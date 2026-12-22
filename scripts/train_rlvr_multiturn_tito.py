#!/usr/bin/env python3
"""
Token-Native Multi-Turn Lean 4.36.0 TITO GRPO/RLVR on $0 Fireworks Free Serverless Training.

Key invariants (verified locally before any remote session):
1. Raw token-ID concatenation across turns (preserves genuine `<|content_thinking|>` tokens verbatim;
   never re-tokenizes assistant text).
2. Hand-built user/compiler feedback gap tokens via `Inkling2Renderer.render_message(...)`
   (strips Inkling 2's effort preamble so `"Thinking effort level:"` appears ONCE at turn 0,
   avoiding the duplicate-header bug in single-message `build_generation_prompt`).
3. Full MoE R3 Router Replay alignment (`routing_matrices` + capture references padded with
   `reference_gaps` across prompt and Lean compiler feedback tokens, `len == len(tokens) - 1`).
4. Pure verified-only binary kernel reward `{1.0, 0.0}` with Goedel-Prover-V2 `(0, 0.75]` filter.
5. Logs ALL rollouts (wins and failures with exact Lean diagnostics) to `all_rollouts.jsonl`,
   verified wins to `harvested_wins.jsonl`, and multi-turn recoveries to `harvested_recoveries.jsonl`.
6. Strictly `$0` (`training_tier="free"`) with guaranteed session deletion in `finally`.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import functools
import json
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.fireworks_guard import INKLING_BASE_MODEL, INKLING_RENDERER, INKLING_TOKENIZER_MODEL
from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.harness import (
    ExtractionStatus,
    SYSTEM_PROMPT_PERSISTENT,
    _clean_lean_stderr,
    _suggest_lemmas_for_unknowns,
    extract_lean_submission,
    opaque_problem_id,
)

_CAPTURE_FIELDS = (
    "top_sampling_references",
    "sampling_mask_references",
    "sample_extra_references",
)


def build_tito_prompt_row(item: dict[str, Any]) -> dict[str, Any]:
    prelude = (item.get("prelude_code") or "").strip()
    prelude_note = (
        f"\nOpened namespaces/prelude in `Spec`:\n```lean\n{prelude}\n```\n"
        if prelude
        else ""
    )
    user_body = (
        f"Problem ID: {opaque_problem_id(item['problem_id'])}\n"
        f"Allowed trusted imports (already imported by `Spec`): {', '.join(item['imports'])}\n"
        f"{prelude_note}\n"
        f"Target statement (`Spec.TargetStatement : Prop`):\n```lean\n{item['target_statement']}\n```\n\n"
        "Submit a complete Lean 4 file starting with `import Spec` defining either:\n"
        "- `namespace Submission ... theorem proof : Spec.TargetStatement := ... end Submission`, OR\n"
        "- `namespace Submission ... theorem disproof : Spec.NegatedTargetStatement := ... end Submission`."
    )
    return {
        "problem_id": item["problem_id"],
        "imports": list(item["imports"]),
        "prelude_code": prelude,
        "target_statement": item["target_statement"],
        "ground_truth": item["ground_truth"],
        "theorem_family": item.get("theorem_family", item["problem_id"]),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_PERSISTENT},
            {"role": "user", "content": user_body},
        ],
    }


def encode_user_gap_tokens(renderer: Any, feedback_text: str, turn_index: int) -> list[int]:
    """Encode a follow-up user/compiler feedback turn WITHOUT re-emitting Inkling 2's effort header.

    Uses `renderer.render_message` directly, which strips `self._effort` on non-system messages
    and returns exact `<|message_user|><|content_text|>...<|end_message|>` token IDs.
    """
    from fireworks.training import sdk
    from training.renderer.base import RenderContext

    rendered = renderer.render_message(
        {"role": "user", "content": feedback_text},
        RenderContext(idx=turn_index, is_last=False),
    )
    tokens: list[int] = []
    chunks = ([rendered.header] if rendered.header else []) + list(rendered.output)
    for chunk in chunks:
        if not isinstance(chunk, sdk.EncodedTextChunk):
            raise RuntimeError(f"Expected text chunk for Lean feedback gap, got {type(chunk).__name__}")
        tokens.extend(int(t) for t in chunk.tokens)
    return tokens


def grade_turn_and_build_feedback(
    *,
    completion_text: str,
    row: dict[str, Any],
    grader: TrustedGrader,
    parse_ok: bool,
    seen_codes: set[str],
    enable_lemma_hints: bool = True,
) -> dict[str, Any]:
    """Grade one turn with the trusted Lean 4.36.0 kernel and build exact compiler feedback on rejection."""
    if not parse_ok or not completion_text or not completion_text.strip():
        reason = "Malformed or truncated completion." if not parse_ok else "Empty completion."
        return {
            "verified": False,
            "reward": 0.0,
            "drop_rollout": False,
            "stop_episode": False,
            "extraction_status": "parse_failed" if not parse_ok else "empty",
            "claim_mode": None,
            "grade_outcome": None,
            "grade_error": reason,
            "compiler_stderr": "",
            "feedback": (
                f"Previous attempt failed formatting ({reason}).\n"
                "Keep reasoning concise and submit one complete ```lean code block starting with `import Spec` "
                "defining either `theorem Submission.proof : Spec.TargetStatement` or "
                "`theorem Submission.disproof : Spec.NegatedTargetStatement`."
            ),
        }

    extraction = extract_lean_submission(completion_text)
    if extraction.status != ExtractionStatus.OK or extraction.code is None or extraction.claim_mode is None:
        reason = extraction.reason or str(extraction.status)
        return {
            "verified": False,
            "reward": 0.0,
            "drop_rollout": False,
            "stop_episode": False,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode) if extraction.claim_mode else None,
            "grade_outcome": None,
            "grade_error": reason,
            "compiler_stderr": "",
            "feedback": (
                f"No valid Lean 4 submission extracted ({reason}).\n"
                "Submit a single complete ```lean code block starting with `import Spec` defining either "
                "`theorem Submission.proof : Spec.TargetStatement` or "
                "`theorem Submission.disproof : Spec.NegatedTargetStatement`."
            ),
        }

    spec = ProblemSpec(
        problem_id=row["problem_id"],
        imports=tuple(row["imports"]),
        prelude_code=row.get("prelude_code", ""),
        target_statement=row["target_statement"],
        spec_provenance_reviewed=True,
    )
    res = grader.grade(spec=spec, candidate_code=extraction.code, mode=extraction.claim_mode)
    if res.infrastructure_failure:
        return {
            "verified": False,
            "reward": 0.0,
            "drop_rollout": True,
            "stop_episode": True,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode),
            "grade_outcome": str(res.outcome),
            "grade_error": res.error,
            "compiler_stderr": "",
            "feedback": "",
        }
    gt = str(row["ground_truth"]).strip().upper()
    verified_match = (
        (gt == "PROVED" and res.verified and res.outcome == GradeOutcome.PROVED)
        or (gt == "DISPROVED" and res.verified and res.outcome == GradeOutcome.DISPROVED)
    )
    if verified_match:
        return {
            "verified": True,
            "reward": 1.0,
            "drop_rollout": False,
            "stop_episode": True,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode),
            "grade_outcome": str(res.outcome),
            "grade_error": None,
            "compiler_stderr": "",
            "feedback": "",
        }

    # Note: Do NOT leak ground truth in feedback! Give ONLY real Lean 4.36.0 compiler diagnostics
    # + allowed-import lemma suggestions, matching evaluation conditions 100%.
    code_norm = " ".join(extraction.code.split())
    repeated = code_norm in seen_codes
    seen_codes.add(code_norm)

    obstruction = res.error or "Submission rejected by Lean 4 grader."
    cleaned_stderr = _clean_lean_stderr(res.compiler_stderr, max_chars=2000) if res.compiler_stderr else ""
    if cleaned_stderr:
        obstruction += f"\nLean stderr:\n{cleaned_stderr}"

    suggestions = ""
    if enable_lemma_hints and cleaned_stderr and "Unknown identifier" in cleaned_stderr:
        suggestions = _suggest_lemmas_for_unknowns(spec.imports, cleaned_stderr, timeout_s=8.0)

    feedback = (
        f"Trusted Lean 4 Grader rejected attempt ({res.outcome}):\n{obstruction}\n\n"
        "Diagnose the exact obstruction and pivot strategy (or test ¬P counterexample)."
    )
    if repeated:
        feedback += (
            "\n\n[REPEAT_DETECTED] Your submission repeated a previous failing Lean proof verbatim. "
            "Change lemma names, tactic path, or test a counterexample."
        )
    if suggestions:
        feedback += f"\n\nAvailable declarations in the allowed imports:\n{suggestions}"

    return {
        "verified": False,
        "reward": 0.0,
        "drop_rollout": False,
        "stop_episode": False,
        "extraction_status": str(extraction.status),
        "claim_mode": str(extraction.claim_mode),
        "grade_outcome": str(res.outcome),
        "grade_error": res.error,
        "compiler_stderr": cleaned_stderr,
        "feedback": feedback,
    }


def assemble_multiturn_rollout_sample(
    *,
    initial_prompt_ids: list[int],
    turn_records: list[dict[str, Any]],
    reward: float,
) -> Any:
    """Stitch token-native multi-turn completions, logprobs, loss mask, and MoE R3 routes
    into a single `RolloutSample` with strict 1:1 alignment.
    """
    from fireworks.training.sdk.routing import concat_routing
    from training.utils.rl.router_replay import reference_gaps
    from training.utils.rl.rollout.types import RolloutSample

    if not turn_records:
        raise ValueError("Cannot assemble empty multi-turn rollout.")

    tokens: list[int] = list(initial_prompt_ids)
    logprobs: list[float] = [0.0] * len(initial_prompt_ids)
    has_raw_lp = all(tr.get("raw_logprobs") is not None for tr in turn_records)
    raw_logprobs: list[float] | None = ([0.0] * len(initial_prompt_ids)) if has_raw_lp else None
    loss_mask: list[int] = [0] * len(initial_prompt_ids)

    first_routes = turn_records[0].get("routing_matrices")
    has_routes = first_routes is not None
    response_routes = reference_gaps(0) if has_routes else None

    capture_refs: dict[str, Any] = {
        key: reference_gaps(0)
        for key in _CAPTURE_FIELDS
        if turn_records[0].get(key) is not None
    }

    texts: list[str] = []
    for idx, tr in enumerate(turn_records):
        gap: list[int] = list(tr.get("gap_tokens") or [])
        if idx == 0 and gap:
            raise ValueError("Turn 0 must not carry gap_tokens; initial prompt is passed separately.")
        if gap:
            tokens.extend(gap)
            logprobs.extend([0.0] * len(gap))
            if raw_logprobs is not None:
                raw_logprobs.extend([0.0] * len(gap))
            loss_mask.extend([0] * len(gap))
            if response_routes is not None:
                response_routes = concat_routing(response_routes, reference_gaps(len(gap)))
            for key in capture_refs:
                capture_refs[key] = concat_routing(capture_refs[key], reference_gaps(len(gap)))

        comp: list[int] = list(tr["completion_tokens"])
        comp_lp: list[float] = [float(x) for x in tr["completion_logprobs"]]
        if len(comp) != len(comp_lp):
            raise ValueError(f"Turn {idx}: completion_tokens ({len(comp)}) != logprobs ({len(comp_lp)})")

        tokens.extend(comp)
        logprobs.extend(comp_lp)
        if raw_logprobs is not None:
            raw_lp = [float(x) for x in tr["raw_logprobs"]]
            if len(raw_lp) != len(comp):
                raw_logprobs = None
            else:
                raw_logprobs.extend(raw_lp)
        loss_mask.extend([1] * len(comp))

        if response_routes is not None:
            t_routes = tr.get("routing_matrices")
            if t_routes is None or len(t_routes) != len(comp):
                raise ValueError(f"Turn {idx}: missing or misaligned R3 routing_matrices")
            response_routes = concat_routing(response_routes, t_routes)
        for key in list(capture_refs.keys()):
            t_ref = tr.get(key)
            if t_ref is None or len(t_ref) != len(comp):
                raise ValueError(f"Turn {idx}: missing or misaligned {key}")
            capture_refs[key] = concat_routing(capture_refs[key], t_ref)

        texts.append(str(tr.get("text", "")))

    full_routing = None
    if response_routes is not None:
        full_routing = concat_routing(reference_gaps(len(initial_prompt_ids) - 1), response_routes)
        if len(full_routing) != len(tokens) - 1:
            raise ValueError(
                f"R3 alignment mismatch: len(routing)={len(full_routing)} != len(tokens)-1={len(tokens) - 1}"
            )
    full_captures = {
        key: concat_routing(reference_gaps(len(initial_prompt_ids) - 1), refs)
        for key, refs in capture_refs.items()
    }

    return RolloutSample(
        tokens=tokens,
        logprobs=logprobs,
        raw_logprobs=raw_logprobs,
        loss_mask=loss_mask,
        routing_matrices=full_routing,
        **full_captures,
        reward=float(reward),
        finish_reason=str(turn_records[-1].get("finish_reason", "stop")),
        text="\n".join(texts),
    )


def goedel_v2_dynamic_filter(group: Any) -> bool:
    """Goedel-Prover-V2 filter: train ONLY on groups with verified pass rate in (0, 0.75]."""
    rewards = getattr(group, "rewards", None) or []
    if not rewards:
        return False
    wins = sum(1 for r in rewards if r >= 0.99)
    return wins > 0 and (wins / len(rewards)) <= 0.75


def make_multiturn_tito_rollout_fn(
    setup: Any,
    *,
    grader: TrustedGrader,
    max_turns: int = 3,
    max_seq_len: int = 32768,
    max_turn_tokens: int = 6144,
    max_lean_concurrency: int = 12,
    reasoning_effort: float = 0.6,
    wins_jsonl: Path | None = None,
    recoveries_jsonl: Path | None = None,
    all_rollouts_jsonl: Path | None = None,
    enable_lemma_hints: bool = True,
) -> Any:
    from training.renderer import get_text_content
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.data import prepare_sampling_messages
    from training.utils.rl.rollout.renderer import (
        _completion_logprobs_from_sampled_completion,
        _is_parse_success,
        _parse_completion,
        model_input_to_token_ids,
    )
    from training.utils.rl.rollout.types import RolloutRun

    renderer = Inkling2Renderer(setup.tokenizer, reasoning_effort=reasoning_effort)
    sampler = setup.sampler
    sem = asyncio.Semaphore(max(1, max_lean_concurrency))
    log_lock = asyncio.Lock()
    win_counts: dict[str, int] = {}

    stop = renderer.get_stop_sequences()
    stop_strings = [setup.tokenizer.decode([s], skip_special_tokens=False) for s in stop]

    async def rollout_fn(row: dict[str, Any]) -> RolloutRun | None:
        initial_msgs = prepare_sampling_messages(row.get("messages", []))
        initial_model_input = renderer.build_generation_prompt(initial_msgs)
        initial_prompt_ids = model_input_to_token_ids(initial_model_input)
        running_prompt_ids = list(initial_prompt_ids)

        seen_codes: set[str] = set()
        turn_records: list[dict[str, Any]] = []
        turn_logs: list[dict[str, Any]] = []
        chat_history: list[dict[str, Any]] = list(initial_msgs)
        final_reward = 0.0

        for turn_idx in range(1, max_turns + 1):
            remaining_ctx = max_seq_len - len(running_prompt_ids) - 16
            if remaining_ctx < 256:
                break

            sk: dict[str, Any] = dict(setup.sample_kwargs or {})
            sk["n"] = 1
            sk["max_tokens"] = min(int(sk.get("max_tokens", max_turn_tokens)), max_turn_tokens, remaining_ctx)
            sk["stop"] = stop_strings

            completions = await sampler.sample_with_prompt_tokens(running_prompt_ids, **sk)
            if not completions:
                break
            c = completions[0]
            prompt_len = int(c.prompt_len)
            out_tokens = list(c.full_tokens[prompt_len:])
            if not out_tokens:
                break

            out_logprobs = _completion_logprobs_from_sampled_completion(
                c,
                prompt_len=prompt_len,
                completion_len=len(out_tokens),
                attr="sampling_logprobs",
                source="sampling_logprobs",
                required=True,
            )
            if out_logprobs is None:
                break
            raw_logprobs = _completion_logprobs_from_sampled_completion(
                c,
                prompt_len=prompt_len,
                completion_len=len(out_tokens),
                attr="inference_logprobs",
                source="raw inference logprobs",
                required=False,
            )

            parsed_msg, termination = _parse_completion(renderer, chat_history, out_tokens)
            parse_ok = _is_parse_success(termination)
            text = get_text_content(parsed_msg)

            async with sem:
                grade_info = await asyncio.to_thread(
                    grade_turn_and_build_feedback,
                    completion_text=text,
                    row=row,
                    grader=grader,
                    parse_ok=parse_ok,
                    seen_codes=seen_codes,
                    enable_lemma_hints=enable_lemma_hints,
                )

            gap_tokens_for_this_turn = turn_records[-1].pop("_next_gap", []) if turn_records else []
            t_rec: dict[str, Any] = {
                "gap_tokens": gap_tokens_for_this_turn,
                "completion_tokens": out_tokens,
                "completion_logprobs": out_logprobs,
                "raw_logprobs": raw_logprobs,
                "routing_matrices": getattr(c, "routing_matrices", None),
                "finish_reason": getattr(c, "finish_reason", "stop"),
                "text": text,
            }
            for key in _CAPTURE_FIELDS:
                t_rec[key] = getattr(c, key, None)
            turn_records.append(t_rec)

            turn_logs.append(
                {
                    "turn_index": turn_idx,
                    "completion_tokens": len(out_tokens),
                    "parse_ok": parse_ok,
                    "extraction_status": grade_info["extraction_status"],
                    "claim_mode": grade_info["claim_mode"],
                    "grade_outcome": grade_info["grade_outcome"],
                    "grade_error": grade_info["grade_error"],
                    "compiler_stderr": grade_info["compiler_stderr"],
                    "feedback_message": grade_info["feedback"],
                    "text": text,
                }
            )
            chat_history.append(parsed_msg)
            running_prompt_ids.extend(out_tokens)

            if grade_info.get("drop_rollout"):
                return None

            if grade_info["verified"]:
                final_reward = 1.0
                break
            if grade_info["stop_episode"] or turn_idx >= max_turns:
                break

            feedback = grade_info["feedback"]
            gap_tokens = encode_user_gap_tokens(renderer, feedback, turn_idx)
            if len(running_prompt_ids) + len(gap_tokens) + 256 >= max_seq_len:
                break
            t_rec["_next_gap"] = gap_tokens
            running_prompt_ids.extend(gap_tokens)
            chat_history.append({"role": "user", "content": feedback})

        if not turn_records:
            return None
        turn_records[-1].pop("_next_gap", None)

        sample = assemble_multiturn_rollout_sample(
            initial_prompt_ids=initial_prompt_ids,
            turn_records=turn_records,
            reward=final_reward,
        )

        pid = str(row["problem_id"])
        async with log_lock:
            log_payload = {
                "problem_id": pid,
                "ground_truth": row["ground_truth"],
                "imports": row["imports"],
                "prelude_code": row["prelude_code"],
                "target_statement": row["target_statement"],
                "reward": final_reward,
                "turns_used": len(turn_records),
                "total_tokens": len(sample.tokens),
                "turn_traces": turn_logs,
                "messages": chat_history,
            }
            if all_rollouts_jsonl is not None:
                with all_rollouts_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(log_payload, default=str) + "\n")
                    fh.flush()
            if final_reward >= 0.99:
                if wins_jsonl is not None and win_counts.get(pid, 0) < 3:
                    win_counts[pid] = win_counts.get(pid, 0) + 1
                    with wins_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(log_payload, default=str) + "\n")
                        fh.flush()
                if recoveries_jsonl is not None and len(turn_records) >= 2:
                    with recoveries_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(log_payload, default=str) + "\n")
                        fh.flush()

        return RolloutRun(segments=[sample], metadata={"turns_used": len(turn_records)})

    return rollout_fn


def run_offline_self_test() -> int:
    """Verify prefix preservation, zero duplicate effort headers, and exact R3 alignment locally ($0)."""
    from fireworks.training.sdk.routing import RoutingReferences
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.rl.rollout.renderer import model_input_to_token_ids
    from training.utils.tokenizers import load_tokenizer

    tok = load_tokenizer(INKLING_TOKENIZER_MODEL)
    ren = Inkling2Renderer(tok, reasoning_effort=0.6)
    init_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_PERSISTENT},
        {"role": "user", "content": "Prove ∀ x : ℝ, x = x."},
    ]
    p0 = model_input_to_token_ids(ren.build_generation_prompt(init_msgs))
    comp1 = tok.encode("<|message_model|><|content_thinking|>Try rfl.<|end_message|><|message_model|><|content_text|>```lean\nimport Spec\n```<|end_message|><|content_model_end_sampling|>", add_special_tokens=False)
    gap1 = encode_user_gap_tokens(ren, "Trusted Lean 4 Grader rejected attempt: unknown identifier foo.", 1)
    p1 = p0 + comp1 + gap1
    comp2 = tok.encode("<|message_model|><|content_thinking|>Fix proof.<|end_message|><|message_model|><|content_text|>```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by intro x; rfl\nend Submission\n```<|end_message|><|content_model_end_sampling|>", add_special_tokens=False)

    assert p1[: len(p0) + len(comp1)] == p0 + comp1, "Prefix invariance broken!"
    decoded_full = tok.decode(p1 + comp2, skip_special_tokens=False)
    effort_count = decoded_full.count("Thinking effort level:")
    assert effort_count == 1, f"Expected exactly 1 effort header, found {effort_count}"
    assert "Thinking effort level:" not in tok.decode(gap1, skip_special_tokens=False), "Gap leaked effort header!"

    from training.utils.rl.router_replay import reference_gaps

    r1 = reference_gaps(len(comp1))
    r2 = reference_gaps(len(comp2))
    sample = assemble_multiturn_rollout_sample(
        initial_prompt_ids=p0,
        turn_records=[
            {
                "gap_tokens": [],
                "completion_tokens": comp1,
                "completion_logprobs": [-0.5] * len(comp1),
                "raw_logprobs": [-0.5] * len(comp1),
                "routing_matrices": r1,
                "finish_reason": "stop",
                "text": "turn1",
            },
            {
                "gap_tokens": gap1,
                "completion_tokens": comp2,
                "completion_logprobs": [-0.2] * len(comp2),
                "raw_logprobs": [-0.2] * len(comp2),
                "routing_matrices": r2,
                "finish_reason": "stop",
                "text": "turn2",
            },
        ],
        reward=1.0,
    )
    assert len(sample.tokens) == len(p0) + len(comp1) + len(gap1) + len(comp2)
    assert sum(sample.loss_mask) == len(comp1) + len(comp2)
    assert sample.loss_mask[: len(p0)] == [0] * len(p0)
    gap_start = len(p0) + len(comp1)
    assert sample.loss_mask[gap_start : gap_start + len(gap1)] == [0] * len(gap1)
    assert len(sample.routing_matrices) == len(sample.tokens) - 1
    from training.utils.rl.rollout.types import RolloutRun, count_trainable_tokens

    run = RolloutRun(segments=[sample], metadata={"turns_used": 2})
    assert count_trainable_tokens(run) == len(comp1) + len(comp2)
    print(
        f"TITO SELF-TEST PASSED: len={len(sample.tokens)}, trainable={count_trainable_tokens(run)}, "
        f"gap_masked={len(gap1)}, effort_headers={effort_count}, R3_len={len(sample.routing_matrices)}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="$0 Fireworks Free Multi-Turn Token-Native Lean 4.36 TITO GRPO/RLVR.")
    ap.add_argument("--self-test", action="store_true", help="Run local offline prefix & R3 alignment self-test ($0).")
    ap.add_argument("--run-name", default="rlvr-v5-tito")
    ap.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "train_analysis_v4.jsonl")
    ap.add_argument("--eval-jsonl", type=Path, nargs="+", default=[REPO_ROOT / "data" / "eval_analysis_v1.jsonl"])
    ap.add_argument("--init-from-checkpoint", default=None)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-rows", type=int, default=400)
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--prompt-groups-per-step", type=int, default=8)
    ap.add_argument("--completions-per-prompt", type=int, default=4)
    ap.add_argument("--max-completion-tokens", type=int, default=6144)
    ap.add_argument("--max-seq-len", type=int, default=32768)
    ap.add_argument("--reasoning-effort", type=float, default=0.6)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-concurrency", type=int, default=32)
    ap.add_argument("--max-lean-concurrency", type=int, default=12)
    ap.add_argument("--dcp-save-interval", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "fireworks-training-runs")
    args = ap.parse_args()

    if args.self_test:
        return run_offline_self_test()

    if not os.environ.get("FIREWORKS_API_KEY"):
        raise RuntimeError("FIREWORKS_API_KEY is not set.")

    eval_items: list[dict[str, Any]] = []
    for ep in args.eval_jsonl:
        if ep.is_file():
            eval_items.extend(json.loads(l) for l in ep.read_text(encoding="utf-8").splitlines() if l.strip())
    train_items = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    eval_ids = {x["problem_id"] for x in eval_items}
    eval_hashes = {x["kernel_expr_sha256"] for x in eval_items if x.get("kernel_expr_sha256")}
    eval_families = {x["theorem_family"] for x in eval_items if x.get("theorem_family")}
    for it in train_items:
        if (
            it["problem_id"] in eval_ids
            or it.get("kernel_expr_sha256") in eval_hashes
            or it.get("theorem_family") in eval_families
        ):
            raise RuntimeError(f"Quarantine violation: {it['problem_id']} overlaps held-out eval!")

    # Balance PROVED & DISPROVED (prioritize matched true/false siblings!)
    dis = [x for x in train_items if x["ground_truth"] == "DISPROVED"]
    pro = [x for x in train_items if x["ground_truth"] == "PROVED"]
    ordered: list[dict[str, Any]] = []
    pi, di = 0, 0
    while len(ordered) < min(args.max_rows, len(train_items)):
        for _ in range(2):
            if pi < len(pro) and len(ordered) < args.max_rows:
                ordered.append(pro[pi])
                pi += 1
        if di < len(dis) and len(ordered) < args.max_rows:
            ordered.append(dis[di])
            di += 1
        if pi >= len(pro) and di >= len(dis):
            break

    rl_rows = [build_tito_prompt_row(x) for x in ordered]
    run_tag = f"{args.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    out_dir = args.run_dir / run_tag
    out_dir.mkdir(parents=True, exist_ok=False)

    grader = TrustedGrader(compile_timeout_s=35.0, verify_timeout_s=35.0, spec_timeout_s=45.0)
    print(f"[preflight] Warming local Lean 4.36.0 Spec cache for {len(rl_rows)} TITO RL prompts...", flush=True)

    def _warm(r: dict[str, Any]) -> tuple[str, str | None]:
        sp = ProblemSpec(
            problem_id=r["problem_id"],
            imports=tuple(r["imports"]),
            prelude_code=r["prelude_code"],
            target_statement=r["target_statement"],
            spec_provenance_reviewed=True,
        )
        pr = grader.prepare_locked_spec(sp, verify_cached_audit=False)
        return r["problem_id"], pr.error

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for pid, err in ex.map(_warm, rl_rows):
            if err is not None:
                raise RuntimeError(f"RL prompt Spec failed preflight for {pid}: {err}")

    from training.recipes.experiment import async_rl_loop_serverless
    from training.recipes.experiment.async_rl_loop_serverless import Config
    from training.utils import WandBConfig
    from training.utils.data import compute_advantages
    from training.utils.progress import TerminalProgress, progress_stop

    cfg = Config(
        base_model=INKLING_BASE_MODEL,
        tokenizer_model=INKLING_TOKENIZER_MODEL,
        learning_rate=args.lr,
        completions_per_prompt=args.completions_per_prompt,
        prompt_groups_per_step=args.prompt_groups_per_step,
        max_completion_tokens=args.max_completion_tokens,
        max_seq_len=args.max_seq_len,
        temperature=args.temperature,
        epochs=args.epochs,
        shuffle=True,
        seed=args.seed,
        max_rows=len(rl_rows),
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        max_concurrency_rollout_sample=args.max_concurrency,
        min_group_size=args.completions_per_prompt,
        init_from_checkpoint=args.init_from_checkpoint,
        resolved_rows_offset=0 if args.init_from_checkpoint else None,
        log_path=str(out_dir),
        metrics_file=str(out_dir / "metrics.jsonl"),
        dcp_save_interval=args.dcp_save_interval,
        save_final_checkpoint=True,
        training_tier="free",
        wandb=WandBConfig(project=None),
    )

    total_est_steps = max(1, (len(rl_rows) * args.epochs) // args.prompt_groups_per_step)
    captured_session: list[str] = []
    with TerminalProgress(run_dir=out_dir, title="Coscientist 1", open_page=False) as progress:
        def _tracking_progress(event: str, /, **fields: Any) -> None:
            if event == "session_started" and fields.get("session"):
                captured_session.append(str(fields["session"]))
            progress(event, **fields)

        _tracking_progress(
            "run_started",
            method="rl",
            base_model=cfg.base_model,
            total_steps=total_est_steps,
            run_id=run_tag,
        )
        try:
            result = async_rl_loop_serverless.main(
                cfg,
                rollout_fn_factory=functools.partial(
                    make_multiturn_tito_rollout_fn,
                    grader=grader,
                    max_turns=args.max_turns,
                    max_seq_len=args.max_seq_len,
                    max_turn_tokens=args.max_completion_tokens,
                    max_lean_concurrency=args.max_lean_concurrency,
                    reasoning_effort=args.reasoning_effort,
                    wins_jsonl=out_dir / "harvested_wins.jsonl",
                    recoveries_jsonl=out_dir / "harvested_recoveries.jsonl",
                    all_rollouts_jsonl=out_dir / "all_rollouts.jsonl",
                ),
                advantage_fn=compute_advantages,
                dynamic_filter_fn=goedel_v2_dynamic_filter,
                rows=rl_rows,
                progress_fn=_tracking_progress,
            )
            (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            print(json.dumps(result, indent=2, default=str), flush=True)
        except BaseException as exc:
            progress_stop(progress, exc)
            raise
        finally:
            if captured_session:
                try:
                    from fireworks.training.sdk import FireworksClient

                    fw_clean = FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"])
                    try:
                        fw_clean.delete_training_session(captured_session[-1])
                        print(f"[cleanup] Deleted free TITO RLVR session: {captured_session[-1]}", flush=True)
                    finally:
                        fw_clean.close()
                except Exception as clean_exc:
                    print(f"[cleanup] Session delete warning: {clean_exc}", file=sys.stderr, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
