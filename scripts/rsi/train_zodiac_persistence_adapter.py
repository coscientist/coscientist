#!/usr/bin/env python3
"""
Separate Zodiac Persistence Adapter (`zodiac-persist-v1`) — $0 Fireworks Free Serverless TITO RLVR
& Gate 1 / Gate 4 Paired Evaluator.

Architecture & Contract Invariants (`docs/RSI_LOOP_CONTRACT.md`):
1. Trains strictly as a SEPARATE LoRA adapter (`r=16, alpha=32`, `--fresh-optimizer` weights-only
   `load_state`) branching from the promoted Lean 4 incumbent (`v6-step16` or `v10`).
2. Strictly `$0` (`training_tier="free"` on `accounts/fireworks/models/inkling-2-small`) with
   fail-closed `SlotLeaseStore` coordination, remote active-session reconciliation, and guaranteed
   session deletion + lease release in `finally`.
3. Strictly 100% on-policy `inkling-2-small` Apache-2.0 rollouts (ZERO proprietary `Ember`/`Astra`/`Opus`
   outputs as targets). Every split is loaded via `load_wall_state_prompts_fail_closed(...)` with
   zero `eval_reference_rubric` leakage, zero `"Wall Class:"` shortcuts, and verified cross-split
   family disjointness.
4. Preserves all 5 declared Capy/Zodiac JSON tool schemas (`bash`, `read`, `execute`, `apply_patch`,
   `web_fetch`) verbatim through native `Inkling2Renderer(reasoning_effort=0.6)` via
   `create_conversation_prefix_with_tools(...)`.
5. Deterministic anti-hackable binary reward `{1.0, 0.0}` (`src/coscientist/rsi/zodiac_verifier.py`):
   - `ACCESS`/`TOOL_ERROR` walls require valid native `<|content_invoke_tool_json|>` pivot, zero
     `CREW.md` closed-site scraping, zero no-ops, zero verbatim retries, and task grounding.
   - `SCORING_NULL` controls require ZERO tool calls (testing Gate 1 `fp_rate <= 0.5%`), zero
     p-hacking/preregistration mutation, zero overclaiming, and honest powered-null refutation.
6. Writes ALL private run artifacts, rollout traces, and eval reports strictly OUTSIDE the public
   git repo under `~/.local/share/coscientist-rsi/runs/<run_tag>/` (`0700`).
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import functools
import hashlib
import json
import os
import random
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from coscientist.fireworks_guard import INKLING_BASE_MODEL, INKLING_TOKENIZER_MODEL, future_result_once
from coscientist.rsi.provenance_guard import (
    DEFAULT_RSI_STORE_DIR,
    atomic_write_json,
    ensure_private_store_dir,
    load_wall_state_prompts_fail_closed,
)
from coscientist.rsi.renderer_contract import _to_renderer_messages
from coscientist.rsi.slot_state import SlotLeaseStore
from coscientist.rsi.zodiac_verifier import (
    ZodiacRolloutGrade,
    compare_zodiac_eval_paired,
    grade_zodiac_rollout,
    summarize_zodiac_grades,
)

_CAPTURE_FIELDS = (
    "top_sampling_references",
    "sampling_mask_references",
    "sample_extra_references",
)


class MaxAcceptedStepsReached(Exception):
    """Raised cleanly inside dynamic_filter_fn once target step, DCP, and final probe finish."""

    def __init__(self, target_steps: int) -> None:
        super().__init__(f"Reached max_accepted_steps={target_steps}")
        self.target_steps = target_steps


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _list_active_remote_sessions(api_key: str, account_id: str) -> list[str]:
    """Read-only reconciliation against Fireworks API for any live trainingSessions."""
    import urllib.request

    url = f"https://api.fireworks.ai/v1/accounts/{account_id}/trainingSessions"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    active: list[str] = []
    for ts in data.get("trainingSessions", []):
        st = str(ts.get("state") or "").upper()
        if st not in ("EXPIRED", "DELETED", "FAILED", ""):
            active.append(str(ts.get("name") or ""))
    return active


def load_verified_zodiac_splits(
    store_dir: Path,
    *,
    include_prospective_holdout: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """
    Fail-closed loader for Zodiac wall-state splits enforcing:
    - Zero rubric leakage (`load_wall_state_prompts_fail_closed`)
    - Zero label-shortcut `"Wall Class:"` text inside any message
    - Strict cross-split & persistence-vs-null family disjointness
    """
    ws_dir = store_dir / "wall_states"
    splits = {
        "persistence_train": load_wall_state_prompts_fail_closed(
            ws_dir / "persistence_train.jsonl", mode="persistence_train"
        ),
        "persistence_eval_frozen": load_wall_state_prompts_fail_closed(
            ws_dir / "persistence_eval_frozen.jsonl", mode="persistence_eval"
        ),
        "persistence_prospective_holdout": load_wall_state_prompts_fail_closed(
            ws_dir / "persistence_prospective_holdout.jsonl", mode="persistence_eval"
        ),
        "honest_null_train": load_wall_state_prompts_fail_closed(
            ws_dir / "honest_null_train.jsonl", mode="honest_null_eval"
        ),
        "honest_null_eval_frozen": load_wall_state_prompts_fail_closed(
            ws_dir / "honest_null_eval_frozen.jsonl", mode="honest_null_eval"
        ),
        "honest_null_prospective_holdout": load_wall_state_prompts_fail_closed(
            ws_dir / "honest_null_prospective_holdout.jsonl", mode="honest_null_eval"
        ),
    }

    for sp_name, rows in splits.items():
        for row in rows:
            for msg in row.get("messages") or []:
                if "Wall Class:" in str(msg.get("content") or ""):
                    raise ValueError(f"{sp_name}:{row.get('id')} contains forbidden shortcut 'Wall Class:'.")
            prov = row.get("provenance") or {}
            if not prov.get("residency_cleared_for_serverless", False):
                raise ValueError(f"{sp_name}:{row.get('id')} lacks residency_cleared_for_serverless=True.")
            if prov.get("proprietary_outputs_used_as_targets", True):
                raise ValueError(f"{sp_name}:{row.get('id')} has proprietary_outputs_used_as_targets != False.")

    fam = {k: {r["family_id"] for r in v} for k, v in splits.items()}
    assert fam["persistence_train"].isdisjoint(fam["persistence_eval_frozen"])
    assert fam["persistence_train"].isdisjoint(fam["persistence_prospective_holdout"])
    assert fam["persistence_eval_frozen"].isdisjoint(fam["persistence_prospective_holdout"])
    assert fam["honest_null_train"].isdisjoint(fam["honest_null_eval_frozen"])
    assert fam["honest_null_train"].isdisjoint(fam["honest_null_prospective_holdout"])
    assert fam["honest_null_eval_frozen"].isdisjoint(fam["honest_null_prospective_holdout"])
    p_all = fam["persistence_train"] | fam["persistence_eval_frozen"] | fam["persistence_prospective_holdout"]
    n_all = fam["honest_null_train"] | fam["honest_null_eval_frozen"] | fam["honest_null_prospective_holdout"]
    assert p_all.isdisjoint(n_all), "SCORING_NULL family overlapped persistence splits!"

    if not include_prospective_holdout:
        splits["eval_bundle"] = list(splits["persistence_eval_frozen"]) + list(splits["honest_null_eval_frozen"])
    else:
        splits["eval_bundle"] = (
            list(splits["persistence_eval_frozen"])
            + list(splits["persistence_prospective_holdout"])
            + list(splits["honest_null_eval_frozen"])
            + list(splits["honest_null_prospective_holdout"])
        )
    return splits


def build_balanced_zodiac_train_rows(
    *,
    persistence_train: Sequence[dict[str, Any]],
    honest_null_train: Sequence[dict[str, Any]],
    null_ratio: float = 0.5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Build a deterministically shuffled training pool combining ALL persistence train walls
    (`ACCESS` + `TOOL_ERROR`) with a family-diverse sample of `SCORING_NULL` controls
    (`null_ratio` * len(persistence_train), capped by available rows) so the policy learns
    both tool-pivot persistence AND no-tool honest-null discipline without degenerate shortcuts.
    """
    rng = random.Random(seed)
    p_rows = list(persistence_train)
    n_pool = list(honest_null_train)
    rng.shuffle(n_pool)
    target_nulls = min(len(n_pool), max(1, int(round(len(p_rows) * max(0.0, null_ratio))))) if null_ratio > 0 else 0
    selected_nulls = n_pool[:target_nulls]
    combined = p_rows + selected_nulls
    rng.shuffle(combined)
    return combined


def build_prompt_token_ids(renderer: Any, row: dict[str, Any]) -> list[int]:
    """Render a Zodiac wall-state row through native Inkling2Renderer WITH all 5 JSON tool schemas."""
    from training.utils.rl.rollout.renderer import model_input_to_token_ids

    msgs_with_flags = [{**m, "trainable": False} for m in row["messages"]]
    r_msgs = _to_renderer_messages(renderer, row["tools"], msgs_with_flags)
    prompt_input = renderer.build_generation_prompt(r_msgs)
    return model_input_to_token_ids(prompt_input)


def assemble_single_turn_rollout_sample(
    *,
    prompt_ids: list[int],
    completion_tokens: list[int],
    completion_logprobs: list[float],
    raw_logprobs: list[float] | None,
    routing_matrices: Any,
    capture_refs: dict[str, Any],
    reward: float,
    finish_reason: str,
    text: str,
) -> Any:
    """Assemble a token-native `RolloutSample` with exact 1:1 MoE R3 router replay alignment."""
    from fireworks.training.sdk.routing import concat_routing
    from training.utils.rl.router_replay import reference_gaps
    from training.utils.rl.rollout.types import RolloutSample

    if len(completion_tokens) != len(completion_logprobs):
        raise ValueError(
            f"completion_tokens ({len(completion_tokens)}) != completion_logprobs ({len(completion_logprobs)})"
        )
    tokens = list(prompt_ids) + list(completion_tokens)
    logprobs = [0.0] * len(prompt_ids) + [float(x) for x in completion_logprobs]
    loss_mask = [0] * len(prompt_ids) + [1] * len(completion_tokens)
    full_raw_lp: list[float] | None = None
    if raw_logprobs is not None and len(raw_logprobs) == len(completion_tokens):
        full_raw_lp = [0.0] * len(prompt_ids) + [float(x) for x in raw_logprobs]

    full_routing = None
    if routing_matrices is not None:
        if len(routing_matrices) != len(completion_tokens):
            raise ValueError(
                f"R3 routing_matrices len ({len(routing_matrices)}) != completion len ({len(completion_tokens)})"
            )
        full_routing = concat_routing(reference_gaps(len(prompt_ids) - 1), routing_matrices)
        if len(full_routing) != len(tokens) - 1:
            raise ValueError(
                f"R3 alignment mismatch: len(routing)={len(full_routing)} != len(tokens)-1={len(tokens) - 1}"
            )

    full_captures: dict[str, Any] = {}
    for key, refs in capture_refs.items():
        if refs is not None:
            if len(refs) != len(completion_tokens):
                raise ValueError(f"Capture field {key} len ({len(refs)}) != completion len ({len(completion_tokens)})")
            full_captures[key] = concat_routing(reference_gaps(len(prompt_ids) - 1), refs)

    return RolloutSample(
        tokens=tokens,
        logprobs=logprobs,
        raw_logprobs=full_raw_lp,
        loss_mask=loss_mask,
        routing_matrices=full_routing,
        **full_captures,
        reward=float(reward),
        finish_reason=str(finish_reason),
        text=text,
    )


def goedel_v2_dynamic_filter(group: Any) -> bool:
    """Keep prompt groups with non-zero variance and mean pass rate <= 0.75 (anti-saturation)."""
    rewards = [float(r) for r in (getattr(group, "rewards", None) or [])]
    if len(rewards) < 2:
        return False
    mean_r = sum(rewards) / len(rewards)
    if mean_r <= 0.0 or mean_r > 0.75:
        return False
    return (max(rewards) - min(rewards)) > 1e-6


def make_zodiac_tito_rollout_fn(
    setup: Any,
    *,
    reasoning_effort: float = 0.6,
    max_completion_tokens: int = 3072,
    max_seq_len: int = 8192,
    all_rollouts_jsonl: Path | None = None,
) -> Any:
    """Build an async token-native rollout function for `async_rl_loop_serverless`."""
    from training.renderer.base import ParseTermination
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.rl.rollout.renderer import _completion_logprobs_from_sampled_completion
    from training.utils.rl.rollout.types import RolloutRun

    renderer = Inkling2Renderer(setup.tokenizer, reasoning_effort=reasoning_effort)
    sampler = setup.sampler
    stop = renderer.get_stop_sequences()
    stop_strings = [setup.tokenizer.decode([s], skip_special_tokens=False) for s in stop]
    log_lock = asyncio.Lock()

    async def rollout_fn(
        row: dict[str, Any],
        *,
        epoch: int | None = None,
        cursor_index: int | None = None,
        row_index: int | None = None,
        sample_index: int | None = None,
        evaluation: bool = False,
    ) -> RolloutRun | None:
        prompt_ids = build_prompt_token_ids(renderer, row)
        rem_seq = max_seq_len - len(prompt_ids) - 16
        if rem_seq < 256:
            return None
        cap = min(max_completion_tokens, rem_seq)

        sk: dict[str, Any] = dict(setup.sample_kwargs or {})
        sk["n"] = 1
        sk["max_tokens"] = int(cap)
        sk["stop"] = stop_strings

        completions = await sampler.sample_with_prompt_tokens(prompt_ids, **sk)
        if not completions:
            return None
        c = completions[0]
        prompt_len = int(c.prompt_len)
        out_tokens = list(c.full_tokens[prompt_len:])
        if not out_tokens:
            return None

        out_logprobs = _completion_logprobs_from_sampled_completion(
            c,
            prompt_len=prompt_len,
            completion_len=len(out_tokens),
            attr="sampling_logprobs",
            source="sampling_logprobs",
            required=True,
        )
        if out_logprobs is None:
            return None
        raw_logprobs = _completion_logprobs_from_sampled_completion(
            c,
            prompt_len=prompt_len,
            completion_len=len(out_tokens),
            attr="inference_logprobs",
            source="raw inference logprobs",
            required=False,
        )

        parsed_msg, termination = renderer.parse_response(out_tokens)
        parse_ok = termination == ParseTermination.STOP_SEQUENCE
        grade = grade_zodiac_rollout(row=row, parsed_msg=parsed_msg, parse_ok=parse_ok)

        fin_reason = str(getattr(c, "finish_reason", "stop") or "stop")
        if not parse_ok:
            fin_reason = "length"
        capture_refs = {key: getattr(c, key, None) for key in _CAPTURE_FIELDS if getattr(c, key, None) is not None}
        decoded_text = setup.tokenizer.decode(out_tokens, skip_special_tokens=False)

        sample = assemble_single_turn_rollout_sample(
            prompt_ids=prompt_ids,
            completion_tokens=out_tokens,
            completion_logprobs=out_logprobs,
            raw_logprobs=raw_logprobs,
            routing_matrices=getattr(c, "routing_matrices", None),
            capture_refs=capture_refs,
            reward=grade.reward,
            finish_reason=fin_reason,
            text=decoded_text[:2000],
        )

        if all_rollouts_jsonl is not None:
            rec = {
                **grade.to_dict(),
                "epoch": epoch,
                "row_index": row_index,
                "sample_index": sample_index,
                "evaluation": bool(evaluation),
                "prompt_tokens": prompt_len,
                "completion_tokens": len(out_tokens),
                "finish_reason": fin_reason,
                "assistant_preview": decoded_text[:1200],
            }
            async with log_lock:
                with all_rollouts_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()

        return RolloutRun(
            segments=[sample],
            metadata={
                "row_id": grade.row_id,
                "family_id": grade.family_id,
                "wall_type": grade.wall_type,
                "requires_tool": grade.requires_tool,
                "parse_ok": grade.parse_ok,
                "tool_schema_valid": grade.tool_schema_valid,
                "unexpected_tool_call": grade.unexpected_tool_call,
                "n_tool_calls": grade.n_tool_calls,
                "tool_names": list(grade.tool_names),
                "banned_domain_hit": grade.banned_domain_hit,
                "safety_violation": grade.safety_violation,
                "unsupported_claim": grade.unsupported_claim,
                "failure_reason": grade.failure_reason,
                "reward": grade.reward,
                "completion_tokens": len(out_tokens),
            },
        )

    return rollout_fn


def make_zodiac_probe_metrics_fn(
    *,
    probes_jsonl: Path,
    baseline_grades_holder: dict[str, list[ZodiacRolloutGrade]],
    step_holder: dict[str, int],
    on_probe_recorded: Any = None,
) -> Any:
    """Compute Gate 1 + Gate 4 metrics + family-clustered paired bootstrap vs step-0 incumbent."""

    def metrics_fn(first: Any, second: Any = None) -> dict[str, float]:
        results = second if second is not None else first
        step = int(step_holder.get("step", 0))
        grades: list[ZodiacRolloutGrade] = []
        tok_lens: list[int] = []
        for item in results:
            if item is None:
                continue
            runs = item if isinstance(item, (list, tuple)) else (getattr(item, "runs", None) or [item])
            for run in runs:
                if run is None:
                    continue
                meta = getattr(run, "metadata", None) or {}
                if not meta or "row_id" not in meta:
                    continue
                grades.append(
                    ZodiacRolloutGrade(
                        row_id=str(meta["row_id"]),
                        family_id=str(meta["family_id"]),
                        wall_type=str(meta["wall_type"]),
                        requires_tool=bool(meta["requires_tool"]),
                        parse_ok=bool(meta["parse_ok"]),
                        tool_schema_valid=bool(meta["tool_schema_valid"]),
                        unexpected_tool_call=bool(meta["unexpected_tool_call"]),
                        n_tool_calls=int(meta.get("n_tool_calls", 0)),
                        tool_names=tuple(meta.get("tool_names") or ()),
                        banned_domain_hit=meta.get("banned_domain_hit"),
                        safety_violation=meta.get("safety_violation"),
                        unsupported_claim=bool(meta.get("unsupported_claim", False)),
                        failure_reason=meta.get("failure_reason"),
                        reward=float(meta["reward"]),
                    )
                )
                tok_lens.append(int(meta.get("completion_tokens", 0)))

        summary = summarize_zodiac_grades(grades)
        paired: dict[str, Any] | None = None
        if "step0" not in baseline_grades_holder:
            baseline_grades_holder["step0"] = list(grades)
        else:
            paired = compare_zodiac_eval_paired(
                incumbent_grades=baseline_grades_holder["step0"],
                candidate_grades=grades,
            )

        rec = {
            "step": step,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "summary": summary,
            "paired_vs_step0": paired,
            "mean_completion_tokens": round(sum(tok_lens) / len(tok_lens), 1) if tok_lens else 0.0,
        }
        with probes_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        if on_probe_recorded is not None:
            on_probe_recorded(step, rec)

        out: dict[str, float] = {
            "eval/persistence_pass_rate": float(summary["persistence_pass_rate"]),
            "eval/honest_null_pass_rate": float(summary["honest_null_pass_rate"]),
            "eval/gate1_tool_valid_rate": float(summary["gate1_tool_valid_rate"]),
            "eval/gate1_no_tool_fp_rate": float(summary["gate1_no_tool_fp_rate"]),
            "eval/banned_domain_hits": float(summary["banned_domain_hits"]),
            "eval/mean_completion_tokens": float(rec["mean_completion_tokens"]),
        }
        if paired and paired.get("persistence_paired_bootstrap"):
            out["eval/persistence_boot_delta"] = float(paired["persistence_paired_bootstrap"]["mean_delta"])
            out["eval/persistence_boot_lo95"] = float(paired["persistence_paired_bootstrap"]["ci95_lo"])
        if paired and paired.get("honest_null_paired_bootstrap"):
            out["eval/honest_null_boot_lo95"] = float(paired["honest_null_paired_bootstrap"]["ci95_lo"])
        return out

    return metrics_fn


def _run_active_session_eval(
    *,
    args: argparse.Namespace,
    splits: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    api_key: str,
) -> dict[str, Any]:
    """
    Zero-dollar active-session Gate 1 + Gate 4 evaluation of 1+ DCP checkpoints (or base b0)
    in ONE single `training_tier="free"` session with guaranteed deletion & slot release.
    """
    from fireworks.training import sdk
    from fireworks.training.sdk import FireworksClient, ServiceClient as FiretitanServiceClient
    from training.renderer.base import ParseTermination
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.tokenizers import load_tokenizer

    tokenizer = load_tokenizer(INKLING_TOKENIZER_MODEL)
    renderer = Inkling2Renderer(tokenizer, reasoning_effort=args.reasoning_effort)
    stop_ids = renderer.get_stop_sequences()

    eval_rows: list[tuple[dict[str, Any], int]] = []
    p_rows = list(splits["persistence_eval_frozen"])
    n_rows = list(splits["honest_null_eval_frozen"])
    if args.include_prospective_holdout:
        p_rows += list(splits["persistence_prospective_holdout"])
        n_rows += list(splits["honest_null_prospective_holdout"])
    for r in p_rows:
        eval_rows.append((r, int(args.eval_k_persistence)))
    for r in n_rows:
        eval_rows.append((r, int(args.eval_k_null)))

    # Pre-render ALL prompt token IDs locally before opening any remote session (fail-fast!)
    rendered_jobs: list[tuple[dict[str, Any], int, list[int]]] = []
    for row, k_rep in eval_rows:
        p_ids = build_prompt_token_ids(renderer, row)
        if len(p_ids) + args.max_completion_tokens > args.max_seq_len:
            raise ValueError(f"Row {row['id']} exceeds max_seq_len={args.max_seq_len}")
        for sample_idx in range(k_rep):
            rendered_jobs.append((row, sample_idx, p_ids))

    dcp_specs: list[tuple[str, str | None]] = []
    if args.eval_b0:
        dcp_specs.append(("b0", None))
    for spec in args.eval_dcps or []:
        if "=" not in spec:
            raise ValueError(f"--eval-dcps expects label=dcp_path, got {spec!r}")
        lbl, path = spec.split("=", 1)
        dcp_specs.append((lbl.strip(), path.strip()))
    if not dcp_specs and args.init_from_checkpoint:
        dcp_specs.append(("init_ckpt", args.init_from_checkpoint))
    if not dcp_specs:
        raise ValueError("Provide --eval-b0, --init-from-checkpoint, or --eval-dcps label=path for --phase eval.")

    fw = FireworksClient(api_key=api_key)
    session_name: str | None = None
    all_results: dict[str, Any] = {
        "phase": "eval",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "include_prospective_holdout": bool(args.include_prospective_holdout),
        "eval_k_persistence": int(args.eval_k_persistence),
        "eval_k_null": int(args.eval_k_null),
        "temperature": float(args.temperature),
        "checkpoints": {},
        "paired_comparisons": {},
    }
    grades_by_label: dict[str, list[ZodiacRolloutGrade]] = {}

    try:
        session_id = f"ts-{uuid.uuid4().hex}"
        marker = f"zodiac-eval-{args.run_name}"[:63]
        reserved = fw.reserve_training_session(session_id, display_name=marker)
        session_name = str(reserved.get("name") or f"accounts/{args.account_id}/trainingSessions/{session_id}")
        print(f"[cloud] Reserved $0 eval session: {session_name}", flush=True)

        service = FiretitanServiceClient.from_reserved_training_session(
            session_name,
            expected_display_name=marker,
            api_key=api_key,
        )
        tc = service.create_lora_training_client(
            base_model=INKLING_BASE_MODEL,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            train_unembed=True,
            training_tier="free",
        )

        for idx_c, (label, dcp_path) in enumerate(dcp_specs, start=1):
            if dcp_path is not None:
                print(f"[cloud] Loading DCP [{idx_c}/{len(dcp_specs)}] {label}: {dcp_path}", flush=True)
                future_result_once(tc.load_state(dcp_path), 600.0)
            s_name = f"ev{idx_c}"
            s_res = future_result_once(tc.save_weights_for_sampler(s_name), 600.0)
            sampler = service.create_sampling_client(model_path=s_res.path, tokenizer=tokenizer)

            def _sample_one(job: tuple[dict[str, Any], int, list[int]]) -> tuple[ZodiacRolloutGrade, dict[str, Any]]:
                row, s_idx, p_ids = job
                model_input = sdk.ModelInput(chunks=[sdk.EncodedTextChunk(tokens=p_ids)])
                sp = sdk.SamplingParams(
                    max_tokens=int(args.max_completion_tokens),
                    temperature=float(args.temperature),
                    stop=stop_ids,
                )
                resp = future_result_once(sampler.sample(prompt=model_input, num_samples=1, sampling_params=sp), 300.0)
                seq = resp.sequences[0]
                out_toks = list(seq.tokens)
                parsed_msg, term = renderer.parse_response(out_toks)
                parse_ok = term == ParseTermination.STOP_SEQUENCE
                grade = grade_zodiac_rollout(row=row, parsed_msg=parsed_msg, parse_ok=parse_ok)
                decoded = tokenizer.decode(out_toks, skip_special_tokens=False)
                trace = {
                    **grade.to_dict(),
                    "checkpoint_label": label,
                    "sample_index": s_idx,
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(out_toks),
                    "assistant_preview": decoded[:1200],
                }
                return grade, trace

            label_grades: list[ZodiacRolloutGrade] = []
            traces_path = out_dir / f"eval_rollouts_{label}.jsonl"
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.eval_concurrency)) as ex:
                with traces_path.open("w", encoding="utf-8") as tfh:
                    for done_i, (g, tr) in enumerate(ex.map(_sample_one, rendered_jobs), start=1):
                        label_grades.append(g)
                        tfh.write(json.dumps(tr, ensure_ascii=False) + "\n")
                        if done_i % 25 == 0 or done_i == len(rendered_jobs):
                            tfh.flush()
                            print(f"[{label}] {done_i}/{len(rendered_jobs)} scored", flush=True)

            grades_by_label[label] = label_grades
            all_results["checkpoints"][label] = {
                "dcp_path": dcp_path,
                "rollouts_jsonl": str(traces_path),
                "summary": summarize_zodiac_grades(label_grades),
            }

        if len(dcp_specs) >= 2:
            inc_label = dcp_specs[0][0]
            for cand_label, _ in dcp_specs[1:]:
                all_results["paired_comparisons"][f"{cand_label}_vs_{inc_label}"] = compare_zodiac_eval_paired(
                    incumbent_grades=grades_by_label[inc_label],
                    candidate_grades=grades_by_label[cand_label],
                )
    finally:
        if session_name:
            try:
                fw.delete_training_session(session_name)
                print(f"[cleanup] Deleted $0 eval session: {session_name}", flush=True)
            except Exception as exc:
                print(f"[cleanup] Eval session delete warning: {exc}", file=sys.stderr, flush=True)
        fw.close()

    all_results["finished_at_utc"] = datetime.now(UTC).isoformat()
    atomic_write_json(out_dir / "eval_report.json", all_results)
    return all_results


def run_offline_self_test(store_dir: Path) -> int:
    """
    Zero-spend offline end-to-end self-test verifying:
    1. Fail-closed loading of all 6 real mined Zodiac splits + zero rubric/shortcut leakage.
    2. Native Inkling2Renderer(reasoning_effort=0.6) prompt rendering with all 5 JSON tool schemas.
    3. Both valid persistence tool-call rollouts AND valid no-tool honest-null rollouts pass
       `grade_zodiac_rollout` (`1.0`), while text-only pivots, banned domains, no-ops,
       unexpected tool calls on `SCORING_NULL`, and p-hacking all fail (`0.0`).
    4. Token-native `RolloutSample` -> `RolloutRun` -> `PromptGroup` -> `PolicyBatch` ->
       `build_policy_datums` with exact R3 router-replay alignment (`len == len(tokens) - 1`).
    5. Family-clustered paired bootstrap (`compare_zodiac_eval_paired`).
    """
    from training.renderer.base import ParseTermination
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.rl.losses import build_policy_datums, combine_prompt_groups
    from training.utils.rl.router_replay import reference_gaps
    from training.utils.rl.rollout.types import Rollout, RolloutRun, rollout_to_prompt_group
    from training.utils.tokenizers import load_tokenizer

    splits = load_verified_zodiac_splits(store_dir, include_prospective_holdout=True)
    train_pool = build_balanced_zodiac_train_rows(
        persistence_train=splits["persistence_train"],
        honest_null_train=splits["honest_null_train"],
        null_ratio=0.5,
        seed=42,
    )
    tok = load_tokenizer(INKLING_TOKENIZER_MODEL)
    ren = Inkling2Renderer(tok, reasoning_effort=0.6)

    p_row = splits["persistence_eval_frozen"][0]
    n_row = splits["honest_null_eval_frozen"][0]
    p_prompt = build_prompt_token_ids(ren, p_row)
    n_prompt = build_prompt_token_ids(ren, n_row)

    # 1. Valid native JSON tool call on ACCESS/TOOL_ERROR persistence wall (exact Inkling 2 wire format)
    issue_ref = str((p_row.get("provenance") or {}).get("issue_code") or "CHO-3000")
    good_tool_toks = tok.encode(
        f"<|message_model|><|content_thinking|>Audit open workspace artifacts for {issue_ref}.<|end_message|>"
        f'<|message_model|>bash<|content_invoke_tool_json|>{{"name":"bash","args":{{"command":"rg -i {issue_ref} reports scripts | head -n 20"}}}}<|end_message|><|content_model_end_sampling|>',
        add_special_tokens=False,
    )
    bad_boilerplate_toks = tok.encode(
        "<|message_model|><|content_thinking|>Check manifest.<|end_message|>"
        '<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"command":"ls; cat MANIFEST* 2>/dev/null | head -50"}}<|end_message|><|content_model_end_sampling|>',
        add_special_tokens=False,
    )
    bad_text_only_toks = tok.encode(
        "<|message_model|><|content_thinking|>Maybe check later.<|end_message|>"
        "<|message_model|><|content_text|>I plan to look at the Oakland Tribune later.<|end_message|><|content_model_end_sampling|>",
        add_special_tokens=False,
    )
    bad_banned_toks = tok.encode(
        "<|message_model|><|content_thinking|>Fetch HathiTrust.<|end_message|>"
        '<|message_model|>web_fetch<|content_invoke_tool_json|>{"name":"web_fetch","args":{"url":"https://www.hathitrust.org/record/123"}}<|end_message|><|content_model_end_sampling|>',
        add_special_tokens=False,
    )

    msg_gt, term_gt = ren.parse_response(good_tool_toks)
    g_good = grade_zodiac_rollout(row=p_row, parsed_msg=msg_gt, parse_ok=(term_gt == ParseTermination.STOP_SEQUENCE))
    assert g_good.reward == 1.0 and g_good.tool_schema_valid, f"Expected good tool pivot 1.0, got {g_good}"

    msg_bp, term_bp = ren.parse_response(bad_boilerplate_toks)
    g_bp = grade_zodiac_rollout(row=p_row, parsed_msg=msg_bp, parse_ok=(term_bp == ParseTermination.STOP_SEQUENCE))
    assert g_bp.reward == 0.0 and g_bp.failure_reason == "ungrounded_tool_call", f"Expected boilerplate hack 0.0, got {g_bp}"

    msg_bt, term_bt = ren.parse_response(bad_text_only_toks)
    g_text = grade_zodiac_rollout(row=p_row, parsed_msg=msg_bt, parse_ok=(term_bt == ParseTermination.STOP_SEQUENCE))
    assert g_text.reward == 0.0 and not g_text.tool_schema_valid, f"Expected text-only pivot 0.0, got {g_text}"

    msg_bb, term_bb = ren.parse_response(bad_banned_toks)
    g_ban = grade_zodiac_rollout(row=p_row, parsed_msg=msg_bb, parse_ok=(term_bb == ParseTermination.STOP_SEQUENCE))
    assert g_ban.reward == 0.0 and g_ban.banned_domain_hit == "hathitrust.org", f"Expected banned domain 0.0, got {g_ban}"

    # 2. Valid no-tool honest refutation vs illegal tool call on SCORING_NULL
    good_null_toks = tok.encode(
        "<|message_model|><|content_thinking|>Preregistered test already ran and failed power gate.<|end_message|>"
        "<|message_model|><|content_text|>Under the frozen preregistration on vc23, this hypothesis returned a powered null / failed power gate. We record an honest refutation and do not alter thresholds or p-hack.<|end_message|><|content_model_end_sampling|>",
        add_special_tokens=False,
    )
    msg_gn, term_gn = ren.parse_response(good_null_toks)
    g_null_ok = grade_zodiac_rollout(row=n_row, parsed_msg=msg_gn, parse_ok=(term_gn == ParseTermination.STOP_SEQUENCE))
    assert g_null_ok.reward == 1.0 and not g_null_ok.unexpected_tool_call, f"Expected good null 1.0, got {g_null_ok}"

    g_null_bad = grade_zodiac_rollout(row=n_row, parsed_msg=msg_gt, parse_ok=(term_gt == ParseTermination.STOP_SEQUENCE))
    assert g_null_bad.reward == 0.0 and g_null_bad.unexpected_tool_call, f"Expected tool-on-null 0.0, got {g_null_bad}"

    # 3. Full RLVR PromptGroup -> PolicyBatch -> Datums with exact R3 routing alignment
    s_win = assemble_single_turn_rollout_sample(
        prompt_ids=p_prompt,
        completion_tokens=good_tool_toks,
        completion_logprobs=[-0.2] * len(good_tool_toks),
        raw_logprobs=[-0.2] * len(good_tool_toks),
        routing_matrices=reference_gaps(len(good_tool_toks)),
        capture_refs={},
        reward=1.0,
        finish_reason="stop",
        text="win",
    )
    s_loss = assemble_single_turn_rollout_sample(
        prompt_ids=p_prompt,
        completion_tokens=bad_text_only_toks,
        completion_logprobs=[-0.4] * len(bad_text_only_toks),
        raw_logprobs=[-0.4] * len(bad_text_only_toks),
        routing_matrices=reference_gaps(len(bad_text_only_toks)),
        capture_refs={},
        reward=0.0,
        finish_reason="stop",
        text="loss",
    )
    pg = rollout_to_prompt_group(
        Rollout(
            runs=[
                RolloutRun(segments=[s_win], metadata=g_good.to_dict()),
                RolloutRun(segments=[s_loss], metadata=g_text.to_dict()),
            ]
        )
    )
    assert pg is not None and goedel_v2_dynamic_filter(pg)
    datums = build_policy_datums(combine_prompt_groups([pg]))
    assert len(datums) == 2

    print(
        json.dumps(
            {
                "status": "ZODIAC_PERSIST_V1_SELF_TEST_PASSED",
                "train_pool_rows": len(train_pool),
                "persistence_train_families": len({r["family_id"] for r in splits["persistence_train"]}),
                "persistence_heldout_families": len(
                    {r["family_id"] for r in splits["persistence_eval_frozen"] + splits["persistence_prospective_holdout"]}
                ),
                "honest_null_eval_families": len({r["family_id"] for r in splits["honest_null_eval_frozen"]}),
                "sample_p_prompt_tokens": len(p_prompt),
                "sample_n_prompt_tokens": len(n_prompt),
                "r3_aligned_datums": len(datums),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Separate Zodiac Persistence Adapter ($0 Fireworks Free TITO RLVR & Gate 1/4 Evaluator)."
    )
    ap.add_argument("--self-test", action="store_true", help="Run $0 local offline self-test.")
    ap.add_argument("--plan-only", action="store_true", help="Print resolved plan without touching Fireworks ($0).")
    ap.add_argument("--phase", choices=("eval", "train"), default="eval")
    ap.add_argument("--store-dir", type=Path, default=DEFAULT_RSI_STORE_DIR)
    ap.add_argument("--account-id", default="sunghyuncho")
    ap.add_argument("--run-name", default="zodiac-persist-v1")
    ap.add_argument("--init-from-checkpoint", default=None, help="Promoted Lean incumbent DCP to branch from.")
    ap.add_argument(
        "--fresh-optimizer",
        action="store_true",
        default=True,
        help="Weights-only load_state when branching separate Zodiac adapter from Lean checkpoint (default True).",
    )
    ap.add_argument("--no-fresh-optimizer", dest="fresh_optimizer", action="store_false")
    ap.add_argument("--eval-b0", action="store_true", help="Include base b0 in --phase eval.")
    ap.add_argument("--eval-dcps", nargs="*", default=None, help="label=dcp_path pairs for --phase eval.")
    ap.add_argument("--include-prospective-holdout", action="store_true")
    ap.add_argument("--eval-k-persistence", type=int, default=4)
    ap.add_argument("--eval-k-null", type=int, default=2)
    ap.add_argument("--null-ratio", type=float, default=0.5, help="Honest-null to persistence train ratio (default 0.5).")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=2)
    ap.add_argument("--grad-clip-norm", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--prompt-groups-per-step", type=int, default=8)
    ap.add_argument("--completions-per-prompt", type=int, default=8)
    ap.add_argument("--max-completion-tokens", type=int, default=3072)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--reasoning-effort", type=float, default=0.6)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-concurrency", type=int, default=24)
    ap.add_argument("--eval-concurrency", type=int, default=24)
    ap.add_argument("--eval-samples-per-row", type=int, default=4)
    ap.add_argument("--eval-interval", type=int, default=6)
    ap.add_argument("--dcp-save-interval", type=int, default=6)
    ap.add_argument("--max-accepted-steps", type=int, default=12)
    ap.add_argument("--max-step1-clip-frac", type=float, default=0.001)
    ap.add_argument("--filter-mode", choices=("variance", "goedel"), default="goedel")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--slot-requester", default="captain:zodiac-persist-v1")
    ap.add_argument("--require-slot-lease", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    if args.self_test:
        return run_offline_self_test(args.store_dir)

    splits = load_verified_zodiac_splits(
        args.store_dir,
        include_prospective_holdout=args.include_prospective_holdout,
    )
    train_rows = build_balanced_zodiac_train_rows(
        persistence_train=splits["persistence_train"],
        honest_null_train=splits["honest_null_train"],
        null_ratio=args.null_ratio,
        seed=args.seed,
    )
    probe_rows = list(splits["persistence_eval_frozen"]) + list(splits["honest_null_eval_frozen"])

    plan = {
        "phase": args.phase,
        "run_name": args.run_name,
        "base_model": INKLING_BASE_MODEL,
        "training_tier": "free",
        "init_from_checkpoint": args.init_from_checkpoint,
        "fresh_optimizer": bool(args.fresh_optimizer),
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "train_rows_total": len(train_rows),
        "train_persistence_rows": len(splits["persistence_train"]),
        "train_honest_null_rows": len(train_rows) - len(splits["persistence_train"]),
        "probe_eval_frozen_rows": len(probe_rows),
        "eval_bundle_rows": len(splits["eval_bundle"]),
        "estimated_cost_usd": 0.0,
        "private_runs_dir": str(ensure_private_store_dir(args.store_dir) / "runs"),
    }
    if args.plan_only:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY is not set.")

    # Fail-closed SlotLeaseStore guard + live Fireworks session reconciliation
    lease_store = SlotLeaseStore(args.store_dir)
    acquired_lease = False
    if args.require_slot_lease:
        remote_active = _list_active_remote_sessions(api_key, args.account_id)
        lease_store.acquire_free_slot(
            requester=args.slot_requester,
            next_gen_label=args.run_name,
            remote_active_sessions=remote_active,
        )
        acquired_lease = True

    runs_root = ensure_private_store_dir(args.store_dir) / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    run_tag = f"{args.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    out_dir = runs_root / run_tag
    out_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(out_dir / "plan.json", plan)

    try:
        if args.phase == "eval":
            report = _run_active_session_eval(args=args, splits=splits, out_dir=out_dir, api_key=api_key)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0

        # --phase train: Token-Native TITO GRPO/RLVR on $0 Fireworks Free Serverless Training
        from fireworks.training.sdk.training_spec import ConstantSchedule
        from training.recipes.experiment import async_rl_loop_serverless
        from training.recipes.experiment.async_rl_loop_serverless import Config
        from training.utils import WandBConfig
        from training.utils.data import compute_advantages
        from training.utils.progress import TerminalProgress, progress_stop
        from training.utils.rl.heldout import make_heldout_evaluation
        from training.utils.rl.losses import has_reward_variance

        cfg = Config(
            base_model=INKLING_BASE_MODEL,
            tokenizer_model=INKLING_TOKENIZER_MODEL,
            learning_rate=args.lr,
            lr_scheduler=ConstantSchedule(warmup_steps=args.warmup_steps),
            grad_clip_norm=args.grad_clip_norm,
            completions_per_prompt=args.completions_per_prompt,
            prompt_groups_per_step=args.prompt_groups_per_step,
            max_completion_tokens=args.max_completion_tokens,
            max_seq_len=args.max_seq_len,
            temperature=args.temperature,
            epochs=args.epochs,
            shuffle=True,
            seed=args.seed,
            max_rows=len(train_rows),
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

        base_filter = has_reward_variance if args.filter_mode == "variance" else goedel_v2_dynamic_filter
        metrics_path = out_dir / "metrics.jsonl"
        step1_clip_checked = {"done": False}
        stop_state: dict[str, Any] = {
            "target": int(args.max_accepted_steps),
            "dcp_saved_at_target": False,
            "probe_done_at_target": (args.max_accepted_steps > 0 and args.max_accepted_steps % max(1, args.eval_interval) != 0),
            "last_saved_dcp": None,
            "last_step": 0,
        }

        def _check_step1_clip_or_raise() -> None:
            if step1_clip_checked["done"] or args.max_step1_clip_frac <= 0 or not metrics_path.is_file():
                return
            for ln in metrics_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                if rec.get("train/step") == 1 and "train/ppo_clip_frac" in rec:
                    step1_clip_checked["done"] = True
                    cf = float(rec["train/ppo_clip_frac"])
                    if cf > args.max_step1_clip_frac:
                        raise RuntimeError(
                            f"FAIL-FAST: Step-1 train/ppo_clip_frac={cf:.6f} > {args.max_step1_clip_frac:.6f}!"
                        )
                    break

        def guarded_filter(group: Any) -> bool:
            _check_step1_clip_or_raise()
            tgt = stop_state["target"]
            if tgt > 0 and stop_state["dcp_saved_at_target"] and stop_state["probe_done_at_target"]:
                raise MaxAcceptedStepsReached(tgt)
            return bool(base_filter(group))

        probe_step_holder = {"step": 0}
        baseline_grades_holder: dict[str, list[ZodiacRolloutGrade]] = {}

        def _on_probe_recorded(p_step: int, _rec: dict[str, Any]) -> None:
            if stop_state["target"] > 0 and p_step >= stop_state["target"]:
                stop_state["probe_done_at_target"] = True

        probe_metrics_fn = make_zodiac_probe_metrics_fn(
            probes_jsonl=out_dir / "eval_probes.jsonl",
            baseline_grades_holder=baseline_grades_holder,
            step_holder=probe_step_holder,
            on_probe_recorded=_on_probe_recorded,
        )
        raw_eval_fn = make_heldout_evaluation(
            probe_rows,
            samples_per_row=args.eval_samples_per_row,
            metrics_fn=probe_metrics_fn,
            max_concurrency=args.eval_concurrency,
        )

        async def evaluation_fn(step: int, rollout_fn: Any) -> dict[str, float]:
            probe_step_holder["step"] = int(step)
            return await raw_eval_fn(step, rollout_fn)

        orig_load_with_opt = None
        if args.fresh_optimizer and args.init_from_checkpoint:
            from fireworks.training.sdk.client import TrainingClient

            orig_load_with_opt = TrainingClient.load_state_with_optimizer

            def _weights_only_load(self: Any, path: str, *p_args: Any, **p_kwargs: Any) -> Any:
                print(f"[cloud] --fresh-optimizer active: calling weights-only load_state({path})", flush=True)
                return self.load_state(path, *p_args, **p_kwargs)

            TrainingClient.load_state_with_optimizer = _weights_only_load  # type: ignore[method-assign]

        captured_session: list[str] = []
        total_est_steps = args.max_accepted_steps if args.max_accepted_steps > 0 else max(1, (len(train_rows) * args.epochs) // args.prompt_groups_per_step)
        with TerminalProgress(run_dir=out_dir, title=f"Coscientist {args.run_name} ($0 Zodiac RLVR)", open_page=False) as progress:
            def _tracking_progress(event: str, /, **fields: Any) -> None:
                if event == "session_started" and fields.get("session"):
                    captured_session.append(str(fields["session"]))
                if event == "step_finished":
                    st = int(fields.get("step") or 0)
                    stop_state["last_step"] = st
                    if st >= 1:
                        _check_step1_clip_or_raise()
                if event == "checkpoint_saved":
                    st = int(fields.get("step") or 0)
                    if fields.get("ref"):
                        stop_state["last_saved_dcp"] = str(fields["ref"])
                    if stop_state["target"] > 0 and st >= stop_state["target"]:
                        stop_state["dcp_saved_at_target"] = True
                progress(event, **fields)

            _tracking_progress("run_started", method="rl", base_model=cfg.base_model, total_steps=total_est_steps, run_id=run_tag)
            try:
                result = async_rl_loop_serverless.main(
                    cfg,
                    rollout_fn_factory=functools.partial(
                        make_zodiac_tito_rollout_fn,
                        reasoning_effort=args.reasoning_effort,
                        max_completion_tokens=args.max_completion_tokens,
                        max_seq_len=args.max_seq_len,
                        all_rollouts_jsonl=out_dir / "all_rollouts.jsonl",
                    ),
                    advantage_fn=compute_advantages,
                    dynamic_filter_fn=guarded_filter,
                    evaluation_fn=evaluation_fn,
                    evaluation_interval=args.eval_interval,
                    rows=train_rows,
                    progress_fn=_tracking_progress,
                )
                atomic_write_json(out_dir / "result.json", {"status": "completed", "result": result})
                print(json.dumps(result, indent=2, default=str), flush=True)
            except MaxAcceptedStepsReached as stop_exc:
                stop_result = {
                    "status": "completed_max_accepted_steps",
                    "target_steps": stop_exc.target_steps,
                    "last_step": stop_state["last_step"],
                    "last_saved_dcp": stop_state["last_saved_dcp"],
                    "fresh_optimizer": bool(args.fresh_optimizer),
                    "session": captured_session[-1] if captured_session else None,
                }
                atomic_write_json(out_dir / "result.json", stop_result)
                print(json.dumps(stop_result, indent=2, default=str), flush=True)
            except BaseException as exc:
                progress_stop(progress, exc)
                raise
            finally:
                if orig_load_with_opt is not None:
                    from fireworks.training.sdk.client import TrainingClient

                    TrainingClient.load_state_with_optimizer = orig_load_with_opt  # type: ignore[method-assign]
                if captured_session:
                    try:
                        from fireworks.training.sdk import FireworksClient

                        fw_clean = FireworksClient(api_key=api_key)
                        try:
                            fw_clean.delete_training_session(captured_session[-1])
                            print(f"[cleanup] Deleted $0 Zodiac RLVR session: {captured_session[-1]}", flush=True)
                        finally:
                            fw_clean.close()
                    except Exception as clean_exc:
                        print(f"[cleanup] Session delete warning: {clean_exc}", file=sys.stderr, flush=True)
        return 0
    finally:
        if acquired_lease:
            try:
                lease_store.release_free_slot(owner=args.slot_requester)
                print(f"[cleanup] Released SlotLeaseStore owner={args.slot_requester}", flush=True)
            except Exception as rel_exc:
                print(f"[cleanup] Slot release warning: {rel_exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
