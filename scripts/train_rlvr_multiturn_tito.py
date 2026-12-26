#!/usr/bin/env python3
"""
Token-Native Multi-Turn Lean 4.36.0 TITO GRPO/RLVR on $0 Fireworks Free Serverless Training (v9+).

Key invariants (verified locally before any remote session):
1. Raw token-ID concatenation across clean Lean-error turns (preserves genuine `<|content_thinking|>`
   tokens verbatim; never re-tokenizes assistant text).
2. Hand-built user/compiler feedback gap tokens via `Inkling2Renderer.render_message(...)`
   (strips Inkling 2's effort preamble so `"Thinking effort level:"` appears ONCE per segment).
3. Multi-segment truncation recovery & branch-reset handoffs (`RolloutRun(segments=[...])`):
   - On length truncation (`not parse_ok`), closes the truncated segment, extracts the drafted Lean
     snippet + reasoning tail (`extract_truncation_draft_context`), switches to low reasoning effort
     (`0.25`), and opens a fresh segment for `[LENGTH_TRUNCATED]` recovery.
   - Anti-truncation-reinforcement guard: if a multi-segment episode RECOVERS (`reward=1.0`),
     earlier truncated segments are excluded from positive-advantage training so GRPO reinforces
     concise recovery rather than 4k-6k tokens of truncated thinking. On failed episodes (`reward=0.0`),
     truncated segments are retained so negative advantage penalizes truncation.
4. Full MoE R3 Router Replay alignment (`routing_matrices` + capture references padded with
   `reference_gaps`, `len == len(tokens) - 1` on EVERY segment).
5. Pure verified-only binary kernel reward `{1.0, 0.0}` (candidate compile timeouts scored as `0.0`,
   not dropped) with Goedel-Prover-V2 `(0, 0.75]` filter, fail-closed quarantine, Step-1 clip guard,
   exact `max_accepted_steps` stop inside `dynamic_filter_fn`, multi-turn held-out probe with
   problem-clustered paired bootstrap CI, and optional `--fresh-optimizer` (weights-only `load_state`).
6. Strictly `$0` (`training_tier="free"`) with guaranteed session deletion in `finally`.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import functools
import json
import math
import os
import random
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.fireworks_guard import INKLING_BASE_MODEL, INKLING_RENDERER, INKLING_TOKENIZER_MODEL
from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.harness import (
    ExternalProofMemory,
    ExtractionStatus,
    SYSTEM_PROMPT_PERSISTENT,
    _clean_lean_stderr,
    _suggest_lemmas_for_unknowns,
    build_initial_prompt_messages,
    build_lean_rejection_feedback,
    build_no_code_fallback_message,
    build_truncation_recovery_message,
    compute_turn_completion_cap,
    compute_turn_splice_budget,
    detect_unclosed_thinking_splice_ids,
    extract_lean_submission,
    extract_truncation_draft_context,
    opaque_problem_id,
)
from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
)

_CAPTURE_FIELDS = (
    "top_sampling_references",
    "sampling_mask_references",
    "sample_extra_references",
)


class MaxAcceptedStepsReached(Exception):
    """Cleanly raised inside dynamic_filter_fn once target step, DCP, and probe complete."""

    def __init__(self, target_steps: int) -> None:
        super().__init__(f"Reached max_accepted_steps={target_steps}")
        self.target_steps = target_steps


_REC_BUDGET_RE = re.compile(r"remaining episode budget:\s*(\d+)\s*tokens,\s*turns left:\s*(\d+)", re.IGNORECASE)


def build_tito_prompt_row(
    item: dict[str, Any],
    *,
    max_turns: int = 4,
    turn1_cap: int = 6144,
    turn_cap: int = 6144,
    max_episode_tokens: int = 16384,
    budget_aware: bool = True,
) -> dict[str, Any]:
    prelude = (item.get("prelude_code") or "").strip()
    messages = build_initial_prompt_messages(
        problem_id=item["problem_id"],
        imports=item["imports"],
        prelude_code=prelude,
        target_statement=item["target_statement"],
        system_prompt=SYSTEM_PROMPT_PERSISTENT,
        memory=None,
        preserve_code_on_branch_reset=True,
        budget_aware_prompts=budget_aware,
        max_turns=max_turns,
        max_tokens=max_episode_tokens,
        per_turn_completion_cap=turn_cap,
        turn1_completion_cap=turn1_cap,
    )
    prefilled_recovery = item.get("prefilled_truncation_recovery_msg")
    initial_tokens_used = int(item.get("initial_tokens_used", 0) or 0)
    initial_turns_used = int(item.get("initial_turns_used", 0) or 0)
    if isinstance(prefilled_recovery, str) and prefilled_recovery.strip():
        rec_clean = prefilled_recovery.strip()
        messages.append({"role": "user", "content": rec_clean})
        if initial_tokens_used <= 0 or initial_turns_used <= 0:
            m_rec = _REC_BUDGET_RE.search(rec_clean)
            if m_rec:
                rem_tok = int(m_rec.group(1))
                rem_turns = int(m_rec.group(2))
                if initial_tokens_used <= 0:
                    initial_tokens_used = max(0, max_episode_tokens - rem_tok)
                if initial_turns_used <= 0:
                    initial_turns_used = max(1, max_turns - rem_turns)
            else:
                if initial_tokens_used <= 0:
                    initial_tokens_used = min(max_episode_tokens // 2, turn1_cap + 500)
                if initial_turns_used <= 0:
                    initial_turns_used = 1
    return {
        "problem_id": item["problem_id"],
        "imports": list(item["imports"]),
        "prelude_code": prelude,
        "target_statement": item["target_statement"],
        "ground_truth": str(item["ground_truth"]).strip().upper(),
        "theorem_family": item.get("theorem_family", item["problem_id"]),
        "is_recovery_start": bool(prefilled_recovery),
        "initial_tokens_used": initial_tokens_used,
        "initial_turns_used": initial_turns_used,
        "messages": messages,
    }


def encode_user_gap_tokens(renderer: Any, feedback_text: str, turn_index: int) -> list[int]:
    """Encode a follow-up user/compiler feedback turn WITHOUT re-emitting Inkling 2's effort header."""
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
    score_candidate_timeout_zero: bool = True,
) -> dict[str, Any]:
    """Grade one turn with the trusted Lean 4.36.0 kernel and build exact compiler feedback on rejection."""
    if not parse_ok or not completion_text or not completion_text.strip():
        reason = "Malformed or truncated completion." if not parse_ok else "Empty completion."
        return {
            "verified": False,
            "reward": 0.0,
            "drop_rollout": False,
            "stop_episode": False,
            "length_truncated": not parse_ok,
            "extraction_status": "parse_failed" if not parse_ok else "empty",
            "claim_mode": None,
            "grade_outcome": None,
            "grade_error": reason,
            "compiler_stderr": "",
            "suggestions": "",
            "submitted_code": None,
            "feedback": "",
        }

    extraction = extract_lean_submission(completion_text)
    if extraction.status != ExtractionStatus.OK or extraction.code is None or extraction.claim_mode is None:
        reason = extraction.reason or str(extraction.status)
        return {
            "verified": False,
            "reward": 0.0,
            "drop_rollout": False,
            "stop_episode": False,
            "length_truncated": False,
            "no_code_submission": True,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode) if extraction.claim_mode else None,
            "grade_outcome": None,
            "grade_error": reason,
            "compiler_stderr": "",
            "suggestions": "",
            "submitted_code": None,
            "feedback": build_no_code_fallback_message(reason),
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
        if (
            score_candidate_timeout_zero
            and res.outcome == GradeOutcome.TIMEOUT
            and res.failure_phase == "candidate_compile"
        ):
            obstruction = res.error or "Lean compilation timed out (candidate timeout)."
            return {
                "verified": False,
                "reward": 0.0,
                "drop_rollout": False,
                "stop_episode": False,
                "length_truncated": False,
                "extraction_status": str(extraction.status),
                "claim_mode": str(extraction.claim_mode),
                "grade_outcome": str(res.outcome),
                "grade_error": obstruction,
                "compiler_stderr": (res.compiler_stderr or "")[:2000],
                "suggestions": "",
                "submitted_code": extraction.code,
                "feedback": (
                    f"Trusted Lean 4 Grader rejected attempt ({res.outcome}):\n{obstruction}\n\n"
                    "Simplify runaway tactics (`simp`/`nlinarith`/`aesop`) or switch proof strategy."
                ),
            }
        return {
            "verified": False,
            "reward": 0.0,
            "drop_rollout": True,
            "stop_episode": True,
            "length_truncated": False,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode),
            "grade_outcome": str(res.outcome),
            "grade_error": res.error,
            "compiler_stderr": "",
            "suggestions": "",
            "submitted_code": extraction.code,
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
            "length_truncated": False,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode),
            "grade_outcome": str(res.outcome),
            "grade_error": None,
            "compiler_stderr": "",
            "suggestions": "",
            "submitted_code": extraction.code,
            "feedback": "",
        }

    code_norm = " ".join(extraction.code.split())
    repeated = code_norm in seen_codes
    seen_codes.add(code_norm)

    obstruction = res.error or "Submission rejected by Lean 4 grader."
    cleaned_stderr = _clean_lean_stderr(res.compiler_stderr, max_chars=2000) if res.compiler_stderr else ""
    if cleaned_stderr:
        obstruction += f"\nLean stderr:\n{cleaned_stderr}"

    suggestions = ""
    if enable_lemma_hints and cleaned_stderr and ("Unknown identifier" in cleaned_stderr or "Unknown constant" in cleaned_stderr):
        suggestions = _suggest_lemmas_for_unknowns(spec.imports, cleaned_stderr, timeout_s=20.0)

    feedback = build_lean_rejection_feedback(
        outcome=str(res.outcome),
        obstruction=obstruction,
        repeated_submission=repeated,
        suggestions=suggestions,
        candidate_code=extraction.code,
    )

    return {
        "verified": False,
        "reward": 0.0,
        "drop_rollout": False,
        "stop_episode": False,
        "length_truncated": False,
        "extraction_status": str(extraction.status),
        "claim_mode": str(extraction.claim_mode),
        "grade_outcome": str(res.outcome),
        "grade_error": res.error,
        "compiler_stderr": cleaned_stderr,
        "suggestions": suggestions,
        "submitted_code": extraction.code,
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


def _select_episode_segment_entries(
    segment_entries: list[dict[str, Any]],
    *,
    final_reward: float,
    drop_truncated_segments_on_win: bool = True,
    balance_loss_segments: bool = True,
    credit_mode: str = "turn_verified_split",
) -> list[dict[str, Any]]:
    """Select segment entries to train on according to `credit_mode`.

    - `turn_verified_split` (v12 / Opus 5.6):
        * Turn-1 baseline: at most 1 Turn-1 segment (verified spliced if won, else clean if present, else truncated).
        * Later-turn recovery baseline (`turn_index >= 2`):
            - Win on Turn >= 2: ONLY the single kernel-verified final segment (0% rejected-turn positive credit!).
            - Loss on Turn >= 2: at most 1 losing recovery segment (final clean if present, else final truncated).
    - `last2_clean` (v11):
        * Wins keep last 2 clean segments; losses keep last 2 clean segments (or truncated only if none clean).
    - `v10` (legacy):
        * Wins keep all clean segments; losses keep first truncated + final segment when >2 segments.
    """
    chosen = [e for e in segment_entries if e.get("turn_records")]
    if credit_mode == "turn_verified_split":
        t1_entries = [e for e in chosen if int(e.get("turn_index", 1)) == 1]
        rec_entries = [e for e in chosen if int(e.get("turn_index", 1)) >= 2]
        selected: list[dict[str, Any]] = []
        if t1_entries:
            t1_verified = [e for e in t1_entries if e.get("verified")]
            t1_clean = [e for e in t1_entries if not e.get("was_truncated", False)]
            if t1_verified:
                selected.append(t1_verified[-1])
            elif t1_clean:
                selected.append(t1_clean[-1])
            else:
                selected.append(t1_entries[-1])
        if rec_entries:
            rec_verified = [e for e in rec_entries if e.get("verified")]
            if rec_verified:
                # ONLY the kernel-verifying segment gets positive credit on later-turn wins!
                selected.append(rec_verified[-1])
            else:
                rec_clean = [e for e in rec_entries if not e.get("was_truncated", False)]
                if rec_clean:
                    selected.append(rec_clean[-1])
                else:
                    selected.append(rec_entries[-1])
        return selected
    if credit_mode == "last2_clean":
        clean = [e for e in chosen if not e.get("was_truncated", False)]
        if final_reward >= 0.99:
            pool = clean if (drop_truncated_segments_on_win and clean) else chosen
            return pool[-2:] if len(pool) > 2 else pool
        if clean:
            return clean[-2:] if len(clean) > 2 else clean
        if balance_loss_segments and len(chosen) > 2:
            return [chosen[0], chosen[-1]]
        return chosen
    if drop_truncated_segments_on_win and final_reward >= 0.99 and len(chosen) > 1:
        non_trunc = [e for e in chosen if not e.get("was_truncated", False)]
        if non_trunc:
            return non_trunc
    elif balance_loss_segments and final_reward < 0.99 and len(chosen) > 2:
        first_trunc_idx = next((i for i, e in enumerate(chosen) if e.get("was_truncated", False)), 0)
        last_idx = len(chosen) - 1
        if first_trunc_idx == last_idx:
            return [chosen[0], chosen[last_idx]]
        return [chosen[first_trunc_idx], chosen[last_idx]]
    return chosen


def finalize_episode_segments_with_meta(
    segment_entries: list[dict[str, Any]],
    *,
    final_reward: float,
    drop_truncated_segments_on_win: bool = True,
    balance_loss_segments: bool = True,
    credit_mode: str = "turn_verified_split",
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Assemble final `RolloutSample` list + aligned per-segment metadata."""
    chosen = _select_episode_segment_entries(
        segment_entries,
        final_reward=final_reward,
        drop_truncated_segments_on_win=drop_truncated_segments_on_win,
        balance_loss_segments=balance_loss_segments,
        credit_mode=credit_mode,
    )
    samples = [
        assemble_multiturn_rollout_sample(
            initial_prompt_ids=e["initial_prompt_ids"],
            turn_records=e["turn_records"],
            reward=final_reward,
        )
        for e in chosen
    ]
    seg_meta = [
        {
            "turn_index": int(e.get("turn_index", 1)),
            "verified": bool(e.get("verified", False)),
            "was_truncated": bool(e.get("was_truncated", False)),
        }
        for e in chosen
    ]
    return samples, seg_meta


def finalize_episode_segments(
    segment_entries: list[dict[str, Any]],
    *,
    final_reward: float,
    drop_truncated_segments_on_win: bool = True,
    balance_loss_segments: bool = True,
    credit_mode: str = "last2_clean",
) -> list[Any]:
    """Assemble final `RolloutSample` list for a multi-segment episode."""
    samples, _ = finalize_episode_segments_with_meta(
        segment_entries,
        final_reward=final_reward,
        drop_truncated_segments_on_win=drop_truncated_segments_on_win,
        balance_loss_segments=balance_loss_segments,
        credit_mode=credit_mode,
    )
    return samples


def apply_turn_verified_split_credit(
    group: Any,
    *,
    max_neg_pos_ratio: float = 1.2,
    eps: float = 1e-8,
) -> bool:
    """Apply Opus 5.6 `v12` zero-rejected-turn credit with separate Turn-1 & Later-turn baselines.

    - Turn-1 segments (`turn_index == 1`) are scored ONLY on Turn-1 verification (`r_T1 ∈ {0, 1}`):
      a rejected Turn 1 NEVER receives positive advantage even if Turn >= 2 later solves.
    - Later-turn segments (`turn_index >= 2`) are scored on later-turn verification (`r_rec ∈ {0, 1}`):
      ONLY the kernel-verifying segment gets positive advantage (`0.0%` rejected-turn positive credit).
    - Accepts the group iff EITHER baseline has mixed outcomes (`0 < wins < n`) and `pos_mass > 0`.
    - Caps aggregate negative token mass to `<= max_neg_pos_ratio * pos_token_mass`.
    """
    data = getattr(group, "data", None)
    advs = getattr(group, "advantages", None)
    run_meta = list(getattr(group, "run_metadata", None) or [])
    if not isinstance(data, list) or not isinstance(advs, list) or len(data) != len(advs) or not data:
        return False

    flat_meta: list[dict[str, Any]] = []
    for rm in run_meta:
        sm = rm.get("segment_meta") if isinstance(rm, dict) else None
        if isinstance(sm, list):
            flat_meta.extend(sm)
    if len(flat_meta) != len(data):
        return False

    t1_items: list[tuple[int, float]] = []
    rec_items: list[tuple[int, float]] = []
    for idx, sm in enumerate(flat_meta):
        ti = int(sm.get("turn_index", 1))
        rew = 1.0 if bool(sm.get("verified", False)) else 0.0
        if ti == 1:
            t1_items.append((idx, rew))
        else:
            rec_items.append((idx, rew))

    def _norm_advs(items: list[tuple[int, float]], *, max_pass_rate: float | None = None) -> tuple[bool, list[tuple[int, float]]]:
        if len(items) < 2:
            return False, [(i, 0.0) for i, _ in items]
        rs = [r for _, r in items]
        wins = sum(1 for r in rs if r >= 0.99)
        if wins == 0 or wins == len(rs):
            return False, [(i, 0.0) for i, _ in items]
        if max_pass_rate is not None and len(rs) >= 8 and (wins / len(rs)) > max_pass_rate:
            return False, [(i, 0.0) for i, _ in items]
        mean_r = sum(rs) / len(rs)
        var = sum((r - mean_r) ** 2 for r in rs) / max(1, len(rs) - 1)
        std = math.sqrt(var)
        if std < eps:
            std = 1.0
        return True, [(i, (r - mean_r) / (std + eps)) for i, r in items]

    t1_var, t1_advs = _norm_advs(t1_items, max_pass_rate=0.75)
    rec_var, rec_advs = _norm_advs(rec_items, max_pass_rate=None)
    if not (t1_var or rec_var):
        return False

    new_advs = [0.0] * len(data)
    for idx, a in t1_advs:
        new_advs[idx] = float(a)
    for idx, a in rec_advs:
        new_advs[idx] = float(a)

    # Hard invariant: ZERO positive credit on any non-verified segment!
    for idx, a in enumerate(new_advs):
        if a > 0.0 and not bool(flat_meta[idx].get("verified", False)):
            new_advs[idx] = 0.0

    # Balance negative vs positive token mass cleanly to <= max_neg_pos_ratio
    pos_mass = 0.0
    neg_mass = 0.0
    comp_lens = getattr(group, "completion_lens", None)
    for idx, a in enumerate(new_advs):
        if a == 0.0:
            continue
        n_tok = extract_datum_trainable_tokens(data[idx])
        if n_tok <= 0.0 and isinstance(comp_lens, list) and idx < len(comp_lens):
            n_tok = float(comp_lens[idx])
        if a > 0.0:
            pos_mass += a * n_tok
        else:
            neg_mass += (-a) * n_tok

    if pos_mass <= 0.0:
        return False
    if max_neg_pos_ratio > 0.0 and neg_mass > max_neg_pos_ratio * pos_mass:
        scale = (max_neg_pos_ratio * pos_mass) / neg_mass
        for idx, a in enumerate(new_advs):
            if a < 0.0:
                new_advs[idx] = a * scale

    orig_n = len(data)
    keep_idx = [i for i, a in enumerate(new_advs) if abs(a) > 1e-12]
    if not keep_idx:
        return False

    group.advantages[:] = new_advs
    if len(keep_idx) < orig_n:
        # Prune zero-advantage datums across ALL parallel PromptGroup fields so zero-adv turns
        # neither dilute GradAccNormalization.NUM_LOSS_TOKENS nor waste forward/backward compute!
        for attr in (
            "data",
            "advantages",
            "inf_logprobs",
            "raw_inf_logprobs",
            "top_sampling_references",
            "sampling_mask_references",
            "sample_extra_references",
            "completion_lens",
            "truncated",
            "completions",
            "prompt_lens",
        ):
            val = getattr(group, attr, None)
            if isinstance(val, list) and len(val) == orig_n:
                val[:] = [val[i] for i in keep_idx]
        keep_set = set(keep_idx)
        cursor = 0
        for rm in run_meta:
            if not isinstance(rm, dict):
                continue
            sm = rm.get("segment_meta")
            if isinstance(sm, list):
                kept_sm = [m for off, m in enumerate(sm) if (cursor + off) in keep_set]
                cursor += len(sm)
                rm["segment_meta"] = kept_sm
                rm["num_segments"] = len(kept_sm)
    return True


def extract_datum_trainable_tokens(datum: Any) -> float:
    """Extract active trainable token count from a Fireworks `sdk.Datum` (`loss_fn_inputs['weights'].data`)."""
    lfi = getattr(datum, "loss_fn_inputs", None)
    if isinstance(lfi, dict):
        for key in ("weights", "loss_mask"):
            tensor = lfi.get(key)
            if tensor is not None:
                vals = getattr(tensor, "data", None)
                if vals is None and isinstance(tensor, (list, tuple)):
                    vals = tensor
                if vals is not None:
                    return float(sum(1 for v in vals if float(v) > 0.0))
    mask = getattr(datum, "loss_mask", None)
    if mask is None and isinstance(datum, dict):
        mask = datum.get("loss_mask")
    if mask is not None:
        return float(sum(1 for v in mask if float(v) > 0.0))
    return 0.0


def accumulate_group_token_mass(group: Any, counts: dict[str, Any]) -> None:
    """Accumulate advantage-weighted positive/negative token mass, winning-turn share,
    and truncated-thinking negative share directly from a Fireworks `PromptGroup`."""
    advs = getattr(group, "advantages", None)
    data = getattr(group, "data", None)
    if not isinstance(advs, list) or not isinstance(data, list) or len(advs) != len(data):
        return
    truncated_flags = list(getattr(group, "truncated", None) or [])
    run_meta = list(getattr(group, "run_metadata", None) or [])

    # Determine verified segments (from segment_meta when available, else final segment of each run).
    flat_seg_meta: list[dict[str, Any]] = []
    for rm in run_meta:
        sm = rm.get("segment_meta") if isinstance(rm, dict) else None
        if isinstance(sm, list):
            flat_seg_meta.extend(sm)
    has_seg_meta = len(flat_seg_meta) == len(data)

    final_seg_indices: set[int] = set()
    if run_meta and all(isinstance(rm, dict) and isinstance(rm.get("num_segments"), int) for rm in run_meta):
        cursor = 0
        for rm in run_meta:
            ns = int(rm["num_segments"])
            if ns > 0 and (cursor + ns - 1) < len(data):
                final_seg_indices.add(cursor + ns - 1)
            cursor += max(0, ns)
        if cursor != len(data):
            final_seg_indices.clear()

    for idx, (adv, datum) in enumerate(zip(advs, data)):
        a = float(adv)
        if a == 0.0:
            continue
        n_tok = extract_datum_trainable_tokens(datum)
        if n_tok <= 0.0:
            comp_lens = getattr(group, "completion_lens", None)
            if isinstance(comp_lens, list) and idx < len(comp_lens):
                n_tok = float(comp_lens[idx])
        is_trunc = (
            bool(flat_seg_meta[idx].get("was_truncated", False))
            if has_seg_meta
            else (bool(truncated_flags[idx]) if idx < len(truncated_flags) else False)
        )
        if a > 0.0:
            mass = a * n_tok
            counts["pos_token_mass"] += mass
            is_verified_seg = (
                bool(flat_seg_meta[idx].get("verified", False))
                if has_seg_meta
                else ((not final_seg_indices) or (idx in final_seg_indices))
            )
            if is_verified_seg:
                counts["winning_turn_pos_mass"] += mass
            else:
                counts["rejected_turn_pos_mass"] = counts.get("rejected_turn_pos_mass", 0.0) + mass
        else:
            mass = (-a) * n_tok
            counts["neg_token_mass"] += mass
            if is_trunc:
                counts["trunc_thinking_neg_mass"] += mass


def goedel_v2_dynamic_filter(group: Any) -> bool:
    """Goedel-Prover-V2 filter: train ONLY on groups with verified pass rate in (0, 0.75]."""
    rewards = getattr(group, "rewards", None) or []
    if not rewards:
        return False
    wins = sum(1 for r in rewards if r >= 0.99)
    return wins > 0 and (wins / len(rewards)) <= 0.75


def _paired_prompt_bootstrap_lo95(
    base_rates: list[float],
    cur_rates: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> float:
    n = min(len(base_rates), len(cur_rates))
    if n == 0:
        return 0.0
    diffs = [cur_rates[i] - base_rates[i] for i in range(n)]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return round(means[int(0.025 * len(means))], 4)


def make_multiturn_probe_metrics_fn(
    *,
    probes_jsonl: Path,
    baseline_rates_holder: dict[str, dict[str, float]],
    step_holder: dict[str, int],
    baseline_label: str = "init_ckpt",
    on_probe_recorded: Any = None,
) -> Any:
    """Multi-turn held-out probe metrics with paired prompt-bootstrap 95% CI + post-truncation recovery stats."""

    def metrics_fn(rows: Sequence[Mapping[str, Any]], runs_by_row: list[list[Any]]) -> dict[str, float]:
        if len(rows) != len(runs_by_row):
            raise RuntimeError(f"Probe row/runs length mismatch: {len(rows)} != {len(runs_by_row)}")
        step = int(step_holder.get("step", 0))
        valid = 0
        dropped = 0
        wins = 0
        prompts_any = 0
        had_trunc_episodes = 0
        recovered_trunc_episodes = 0
        toks_all: list[int] = []
        lps_all: list[float] = []
        per_prompt_rates: dict[str, float] = {}
        per_prompt_detail: list[dict[str, Any]] = []

        for row, runs in zip(rows, runs_by_row):
            pid = str(row.get("problem_id", ""))
            rw_valid = 0
            rw_wins = 0
            for run in runs:
                if run is None or not getattr(run, "segments", None):
                    dropped += 1
                    continue
                valid += 1
                rw_valid += 1
                r = float(run.segments[-1].reward)
                if r >= 0.99:
                    wins += 1
                    rw_wins += 1
                md = dict(getattr(run, "metadata", None) or {})
                if md.get("had_truncation"):
                    had_trunc_episodes += 1
                    if r >= 0.99:
                        recovered_trunc_episodes += 1
                ep_toks = int(md.get("episode_completion_tokens", 0))
                if ep_toks > 0:
                    toks_all.append(ep_toks)
                else:
                    toks_all.append(sum(sum(1 for m in seg.loss_mask if m) for seg in run.segments))
                for seg in run.segments:
                    active_lps = [float(lp) for lp, m in zip(seg.logprobs, seg.loss_mask) if m]
                    if active_lps:
                        lps_all.append(-sum(active_lps) / len(active_lps))
            if rw_valid > 0:
                rate = rw_wins / rw_valid
                per_prompt_rates[pid] = rate
            else:
                rate = None
            if rw_wins > 0:
                prompts_any += 1
            per_prompt_detail.append({"problem_id": pid, "wins": rw_wins, "valid": rw_valid, "rate": round(rate, 4) if rate is not None else None})

        pass_rate = (wins / valid) if valid > 0 else 0.0
        mean_tok = (sum(toks_all) / len(toks_all)) if toks_all else 0.0
        mean_nlp = (sum(lps_all) / len(lps_all)) if lps_all else 0.0
        trunc_ep_rate = (had_trunc_episodes / valid) if valid > 0 else 0.0
        post_trunc_rec_rate = (recovered_trunc_episodes / had_trunc_episodes) if had_trunc_episodes > 0 else 0.0

        delta_vs_0: float | None = None
        boot_lo95: float | None = None
        paired_n = 0
        if step == 0:
            baseline_rates_holder["step0"] = dict(per_prompt_rates)
            delta_vs_0 = 0.0
            boot_lo95 = 0.0
            paired_n = len(per_prompt_rates)
        elif "step0" in baseline_rates_holder:
            b0_map = baseline_rates_holder["step0"]
            common = sorted(set(b0_map) & set(per_prompt_rates))
            paired_n = len(common)
            if common:
                b0_l = [b0_map[p] for p in common]
                cur_l = [per_prompt_rates[p] for p in common]
                delta_vs_0 = (sum(cur_l) - sum(b0_l)) / len(common)
                boot_lo95 = _paired_prompt_bootstrap_lo95(b0_l, cur_l)

        record = {
            "step": step,
            "baseline_label": baseline_label,
            "pass_rate": round(pass_rate, 4),
            "wins": wins,
            "valid": valid,
            "dropped": dropped,
            "paired_prompts": paired_n,
            "prompts_solved_any": prompts_any,
            "prompts_total": len(rows),
            "mean_completion_tokens": round(mean_tok, 1),
            "mean_neg_logprob": round(mean_nlp, 5),
            "had_truncation_episodes": had_trunc_episodes,
            "recovered_truncation_episodes": recovered_trunc_episodes,
            "truncated_episode_rate": round(trunc_ep_rate, 4),
            "post_truncation_recovery_rate": round(post_trunc_rec_rate, 4),
            "delta_vs_step0": round(delta_vs_0, 4) if delta_vs_0 is not None else None,
            "paired_boot_lo95": round(boot_lo95, 4) if boot_lo95 is not None else None,
            "per_prompt": per_prompt_detail,
        }
        with probes_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
            fh.flush()
        if on_probe_recorded is not None:
            on_probe_recorded(step, record)
        d_str = f"{delta_vs_0:+.3f}" if delta_vs_0 is not None else "n/a"
        l_str = f"{boot_lo95:+.3f}" if boot_lo95 is not None else "n/a"
        print(
            f"[probe step={step} vs={baseline_label}] pass={wins}/{valid} ({pass_rate:.3f}) "
            f"delta={d_str} boot_lo95={l_str} paired={paired_n}/{len(rows)} any={prompts_any}/{len(rows)} "
            f"tok={mean_tok:.0f} ent={mean_nlp:.4f} trunc_ep={trunc_ep_rate:.3f} "
            f"post_trunc_rec={recovered_trunc_episodes}/{had_trunc_episodes} ({post_trunc_rec_rate:.3f})",
            flush=True,
        )
        out_m = {
            "eval/pass_rate": round(pass_rate, 4),
            "eval/valid_rollouts": float(valid),
            "eval/prompts_solved_any": float(prompts_any),
            "eval/mean_completion_tokens": round(mean_tok, 1),
            "eval/mean_neg_logprob": round(mean_nlp, 5),
            "eval/truncated_episode_rate": round(trunc_ep_rate, 4),
            "eval/post_truncation_recovery_rate": round(post_trunc_rec_rate, 4),
        }
        if delta_vs_0 is not None:
            out_m["eval/delta_vs_step0"] = round(delta_vs_0, 4)
        if boot_lo95 is not None:
            out_m["eval/paired_boot_lo95"] = round(boot_lo95, 4)
        return out_m

    return metrics_fn


def make_multiturn_tito_rollout_fn(
    setup: Any,
    *,
    grader: TrustedGrader,
    max_turns: int = 4,
    max_seq_len: int = 16384,
    max_episode_tokens: int = 16384,
    max_turn_tokens: int = 6144,
    turn1_completion_cap: int = 6144,
    reserve_final_turn_tokens: int = 3500,
    branch_reset_every_n_turns: int = 3,
    max_lean_concurrency: int = 12,
    reasoning_effort: float = 0.6,
    truncation_recovery_effort: float = 0.25,
    per_turn_segments: bool = True,
    sticky_low_effort_after_truncation: bool = True,
    answer_splice_tokens: int = 0,
    drop_truncated_segments_on_win: bool = True,
    balance_loss_segments: bool = True,
    credit_mode: str = "last2_clean",
    score_candidate_timeout_zero: bool = True,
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

    main_renderer = Inkling2Renderer(setup.tokenizer, reasoning_effort=reasoning_effort)
    recovery_renderer = Inkling2Renderer(setup.tokenizer, reasoning_effort=truncation_recovery_effort)
    sampler = setup.sampler
    sem = asyncio.Semaphore(max(1, max_lean_concurrency))
    log_lock = asyncio.Lock()
    win_counts: dict[str, int] = {}

    stop = main_renderer.get_stop_sequences()
    stop_strings = [setup.tokenizer.decode([s], skip_special_tokens=False) for s in stop]

    def _build_fresh_messages(row_item: dict[str, Any], mem: ExternalProofMemory | None) -> list[dict[str, str]]:
        return build_initial_prompt_messages(
            problem_id=row_item["problem_id"],
            imports=row_item["imports"],
            prelude_code=row_item.get("prelude_code", ""),
            target_statement=row_item["target_statement"],
            system_prompt=SYSTEM_PROMPT_PERSISTENT,
            memory=mem,
            preserve_code_on_branch_reset=True,
            budget_aware_prompts=True,
            max_turns=max_turns,
            max_tokens=max_episode_tokens,
            per_turn_completion_cap=max_turn_tokens,
            turn1_completion_cap=turn1_completion_cap,
        )

    async def rollout_fn(
        row: dict[str, Any],
        *,
        epoch: int | None = None,
        cursor_index: int | None = None,
        row_index: int | None = None,
        sample_index: int | None = None,
        evaluation: bool = False,
    ) -> RolloutRun | None:
        initial_msgs = prepare_sampling_messages(row.get("messages", []))
        is_recovery_start = bool(row.get("is_recovery_start"))
        initial_tokens_used = int(row.get("initial_tokens_used", 0) or 0) if is_recovery_start else 0
        initial_turns_used = int(row.get("initial_turns_used", 0) or 0) if is_recovery_start else 0

        sticky_low_effort = bool(is_recovery_start and sticky_low_effort_after_truncation)
        active_renderer = recovery_renderer if is_recovery_start else main_renderer

        cur_seg_init_ids = model_input_to_token_ids(active_renderer.build_generation_prompt(initial_msgs))
        running_prompt_ids = list(cur_seg_init_ids)
        cur_turn_records: list[dict[str, Any]] = []
        segment_entries: list[dict[str, Any]] = []

        seen_codes: set[str] = set()
        turn_logs: list[dict[str, Any]] = []
        win_turn_token_records: list[dict[str, Any]] = []
        chat_history: list[dict[str, Any]] = [dict(m) for m in initial_msgs]
        memory = ExternalProofMemory()

        final_reward = 0.0
        episode_tokens_used = initial_tokens_used
        episode_comp_tokens = 0
        had_truncation = is_recovery_start
        spliced_turns = 0
        turns_executed = 0

        start_turn = max(1, initial_turns_used + 1)
        for turn_idx in range(start_turn, max_turns + 1):
            prompt_len_this_turn = len(running_prompt_ids)
            cap, raw_rem = compute_turn_completion_cap(
                max_episode_tokens=max_episode_tokens,
                tokens_used=episode_tokens_used,
                prompt_tokens=prompt_len_this_turn,
                turn_index=turn_idx,
                max_turns=max_turns,
                per_turn_completion_cap=max_turn_tokens,
                turn1_completion_cap=turn1_completion_cap,
                reserve_final_turn_tokens=reserve_final_turn_tokens,
                is_recovery_start=is_recovery_start,
                max_seq_len=max_seq_len,
            )
            if raw_rem < 128 or cap < 128:
                break
            cap, splice_budget = compute_turn_splice_budget(
                think_cap=cap,
                raw_rem=raw_rem,
                answer_splice_tokens=answer_splice_tokens,
                turn_index=turn_idx,
                max_turns=max_turns,
                reserve_final_turn_tokens=reserve_final_turn_tokens,
            )

            sk: dict[str, Any] = dict(setup.sample_kwargs or {})
            sk["n"] = 1
            sk["max_tokens"] = cap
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

            turns_executed += 1
            episode_tokens_used += prompt_len + len(out_tokens)
            episode_comp_tokens += len(out_tokens)

            parsed_msg, termination = _parse_completion(active_renderer, chat_history, out_tokens)
            parse_ok = _is_parse_success(termination)
            text = get_text_content(parsed_msg)
            fin_reason = str(getattr(c, "finish_reason", "stop") or "stop")
            if not parse_ok:
                fin_reason = "length"

            gap_tokens_for_this_turn = cur_turn_records[-1].pop("_next_gap", []) if cur_turn_records else []
            t_rec: dict[str, Any] = {
                "gap_tokens": gap_tokens_for_this_turn,
                "completion_tokens": out_tokens,
                "completion_logprobs": out_logprobs,
                "raw_logprobs": raw_logprobs,
                "routing_matrices": getattr(c, "routing_matrices", None),
                "finish_reason": fin_reason,
                "text": text,
            }
            for key in _CAPTURE_FIELDS:
                t_rec[key] = getattr(c, key, None)

            spliced_this_turn = False
            if (not parse_ok) and splice_budget >= 64:
                splice_ids = detect_unclosed_thinking_splice_ids(setup.tokenizer, out_tokens)
                if splice_ids and (prompt_len + len(out_tokens) + len(splice_ids) + splice_budget) <= max_seq_len:
                    # Close truncated thinking segment cleanly, then sample answer continuation as a separate clean segment!
                    cur_turn_records.append(t_rec)
                    segment_entries.append(
                        {
                            "initial_prompt_ids": cur_seg_init_ids,
                            "turn_records": cur_turn_records,
                            "turn_index": turn_idx,
                            "verified": False,
                            "was_truncated": True,
                        }
                    )
                    cur_turn_records = []
                    cont_prompt_ids = list(running_prompt_ids) + list(out_tokens) + list(splice_ids)
                    sk_ans = dict(sk)
                    sk_ans["max_tokens"] = int(splice_budget)
                    ans_completions = await sampler.sample_with_prompt_tokens(cont_prompt_ids, **sk_ans)
                    if ans_completions:
                        ac = ans_completions[0]
                        a_plen = int(ac.prompt_len)
                        ans_tokens = list(ac.full_tokens[a_plen:])
                        ans_lps = (
                            _completion_logprobs_from_sampled_completion(
                                ac,
                                prompt_len=a_plen,
                                completion_len=len(ans_tokens),
                                attr="sampling_logprobs",
                                source="sampling_logprobs",
                                required=True,
                            )
                            if ans_tokens
                            else None
                        )
                        if ans_tokens and ans_lps is not None:
                            ans_raw_lps = _completion_logprobs_from_sampled_completion(
                                ac,
                                prompt_len=a_plen,
                                completion_len=len(ans_tokens),
                                attr="inference_logprobs",
                                source="raw inference logprobs",
                                required=False,
                            )
                            episode_tokens_used += len(splice_ids) + len(ans_tokens)
                            episode_comp_tokens += len(splice_ids) + len(ans_tokens)
                            combined_tokens = list(out_tokens) + list(splice_ids) + ans_tokens
                            parsed_msg, termination = _parse_completion(active_renderer, chat_history, combined_tokens)
                            parse_ok = _is_parse_success(termination)
                            text = get_text_content(parsed_msg)
                            fin_reason = str(getattr(ac, "finish_reason", "stop") or "stop")
                            if not parse_ok:
                                fin_reason = "length"
                            cur_seg_init_ids = cont_prompt_ids
                            t_rec = {
                                "gap_tokens": [],
                                "completion_tokens": ans_tokens,
                                "completion_logprobs": ans_lps,
                                "raw_logprobs": ans_raw_lps,
                                "routing_matrices": getattr(ac, "routing_matrices", None),
                                "finish_reason": fin_reason,
                                "text": text,
                            }
                            for key in _CAPTURE_FIELDS:
                                t_rec[key] = getattr(ac, key, None)
                            out_tokens = combined_tokens
                            spliced_this_turn = True
                            spliced_turns += 1
                            had_truncation = True
                            if sticky_low_effort_after_truncation:
                                sticky_low_effort = True

            async with sem:
                grade_info = await asyncio.to_thread(
                    grade_turn_and_build_feedback,
                    completion_text=text,
                    row=row,
                    grader=grader,
                    parse_ok=parse_ok,
                    seen_codes=seen_codes,
                    enable_lemma_hints=enable_lemma_hints,
                    score_candidate_timeout_zero=score_candidate_timeout_zero,
                )

            cur_turn_records.append(t_rec)

            win_turn_token_records.append(
                {
                    "turn_index": turn_idx,
                    "prompt_token_ids": list(running_prompt_ids),
                    "completion_token_ids": list(out_tokens),
                    "spliced_answer": spliced_this_turn,
                    "verified": bool(grade_info["verified"]),
                }
            )
            turn_logs.append(
                {
                    "turn_index": turn_idx,
                    "prompt_tokens": prompt_len,
                    "completion_tokens": len(out_tokens),
                    "parse_ok": parse_ok,
                    "spliced_answer": spliced_this_turn,
                    "finish_reason": fin_reason,
                    "extraction_status": grade_info["extraction_status"],
                    "claim_mode": grade_info["claim_mode"],
                    "grade_outcome": grade_info["grade_outcome"],
                    "grade_error": grade_info["grade_error"],
                    "compiler_stderr": grade_info["compiler_stderr"],
                    "feedback_message": grade_info["feedback"],
                    "text": text[:1200],
                }
            )
            if grade_info.get("submitted_code"):
                obstruction_full = (grade_info.get("grade_error") or "") + (
                    f"\nLean stderr:\n{grade_info['compiler_stderr']}" if grade_info.get("compiler_stderr") else ""
                )
                memory.exact_obstructions.append(f"Turn {turn_idx} ({grade_info['claim_mode']}): {obstruction_full[:600]}")
                memory.failed_approaches.append(f"Turn {turn_idx}: {grade_info['claim_mode']} attempt rejected ({grade_info['grade_outcome']}).")
                memory.last_submitted_code = grade_info["submitted_code"]
                memory.last_obstruction_full = obstruction_full
                memory.last_suggestions = grade_info.get("suggestions") or None
            elif not parse_ok:
                memory.failed_approaches.append(
                    f"Turn {turn_idx}: hit length limit ({len(out_tokens)} tokens) inside thinking before emitting Lean code."
                )
                memory.exact_obstructions.append(f"Turn {turn_idx}: {grade_info['grade_error']}")
            elif grade_info.get("no_code_submission"):
                memory.failed_approaches.append(
                    f"Turn {turn_idx}: submission {grade_info['extraction_status']} ({grade_info['grade_error']})."
                )
                memory.exact_obstructions.append(f"Turn {turn_idx}: {grade_info['grade_error']}")

            if grade_info.get("drop_rollout"):
                return None

            if grade_info["verified"]:
                final_reward = 1.0
                segment_entries.append(
                    {
                        "initial_prompt_ids": cur_seg_init_ids,
                        "turn_records": cur_turn_records,
                        "turn_index": turn_idx,
                        "verified": True,
                        "was_truncated": False,
                    }
                )
                cur_turn_records = []
                break

            if grade_info["stop_episode"] or turn_idx >= max_turns or episode_tokens_used >= max_episode_tokens:
                segment_entries.append(
                    {
                        "initial_prompt_ids": cur_seg_init_ids,
                        "turn_records": cur_turn_records,
                        "turn_index": turn_idx,
                        "verified": False,
                        "was_truncated": bool((not parse_ok) and (not spliced_this_turn)),
                    }
                )
                cur_turn_records = []
                break

            if not parse_ok:
                # Close truncated segment and open a clean low-effort recovery segment (identical to harness.py)!
                had_truncation = True
                if sticky_low_effort_after_truncation:
                    sticky_low_effort = True
                segment_entries.append(
                    {
                        "initial_prompt_ids": cur_seg_init_ids,
                        "turn_records": cur_turn_records,
                        "turn_index": turn_idx,
                        "verified": False,
                        "was_truncated": bool(not spliced_this_turn),
                    }
                )
                cur_turn_records = []
                raw_decoded = setup.tokenizer.decode(out_tokens, skip_special_tokens=True)
                draft_ctx = extract_truncation_draft_context(raw_decoded, max_chars=1400)
                memory.last_truncation_draft = draft_ctx or None
                recovery_msg = build_truncation_recovery_message(
                    completion_tokens=len(out_tokens),
                    remaining_budget=max(0, max_episode_tokens - episode_tokens_used),
                    remaining_turns=max(0, max_turns - turn_idx),
                    draft_ctx=draft_ctx,
                )
                turn_logs[-1]["feedback_message"] = recovery_msg
                active_renderer = recovery_renderer
                chat_history = _build_fresh_messages(row, mem=None) + [{"role": "user", "content": recovery_msg}]
                cur_seg_init_ids = model_input_to_token_ids(active_renderer.build_generation_prompt(chat_history))
                running_prompt_ids = list(cur_seg_init_ids)
                continue

            if grade_info.get("no_code_submission"):
                # Match harness.py: reset messages with memory + no-code fallback message!
                segment_entries.append(
                    {
                        "initial_prompt_ids": cur_seg_init_ids,
                        "turn_records": cur_turn_records,
                        "turn_index": turn_idx,
                        "verified": False,
                        "was_truncated": False,
                    }
                )
                cur_turn_records = []
                active_renderer = recovery_renderer if sticky_low_effort else main_renderer
                fallback_msg = grade_info["feedback"]
                chat_history = _build_fresh_messages(row, mem=memory) + [{"role": "user", "content": fallback_msg}]
                cur_seg_init_ids = model_input_to_token_ids(active_renderer.build_generation_prompt(chat_history))
                running_prompt_ids = list(cur_seg_init_ids)
                continue

            if branch_reset_every_n_turns > 0 and (turn_idx % branch_reset_every_n_turns == 0):
                # Clean branch reset preserving last Lean code & stderr (identical to harness.py, keeping sticky low effort)!
                segment_entries.append(
                    {
                        "initial_prompt_ids": cur_seg_init_ids,
                        "turn_records": cur_turn_records,
                        "turn_index": turn_idx,
                        "verified": False,
                        "was_truncated": False,
                    }
                )
                cur_turn_records = []
                active_renderer = recovery_renderer if sticky_low_effort else main_renderer
                chat_history = _build_fresh_messages(row, mem=memory)
                cur_seg_init_ids = model_input_to_token_ids(active_renderer.build_generation_prompt(chat_history))
                running_prompt_ids = list(cur_seg_init_ids)
                continue

            if per_turn_segments:
                # Harness V3/V4.1 parity: close this turn's segment cleanly and open the next turn
                # with ONLY visible assistant answer (`text`, thinking dropped!) + Lean compiler feedback!
                segment_entries.append(
                    {
                        "initial_prompt_ids": cur_seg_init_ids,
                        "turn_records": cur_turn_records,
                        "turn_index": turn_idx,
                        "verified": False,
                        "was_truncated": False,
                    }
                )
                cur_turn_records = []
                active_renderer = recovery_renderer if sticky_low_effort else main_renderer
                feedback = grade_info["feedback"]
                chat_history.append({"role": "assistant", "content": text})
                chat_history.append({"role": "user", "content": feedback})
                cur_seg_init_ids = model_input_to_token_ids(active_renderer.build_generation_prompt(chat_history))
                running_prompt_ids = list(cur_seg_init_ids)
                continue

            # Legacy single-segment TITO mode (only when --no-per-turn-segments is explicitly set)
            chat_history.append(parsed_msg)
            running_prompt_ids.extend(out_tokens)
            feedback = grade_info["feedback"]
            gap_tokens = encode_user_gap_tokens(active_renderer, feedback, turn_idx)
            if len(running_prompt_ids) + len(gap_tokens) + 256 >= max_seq_len:
                segment_entries.append(
                    {
                        "initial_prompt_ids": cur_seg_init_ids,
                        "turn_records": cur_turn_records,
                        "turn_index": turn_idx,
                        "verified": False,
                        "was_truncated": False,
                    }
                )
                cur_turn_records = []
                break
            t_rec["_next_gap"] = gap_tokens
            running_prompt_ids.extend(gap_tokens)
            chat_history.append({"role": "user", "content": feedback})

        if cur_turn_records:
            cur_turn_records[-1].pop("_next_gap", None)
            segment_entries.append(
                {
                    "initial_prompt_ids": cur_seg_init_ids,
                    "turn_records": cur_turn_records,
                    "turn_index": max(1, initial_turns_used + turns_executed),
                    "verified": bool(final_reward >= 0.99),
                    "was_truncated": False,
                }
            )

        if not segment_entries:
            return None

        segments, seg_meta = finalize_episode_segments_with_meta(
            segment_entries,
            final_reward=final_reward,
            drop_truncated_segments_on_win=drop_truncated_segments_on_win,
            balance_loss_segments=balance_loss_segments,
            credit_mode=credit_mode,
        )
        if not segments:
            return None

        pid = str(row["problem_id"])
        gt = str(row["ground_truth"]).strip().upper()
        async with log_lock:
            log_payload = {
                "problem_id": pid,
                "ground_truth": gt,
                "imports": row["imports"],
                "prelude_code": row["prelude_code"],
                "target_statement": row["target_statement"],
                "epoch": epoch,
                "cursor_index": cursor_index,
                "row_index": row_index,
                "sample_index": sample_index,
                "evaluation": bool(evaluation),
                "is_recovery_start": is_recovery_start,
                "initial_tokens_used": initial_tokens_used,
                "initial_turns_used": initial_turns_used,
                "had_truncation": had_truncation,
                "spliced_turns": spliced_turns,
                "recovered_from_truncation": bool(had_truncation and final_reward >= 0.99),
                "reward": final_reward,
                "turns_used": turns_executed,
                "num_segments": len(segments),
                "episode_tokens_used": episode_tokens_used,
                "episode_completion_tokens": episode_comp_tokens,
                "turn_traces": turn_logs,
            }
            if all_rollouts_jsonl is not None:
                with all_rollouts_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(log_payload, default=str) + "\n")
                    fh.flush()
            if (not evaluation) and final_reward >= 0.99:
                win_payload = dict(log_payload)
                win_payload["turn_token_records"] = win_turn_token_records
                if wins_jsonl is not None and win_counts.get(pid, 0) < 3:
                    win_counts[pid] = win_counts.get(pid, 0) + 1
                    with wins_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(win_payload, default=str) + "\n")
                        fh.flush()
                if recoveries_jsonl is not None and (turns_executed >= 2 or is_recovery_start):
                    with recoveries_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(win_payload, default=str) + "\n")
                        fh.flush()

        return RolloutRun(
            segments=segments,
            metadata={
                "ground_truth": gt,
                "problem_id": pid,
                "turns_used": turns_executed,
                "num_segments": len(segments),
                "segment_meta": seg_meta,
                "had_truncation": had_truncation,
                "recovered_from_truncation": bool(had_truncation and final_reward >= 0.99),
                "episode_completion_tokens": episode_comp_tokens,
            },
        )

    return rollout_fn


def _group_ground_truth(group: Any, rl_rows: list[dict[str, Any]]) -> str | None:
    for attr in ("row_meta", "row"):
        row_obj = getattr(group, attr, None)
        if isinstance(row_obj, dict) and row_obj.get("ground_truth"):
            return str(row_obj["ground_truth"]).upper()
    run_meta = getattr(group, "run_metadata", None)
    if isinstance(run_meta, list):
        for rm in run_meta:
            if isinstance(rm, dict) and rm.get("ground_truth"):
                return str(rm["ground_truth"]).upper()
    row_idx = getattr(group, "row_index", None)
    if isinstance(row_idx, int) and 0 <= row_idx < len(rl_rows):
        return str(rl_rows[row_idx].get("ground_truth", "")).upper()
    return None


def run_offline_self_test() -> int:
    """Verify single-segment TITO, multi-segment truncation recovery, R3 alignment, and group metadata ($0)."""
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.rl.losses import build_policy_datums, combine_prompt_groups
    from training.utils.rl.router_replay import reference_gaps
    from training.utils.rl.rollout.renderer import model_input_to_token_ids
    from training.utils.rl.rollout.types import (
        Rollout,
        RolloutRun,
        count_trainable_tokens,
        rollout_to_prompt_group,
    )
    from training.utils.tokenizers import load_tokenizer

    tok = load_tokenizer(INKLING_TOKENIZER_MODEL)
    ren_main = Inkling2Renderer(tok, reasoning_effort=0.6)
    ren_rec = Inkling2Renderer(tok, reasoning_effort=0.25)

    init_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_PERSISTENT},
        {"role": "user", "content": "Prove ∀ x : ℝ, x = x."},
    ]
    p0 = model_input_to_token_ids(ren_main.build_generation_prompt(init_msgs))
    comp1 = tok.encode(
        "<|message_model|><|content_thinking|>Try rfl.<|end_message|>"
        "<|message_model|><|content_text|>```lean\nimport Spec\n```<|end_message|><|content_model_end_sampling|>",
        add_special_tokens=False,
    )
    gap1 = encode_user_gap_tokens(ren_main, "Trusted Lean 4 Grader rejected attempt: unknown identifier foo.", 1)
    p1 = p0 + comp1 + gap1
    comp2 = tok.encode(
        "<|message_model|><|content_thinking|>Fix proof.<|end_message|>"
        "<|message_model|><|content_text|>```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by intro x; rfl\nend Submission\n```<|end_message|><|content_model_end_sampling|>",
        add_special_tokens=False,
    )

    assert p1[: len(p0) + len(comp1)] == p0 + comp1, "Prefix invariance broken!"
    decoded_full = tok.decode(p1 + comp2, skip_special_tokens=False)
    effort_count = decoded_full.count("Thinking effort level:")
    assert effort_count == 1, f"Expected exactly 1 effort header, found {effort_count}"
    assert "Thinking effort level:" not in tok.decode(gap1, skip_special_tokens=False), "Gap leaked effort header!"

    # Test 1: Single-segment 2-turn TITO
    seg_single = assemble_multiturn_rollout_sample(
        initial_prompt_ids=p0,
        turn_records=[
            {"gap_tokens": [], "completion_tokens": comp1, "completion_logprobs": [-0.5] * len(comp1), "raw_logprobs": [-0.5] * len(comp1), "routing_matrices": reference_gaps(len(comp1)), "finish_reason": "stop", "text": "t1"},
            {"gap_tokens": gap1, "completion_tokens": comp2, "completion_logprobs": [-0.2] * len(comp2), "raw_logprobs": [-0.2] * len(comp2), "routing_matrices": reference_gaps(len(comp2)), "finish_reason": "stop", "text": "t2"},
        ],
        reward=1.0,
    )
    assert len(seg_single.routing_matrices) == len(seg_single.tokens) - 1

    # Test 2: Multi-segment credit assignment (`last2_clean` vs legacy `v10`)
    comp_trunc = tok.encode("<|message_model|><|content_thinking|>Rambling without closing thinking", add_special_tokens=False)
    rec_msgs = init_msgs + [{"role": "user", "content": "[LENGTH_TRUNCATED] Output concise Lean code now."}]
    p_rec = model_input_to_token_ids(ren_rec.build_generation_prompt(rec_msgs))
    entries_trunc_plus_clean = [
        {"initial_prompt_ids": p0, "turn_records": [{"gap_tokens": [], "completion_tokens": comp_trunc, "completion_logprobs": [-0.4] * len(comp_trunc), "raw_logprobs": [-0.4] * len(comp_trunc), "routing_matrices": reference_gaps(len(comp_trunc)), "finish_reason": "length", "text": ""}], "was_truncated": True},
        {"initial_prompt_ids": p_rec, "turn_records": [{"gap_tokens": [], "completion_tokens": comp1, "completion_logprobs": [-0.3] * len(comp1), "raw_logprobs": [-0.3] * len(comp1), "routing_matrices": reference_gaps(len(comp1)), "finish_reason": "stop", "text": "t2"}], "was_truncated": False},
        {"initial_prompt_ids": p_rec, "turn_records": [{"gap_tokens": [], "completion_tokens": comp1, "completion_logprobs": [-0.3] * len(comp1), "raw_logprobs": [-0.3] * len(comp1), "routing_matrices": reference_gaps(len(comp1)), "finish_reason": "stop", "text": "t3"}], "was_truncated": False},
        {"initial_prompt_ids": p_rec, "turn_records": [{"gap_tokens": [], "completion_tokens": comp2, "completion_logprobs": [-0.2] * len(comp2), "raw_logprobs": [-0.2] * len(comp2), "routing_matrices": reference_gaps(len(comp2)), "finish_reason": "stop", "text": "ok"}], "was_truncated": False},
    ]
    win_segs = finalize_episode_segments(entries_trunc_plus_clean, final_reward=1.0, credit_mode="last2_clean")
    loss_segs = finalize_episode_segments(entries_trunc_plus_clean, final_reward=0.0, credit_mode="last2_clean")
    loss_all_trunc = finalize_episode_segments(entries_trunc_plus_clean[:1], final_reward=0.0, credit_mode="last2_clean")
    assert len(win_segs) == 2 and all(s.finish_reason != "length" for s in win_segs), "v11 win must keep last 2 clean segs!"
    assert len(loss_segs) == 2 and all(s.finish_reason != "length" for s in loss_segs), "v11 loss with clean segs must keep last 2 clean segs!"
    assert len(loss_all_trunc) == 1 and loss_all_trunc[0].finish_reason == "length", "v11 loss with NO clean seg must retain truncated seg!"

    # Test 3: End-to-end heterogeneous multi-segment PromptGroup -> Datums + _group_ground_truth + exact weights.data token mass!
    run_win = RolloutRun(segments=win_segs, metadata={"ground_truth": "DISPROVED", "problem_id": "p_test", "num_segments": len(win_segs)})
    run_loss = RolloutRun(segments=loss_all_trunc, metadata={"ground_truth": "DISPROVED", "problem_id": "p_test", "num_segments": len(loss_all_trunc)})
    pg = rollout_to_prompt_group(Rollout(runs=[run_win, run_loss]))
    assert pg is not None
    assert len(pg.rewards) == 2
    assert len(pg.data) == 3  # 2 datums from win_segs + 1 datum from loss_all_trunc!
    assert len(pg.advantages) == 3
    assert pg.advantages[0] > 0 and pg.advantages[1] > 0 and pg.advantages[2] < 0
    assert _group_ground_truth(pg, []) == "DISPROVED", "_group_ground_truth failed on real PromptGroup!"
    mass_counts = {"pos_token_mass": 0.0, "neg_token_mass": 0.0, "winning_turn_pos_mass": 0.0, "trunc_thinking_neg_mass": 0.0}
    accumulate_group_token_mass(pg, mass_counts)
    assert mass_counts["pos_token_mass"] > 0 and mass_counts["neg_token_mass"] > 0, f"Token mass zero: {mass_counts}"
    assert 0.0 < mass_counts["winning_turn_pos_mass"] < mass_counts["pos_token_mass"], f"Winning turn share wrong: {mass_counts}"
    assert mass_counts["trunc_thinking_neg_mass"] > 0, f"Trunc neg share missing: {mass_counts}"

    # Test 4: Exact CosineSchedule decay over max_accepted_steps=16 (2e-5 -> 5e-6)
    from fireworks.training.sdk.training_spec import CosineSchedule, compute_lr
    cos_spec = CosineSchedule(warmup_steps=3, min_lr_ratio=0.25)
    lr1 = compute_lr(cos_spec, step=1, base_lr=2e-5, total_steps=16)
    lr3 = compute_lr(cos_spec, step=3, base_lr=2e-5, total_steps=16)
    lr16 = compute_lr(cos_spec, step=16, base_lr=2e-5, total_steps=16)
    assert abs(lr1 - 2e-5 / 3) < 1e-9 and abs(lr3 - 2e-5) < 1e-9 and abs(lr16 - 5e-6) < 1e-9, (lr1, lr3, lr16)

    # Test 5: v12 turn_verified_split zero-advantage pruning + build_policy_datums end-to-end!
    v12_e1 = {
        "initial_prompt_ids": p0,
        "turn_records": [{"gap_tokens": [], "completion_tokens": comp1, "completion_logprobs": [-0.3] * len(comp1), "raw_logprobs": [-0.3] * len(comp1), "routing_matrices": reference_gaps(len(comp1)), "finish_reason": "stop", "text": "t1_fail"}],
        "turn_index": 1,
        "verified": False,
        "was_truncated": False,
    }
    v12_e2_win = {
        "initial_prompt_ids": p_rec,
        "turn_records": [{"gap_tokens": [], "completion_tokens": comp2, "completion_logprobs": [-0.2] * len(comp2), "raw_logprobs": [-0.2] * len(comp2), "routing_matrices": reference_gaps(len(comp2)), "finish_reason": "stop", "text": "t2_win"}],
        "turn_index": 2,
        "verified": True,
        "was_truncated": False,
    }
    v12_e2_loss = {
        "initial_prompt_ids": p_rec,
        "turn_records": [{"gap_tokens": [], "completion_tokens": comp1, "completion_logprobs": [-0.3] * len(comp1), "raw_logprobs": [-0.3] * len(comp1), "routing_matrices": reference_gaps(len(comp1)), "finish_reason": "stop", "text": "t2_loss"}],
        "turn_index": 2,
        "verified": False,
        "was_truncated": False,
    }
    v12_sw, v12_mw = finalize_episode_segments_with_meta([v12_e1, v12_e2_win], final_reward=1.0, credit_mode="turn_verified_split")
    v12_sl, v12_ml = finalize_episode_segments_with_meta([v12_e1, v12_e2_loss], final_reward=0.0, credit_mode="turn_verified_split")
    pg_v12 = rollout_to_prompt_group(
        Rollout(
            runs=[
                RolloutRun(segments=v12_sw, metadata={"ground_truth": "PROVED", "num_segments": len(v12_sw), "segment_meta": v12_mw}),
                RolloutRun(segments=v12_sl, metadata={"ground_truth": "PROVED", "num_segments": len(v12_sl), "segment_meta": v12_ml}),
            ]
        )
    )
    assert pg_v12 is not None and len(pg_v12.data) == 4
    assert apply_turn_verified_split_credit(pg_v12, max_neg_pos_ratio=1.2) is True
    assert len(pg_v12.data) == 2, f"Expected 2 pruned datums, got {len(pg_v12.data)}"
    v12_datums = build_policy_datums(combine_prompt_groups([pg_v12]))
    assert len(v12_datums) == 2

    batch = combine_prompt_groups([pg])
    datums = build_policy_datums(batch)
    assert len(datums) == 3
    print(
        f"TITO v12 SELF-TEST PASSED: single_seg_len={len(seg_single.tokens)}, "
        f"win_segs={len(win_segs)}, loss_clean_segs={len(loss_segs)}, loss_trunc_segs={len(loss_all_trunc)}, "
        f"multi_seg_datums={len(datums)}, v12_pruned_datums={len(v12_datums)}, gt={_group_ground_truth(pg, [])}, "
        f"pos_mass={mass_counts['pos_token_mass']:.1f}, neg_mass={mass_counts['neg_token_mass']:.1f}, "
        f"win_turn_share={mass_counts['winning_turn_pos_mass']/mass_counts['pos_token_mass']:.2f}, "
        f"cos_lr=(s1:{lr1:.2e}, s3:{lr3:.2e}, s16:{lr16:.2e})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="$0 Fireworks Free Multi-Turn Token-Native Lean 4.36 TITO GRPO/RLVR (v9+).")
    ap.add_argument("--self-test", action="store_true", help="Run local offline TITO & multi-segment self-test ($0).")
    ap.add_argument("--run-name", default="rlvr-v9-tito")
    ap.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "train_analysis_v6_clean.jsonl")
    ap.add_argument("--eval-jsonl", type=Path, action="append", default=None)
    ap.add_argument("--allow-eval-module-imports", action="store_true")
    ap.add_argument("--init-from-checkpoint", default=None)
    ap.add_argument(
        "--fresh-optimizer",
        action="store_true",
        help="Use weights-only `load_state` instead of `load_state_with_optimizer` when warm-starting from a DCP.",
    )
    ap.add_argument("--resume-step-offset", type=int, default=0)
    ap.add_argument("--resume-rows-offset", type=int, default=None)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    ap.add_argument("--min-lr-ratio", type=float, default=0.25)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--grad-clip-norm", type=float, default=0.1)
    ap.add_argument("--credit-mode", choices=("turn_verified_split", "last2_clean", "v10"), default="turn_verified_split")
    ap.add_argument("--compile-timeout-s", type=float, default=45.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--keep-all-train-rows", action="store_true")
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--prompt-groups-per-step", type=int, default=8)
    ap.add_argument("--completions-per-prompt", type=int, default=8)
    ap.add_argument("--max-completion-tokens", type=int, default=6144)
    ap.add_argument("--turn1-completion-cap", type=int, default=6144)
    ap.add_argument("--max-episode-tokens", type=int, default=16384)
    ap.add_argument("--reserve-final-turn-tokens", type=int, default=3500)
    ap.add_argument("--branch-reset-every-n-turns", type=int, default=3)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--reasoning-effort", type=float, default=0.6)
    ap.add_argument("--truncation-recovery-effort", type=float, default=0.25)
    ap.add_argument(
        "--per-turn-segments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start a clean new segment each turn with thinking dropped (100%% Harness V3 parity with eval).",
    )
    ap.add_argument(
        "--sticky-low-effort",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep low reasoning effort for the rest of the episode after any truncation/splice.",
    )
    ap.add_argument(
        "--answer-splice-tokens",
        type=int,
        default=0,
        help="If >0, splice Inkling-2 end-of-thinking + answer-start tokens on unclosed thinking truncation and allow up to N answer tokens.",
    )
    ap.add_argument(
        "--balance-loss-segments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cap losing multi-segment episodes to first truncated + final segment so neg/pos token mass stays near <=1.2x.",
    )
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-concurrency", type=int, default=32)
    ap.add_argument("--max-lean-concurrency", type=int, default=12)
    ap.add_argument("--dcp-save-interval", type=int, default=8)
    ap.add_argument("--max-accepted-steps", type=int, default=16)
    ap.add_argument("--max-step1-clip-frac", type=float, default=0.001)
    ap.add_argument("--eval-probe-jsonl", type=Path, default=None)
    ap.add_argument("--eval-samples-per-row", type=int, default=8)
    ap.add_argument("--eval-interval", type=int, default=8)
    ap.add_argument("--eval-concurrency", type=int, default=24)
    ap.add_argument("--filter-mode", choices=("variance", "goedel"), default="goedel")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "fireworks-training-runs")
    args = ap.parse_args()

    if args.self_test:
        return run_offline_self_test()

    if not os.environ.get("FIREWORKS_API_KEY"):
        raise RuntimeError("FIREWORKS_API_KEY is not set.")

    eval_paths = [REPO_ROOT / "data" / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]
    if args.eval_jsonl:
        seen_r = {p.resolve() for p in eval_paths}
        for ep in args.eval_jsonl:
            if ep.resolve() not in seen_r:
                eval_paths.append(ep)
                seen_r.add(ep.resolve())

    train_items = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Deduplicate by problem_id ONLY for quarantine check (allows recovery-start rows sharing a train problem_id)
    uniq_train_for_q: dict[str, dict[str, Any]] = {}
    for it in train_items:
        uniq_train_for_q.setdefault(it["problem_id"], it)
    assert_jsonl_dataset_quarantine(
        list(uniq_train_for_q.values()),
        eval_paths,
        allow_eval_module_imports=args.allow_eval_module_imports,
    )

    rng = random.Random(args.seed)
    ordered = list(train_items)
    rng.shuffle(ordered)
    if args.max_rows > 0 and not args.keep_all_train_rows:
        ordered = ordered[: args.max_rows]

    rl_rows = [
        build_tito_prompt_row(
            x,
            max_turns=args.max_turns,
            turn1_cap=args.turn1_completion_cap,
            turn_cap=args.max_completion_tokens,
            max_episode_tokens=args.max_episode_tokens,
            budget_aware=True,
        )
        for x in ordered
    ]

    probe_rows: list[dict[str, Any]] | None = None
    if args.eval_probe_jsonl is not None:
        probe_items = [json.loads(l) for l in args.eval_probe_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert_jsonl_dataset_quarantine(probe_items, eval_paths, allow_eval_module_imports=args.allow_eval_module_imports)
        assert_jsonl_dataset_quarantine(list(uniq_train_for_q.values()), [args.eval_probe_jsonl], allow_eval_module_imports=args.allow_eval_module_imports)
        probe_rows = [
            build_tito_prompt_row(
                x,
                max_turns=args.max_turns,
                turn1_cap=args.turn1_completion_cap,
                turn_cap=args.max_completion_tokens,
                max_episode_tokens=args.max_episode_tokens,
                budget_aware=True,
            )
            for x in probe_items
        ]

    n_pro = sum(1 for r in rl_rows if r["ground_truth"] == "PROVED")
    n_dis = sum(1 for r in rl_rows if r["ground_truth"] == "DISPROVED")
    n_rec = sum(1 for r in rl_rows if r.get("is_recovery_start"))
    print(
        f"[preflight] Selected TITO v9 train pool: n={len(rl_rows)} PROVED={n_pro} DISPROVED={n_dis} "
        f"recovery_starts={n_rec} probe={len(probe_rows) if probe_rows else 0}",
        flush=True,
    )

    run_tag = f"{args.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    out_dir = args.run_dir / run_tag
    out_dir.mkdir(parents=True, exist_ok=False)

    (out_dir / "selected_train_ids.json").write_text(
        json.dumps(
            {
                "run_tag": run_tag,
                "train_jsonl": str(args.train_jsonl),
                "eval_probe_jsonl": str(args.eval_probe_jsonl) if args.eval_probe_jsonl else None,
                "init_from_checkpoint": args.init_from_checkpoint,
                "fresh_optimizer": bool(args.fresh_optimizer),
                "lr": args.lr,
                "lr_schedule": args.lr_schedule,
                "min_lr_ratio": args.min_lr_ratio,
                "warmup_steps": args.warmup_steps,
                "grad_clip_norm": args.grad_clip_norm,
                "credit_mode": args.credit_mode,
                "compile_timeout_s": args.compile_timeout_s,
                "max_turns": args.max_turns,
                "turn1_completion_cap": args.turn1_completion_cap,
                "max_completion_tokens": args.max_completion_tokens,
                "max_episode_tokens": args.max_episode_tokens,
                "reserve_final_turn_tokens": args.reserve_final_turn_tokens,
                "truncation_recovery_effort": args.truncation_recovery_effort,
                "max_accepted_steps": args.max_accepted_steps,
                "n_train": len(rl_rows),
                "n_proved": n_pro,
                "n_disproved": n_dis,
                "n_recovery_starts": n_rec,
                "n_probe": len(probe_rows) if probe_rows else 0,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    grader = TrustedGrader(
        compile_timeout_s=float(args.compile_timeout_s),
        verify_timeout_s=float(args.compile_timeout_s),
        spec_timeout_s=max(45.0, float(args.compile_timeout_s)),
    )
    warm_unique: dict[str, dict[str, Any]] = {}
    for r in rl_rows + (probe_rows or []):
        warm_unique.setdefault(r["problem_id"], r)
    print(f"[preflight] Warming local Lean 4.36.0 Spec cache for {len(warm_unique)} unique RL/probe prompts...", flush=True)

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

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, args.max_lean_concurrency))) as ex:
        for pid, err in ex.map(_warm, warm_unique.values()):
            if err is not None:
                raise RuntimeError(f"RL prompt Spec failed preflight for {pid}: {err}")

    from fireworks.training.sdk.training_spec import ConstantSchedule, CosineSchedule
    from training.recipes.experiment import async_rl_loop_serverless
    from training.recipes.experiment.async_rl_loop_serverless import Config
    from training.utils import WandBConfig
    from training.utils.data import compute_advantages
    from training.utils.progress import TerminalProgress, progress_stop
    from training.utils.rl.heldout import make_heldout_evaluation
    from training.utils.rl.losses import has_reward_variance

    resolved_offset = args.resume_rows_offset
    if args.init_from_checkpoint and resolved_offset is None:
        resolved_offset = 0

    lr_sched = (
        CosineSchedule(warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio)
        if args.lr_schedule == "cosine"
        else ConstantSchedule(warmup_steps=args.warmup_steps)
    )

    cfg = Config(
        base_model=INKLING_BASE_MODEL,
        tokenizer_model=INKLING_TOKENIZER_MODEL,
        learning_rate=args.lr,
        lr_scheduler=lr_sched,
        grad_clip_norm=args.grad_clip_norm,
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
        step_offset=args.resume_step_offset,
        resolved_rows_offset=resolved_offset,
        log_path=str(out_dir),
        metrics_file=str(out_dir / "metrics.jsonl"),
        dcp_save_interval=args.dcp_save_interval,
        save_final_checkpoint=True,
        training_tier="free",
        wandb=WandBConfig(project=None),
    )

    base_filter = has_reward_variance if args.filter_mode == "variance" else goedel_v2_dynamic_filter
    step1_clip_checked = {"done": False}
    metrics_path = out_dir / "metrics.jsonl"
    stop_state = {
        "target": int(args.max_accepted_steps),
        "dcp_saved_at_target": False,
        "probe_done_at_target": probe_rows is None or (args.max_accepted_steps > 0 and args.max_accepted_steps % max(1, args.eval_interval) != 0),
        "last_saved_dcp": None,
        "last_step": 0,
    }
    direction_counts = {
        "accepted_proved": 0,
        "accepted_disproved": 0,
        "rejected_proved": 0,
        "rejected_disproved": 0,
        "pos_token_mass": 0.0,
        "neg_token_mass": 0.0,
        "winning_turn_pos_mass": 0.0,
        "rejected_turn_pos_mass": 0.0,
        "trunc_thinking_neg_mass": 0.0,
    }
    direction_log_path = out_dir / "direction_stats.jsonl"

    def _accumulate_group_token_mass(group: Any) -> None:
        accumulate_group_token_mass(group, direction_counts)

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
                    raise RuntimeError(f"FAIL-FAST: Step-1 train/ppo_clip_frac={cf:.6f} > {args.max_step1_clip_frac:.6f}!")
                break

    def guarded_dynamic_filter(group: Any) -> bool:
        _check_step1_clip_or_raise()
        tgt = stop_state["target"]
        if tgt > 0 and stop_state["dcp_saved_at_target"] and stop_state["probe_done_at_target"]:
            raise MaxAcceptedStepsReached(tgt)
        if args.credit_mode == "turn_verified_split":
            accepted = apply_turn_verified_split_credit(group, max_neg_pos_ratio=1.2)
        else:
            accepted = bool(base_filter(group))
        gt = _group_ground_truth(group, rl_rows)
        if gt == "PROVED":
            direction_counts["accepted_proved" if accepted else "rejected_proved"] += 1
        elif gt == "DISPROVED":
            direction_counts["accepted_disproved" if accepted else "rejected_disproved"] += 1
        if accepted:
            _accumulate_group_token_mass(group)
        return accepted

    evaluation_fn = None
    probe_step_holder = {"step": 0}
    if probe_rows is not None:
        baseline_label = "init_ckpt" if args.init_from_checkpoint else "base"

        def _on_probe_recorded(p_step: int, _rec: dict[str, Any]) -> None:
            if stop_state["target"] > 0 and p_step >= stop_state["target"]:
                stop_state["probe_done_at_target"] = True

        probe_metrics_fn = make_multiturn_probe_metrics_fn(
            probes_jsonl=out_dir / "eval_probes.jsonl",
            baseline_rates_holder={},
            step_holder=probe_step_holder,
            baseline_label=baseline_label,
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

    # Optional weights-only warm-start (fresh Adam optimizer!) via temporary scoped patch on TrainingClient
    orig_load_with_opt = None
    if args.fresh_optimizer and args.init_from_checkpoint:
        from fireworks.training.sdk.client import TrainingClient

        orig_load_with_opt = TrainingClient.load_state_with_optimizer

        def _weights_only_load(self: Any, path: str, *p_args: Any, **p_kwargs: Any) -> Any:
            print(f"[cloud] --fresh-optimizer active: calling weights-only load_state({path})", flush=True)
            return self.load_state(path, *p_args, **p_kwargs)

        TrainingClient.load_state_with_optimizer = _weights_only_load  # type: ignore[method-assign]

    # Exact cosine horizon fix (Opus 5.6 P2): override `total_steps` to `max_accepted_steps` so cosine
    # decays smoothly over the real stop horizon (e.g., 16 steps) rather than `ceil(rows*epochs/groups)`.
    orig_compute_lr = None
    if args.lr_schedule == "cosine" and args.max_accepted_steps > 0:
        orig_compute_lr = async_rl_loop_serverless.compute_lr
        target_horizon = int(args.max_accepted_steps)

        def _scoped_compute_lr(spec: Any, step: int, base_lr: float, *, total_steps: int | None = None) -> float:
            return orig_compute_lr(spec, step, base_lr, total_steps=target_horizon)

        async_rl_loop_serverless.compute_lr = _scoped_compute_lr  # type: ignore[assignment]

    total_est_steps = args.max_accepted_steps if args.max_accepted_steps > 0 else max(1, (len(rl_rows) * args.epochs) // args.prompt_groups_per_step)
    captured_session: list[str] = []
    with TerminalProgress(run_dir=out_dir, title=f"Coscientist 1 ({args.run_name})", open_page=False) as progress:
        def _tracking_progress(event: str, /, **fields: Any) -> None:
            if event == "session_started" and fields.get("session"):
                captured_session.append(str(fields["session"]))
            if event == "step_finished":
                st = int(fields.get("step") or 0)
                stop_state["last_step"] = st
                ap_n, ad_n = direction_counts["accepted_proved"], direction_counts["accepted_disproved"]
                tot_acc = ap_n + ad_n
                pos_m = float(direction_counts["pos_token_mass"])
                neg_m = float(direction_counts["neg_token_mass"])
                win_m = float(direction_counts["winning_turn_pos_mass"])
                rej_m = float(direction_counts.get("rejected_turn_pos_mass", 0.0))
                trn_m = float(direction_counts["trunc_thinking_neg_mass"])
                np_ratio = round(neg_m / pos_m, 3) if pos_m > 0 else None
                win_share = round(win_m / pos_m, 4) if pos_m > 0 else None
                rej_share = round(rej_m / pos_m, 4) if pos_m > 0 else None
                trn_share = round(trn_m / neg_m, 4) if neg_m > 0 else None
                rec_dir = {
                    "step": st,
                    "accepted_proved": ap_n,
                    "accepted_disproved": ad_n,
                    "rejected_proved": direction_counts["rejected_proved"],
                    "rejected_disproved": direction_counts["rejected_disproved"],
                    "accepted_disproved_share": round(ad_n / tot_acc, 4) if tot_acc > 0 else None,
                    "pos_token_mass": round(pos_m, 1),
                    "neg_token_mass": round(neg_m, 1),
                    "neg_pos_token_ratio": np_ratio,
                    "winning_turn_pos_share": win_share,
                    "rejected_turn_pos_share": rej_share,
                    "trunc_thinking_neg_share": trn_share,
                }
                with direction_log_path.open("a", encoding="utf-8") as dfh:
                    dfh.write(json.dumps(rec_dir) + "\n")
                if tot_acc > 0:
                    ratio_s = f"{np_ratio:.2f}x" if np_ratio is not None else "n/a"
                    win_s = f"{win_share:.1%}" if win_share is not None else "n/a"
                    rej_s = f"{rej_share:.1%}" if rej_share is not None else "n/a"
                    trn_s = f"{trn_share:.1%}" if trn_share is not None else "n/a"
                    print(
                        f"[direction step={st}] accepted_proved={ap_n} accepted_disproved={ad_n} "
                        f"disproved_share={ad_n/tot_acc:.1%} neg/pos_tok_mass={ratio_s} "
                        f"win_turn_pos={win_s} rej_turn_pos={rej_s} trunc_neg={trn_s}",
                        flush=True,
                    )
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
                    make_multiturn_tito_rollout_fn,
                    grader=grader,
                    max_turns=args.max_turns,
                    max_seq_len=args.max_seq_len,
                    max_episode_tokens=args.max_episode_tokens,
                    max_turn_tokens=args.max_completion_tokens,
                    turn1_completion_cap=args.turn1_completion_cap,
                    reserve_final_turn_tokens=args.reserve_final_turn_tokens,
                    branch_reset_every_n_turns=args.branch_reset_every_n_turns,
                    max_lean_concurrency=args.max_lean_concurrency,
                    reasoning_effort=args.reasoning_effort,
                    truncation_recovery_effort=args.truncation_recovery_effort,
                    per_turn_segments=bool(args.per_turn_segments),
                    sticky_low_effort_after_truncation=bool(args.sticky_low_effort),
                    answer_splice_tokens=max(0, int(args.answer_splice_tokens)),
                    balance_loss_segments=bool(args.balance_loss_segments),
                    credit_mode=str(args.credit_mode),
                    wins_jsonl=out_dir / "harvested_wins.jsonl",
                    recoveries_jsonl=out_dir / "harvested_recoveries.jsonl",
                    all_rollouts_jsonl=out_dir / "all_rollouts.jsonl",
                ),
                advantage_fn=compute_advantages,
                dynamic_filter_fn=guarded_dynamic_filter,
                evaluation_fn=evaluation_fn,
                evaluation_interval=args.eval_interval,
                rows=rl_rows,
                progress_fn=_tracking_progress,
            )
            (out_dir / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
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
            (out_dir / "result.json").write_text(json.dumps(stop_result, indent=2, default=str), encoding="utf-8")
            print(json.dumps(stop_result, indent=2, default=str), flush=True)
        except BaseException as exc:
            progress_stop(progress, exc)
            raise
        finally:
            if orig_compute_lr is not None:
                async_rl_loop_serverless.compute_lr = orig_compute_lr  # type: ignore[assignment]
            if orig_load_with_opt is not None:
                from fireworks.training.sdk.client import TrainingClient

                TrainingClient.load_state_with_optimizer = orig_load_with_opt  # type: ignore[method-assign]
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
