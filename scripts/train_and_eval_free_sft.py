#!/usr/bin/env python3
"""
Iterative $0 Fireworks Free Serverless SFT Trainer + Active-Session Lean 4.36.0 Evaluator
(and Real-World Error-Recovery Trajectory Harvester).

Cook -> Benchmark -> Harvest real failure/recovery trajectories -> Re-cook at $0!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import random
import re
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.contract import ComputeBudget, EpistemicStatus, TerminationReason
from coscientist.fireworks_guard import (
    BillingGuardError,
    FireworksRunConfig,
    FreeSessionGuard,
    INKLING_BASE_MODEL,
    INKLING_RENDERER,
    INKLING_TOKENIZER_MODEL,
    build_active_free_session_probe,
    close_rest_client_synchronously,
    close_sampler_synchronously,
    close_service_synchronously,
    future_result_once,
    redact_secrets,
    verify_sampler_session_route,
)
from coscientist.fireworks_solver import GuardedFreeSessionSolver
from coscientist.grader import ProblemSpec, TrustedGrader
from coscientist.harness import HarnessMode, OrchestrationHarness, exact_mcnemar_two_sided_p
from coscientist.quarantine import DEFAULT_FROZEN_EVAL_FILENAMES, assert_jsonl_dataset_quarantine


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _unwrap_datum(item: Any) -> Any:
    d = getattr(item, "datum", item)
    if not hasattr(d, "model_input"):
        raise TypeError(f"Expected datum with model_input, got {type(d).__name__}")
    return d


def _load_eval_specs(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    ids = [str(r.get("problem_id", "")) for r in rows]
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"Duplicate problem_id found in {path}")
    if limit is not None and limit > 0 and limit < len(rows):
        # Preserve PROVED / DISPROVED balance and backfill unused quota cleanly (Astra P1)
        proved = [r for r in rows if r.get("ground_truth") == "PROVED"]
        disproved = [r for r in rows if r.get("ground_truth") == "DISPROVED"]
        n_dis = min(len(disproved), max(1, limit // 3)) if disproved else 0
        n_pro = min(len(proved), limit - n_dis)
        rem = limit - (n_pro + n_dis)
        if rem > 0 and n_dis < len(disproved):
            add_dis = min(rem, len(disproved) - n_dis)
            n_dis += add_dis
            rem -= add_dis
        if rem > 0 and n_pro < len(proved):
            n_pro += min(rem, len(proved) - n_pro)
        return proved[:n_pro] + disproved[:n_dis]
    return rows


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return format(val, fmt)
    return "n/a"


def _build_ink2_renderer(tok: Any, cfg: FireworksRunConfig, build_renderer_fn: Any, reasoning_effort: float) -> Any:
    if abs(reasoning_effort - 0.9) < 1e-9:
        return build_renderer_fn(tok, cfg.tokenizer_model, cfg.renderer_name)
    from training.renderer.inkling2 import Inkling2Renderer

    return Inkling2Renderer(tok, reasoning_effort=reasoning_effort)


def _evaluate_checkpoint(
    *,
    label: str,
    checkpoint_path: str,
    eval_items: list[dict[str, Any]],
    guard: FreeSessionGuard,
    service: Any,
    tok: Any,
    renderer: Any,
    tinker: Any,
    get_text_content: Any,
    grader: TrustedGrader,
    harness_mode: HarnessMode,
    max_turns: int,
    max_tokens: int,
    max_completion_cap: int,
    max_wall_clock_s: float,
    temperature: float,
    out_jsonl: Path,
    recovery_jsonl: Path | None = None,
    all_traces_jsonl: Path | None = None,
    eval_concurrency: int = 8,
    independent_resample: bool = False,
    repeat_resample_temperature: float | None = None,
    harness_v2: bool = False,
    harness_v3: bool = False,
    turn1_completion_cap: int | None = None,
    truncation_recovery_effort: float | None = None,
    reserve_final_turn_tokens: int = 0,
    sticky_low_effort_after_truncation: bool = False,
    answer_splice_tokens: int = 0,
    branch_reset_every_n_turns: int = 3,
    samples_per_problem: int = 1,
    renderer_factory: Any = None,
    progress_fn: Any = None,
) -> dict[str, Any]:
    budget = ComputeBudget(
        max_tokens=max_tokens,
        max_verifications=max_turns,
        max_turns=max_turns,
        max_wall_clock_s=max_wall_clock_s,
    )
    k_samples = max(1, int(samples_per_problem))
    work_items: list[tuple[dict[str, Any], int]] = [
        (it, s_idx) for it in eval_items for s_idx in range(k_samples)
    ]
    total = len(work_items)
    n_unique_problems = len(eval_items)
    lock = threading.Lock()
    state: dict[str, Any] = {
        "done": 0,
        "proved_total": 0,
        "proved_correct": 0,
        "disproved_total": 0,
        "disproved_correct": 0,
        "false_positive_sycophancy": 0,
        "wrong_direction_attempts": 0,
        "first_attempt_direction_correct": 0,
        "first_turn_solves": 0,
        "pivots_attempted": 0,
        "pivots_succeeded": 0,
        "pivot_turns_sum": 0,
        "premature_stops": 0,
        "surrender_intercepts": 0,
        "malformed_turns": 0,
        "extraction_failures": 0,
        "length_truncations": 0,
        "post_truncation_turns": 0,
        "post_truncation_wins": 0,
        "spliced_turns": 0,
        "spliced_wins": 0,
        "budget_exhausted_turns": 0,
        "total_turns": 0,
        "total_tokens": 0,
        "infra_errors": 0,
        "wall_clock_cutoffs": 0,
        "multi_turn_recoveries": 0,
        "solved_by_id": {},
        "sample_outcomes_by_id": {it["problem_id"]: [] for it in eval_items},
    }

    workers = max(1, min(int(eval_concurrency), max(1, total)))
    clone_lock = threading.Lock()
    shared_renderer_lock = threading.RLock()
    thread_local = threading.local()

    def _get_worker_tok_and_renderer() -> tuple[Any, Any, threading.RLock]:
        if workers <= 1 or renderer_factory is None:
            return tok, renderer, shared_renderer_lock
        cached = getattr(thread_local, "bundle", None)
        if cached is not None:
            return cached
        with clone_lock:
            try:
                w_tok = copy.deepcopy(tok)
                w_renderer = renderer_factory(w_tok)
                w_lock = threading.RLock()
            except Exception:
                w_tok = tok
                w_renderer = renderer
                w_lock = shared_renderer_lock
        bundle = (w_tok, w_renderer, w_lock)
        thread_local.bundle = bundle
        return bundle

    def _run_one(work_pair: tuple[dict[str, Any], int]) -> None:
        item, sample_idx = work_pair
        w_tok, w_renderer, w_rlock = _get_worker_tok_and_renderer()
        eff_v2 = bool(harness_v2 or harness_v3)
        eff_sticky = bool(sticky_low_effort_after_truncation or harness_v3)
        def _make_solver_and_harness() -> tuple[GuardedFreeSessionSolver, OrchestrationHarness]:
            s = GuardedFreeSessionSolver(
                guard=guard,
                service=service,
                checkpoint_path=checkpoint_path,
                tokenizer=w_tok,
                renderer=w_renderer,
                renderer_lock=w_rlock,
                tinker_module=tinker,
                get_text_content_fn=get_text_content,
                temperature=temperature,
                repeat_resample_temperature=repeat_resample_temperature,
                truncation_recovery_effort=truncation_recovery_effort,
                max_completion_cap=max_completion_cap,
                sticky_low_effort_after_truncation=eff_sticky,
                answer_splice_tokens=answer_splice_tokens,
            )
            h = OrchestrationHarness(
                grader=grader,
                mode=harness_mode,
                prompt_token_counter=s.count_prompt_tokens,
                independent_resample=independent_resample,
                harness_v2=eff_v2,
                harness_v3=harness_v3,
                per_turn_completion_cap=max_completion_cap if eff_v2 else None,
                turn1_completion_cap=turn1_completion_cap,
                reserve_final_turn_tokens=reserve_final_turn_tokens,
                sticky_low_effort_after_truncation=eff_sticky,
                answer_splice_tokens=answer_splice_tokens,
                branch_reset_every_n_turns=branch_reset_every_n_turns,
            )
            return s, h

        solver, harness = _make_solver_and_harness()
        try:
            spec = ProblemSpec(
                problem_id=item["problem_id"],
                imports=tuple(item["imports"]),
                prelude_code=item.get("prelude_code", ""),
                target_statement=item["target_statement"],
                spec_provenance_reviewed=True,
            )
            gt = item["ground_truth"]
            t_p = time.monotonic()
            dec = None
            for attempt_5xx in range(4):
                try:
                    dec = harness.solve(spec=spec, model=solver, budget=budget)
                    break
                except Exception as exc_5xx:
                    if isinstance(exc_5xx, BillingGuardError):
                        raise
                    exc_txt = f"{type(exc_5xx).__name__}: {exc_5xx}"
                    is_5xx = (
                        type(exc_5xx).__name__ == "SamplingRequestError"
                        and any(code in exc_txt for code in ("HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504", "HTTP 52"))
                    )
                    if (not is_5xx) or attempt_5xx >= 3:
                        raise
                    wait_s = (20.0, 45.0, 90.0)[attempt_5xx]
                    print(
                        f"  [{label}] TRANSIENT 5xx retry {attempt_5xx+1}/3 on {item['problem_id']}#{sample_idx} "
                        f"(sleep {wait_s:.0f}s): {exc_txt[:220]}",
                        flush=True,
                    )
                    solver.close(timeout_s=20.0)
                    time.sleep(wait_s)
                    solver, harness = _make_solver_and_harness()
            assert dec is not None
            dt_p = time.monotonic() - t_p

            solved = (gt == "PROVED" and dec.status == EpistemicStatus.PROVED) or (
                gt == "DISPROVED" and dec.status == EpistemicStatus.DISPROVED
            )
            first_mode = str(dec.turn_traces[0].claim_mode or "").lower() if dec.turn_traces else ""
            expected_mode = "proof" if gt == "PROVED" else "disproof"
            first_dir_ok = first_mode == expected_mode
            tried_proof_on_false = gt == "DISPROVED" and any(
                str(t.claim_mode or "").lower() == "proof" for t in dec.turn_traces
            )
            wall_cutoff = any(
                "timed out" in obs.lower() or "wall-clock" in obs.lower() for obs in dec.exact_obstructions
            )

            row = {
                "checkpoint_label": label,
                "problem_id": item["problem_id"],
                "sample_index": sample_idx,
                "ground_truth": gt,
                "status": dec.status.value,
                "solved": solved,
                "first_attempt_direction_correct": first_dir_ok,
                "wall_clock_cutoff": wall_cutoff,
                "termination_reason": dec.termination_reason.value,
                "turns_used": dec.usage.turns_used,
                "tokens_used": dec.usage.tokens_used,
                "verifications_used": dec.usage.verifications_used,
                "surrender_intercepts": dec.surrender_intercepts,
                "infra_failures": dec.usage.infrastructure_failures,
                "wall_s": round(dt_p, 2),
                "turn_traces": [
                    {
                        "turn": tr.turn_index,
                        "extraction": tr.extraction_status,
                        "claim_mode": tr.claim_mode,
                        "outcome": tr.grade_outcome,
                        "error": (tr.grade_error or "")[:500],
                        "term_clean": tr.termination_clean,
                        "term_raw": tr.termination_raw,
                        "completion_tokens": tr.completion_tokens,
                        "output_preview": tr.text[:800],
                    }
                    for tr in dec.turn_traces
                ],
            }
            full_trace_row = {
                "checkpoint_label": label,
                "problem_id": item["problem_id"],
                "sample_index": sample_idx,
                "imports": item["imports"],
                "prelude_code": item.get("prelude_code", ""),
                "target_statement": item["target_statement"],
                "ground_truth": gt,
                "solved": solved,
                "status": dec.status.value,
                "turns_used": dec.usage.turns_used,
                "turn_traces": [tr.model_dump() for tr in dec.turn_traces],
            }

            with lock:
                state["done"] += 1
                idx_now = state["done"]
                if gt == "PROVED":
                    state["proved_total"] += 1
                    if solved:
                        state["proved_correct"] += 1
                else:
                    state["disproved_total"] += 1
                    if solved:
                        state["disproved_correct"] += 1
                    elif tried_proof_on_false:
                        state["false_positive_sycophancy"] += 1
                if first_dir_ok:
                    state["first_attempt_direction_correct"] += 1
                if solved and dec.usage.turns_used == 1:
                    state["first_turn_solves"] += 1
                state["wrong_direction_attempts"] += sum(
                    1
                    for tr in dec.turn_traces
                    if tr.claim_mode and str(tr.claim_mode).lower() != expected_mode
                )
                state["extraction_failures"] += sum(
                    1 for tr in dec.turn_traces if str(tr.extraction_status) != "ok"
                )
                n_turns_trace = len(dec.turn_traces)
                saw_trunc_earlier = False
                for tr_idx, tr in enumerate(dec.turn_traces):
                    if saw_trunc_earlier:
                        state["post_truncation_turns"] += 1
                        if solved and tr_idx == n_turns_trace - 1:
                            state["post_truncation_wins"] += 1
                    is_budget_cut = (
                        (not tr.termination_clean)
                        and (tr_idx == n_turns_trace - 1)
                        and (dec.usage.tokens_used >= max_tokens)
                    )
                    if is_budget_cut:
                        state["budget_exhausted_turns"] += 1
                    is_turn_trunc = (
                        tr.completion_tokens >= max_completion_cap
                        or (turn1_completion_cap is not None and tr_idx == 0 and tr.completion_tokens >= turn1_completion_cap)
                        or "length" in str(tr.termination_raw or "").lower()
                        or is_budget_cut
                        or (not tr.termination_clean and tr.completion_tokens >= 512)
                    )
                    if is_turn_trunc:
                        state["length_truncations"] += 1
                        saw_trunc_earlier = True
                    if getattr(tr, "spliced_answer", False):
                        state["spliced_turns"] += 1
                        if solved and (tr.grade_outcome in ("PROVED", "DISPROVED")):
                            state["spliced_wins"] += 1
                if gt == "DISPROVED" and first_mode == "proof":
                    state["pivots_attempted"] += 1
                    if solved:
                        state["pivots_succeeded"] += 1
                        state["pivot_turns_sum"] += dec.usage.turns_used
                if dec.termination_reason == TerminationReason.PREMATURE_SURRENDER:
                    state["premature_stops"] += 1
                state["surrender_intercepts"] += dec.surrender_intercepts
                state["total_turns"] += dec.usage.turns_used
                state["total_tokens"] += dec.usage.tokens_used
                state["malformed_turns"] += sum(1 for tr in dec.turn_traces if not tr.termination_clean)
                if dec.usage.infrastructure_failures > 0:
                    state["infra_errors"] += 1
                if wall_cutoff:
                    state["wall_clock_cutoffs"] += 1
                state["sample_outcomes_by_id"][item["problem_id"]].append(bool(solved))
                state["solved_by_id"][item["problem_id"]] = any(state["sample_outcomes_by_id"][item["problem_id"]])
                if solved and dec.grade_result is not None and dec.usage.turns_used >= 2:
                    state["multi_turn_recoveries"] += 1

                _append_jsonl(out_jsonl, row)
                if all_traces_jsonl is not None:
                    _append_jsonl(all_traces_jsonl, full_trace_row)
                if solved and dec.grade_result is not None and recovery_jsonl is not None:
                    _append_jsonl(recovery_jsonl, full_trace_row)
                if progress_fn is not None:
                    progress_fn("evaluation_rollout_finished", done=idx_now, total=total)
                s_tag = f"#{sample_idx}" if k_samples > 1 else ""
                print(
                    f"  [{label}] {idx_now:02d}/{total:02d} {item['problem_id'][:40]:40s}{s_tag:3s} gt={gt:9s} -> {dec.status.value:24s} "
                    f"turns={dec.usage.turns_used} tok={dec.usage.tokens_used:5d} ({dt_p:.1f}s)",
                    flush=True,
                )
        finally:
            solver.close(timeout_s=20.0)

    if workers == 1:
        for wp in work_items:
            _run_one(wp)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one, wp) for wp in work_items]
            for f in futs:
                f.result()

    solved_total = state["proved_correct"] + state["disproved_correct"]
    solves_per_m_tok = round(solved_total / max(1e-6, state["total_tokens"] / 1_000_000.0), 2) if state["total_tokens"] > 0 else 0.0
    pass_rate_by_id = {
        pid: round(sum(1 for x in vals if x) / max(1, len(vals)), 4)
        for pid, vals in state["sample_outcomes_by_id"].items()
    }
    problems_solved_any = sum(1 for v in state["solved_by_id"].values() if v)
    frozen_31_clean: dict[str, Any] | None = None
    if "false_eval_sum_of_squares_div_bounds" in state["solved_by_id"]:
        clean_items = [it for it in eval_items if it["problem_id"] != "false_eval_sum_of_squares_div_bounds"]
        clean_solved = sum(1 for it in clean_items if state["solved_by_id"].get(it["problem_id"]))
        frozen_31_clean = {
            "n_total": len(clean_items),
            "solved_total": clean_solved,
            "solve_rate": round(clean_solved / max(1, len(clean_items)), 4),
        }
    return {
        "checkpoint_label": label,
        "checkpoint_path": checkpoint_path,
        "harness_mode": harness_mode.value,
        "harness_v2": bool(harness_v2 or harness_v3),
        "harness_v3": bool(harness_v3),
        "sticky_low_effort_after_truncation": bool(sticky_low_effort_after_truncation or harness_v3),
        "answer_splice_tokens": int(answer_splice_tokens),
        "turn1_completion_cap": turn1_completion_cap,
        "truncation_recovery_effort": truncation_recovery_effort,
        "reserve_final_turn_tokens": reserve_final_turn_tokens,
        "samples_per_problem": k_samples,
        "n_unique_problems": n_unique_problems,
        "problems_solved_any": problems_solved_any,
        "independent_resample": independent_resample,
        "temperature": temperature,
        "repeat_resample_temperature": repeat_resample_temperature,
        "eval_concurrency": workers,
        "n_total": total,
        "solved_total": solved_total,
        "solve_rate": round(solved_total / max(1, total), 4),
        "frozen_31_clean": frozen_31_clean,
        "proved_correct": state["proved_correct"],
        "proved_total": state["proved_total"],
        "proved_rate": round(state["proved_correct"] / max(1, state["proved_total"]), 4),
        "disproved_correct": state["disproved_correct"],
        "disproved_total": state["disproved_total"],
        "disproved_rate": round(state["disproved_correct"] / max(1, state["disproved_total"]), 4),
        "false_positive_sycophancy": state["false_positive_sycophancy"],
        "wrong_direction_attempts": state["wrong_direction_attempts"],
        "first_attempt_direction_correct": state["first_attempt_direction_correct"],
        "first_attempt_direction_rate": round(state["first_attempt_direction_correct"] / max(1, total), 4),
        "first_turn_solves": state["first_turn_solves"],
        "pivots_attempted": state["pivots_attempted"],
        "pivots_succeeded": state["pivots_succeeded"],
        "turns_to_pivot_avg": round(state["pivot_turns_sum"] / max(1, state["pivots_succeeded"]), 2) if state["pivots_succeeded"] else None,
        "premature_stops": state["premature_stops"],
        "surrender_intercepts": state["surrender_intercepts"],
        "malformed_turns": state["malformed_turns"],
        "extraction_failures": state["extraction_failures"],
        "length_truncations": state["length_truncations"],
        "post_truncation_turns": state["post_truncation_turns"],
        "post_truncation_wins": state["post_truncation_wins"],
        "spliced_turns": state["spliced_turns"],
        "spliced_wins": state["spliced_wins"],
        "budget_exhausted_turns": state["budget_exhausted_turns"],
        "total_turns": state["total_turns"],
        "total_tokens": state["total_tokens"],
        "avg_tokens_per_problem": round(state["total_tokens"] / max(1, total), 1),
        "solves_per_million_tokens": solves_per_m_tok,
        "infra_errors": state["infra_errors"],
        "wall_clock_cutoffs": state["wall_clock_cutoffs"],
        "multi_turn_recoveries": state["multi_turn_recoveries"],
        "solved_by_id": state["solved_by_id"],
        "pass_rate_by_id": pass_rate_by_id,
    }


def _merge_eval_chunk_summaries(label: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-chunk `_evaluate_checkpoint` summaries from interleaved multi-DCP eval."""
    if len(chunks) == 1:
        return chunks[0]
    base = dict(chunks[-1])
    sum_keys = (
        "n_unique_problems",
        "problems_solved_any",
        "n_total",
        "solved_total",
        "proved_correct",
        "proved_total",
        "disproved_correct",
        "disproved_total",
        "false_positive_sycophancy",
        "wrong_direction_attempts",
        "first_attempt_direction_correct",
        "first_turn_solves",
        "pivots_attempted",
        "pivots_succeeded",
        "premature_stops",
        "surrender_intercepts",
        "malformed_turns",
        "extraction_failures",
        "length_truncations",
        "post_truncation_turns",
        "post_truncation_wins",
        "spliced_turns",
        "spliced_wins",
        "budget_exhausted_turns",
        "total_turns",
        "total_tokens",
        "infra_errors",
        "wall_clock_cutoffs",
        "multi_turn_recoveries",
    )
    for k in sum_keys:
        base[k] = sum(int(c.get(k, 0) or 0) for c in chunks)
    solved_by_id: dict[str, bool] = {}
    pass_rate_by_id: dict[str, float] = {}
    for c in chunks:
        solved_by_id.update(c.get("solved_by_id") or {})
        pass_rate_by_id.update(c.get("pass_rate_by_id") or {})
    base["checkpoint_label"] = label
    base["solved_by_id"] = solved_by_id
    base["pass_rate_by_id"] = pass_rate_by_id
    base["n_unique_problems"] = len(solved_by_id)
    base["problems_solved_any"] = sum(1 for v in solved_by_id.values() if v)
    total = max(1, int(base["n_total"]))
    base["solve_rate"] = round(int(base["solved_total"]) / total, 4)
    base["proved_rate"] = round(int(base["proved_correct"]) / max(1, int(base["proved_total"])), 4)
    base["disproved_rate"] = round(int(base["disproved_correct"]) / max(1, int(base["disproved_total"])), 4)
    base["first_attempt_direction_rate"] = round(int(base["first_attempt_direction_correct"]) / total, 4)
    base["avg_tokens_per_problem"] = round(int(base["total_tokens"]) / total, 1)
    base["solves_per_million_tokens"] = (
        round(int(base["solved_total"]) / max(1e-6, int(base["total_tokens"]) / 1_000_000.0), 2)
        if int(base["total_tokens"]) > 0
        else 0.0
    )
    if "false_eval_sum_of_squares_div_bounds" in solved_by_id:
        clean_ids = [pid for pid in solved_by_id if pid != "false_eval_sum_of_squares_div_bounds"]
        clean_solved = sum(1 for pid in clean_ids if solved_by_id.get(pid))
        base["frozen_31_clean"] = {
            "n_total": len(clean_ids),
            "solved_total": clean_solved,
            "solve_rate": round(clean_solved / max(1, len(clean_ids)), 4),
        }
    else:
        base["frozen_31_clean"] = None
    return base


def _paired_bootstrap_ci(b0_rates: list[float], cand_rates: list[float], *, n_boot: int = 4000, seed: int = 42) -> tuple[float, float]:
    n = min(len(b0_rates), len(cand_rates))
    if n == 0:
        return (0.0, 0.0)
    diffs = [cand_rates[i] - b0_rates[i] for i in range(n)]
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return (round(means[int(0.025 * len(means))], 4), round(means[int(0.975 * len(means))], 4))


def _paired_sign_flip_perm_p(b0_rates: list[float], cand_rates: list[float], *, n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided paired sign-flip permutation p-value over per-problem pass-rate differences."""
    n = min(len(b0_rates), len(cand_rates))
    if n == 0:
        return 1.0
    diffs = [cand_rates[i] - b0_rates[i] for i in range(n) if abs(cand_rates[i] - b0_rates[i]) > 1e-12]
    if not diffs:
        return 1.0
    obs = abs(sum(diffs))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = 0.0
        for d in diffs:
            s += d if rng.getrandbits(1) else -d
        if abs(s) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def _load_state_with_retry(tc: Any, dcp_path: str, wait_fn: Any, *, max_attempts: int = 4) -> None:
    """Retry transient Fireworks durable-storage hiccups on `tc.load_state(dcp_path)`."""
    for att in range(1, max_attempts + 1):
        try:
            wait_fn(tc.load_state(dcp_path), 600.0)
            return
        except Exception as exc:
            if isinstance(exc, BillingGuardError) or att >= max_attempts:
                raise
            msg = f"{type(exc).__name__}: {exc}"
            if "durable storage" not in msg.lower() and "retry the request" not in msg.lower() and "HTTP 5" not in msg:
                raise
            wait_s = 15.0 * att
            print(f"[cloud] Transient load_state failure ({att}/{max_attempts}, sleep {wait_s:.0f}s): {msg[:200]}", flush=True)
            time.sleep(wait_s)


def _prepare_eval_dcp_sampler_paths(
    parsed_dcps: list[tuple[str, str]],
    *,
    tc: Any,
    guard: Any,
    wait_fn: Any,
    existing_b0_sampler_path: str | None = None,
    has_mutated_weights: bool = False,
) -> dict[str, str]:
    """Prepare Fireworks sampler checkpoints for `--eval-dcps`, supporting `label=BASE` sentinel.

    CRITICAL ORDERING: Any `BASE` arm MUST be snapshotted BEFORE calling `tc.load_state(...)`
    on any DCP arm (because `load_state` mutates LoRA/unembed weights in-place).
    """
    sampler_paths: dict[str, str] = {}
    base_arms = [(lbl, path) for lbl, path in parsed_dcps if path.strip().upper() == "BASE"]
    dcp_arms = [(lbl, path) for lbl, path in parsed_dcps if path.strip().upper() != "BASE"]

    if base_arms:
        if has_mutated_weights:
            raise ValueError(
                "Cannot evaluate `BASE` sentinel in `--eval-dcps` after weights were already mutated "
                "by `--resume-dcp` or SFT training."
            )
        if existing_b0_sampler_path is not None:
            base_sampler_path = existing_b0_sampler_path
            print(f"[eval-dcps setup] Reusing existing base b0 sampler snapshot: {base_sampler_path}", flush=True)
        else:
            print(f"[eval-dcps setup] Snapshotting unmodified BASE weights BEFORE any load_state...", flush=True)
            b_res = wait_fn(tc.save_weights_for_sampler("b0"), 600.0)
            base_sampler_path = guard.register_sampler_checkpoint("b0", b_res.path)
        for lbl, _ in base_arms:
            sampler_paths[lbl] = base_sampler_path

    for idx_dcp, (d_label, d_path) in enumerate(dcp_arms, start=1):
        print(f"[eval-dcps setup] Loading DCP [{idx_dcp}/{len(dcp_arms)}] {d_label}: {d_path}", flush=True)
        _load_state_with_retry(tc, d_path, wait_fn)
        s_name = f"s{idx_dcp}"
        s_res = wait_fn(tc.save_weights_for_sampler(s_name), 600.0)
        sampler_paths[d_label] = guard.register_sampler_checkpoint(s_name, s_res.path)

    return sampler_paths


def build_thinking_preserving_token_datum(
    prompt_token_ids: list[int],
    completion_token_ids: list[int],
    *,
    tokenizer: Any,
    max_seq_len: int,
    require_thinking_markers: bool = True,
) -> tuple[Any | None, str | None]:
    """Build an exact token-native Fireworks `sdk.Datum` for thinking-preserving SFT.

    Zero re-tokenization drift: uses the exact native `(prompt_token_ids, completion_token_ids)`
    generated by the model (including `<|content_thinking|>...<|content_text|>...`), masking
    `weights=0.0` on all prompt tokens and `weights=1.0` (mean-reduced) ONLY on completion tokens.
    """
    import torch
    from fireworks.training import sdk
    from training.renderer.supervised import datum_from_model_input_weights

    if not prompt_token_ids or not completion_token_ids:
        return None, "empty_tokens"
    p_ids = [int(t) for t in prompt_token_ids]
    c_ids = [int(t) for t in completion_token_ids]
    if len(p_ids) < 8 or len(c_ids) < 8:
        return None, "too_short"
    total_len = len(p_ids) + len(c_ids)
    if total_len > max_seq_len:
        return None, f"exceeds_max_seq_len({total_len}>{max_seq_len})"

    if require_thinking_markers and hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            think_id = int(tokenizer.convert_tokens_to_ids("<|content_thinking|>"))
            text_id = int(tokenizer.convert_tokens_to_ids("<|content_text|>"))
            end_id = int(tokenizer.convert_tokens_to_ids("<|end_message|>"))
            stop_id = int(tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>"))
        except Exception:
            think_id = text_id = end_id = stop_id = -1
        if min(think_id, text_id, end_id, stop_id) >= 0 and len({think_id, text_id, end_id, stop_id}) == 4:
            if think_id not in c_ids:
                return None, "missing_thinking_marker"
            if text_id not in c_ids:
                return None, "missing_text_marker"
            if stop_id not in c_ids:
                return None, "missing_stop_marker"
            if c_ids.index(think_id) >= c_ids.index(text_id):
                return None, "malformed_thinking_order"

    full_ids = p_ids + c_ids
    weights = torch.tensor([0.0] * len(p_ids) + [1.0] * len(c_ids), dtype=torch.float32)
    datum = datum_from_model_input_weights(
        sdk.ModelInput.from_ints(full_ids),
        weights,
        max_length=max_seq_len,
        reduction="mean",
    )
    return datum, None


def _paired_delta(b0: dict[str, Any], sft: dict[str, Any]) -> dict[str, Any]:
    b0_map = b0.get("solved_by_id") or {}
    sft_map = sft.get("solved_by_id") or {}
    if set(b0_map) != set(sft_map):
        missing_in_sft = sorted(set(b0_map) - set(sft_map))
        missing_in_b0 = sorted(set(sft_map) - set(b0_map))
        raise RuntimeError(
            f"Incomplete paired evaluation sets: missing_in_candidate={missing_in_sft[:5]}, missing_in_base={missing_in_b0[:5]}"
        )
    common = sorted(b0_map)
    wins = [k for k in common if (not b0_map[k]) and sft_map[k]]
    losses = [k for k in common if b0_map[k] and (not sft_map[k])]
    both = [k for k in common if b0_map[k] and sft_map[k]]
    neither = [k for k in common if (not b0_map[k]) and (not sft_map[k])]
    n = max(1, len(common))
    b0_pr = b0.get("pass_rate_by_id") or {k: (1.0 if b0_map[k] else 0.0) for k in common}
    sft_pr = sft.get("pass_rate_by_id") or {k: (1.0 if sft_map[k] else 0.0) for k in common}
    b0_list = [float(b0_pr[k]) for k in common]
    sft_list = [float(sft_pr[k]) for k in common]
    mean_delta_pr = round((sum(sft_list) - sum(b0_list)) / n, 4)
    lo95, hi95 = _paired_bootstrap_ci(b0_list, sft_list)
    perm_p = _paired_sign_flip_perm_p(b0_list, sft_list)
    return {
        "paired_n": len(common),
        "sft_wins_over_b0": len(wins),
        "b0_wins_over_sft": len(losses),
        "both_solved": len(both),
        "neither_solved": len(neither),
        "net_gain_problems": len(wins) - len(losses),
        "delta_solve_rate": round((len(wins) - len(losses)) / n, 4),
        "mean_pass_rate_delta": mean_delta_pr,
        "paired_boot_lo95": lo95,
        "paired_boot_hi95": hi95,
        "perm_p_two_sided": perm_p,
        "mcnemar_p_two_sided": round(exact_mcnemar_two_sided_p(len(wins), len(losses)), 6),
        "delta_proved_rate": round(sft["proved_rate"] - b0["proved_rate"], 4),
        "delta_disproved_rate": round(sft["disproved_rate"] - b0["disproved_rate"], 4),
        "won_ids": wins,
        "lost_ids": losses,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Iterative $0 Fireworks Free Serverless SFT + Active-Session Eval.")
    ap.add_argument("--account-id", default="sunghyuncho")
    ap.add_argument("--run-name", required=True, help="Short run label, e.g. sft-v1")
    ap.add_argument("--train-jsonl", type=Path, default=None, help="SFT chat JSONL to train on (omit for eval-only).")
    ap.add_argument(
        "--train-token-jsonl",
        type=Path,
        default=None,
        help="Token-native thinking-preserving SFT JSONL with exact prompt_token_ids + completion_token_ids.",
    )
    ap.add_argument("--eval-jsonl", type=Path, required=True, help="Frozen held-out eval JSONL.")
    ap.add_argument("--eval-limit", type=int, default=0, help="Optional cap on eval problems (0 = all).")
    ap.add_argument("--eval-b0", action="store_true", help="Also evaluate step-0 b0 in the same $0 session.")
    ap.add_argument("--harness-mode", choices=["persistent", "ordinary"], default="persistent")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--grad-clip-norm", type=float, default=0.5, help="Gradient clipping norm for SFT AdamParams (0 = off).")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument(
        "--train-unembed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable LoRA on unembed/lm_head (set --train-unembed when loading async_rl_loop_serverless RLVR DCP checkpoints).",
    )
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-completion-cap", type=int, default=4096)
    ap.add_argument("--harness-v2", action="store_true", help="Enable v9 Step A harness fixes (budget prompt, truncation recovery, token reserve, branch-reset code preservation).")
    ap.add_argument("--harness-v3", action="store_true", help="Enable v10 Harness V3 (intact truncation draft header, sticky low effort after truncation, fixed lemma hints, optional answer splice).")
    ap.add_argument("--answer-splice-tokens", type=int, default=0, help="If >0, splice Inkling-2 end-of-thinking + answer-start tokens on unclosed thinking truncation and allow up to N answer tokens.")
    ap.add_argument("--turn1-completion-cap", type=int, default=0, help="Optional Turn-1 completion cap override (0 = same as --max-completion-cap).")
    ap.add_argument("--truncation-recovery-effort", type=float, default=-1.0, help="Reasoning effort on [LENGTH_TRUNCATED] turns (<0 = 0.25 when --harness-v2/--harness-v3 else disabled).")
    ap.add_argument("--reserve-final-turn-tokens", type=int, default=-1, help="Tokens reserved for final turn (<0 = 3500 when --harness-v2/--harness-v3 else 0).")
    ap.add_argument("--branch-reset-every-n-turns", type=int, default=3, help="Reset conversation with ExternalProofMemory every N turns (default 3; use 4 for 8-turn deep search).")
    ap.add_argument("--eval-samples-per-problem", type=int, default=1, help="Number of episodes per eval problem (K>1 for T=1.0 problem-clustered bootstrap).")
    ap.add_argument(
        "--ablate-harness-variants",
        action="store_true",
        help="Run paired 3-way harness ablation (legacy vs v2_cap6144 vs v2_cap4096) on --resume-dcp in ONE $0 session.",
    )
    ap.add_argument(
        "--ablate-v3-variants",
        action="store_true",
        help="Run paired 3-way Harness V3 ablation (v2_baseline vs v3_nosplice vs v3_splice2048) on --resume-dcp in ONE $0 session.",
    )
    ap.add_argument(
        "--ablate-v4-turn1-cap",
        action="store_true",
        help="Run paired 2-way Harness V4 Turn-1 cap ablation (v4_cap6144 vs v4_cap4096, both with splice=2048) on --resume-dcp in ONE $0 session.",
    )
    ap.add_argument("--reasoning-effort", type=float, default=0.6)
    ap.add_argument("--max-wall-clock-s", type=float, default=1800.0)
    ap.add_argument("--eval-concurrency", type=int, default=8)
    ap.add_argument("--eval-temperature", type=float, default=0.0)
    ap.add_argument(
        "--repeat-resample-temp",
        type=float,
        default=None,
        help="Optional explicit temperature override on [REPEAT_DETECTED] turns (default None = deterministic).",
    )
    ap.add_argument("--independent-resample", action="store_true", help="Reset conversation per turn instead of passing Lean feedback.")
    ap.add_argument(
        "--train-on-what",
        default="last_assistant_message",
        choices=["last_assistant_message", "all_assistant_messages"],
        help="SFT loss mask policy (default: last_assistant_message so failed turns carry zero loss).",
    )
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--rollout-jsonl", type=Path, default=None, help="Optional disjoint train pool to harvest trajectories on.")
    ap.add_argument("--rollout-limit", type=int, default=0, help="Optional cap on rollout problems.")
    ap.add_argument("--rollout-temp", type=float, default=0.6, help="Sampling temperature for trajectory harvesting.")
    ap.add_argument("--resume-dcp", default=None, help="Optional DCP path from previous iteration to continue LoRA.")
    ap.add_argument(
        "--eval-dcps",
        action="append",
        default=[],
        help="Repeatable `label=dcp_path` entries to evaluate multiple DCP checkpoints in ONE $0 session.",
    )
    ap.add_argument(
        "--interleave-chunk-size",
        type=int,
        default=0,
        help="If >0 with >=2 `--eval-dcps`, interleave arms in rotating problem chunks of this size (eliminates machine-load confound).",
    )
    ap.add_argument("--promote-model-id", default=None, help="Optional output model ID to promote final checkpoint.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "fireworks-training-runs")
    args = ap.parse_args()

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY is not set.")

    cfg = FireworksRunConfig(
        account_id=args.account_id,
        base_model=INKLING_BASE_MODEL,
        tokenizer_model=INKLING_TOKENIZER_MODEL,
        renderer_name=INKLING_RENDERER,
        training_tier="free",
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        train_unembed=args.train_unembed,
        max_seq_len=args.max_seq_len,
        output_model_id=args.promote_model_id,
    )
    cfg.assert_fail_closed_billing(require_free_only=True)

    from fireworks.training import tinker
    from fireworks.training.sdk import FireworksClient, FiretitanServiceClient
    from training.renderer import get_text_content
    from training.renderer.base import TrainOnWhat
    from training.utils.progress import TerminalProgress, progress_stop
    from training.utils.supervised import build_renderer, render_messages_to_datums
    from training.utils.tokenizers import load_tokenizer

    run_tag = f"{args.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    out_dir = args.run_dir / run_tag
    out_dir.mkdir(parents=True, exist_ok=False)
    step_metrics_path = out_dir / "step_metrics.jsonl"
    summary_path = out_dir / "summary.json"

    eval_items = _load_eval_specs(args.eval_jsonl, limit=args.eval_limit if args.eval_limit > 0 else None)
    rollout_items = (
        _load_eval_specs(args.rollout_jsonl, limit=args.rollout_limit if args.rollout_limit > 0 else None)
        if args.rollout_jsonl is not None
        else []
    )
    if rollout_items:
        default_eval_paths = [REPO_ROOT / "data" / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]
        assert_jsonl_dataset_quarantine(rollout_items, default_eval_paths, allow_eval_module_imports=False)
    print(f"[setup] Run dir: {out_dir} | Eval items: {len(eval_items)} | Rollout items: {len(rollout_items)}", flush=True)

    # Pre-warm local Lean 4.36.0 Spec cache in parallel BEFORE opening remote session!
    grader = TrustedGrader(compile_timeout_s=45.0, verify_timeout_s=45.0, spec_timeout_s=60.0)
    preflight_items = eval_items + rollout_items
    print(f"[preflight] Warming local Lean 4.36.0 Spec cache for {len(preflight_items)} problems (8 workers)...", flush=True)

    def _warm_one(it: dict[str, Any]) -> tuple[str, str | None]:
        sp = ProblemSpec(
            problem_id=it["problem_id"],
            imports=tuple(it["imports"]),
            prelude_code=it.get("prelude_code", ""),
            target_statement=it["target_statement"],
            spec_provenance_reviewed=True,
        )
        pr = grader.prepare_locked_spec(sp, verify_cached_audit=False)
        return it["problem_id"], pr.error

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for pid, err in ex.map(_warm_one, preflight_items):
            if err is not None:
                raise RuntimeError(f"Spec failed local preflight for {pid}: {err}")

    tok = load_tokenizer(cfg.tokenizer_model)
    renderer_factory = lambda t: _build_ink2_renderer(t, cfg, build_renderer, args.reasoning_effort)
    renderer = renderer_factory(tok)

    datums: list[Any] = []
    if args.train_jsonl is not None:
        raw_rows = [json.loads(ln) for ln in args.train_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        train_on_what = TrainOnWhat(args.train_on_what)
        skipped = 0
        total_pos_weight_toks = 0
        total_seq_toks = 0
        multi_turn_rows = 0
        for row in raw_rows:
            msgs = row["messages"]
            if sum(1 for m in msgs if m.get("role") == "assistant") > 1:
                multi_turn_rows += 1
            rendered = render_messages_to_datums(
                msgs,
                renderer=renderer,
                train_on_what=train_on_what,
                max_seq_len=cfg.max_seq_len,
                reduction="mean",
            )
            if rendered:
                row_kept = 0
                for item_r in rendered:
                    d = _unwrap_datum(item_r)
                    weights = d.loss_fn_inputs.get("weights") if hasattr(d, "loss_fn_inputs") else None
                    if weights is not None:
                        w_list = weights.tolist() if hasattr(weights, "tolist") else list(weights)
                        pos = sum(1 for w in w_list if float(w) > 0.0)
                        total_pos_weight_toks += pos
                        total_seq_toks += len(w_list)
                        if pos == 0:
                            continue
                    datums.append(d)
                    row_kept += 1
                if row_kept == 0:
                    skipped += 1
            else:
                skipped += 1
        if not datums:
            raise RuntimeError(f"Zero usable SFT datums rendered from {args.train_jsonl} (skipped={skipped}).")
        print(
            f"[preflight] Rendered {len(datums)} SFT datums (skipped={skipped}, multi_turn={multi_turn_rows}, "
            f"train_on_what={train_on_what.value}, weighted_toks={total_pos_weight_toks}/{total_seq_toks}) from {args.train_jsonl}",
            flush=True,
        )
    elif args.train_token_jsonl is not None:
        raw_rows = [json.loads(ln) for ln in args.train_token_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Fail-closed quarantine check on all token-SFT training rows!
        q_rows = [r for r in raw_rows if r.get("problem_id") and r.get("target_statement")]
        if q_rows:
            uniq_q = {}
            for r in q_rows:
                uniq_q.setdefault(r["problem_id"], r)
            q_evals = [REPO_ROOT / "data" / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]
            probe_p = REPO_ROOT / "data" / "probe_v9_60.jsonl"
            if probe_p.is_file():
                q_evals.append(probe_p)
            assert_jsonl_dataset_quarantine(list(uniq_q.values()), q_evals, allow_eval_module_imports=False)
        skipped_reasons: dict[str, int] = {}
        total_comp_toks = 0
        total_seq_toks = 0
        t1_count = 0
        mt_count = 0
        for row in raw_rows:
            p_ids = row.get("prompt_token_ids") or []
            c_ids = row.get("completion_token_ids") or []
            d, err_r = build_thinking_preserving_token_datum(
                p_ids,
                c_ids,
                tokenizer=tok,
                max_seq_len=cfg.max_seq_len,
                require_thinking_markers=True,
            )
            if d is None:
                skipped_reasons[err_r or "unknown"] = skipped_reasons.get(err_r or "unknown", 0) + 1
                continue
            datums.append(d)
            total_comp_toks += len(c_ids)
            total_seq_toks += len(p_ids) + len(c_ids)
            if int(row.get("turn_index") or 1) == 1:
                t1_count += 1
            else:
                mt_count += 1
        if not datums:
            raise RuntimeError(
                f"Zero usable token-native thinking-preserving SFT datums from {args.train_token_jsonl} "
                f"(skipped={skipped_reasons})."
            )
        print(
            f"[preflight] Loaded {len(datums)} thinking-preserving token SFT datums "
            f"(T1={t1_count}, MT={mt_count}, skipped={skipped_reasons}, "
            f"comp_toks={total_comp_toks}/{total_seq_toks}) from {args.train_token_jsonl}",
            flush=True,
        )

    fw: Any = None
    service: Any = None
    session_name: str | None = None
    t_run_start = time.monotonic()
    total_planned_steps = math.ceil(len(datums) / args.batch_size) * args.epochs if datums else 0
    summary: dict[str, Any] = {
        "run_tag": run_tag,
        "out_dir": str(out_dir),
        "run_page": (out_dir / "run.html").resolve().as_uri(),
        "account_id": cfg.account_id,
        "training_tier": "free",
        "base_model": cfg.base_model,
        "reasoning_effort": args.reasoning_effort,
        "max_completion_cap": args.max_completion_cap,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "train_unembed": cfg.train_unembed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "base_lr": args.lr,
        "n_train_datums": len(datums),
        "n_eval_items": len(eval_items),
        "n_rollout_items": len(rollout_items),
        "resume_dcp": args.resume_dcp,
        "session_name": None,
        "run_id": None,
        "client_session_id": None,
        "dcp_checkpoint": None,
        "sampler_checkpoint": None,
        "promoted_model": None,
        "b0_eval": None,
        "sft_eval": None,
        "paired_delta": None,
        "rollout_harvest": None,
        "steps_completed": 0,
        "final_loss": None,
        "final_grad_norm": None,
        "session_deleted": False,
        "error": None,
    }

    with TerminalProgress(
        evaluation_samples=len(eval_items),
        accuracy_metric="eval/solve_rate",
        accuracy_label="Lean solve rate",
        run_dir=out_dir,
        title=f"Coscientist {args.run_name} ($0 Free SFT)",
        open_page=False,
    ) as progress:
        progress(
            "run_started",
            method="sft",
            base_model=cfg.base_model,
            total_steps=total_planned_steps,
            run_id=run_tag,
        )
        try:
            fw = FireworksClient(api_key=api_key)
            if fw.account_id != cfg.account_id:
                raise BillingGuardError(f"Account mismatch: {fw.account_id!r} != {cfg.account_id!r}")

            progress("session_starting", base_model=cfg.base_model)
            session_id = f"ts-{uuid.uuid4().hex}"
            marker = f"cosci-{run_tag}"[:63]
            reserved = fw.reserve_training_session(session_id, display_name=marker)
            session_name = str(reserved.get("name") or f"accounts/{cfg.account_id}/trainingSessions/{session_id}")
            summary["session_name"] = session_name
            print(f"[cloud] Reserved free session: {session_name}", flush=True)

            service = FiretitanServiceClient.from_reserved_training_session(
                session_name,
                expected_display_name=marker,
                api_key=api_key,
            )
            tc = service.create_lora_training_client(
                base_model=cfg.base_model,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                train_unembed=cfg.train_unembed,
                training_tier="free",
            )
            run_id = getattr(tc, "run_id", None)
            client_sid = getattr(tc, "session_id", None)
            summary["run_id"] = run_id
            summary["client_session_id"] = client_sid
            progress("session_started", session=session_name, run=run_id)
            print(f"[cloud] Active free run: run_id={run_id} client_sid={client_sid}", flush=True)

            probe = build_active_free_session_probe(
                cfg=cfg,
                fw=fw,
                service=service,
                tc=tc,
                session_name=session_name,
                run_id=run_id,
                client_session_id=client_sid,
            )
            guard = FreeSessionGuard(
                config=cfg,
                training_session_name=session_name,
                run_id=run_id,
                client_session_id=client_sid,
                session_active_probe=probe,
            )

            hmode = HarnessMode.PERSISTENT if args.harness_mode == "persistent" else HarnessMode.ORDINARY
            eff_v2_or_v3 = bool(args.harness_v2 or args.harness_v3)
            eff_t1_cap = args.turn1_completion_cap if args.turn1_completion_cap > 0 else None
            eff_rec_effort = (
                args.truncation_recovery_effort
                if args.truncation_recovery_effort >= 0.0
                else (0.25 if eff_v2_or_v3 else None)
            )
            eff_reserve = (
                args.reserve_final_turn_tokens
                if args.reserve_final_turn_tokens >= 0
                else (3500 if eff_v2_or_v3 else 0)
            )
            harness_eval_kwargs: dict[str, Any] = {
                "harness_v2": eff_v2_or_v3,
                "harness_v3": bool(args.harness_v3),
                "sticky_low_effort_after_truncation": bool(args.harness_v3),
                "answer_splice_tokens": max(0, int(args.answer_splice_tokens)),
                "turn1_completion_cap": eff_t1_cap,
                "truncation_recovery_effort": eff_rec_effort,
                "reserve_final_turn_tokens": eff_reserve,
                "branch_reset_every_n_turns": max(0, int(args.branch_reset_every_n_turns)),
                "samples_per_problem": max(1, int(args.eval_samples_per_problem)),
            }

            # Optional step-0 b0 baseline evaluation in the SAME $0 session
            existing_b0_sampler_path: str | None = None
            if args.eval_b0:
                b0_res = future_result_once(tc.save_weights_for_sampler("b0"), 600.0)
                b0_path = guard.register_sampler_checkpoint("b0", b0_res.path)
                existing_b0_sampler_path = b0_path
                progress("evaluation_started", step=0)
                print(f"[eval-b0] Evaluating base b0 ({b0_path}) on {len(eval_items)} held-out problems...", flush=True)
                summary["b0_eval"] = _evaluate_checkpoint(
                    label="b0",
                    checkpoint_path=b0_path,
                    eval_items=eval_items,
                    guard=guard,
                    service=service,
                    tok=tok,
                    renderer=renderer,
                    tinker=tinker,
                    get_text_content=get_text_content,
                    grader=grader,
                    harness_mode=hmode,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    max_completion_cap=args.max_completion_cap,
                    max_wall_clock_s=args.max_wall_clock_s,
                    temperature=args.eval_temperature,
                    out_jsonl=out_dir / "eval_b0.jsonl",
                    all_traces_jsonl=out_dir / "all_traces_b0.jsonl",
                    eval_concurrency=args.eval_concurrency,
                    independent_resample=args.independent_resample,
                    repeat_resample_temperature=args.repeat_resample_temp,
                    renderer_factory=renderer_factory,
                    progress_fn=progress,
                    **harness_eval_kwargs,
                )
                progress(
                    "evaluation_finished",
                    step=0,
                    metrics={
                        "eval/solve_rate": summary["b0_eval"]["solve_rate"],
                        "eval/proved_rate": summary["b0_eval"]["proved_rate"],
                        "eval/disproved_rate": summary["b0_eval"]["disproved_rate"],
                    },
                )
                print(f"[eval-b0] SUMMARY: {json.dumps(summary['b0_eval'])}", flush=True)
                _write_json_atomic(summary_path, summary)

            if args.resume_dcp:
                print(f"[cloud] Loading prior DCP checkpoint: {args.resume_dcp}", flush=True)
                _load_state_with_retry(tc, args.resume_dcp, future_result_once)

            active_sampler_path: str | None = None

            # SFT Training Loop ($0 Fireworks Free Serverless Training!)
            if datums:
                rng = random.Random(args.seed)
                steps_per_epoch = math.ceil(len(datums) / args.batch_size)
                total_steps = steps_per_epoch * args.epochs
                warmup_steps = max(2, int(0.08 * total_steps))
                progress("training_started", step=0, total_steps=total_steps)
                print(
                    f"[train] Starting $0 SFT: {len(datums)} datums x {args.epochs} epochs = {total_steps} steps "
                    f"(batch={args.batch_size}, base_lr={args.lr}, warmup={warmup_steps})",
                    flush=True,
                )
                global_step = 0
                for ep in range(1, args.epochs + 1):
                    epoch_order = list(datums)
                    rng.shuffle(epoch_order)
                    for b_start in range(0, len(epoch_order), args.batch_size):
                        batch = epoch_order[b_start : b_start + args.batch_size]
                        lr_now = _cosine_lr(global_step, total_steps, args.lr, warmup_steps)
                        progress("step_started", step=global_step + 1, total_steps=total_steps)
                        t_st = time.monotonic()
                        fb_fut = tc.forward_backward(batch, "cross_entropy")
                        opt_fut = tc.optim_step(
                            tinker.AdamParams(learning_rate=lr_now, grad_clip_norm=float(args.grad_clip_norm)),
                            emit_grad_norm_metrics=True,
                        )
                        fb_res = future_result_once(fb_fut, 900.0)
                        opt_res = future_result_once(opt_fut, 900.0)
                        dt_st = time.monotonic() - t_st
                        global_step += 1

                        fb_m = dict(getattr(fb_res, "metrics", None) or {})
                        opt_m = dict(getattr(opt_res, "metrics", None) or {})
                        loss_val = fb_m.get("loss:sum")
                        gn_val = opt_m.get("grad_norm", opt_m.get("grad_norm:last"))
                        rec = {
                            "step": global_step,
                            "total_steps": total_steps,
                            "epoch": ep,
                            "lr": lr_now,
                            "loss": loss_val,
                            "grad_norm": gn_val,
                            "total_tokens": fb_m.get("total_tokens:sum"),
                            "step_s": round(dt_st, 2),
                        }
                        _append_jsonl(step_metrics_path, rec)
                        progress(
                            "step_finished",
                            step=global_step,
                            total_steps=total_steps,
                            loss=loss_val,
                            grad_norm=gn_val,
                            lr=lr_now,
                        )
                        summary["steps_completed"] = global_step
                        summary["final_loss"] = loss_val
                        summary["final_grad_norm"] = gn_val
                        if global_step == 1 or global_step % 5 == 0 or global_step == total_steps:
                            print(
                                f"  [step {global_step:03d}/{total_steps:03d} ep={ep}] "
                                f"loss={_fmt_num(loss_val)} grad_norm={_fmt_num(gn_val)} lr={lr_now:.2e} ({dt_st:.1f}s)",
                                flush=True,
                            )

                    if ep < args.epochs:
                        ep_dcp_name = f"d-ep{ep}"
                        d_ep_res = future_result_once(tc.save_state(ep_dcp_name), 600.0)
                        ep_dcp_path = guard.register_dcp_checkpoint(ep_dcp_name, d_ep_res.path)
                        summary[f"dcp_epoch_{ep}"] = ep_dcp_path
                        print(f"[cloud] Saved intermediate epoch {ep} DCP={ep_dcp_path}", flush=True)
                        _write_json_atomic(summary_path, summary)

                # Save DCP (for future continuation!) + Sampler checkpoint (`s1`) for immediate $0 eval!
                progress("checkpoint_saving", step=global_step)
                d_res = future_result_once(tc.save_state("d1"), 600.0)
                summary["dcp_checkpoint"] = guard.register_dcp_checkpoint("d1", d_res.path)
                progress("checkpoint_saved", step=global_step, ref=summary["dcp_checkpoint"])
                s_res = future_result_once(tc.save_weights_for_sampler("s1"), 600.0)
                s1_path = guard.register_sampler_checkpoint("s1", s_res.path)
                summary["sampler_checkpoint"] = s1_path
                active_sampler_path = s1_path
                print(f"[cloud] Saved DCP={summary['dcp_checkpoint']} | Sampler={s1_path}", flush=True)
                _write_json_atomic(summary_path, summary)

                # Evaluate trained checkpoint IN THE SAME $0 SESSION!
                progress("evaluation_started", step=global_step)
                print(f"[eval-s1] Evaluating trained {args.run_name} ({s1_path}) on {len(eval_items)} held-out problems...", flush=True)
                summary["sft_eval"] = _evaluate_checkpoint(
                    label=args.run_name,
                    checkpoint_path=s1_path,
                    eval_items=eval_items,
                    guard=guard,
                    service=service,
                    tok=tok,
                    renderer=renderer,
                    tinker=tinker,
                    get_text_content=get_text_content,
                    grader=grader,
                    harness_mode=hmode,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    max_completion_cap=args.max_completion_cap,
                    max_wall_clock_s=args.max_wall_clock_s,
                    temperature=args.eval_temperature,
                    out_jsonl=out_dir / f"eval_{args.run_name}.jsonl",
                    all_traces_jsonl=out_dir / f"all_traces_{args.run_name}.jsonl",
                    eval_concurrency=args.eval_concurrency,
                    independent_resample=args.independent_resample,
                    repeat_resample_temperature=args.repeat_resample_temp,
                    renderer_factory=renderer_factory,
                    progress_fn=progress,
                    **harness_eval_kwargs,
                )
                progress(
                    "evaluation_finished",
                    step=global_step,
                    label="tuned",
                    metrics={
                        "eval/solve_rate": summary["sft_eval"]["solve_rate"],
                        "eval/proved_rate": summary["sft_eval"]["proved_rate"],
                        "eval/disproved_rate": summary["sft_eval"]["disproved_rate"],
                    },
                )
                print(f"[eval-s1] SUMMARY: {json.dumps(summary['sft_eval'])}", flush=True)
                if summary["b0_eval"] is not None:
                    summary["paired_delta"] = _paired_delta(summary["b0_eval"], summary["sft_eval"])
                    print(f"[paired] b0 vs {args.run_name}: {json.dumps(summary['paired_delta'])}", flush=True)
                _write_json_atomic(summary_path, summary)
            elif args.resume_dcp:
                s_res = future_result_once(tc.save_weights_for_sampler("s1"), 600.0)
                active_sampler_path = guard.register_sampler_checkpoint("s1", s_res.path)
                summary["sampler_checkpoint"] = active_sampler_path
                if eval_items and (args.ablate_harness_variants or args.ablate_v3_variants or args.ablate_v4_turn1_cap):
                    if args.ablate_v4_turn1_cap:
                        base_label = "v4_cap6144"
                        variants = [
                            (
                                "v4_cap6144",
                                {
                                    "harness_v2": True,
                                    "harness_v3": True,
                                    "sticky_low_effort_after_truncation": True,
                                    "answer_splice_tokens": 2048,
                                    "turn1_completion_cap": None,
                                    "truncation_recovery_effort": 0.25,
                                    "reserve_final_turn_tokens": 3500,
                                },
                            ),
                            (
                                "v4_cap4096",
                                {
                                    "harness_v2": True,
                                    "harness_v3": True,
                                    "sticky_low_effort_after_truncation": True,
                                    "answer_splice_tokens": 2048,
                                    "turn1_completion_cap": 4096,
                                    "truncation_recovery_effort": 0.25,
                                    "reserve_final_turn_tokens": 3500,
                                },
                            ),
                        ]
                    elif args.ablate_v3_variants:
                        base_label = "v2_baseline"
                        variants = [
                            (
                                "v2_baseline",
                                {
                                    "harness_v2": True,
                                    "harness_v3": False,
                                    "sticky_low_effort_after_truncation": False,
                                    "answer_splice_tokens": 0,
                                    "turn1_completion_cap": None,
                                    "truncation_recovery_effort": 0.25,
                                    "reserve_final_turn_tokens": 3500,
                                },
                            ),
                            (
                                "v3_nosplice",
                                {
                                    "harness_v2": True,
                                    "harness_v3": True,
                                    "sticky_low_effort_after_truncation": True,
                                    "answer_splice_tokens": 0,
                                    "turn1_completion_cap": None,
                                    "truncation_recovery_effort": 0.25,
                                    "reserve_final_turn_tokens": 3500,
                                },
                            ),
                            (
                                "v3_splice2048",
                                {
                                    "harness_v2": True,
                                    "harness_v3": True,
                                    "sticky_low_effort_after_truncation": True,
                                    "answer_splice_tokens": 2048,
                                    "turn1_completion_cap": None,
                                    "truncation_recovery_effort": 0.25,
                                    "reserve_final_turn_tokens": 3500,
                                },
                            ),
                        ]
                    else:
                        base_label = "legacy_6144"
                        variants = [
                            ("legacy_6144", {"harness_v2": False, "turn1_completion_cap": None, "truncation_recovery_effort": None, "reserve_final_turn_tokens": 0}),
                            ("v2_cap6144", {"harness_v2": True, "turn1_completion_cap": None, "truncation_recovery_effort": 0.25, "reserve_final_turn_tokens": 3500}),
                            ("v2_cap4096", {"harness_v2": True, "turn1_completion_cap": 4096, "truncation_recovery_effort": 0.25, "reserve_final_turn_tokens": 3500}),
                        ]
                    summary["harness_ablation"] = {}
                    summary["harness_ablation_deltas"] = {}
                    base_res: dict[str, Any] | None = None
                    for v_name, v_kw in variants:
                        print(f"[ablate-{v_name}] Evaluating {args.run_name} ({active_sampler_path}) under {v_name}...", flush=True)
                        v_res = _evaluate_checkpoint(
                            label=v_name,
                            checkpoint_path=active_sampler_path,
                            eval_items=eval_items,
                            guard=guard,
                            service=service,
                            tok=tok,
                            renderer=renderer,
                            tinker=tinker,
                            get_text_content=get_text_content,
                            grader=grader,
                            harness_mode=hmode,
                            max_turns=args.max_turns,
                            max_tokens=args.max_tokens,
                            max_completion_cap=args.max_completion_cap,
                            max_wall_clock_s=args.max_wall_clock_s,
                            temperature=args.eval_temperature,
                            out_jsonl=out_dir / f"eval_{v_name}.jsonl",
                            all_traces_jsonl=out_dir / f"all_traces_{v_name}.jsonl",
                            eval_concurrency=args.eval_concurrency,
                            independent_resample=args.independent_resample,
                            repeat_resample_temperature=args.repeat_resample_temp,
                            samples_per_problem=max(1, int(args.eval_samples_per_problem)),
                            renderer_factory=renderer_factory,
                            progress_fn=progress,
                            **v_kw,
                        )
                        summary["harness_ablation"][v_name] = v_res
                        summary["sft_eval"] = v_res
                        print(f"[ablate-{v_name}] SUMMARY: {json.dumps(v_res)}", flush=True)
                        if base_res is None:
                            base_res = v_res
                        else:
                            delta_v = _paired_delta(base_res, v_res)
                            summary["harness_ablation_deltas"][f"{base_label}_vs_{v_name}"] = delta_v
                            print(f"[paired] {base_label} vs {v_name}: {json.dumps(delta_v)}", flush=True)
                        _write_json_atomic(summary_path, summary)
                elif eval_items:
                    progress("evaluation_started", step=0)
                    print(f"[eval-dcp] Evaluating loaded DCP {args.run_name} ({active_sampler_path}) on {len(eval_items)} held-out problems...", flush=True)
                    summary["sft_eval"] = _evaluate_checkpoint(
                        label=args.run_name,
                        checkpoint_path=active_sampler_path,
                        eval_items=eval_items,
                        guard=guard,
                        service=service,
                        tok=tok,
                        renderer=renderer,
                        tinker=tinker,
                        get_text_content=get_text_content,
                        grader=grader,
                        harness_mode=hmode,
                        max_turns=args.max_turns,
                        max_tokens=args.max_tokens,
                        max_completion_cap=args.max_completion_cap,
                        max_wall_clock_s=args.max_wall_clock_s,
                        temperature=args.eval_temperature,
                        out_jsonl=out_dir / f"eval_{args.run_name}.jsonl",
                        all_traces_jsonl=out_dir / f"all_traces_{args.run_name}.jsonl",
                        eval_concurrency=args.eval_concurrency,
                        independent_resample=args.independent_resample,
                        repeat_resample_temperature=args.repeat_resample_temp,
                        renderer_factory=renderer_factory,
                        progress_fn=progress,
                        **harness_eval_kwargs,
                    )
                    progress(
                        "evaluation_finished",
                        step=0,
                        label="tuned",
                        metrics={
                            "eval/solve_rate": summary["sft_eval"]["solve_rate"],
                            "eval/proved_rate": summary["sft_eval"]["proved_rate"],
                            "eval/disproved_rate": summary["sft_eval"]["disproved_rate"],
                        },
                    )
                    print(f"[eval-dcp] SUMMARY: {json.dumps(summary['sft_eval'])}", flush=True)
                    if summary["b0_eval"] is not None:
                        summary["paired_delta"] = _paired_delta(summary["b0_eval"], summary["sft_eval"])
                        print(f"[paired] b0 vs {args.run_name}: {json.dumps(summary['paired_delta'])}", flush=True)
                    _write_json_atomic(summary_path, summary)

            elif args.eval_dcps:
                summary["multi_dcp_evals"] = {}
                summary["multi_dcp_paired_deltas"] = {}
                parsed_dcps: list[tuple[str, str]] = []
                for spec_str in args.eval_dcps:
                    if "=" not in spec_str:
                        raise ValueError(f"--eval-dcps entry must be `label=dcp_path`, got {spec_str!r}")
                    d_label, d_path = spec_str.split("=", 1)
                    parsed_dcps.append((d_label.strip(), d_path.strip()))

                sampler_paths = _prepare_eval_dcp_sampler_paths(
                    parsed_dcps,
                    tc=tc,
                    guard=guard,
                    wait_fn=future_result_once,
                    existing_b0_sampler_path=existing_b0_sampler_path,
                    has_mutated_weights=bool(args.resume_dcp or datums),
                )
                active_sampler_path = sampler_paths[parsed_dcps[-1][0]]

                chunk_sz = int(args.interleave_chunk_size or 0)
                if chunk_sz > 0 and len(parsed_dcps) >= 2:
                    chunks = [eval_items[i : i + chunk_sz] for i in range(0, len(eval_items), chunk_sz)]
                    chunk_results_by_label: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl, _ in parsed_dcps}
                    print(
                        f"[interleave] Running {len(parsed_dcps)} DCP/BASE arms interleaved across {len(chunks)} chunks "
                        f"of <= {chunk_sz} problems (rotating arm order per chunk, 0 reload overhead)...",
                        flush=True,
                    )
                    for c_idx, chunk_items in enumerate(chunks):
                        rot = parsed_dcps[c_idx % len(parsed_dcps) :] + parsed_dcps[: c_idx % len(parsed_dcps)]
                        for d_label, _d_path in rot:
                            s_path = sampler_paths[d_label]
                            print(
                                f"[interleave chunk {c_idx+1}/{len(chunks)}] Evaluating {d_label} ({len(chunk_items)} problems)...",
                                flush=True,
                            )
                            c_res = _evaluate_checkpoint(
                                label=d_label,
                                checkpoint_path=s_path,
                                eval_items=chunk_items,
                                guard=guard,
                                service=service,
                                tok=tok,
                                renderer=renderer,
                                tinker=tinker,
                                get_text_content=get_text_content,
                                grader=grader,
                                harness_mode=hmode,
                                max_turns=args.max_turns,
                                max_tokens=args.max_tokens,
                                max_completion_cap=args.max_completion_cap,
                                max_wall_clock_s=args.max_wall_clock_s,
                                temperature=args.eval_temperature,
                                out_jsonl=out_dir / f"eval_{d_label}.jsonl",
                                all_traces_jsonl=out_dir / f"all_traces_{d_label}.jsonl",
                                eval_concurrency=args.eval_concurrency,
                                independent_resample=args.independent_resample,
                                repeat_resample_temperature=args.repeat_resample_temp,
                                renderer_factory=renderer_factory,
                                progress_fn=progress,
                                **harness_eval_kwargs,
                            )
                            chunk_results_by_label[d_label].append(c_res)
                            merged_now = _merge_eval_chunk_summaries(d_label, chunk_results_by_label[d_label])
                            summary["multi_dcp_evals"][d_label] = merged_now
                            if _d_path.strip().upper() == "BASE":
                                summary["b0_eval"] = merged_now
                            summary["sft_eval"] = summary["multi_dcp_evals"].get(parsed_dcps[-1][0], merged_now)
                            _write_json_atomic(summary_path, summary)
                    summary["sft_eval"] = summary["multi_dcp_evals"][parsed_dcps[-1][0]]
                    # Compute all ordered pairwise deltas once all chunks complete
                    for i_a in range(len(parsed_dcps)):
                        lbl_a = parsed_dcps[i_a][0]
                        ev_a = summary["multi_dcp_evals"][lbl_a]
                        print(f"[eval-{lbl_a}] SUMMARY: {json.dumps(ev_a)}", flush=True)
                        if summary["b0_eval"] is not None and lbl_a != "b0" and parsed_dcps[i_a][1].strip().upper() != "BASE":
                            delta_b0 = _paired_delta(summary["b0_eval"], ev_a)
                            summary["multi_dcp_paired_deltas"][f"b0_vs_{lbl_a}"] = delta_b0
                            summary["paired_delta"] = delta_b0
                        for i_b in range(i_a + 1, len(parsed_dcps)):
                            lbl_b = parsed_dcps[i_b][0]
                            ev_b = summary["multi_dcp_evals"][lbl_b]
                            delta_ab = _paired_delta(ev_a, ev_b)
                            summary["multi_dcp_paired_deltas"][f"{lbl_a}_vs_{lbl_b}"] = delta_ab
                            print(f"[paired] {lbl_a} vs {lbl_b}: {json.dumps(delta_ab)}", flush=True)
                    _write_json_atomic(summary_path, summary)
                else:
                    prev_label: str | None = None
                    prev_eval: dict[str, Any] | None = None
                    for idx_dcp, (d_label, d_path) in enumerate(parsed_dcps, start=1):
                        s_path = sampler_paths[d_label]
                        active_sampler_path = s_path
                        ev_res = _evaluate_checkpoint(
                            label=d_label,
                            checkpoint_path=s_path,
                            eval_items=eval_items,
                            guard=guard,
                            service=service,
                            tok=tok,
                            renderer=renderer,
                            tinker=tinker,
                            get_text_content=get_text_content,
                            grader=grader,
                            harness_mode=hmode,
                            max_turns=args.max_turns,
                            max_tokens=args.max_tokens,
                            max_completion_cap=args.max_completion_cap,
                            max_wall_clock_s=args.max_wall_clock_s,
                            temperature=args.eval_temperature,
                            out_jsonl=out_dir / f"eval_{d_label}.jsonl",
                            all_traces_jsonl=out_dir / f"all_traces_{d_label}.jsonl",
                            eval_concurrency=args.eval_concurrency,
                            independent_resample=args.independent_resample,
                            repeat_resample_temperature=args.repeat_resample_temp,
                            renderer_factory=renderer_factory,
                            progress_fn=progress,
                            **harness_eval_kwargs,
                        )
                        summary["multi_dcp_evals"][d_label] = ev_res
                        if d_path.strip().upper() == "BASE" and summary["b0_eval"] is None:
                            summary["b0_eval"] = ev_res
                        summary["sft_eval"] = ev_res
                        print(f"[eval-{d_label}] SUMMARY: {json.dumps(ev_res)}", flush=True)
                        if summary["b0_eval"] is not None and d_label != "b0" and d_path.strip().upper() != "BASE":
                            delta_b0 = _paired_delta(summary["b0_eval"], ev_res)
                            summary["multi_dcp_paired_deltas"][f"b0_vs_{d_label}"] = delta_b0
                            summary["paired_delta"] = delta_b0
                            print(f"[paired] b0 vs {d_label}: {json.dumps(delta_b0)}", flush=True)
                        if prev_label is not None and prev_eval is not None:
                            delta_prev = _paired_delta(prev_eval, ev_res)
                            summary["multi_dcp_paired_deltas"][f"{prev_label}_vs_{d_label}"] = delta_prev
                            print(f"[paired] {prev_label} vs {d_label}: {json.dumps(delta_prev)}", flush=True)
                        prev_label, prev_eval = d_label, ev_res
                        _write_json_atomic(summary_path, summary)

            # Optional Expert-Iteration Rollout Harvesting on a DISJOINT training pool at $0!
            if rollout_items and active_sampler_path is not None:
                print(
                    f"[rollout] Harvesting trajectories from {active_sampler_path} on {len(rollout_items)} disjoint train problems "
                    f"(temp={args.rollout_temp})...",
                    flush=True,
                )
                summary["rollout_harvest"] = _evaluate_checkpoint(
                    label=f"{args.run_name}-rollout",
                    checkpoint_path=active_sampler_path,
                    eval_items=rollout_items,
                    guard=guard,
                    service=service,
                    tok=tok,
                    renderer=renderer,
                    tinker=tinker,
                    get_text_content=get_text_content,
                    grader=grader,
                    harness_mode=hmode,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    max_completion_cap=args.max_completion_cap,
                    max_wall_clock_s=args.max_wall_clock_s,
                    temperature=args.rollout_temp,
                    out_jsonl=out_dir / f"rollout_{args.run_name}.jsonl",
                    recovery_jsonl=out_dir / f"harvested_solved_{args.run_name}.jsonl",
                    all_traces_jsonl=out_dir / f"all_rollout_traces_{args.run_name}.jsonl",
                    eval_concurrency=args.eval_concurrency,
                    independent_resample=args.independent_resample,
                    repeat_resample_temperature=args.repeat_resample_temp,
                    renderer_factory=renderer_factory,
                )
                print(f"[rollout] SUMMARY: {json.dumps(summary['rollout_harvest'])}", flush=True)
                _write_json_atomic(summary_path, summary)

            # Optional promotion to named Fireworks model (zero deployment!)
            if args.promote_model_id and active_sampler_path is not None:
                progress("promoting", model=args.promote_model_id)
                s1_qual = guard.qualified_sampler_name("s1")
                expected_cname = f"{run_id}-{s1_qual}"
                poll_end = time.monotonic() + 90.0
                chosen_name: str | None = None
                while time.monotonic() < poll_end:
                    rows = fw.list_training_session_checkpoints(session_name) or []
                    for r in rows:
                        if r.get("promotable") is True and r.get("checkpointName") == expected_cname:
                            chosen_name = r.get("name")
                            break
                    if chosen_name:
                        break
                    time.sleep(3.0)
                if chosen_name:
                    prom = fw.promote_session_checkpoint(
                        name=chosen_name,
                        output_model_id=args.promote_model_id,
                        base_model=cfg.base_model,
                    )
                    summary["promoted_model"] = prom.get("name") if isinstance(prom, dict) else str(prom)
                    progress("promoted", model=summary["promoted_model"])
                    print(f"[cloud] Promoted checkpoint -> {summary['promoted_model']}", flush=True)

            final_acc = (summary["sft_eval"] or summary["b0_eval"] or {}).get("solve_rate")
            progress(
                "run_finished",
                duration_s=round(time.monotonic() - t_run_start, 2),
                steps=summary["steps_completed"],
                final_loss=summary["final_loss"],
                model=summary["promoted_model"],
                sampler_checkpoint=summary["sampler_checkpoint"],
                accuracy=final_acc,
                session=session_name,
                cost=None,
            )

        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
            progress_stop(progress, exc)
            print(f"[error] {summary['error']}", file=sys.stderr, flush=True)
        finally:
            if service is not None:
                try:
                    close_service_synchronously(service)
                except Exception as exc:
                    print(f"[cleanup] service close warning: {redact_secrets(str(exc))}", file=sys.stderr, flush=True)
            if session_name is not None and fw is not None:
                try:
                    fw.delete_training_session(session_name)
                    summary["session_deleted"] = True
                    print(f"[cleanup] Deleted free training session: {session_name}", flush=True)
                except Exception as exc:
                    print(f"[cleanup] session delete error: {redact_secrets(str(exc))}", file=sys.stderr, flush=True)
            if fw is not None:
                try:
                    close_rest_client_synchronously(fw)
                except Exception as exc:
                    print(f"[cleanup] fw close warning: {redact_secrets(str(exc))}", file=sys.stderr, flush=True)
            _write_json_atomic(summary_path, summary)
            print(json.dumps(summary, indent=2), flush=True)

    return 0 if summary["error"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
