#!/usr/bin/env python3
"""
Iteration 3+ — Real On-Policy Lean 4.36.0 Verifiable-Reward RL (Serverless GRPO / RLVR)
on `thinkingmachines/Inkling-2-Small` at $0 via Fireworks Free Serverless Training!

Features:
- Uses Fireworks cookbook's maintained `async_rl_loop_serverless` with `training_tier="free"` ($0)
  and automatic MoE R3 expert-route replay (`Inkling-2-Small` 594B/17B MoE).
- Supports `--init-from-checkpoint <dcp_path>` to continue directly from `sft-v2`'s LoRA DCP!
- Uses our real double-kernel-replaying Lean 4.36.0 `TrustedGrader` (with bounded 8-worker concurrency)
  as the exact pure binary verifiable reward oracle:
    +1.00 : kernel-verified PROVED (on true theorem) or DISPROVED (on false conjecture)
     0.00 : malformed / truncated / unextractable / wrong-direction / Lean compile failure (no partial shaping)
- Dynamic reward-variance filtering (`has_reward_variance`) skips all-0 and all-1 groups automatically.
- Strictly trains ONLY on disjoint `data/train_analysis_v2.jsonl` (asserts ZERO overlap with
  frozen `data/eval_analysis_v1.jsonl` before reserving any remote session!).
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import functools
import json
import os
import random
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.fireworks_guard import (
    INKLING_BASE_MODEL,
    INKLING_RENDERER,
    INKLING_TOKENIZER_MODEL,
)
from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.harness import (
    ExtractionStatus,
    SYSTEM_PROMPT_PERSISTENT,
    extract_lean_submission,
    opaque_problem_id,
)
from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
)


class MaxAcceptedStepsReached(Exception):
    """Cleanly raised once the exact target accepted step, its DCP, and its probe have completed."""

    def __init__(self, target_steps: int) -> None:
        super().__init__(f"Reached max_accepted_steps={target_steps}")
        self.target_steps = target_steps


def select_stratified_rl_rows(
    train_items: list[dict[str, Any]],
    *,
    max_rows: int = 0,
    proved_fraction: float = 0.75,
    max_per_family: int = 6,
    seed: int = 42,
    keep_all: bool = False,
) -> list[dict[str, Any]]:
    """
    Deterministic seeded stratified shuffle with per-family capping BEFORE slicing `max_rows`
    (fixes Opus 5.6 + Astra P0 where file-order slicing excluded all `mlv4` rows!).
    """
    rng = random.Random(seed)
    items = list(train_items)

    # Apply per-family cap after shuffling within each family so every prefix (`mlv4`/`mlv3`/`mathlib`) is represented.
    if max_per_family > 0:
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            fam = str(it.get("theorem_family") or it["problem_id"]).lower()
            by_fam.setdefault(fam, []).append(it)
        capped: list[dict[str, Any]] = []
        for fam in sorted(by_fam):
            bucket = list(by_fam[fam])
            rng.shuffle(bucket)
            capped.extend(bucket[:max_per_family])
        items = capped

    if keep_all:
        rng.shuffle(items)
        return items[:max_rows] if max_rows > 0 else items

    pro = [x for x in items if str(x.get("ground_truth", "")).upper() == "PROVED"]
    dis = [x for x in items if str(x.get("ground_truth", "")).upper() == "DISPROVED"]
    rng.shuffle(pro)
    rng.shuffle(dis)

    target_total = len(items) if max_rows <= 0 else min(max_rows, len(items))
    if not dis:
        return pro[:target_total]
    if not pro:
        return dis[:target_total]

    n_pro_target = int(round(target_total * min(0.95, max(0.05, proved_fraction))))
    n_dis_target = target_total - n_pro_target
    n_pro = min(len(pro), n_pro_target)
    n_dis = min(len(dis), n_dis_target)
    rem = target_total - (n_pro + n_dis)
    if rem > 0 and n_pro < len(pro):
        add_p = min(rem, len(pro) - n_pro)
        n_pro += add_p
        rem -= add_p
    if rem > 0 and n_dis < len(dis):
        n_dis += min(rem, len(dis) - n_dis)

    selected = pro[:n_pro] + dis[:n_dis]
    rng.shuffle(selected)
    return selected


def build_rl_prompt_row(item: dict[str, Any]) -> dict[str, Any]:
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
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_PERSISTENT},
            {"role": "user", "content": user_body},
        ],
    }


def lean_rlvr_grade_detail(
    completion: str,
    row: dict[str, Any],
    grader: TrustedGrader,
    parse_ok: bool,
    *,
    score_candidate_timeout_zero: bool = True,
) -> dict[str, Any]:
    """Pure verified-only Lean 4.36.0 kernel reward (1.0 verified PROVED/DISPROVED, 0.0 otherwise)
    plus full diagnostic metadata for inspecting failed rollouts.
    """
    if not parse_ok or not completion or not completion.strip():
        return {
            "reward": 0.0,
            "extraction_status": "parse_failed" if not parse_ok else "empty",
            "claim_mode": None,
            "grade_outcome": None,
            "grade_error": None,
            "compiler_stderr": "",
        }
    extraction = extract_lean_submission(completion)
    if extraction.status != ExtractionStatus.OK or extraction.code is None or extraction.claim_mode is None:
        return {
            "reward": 0.0,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode) if extraction.claim_mode else None,
            "grade_outcome": None,
            "grade_error": extraction.reason,
            "compiler_stderr": "",
        }

    gt = str(row["ground_truth"]).strip().upper()
    if gt == "DISPROVED" and extraction.claim_mode == ClaimMode.PROOF:
        return {
            "reward": 0.0,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode),
            "grade_outcome": "WRONG_DIRECTION",
            "grade_error": "Submitted proof attempt for false conjecture.",
            "compiler_stderr": "",
        }
    if gt == "PROVED" and extraction.claim_mode == ClaimMode.DISPROOF:
        return {
            "reward": 0.0,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode),
            "grade_outcome": "WRONG_DIRECTION",
            "grade_error": "Submitted disproof attempt for true theorem.",
            "compiler_stderr": "",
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
        # Opus 5.6 P1 fix: a candidate proof timeout (e.g. runaway `simp`/`nlinarith`) when Spec & sandbox
        # succeeded is a candidate failure (reward=0.0), not an infrastructure outage — avoids biasing
        # group retries against hard Mathlib theorems while still dropping real sandbox/spec failures.
        if (
            score_candidate_timeout_zero
            and res.outcome == GradeOutcome.TIMEOUT
            and res.failure_phase == "candidate_compile"
        ):
            return {
                "reward": 0.0,
                "infrastructure_failure": False,
                "candidate_timeout": True,
                "extraction_status": str(extraction.status),
                "claim_mode": str(extraction.claim_mode),
                "grade_outcome": str(res.outcome),
                "grade_error": res.error,
                "compiler_stderr": (res.compiler_stderr or "")[:2000],
            }
        return {
            "reward": None,
            "infrastructure_failure": True,
            "candidate_timeout": res.outcome == GradeOutcome.TIMEOUT,
            "extraction_status": str(extraction.status),
            "claim_mode": str(extraction.claim_mode),
            "grade_outcome": str(res.outcome),
            "grade_error": res.error,
            "compiler_stderr": (res.compiler_stderr or "")[:2000],
        }
    reward = 0.0
    if gt == "PROVED" and res.verified and res.outcome == GradeOutcome.PROVED:
        reward = 1.0
    elif gt == "DISPROVED" and res.verified and res.outcome == GradeOutcome.DISPROVED:
        reward = 1.0
    return {
        "reward": reward,
        "infrastructure_failure": False,
        "extraction_status": str(extraction.status),
        "claim_mode": str(extraction.claim_mode),
        "grade_outcome": str(res.outcome),
        "grade_error": res.error,
        "compiler_stderr": (res.compiler_stderr or "")[:2000],
    }


def lean_rlvr_reward(completion: str, row: dict[str, Any], grader: TrustedGrader, parse_ok: bool) -> float | None:
    val = lean_rlvr_grade_detail(completion, row, grader, parse_ok)["reward"]
    return None if val is None else float(val)


def goedel_v2_dynamic_filter(group: Any) -> bool:
    """Goedel-Prover-V2 filter: train ONLY on groups with verified pass rate in (0, 0.75]."""
    rewards = getattr(group, "rewards", None) or []
    if not rewards:
        return False
    wins = sum(1 for r in rewards if r >= 0.99)
    return wins > 0 and (wins / len(rewards)) <= 0.75


def _rollout_entropy_and_len(run: Any) -> tuple[int | None, float | None, str | None]:
    segs = getattr(run, "segments", None) or []
    if not segs:
        return None, None, None
    seg = segs[0]
    active_lps = [float(lp) for lp, m in zip(seg.logprobs, seg.loss_mask) if m]
    if not active_lps:
        return 0, None, getattr(seg, "finish_reason", None)
    return len(active_lps), round(-sum(active_lps) / len(active_lps), 5), getattr(seg, "finish_reason", None)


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


def make_probe_metrics_fn(
    *,
    probes_jsonl: Path,
    baseline_rates_holder: dict[str, dict[str, float]],
    step_holder: dict[str, int],
    baseline_label: str = "base",
    on_probe_recorded: Any = None,
) -> Any:
    """Compute exact held-out / probe metrics plus paired prompt-bootstrap 95% CI vs step 0.

    Fixes Opus 5.6 + Astra P0/P1 probe bugs:
      - Requires `step == 0` strictly to set the baseline (never silently promotes step 8 if step 0 fails).
      - Pairs prompts by immutable `problem_id` (never positional `zip`).
      - Tracks completely dropped prompts separately instead of scoring them as 0.0 in paired diffs.
    """

    def metrics_fn(rows: Sequence[Mapping[str, Any]], runs_by_row: list[list[Any]]) -> dict[str, float]:
        if len(rows) != len(runs_by_row):
            raise RuntimeError(f"Probe row/runs length mismatch: {len(rows)} != {len(runs_by_row)}")
        step = int(step_holder.get("step", 0))
        valid = 0
        dropped = 0
        dropped_prompts = 0
        wins = 0
        truncated = 0
        prompts_any = 0
        lps_all: list[float] = []
        toks_all: list[int] = []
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
                r = float(run.segments[0].reward)
                if r >= 0.99:
                    wins += 1
                    rw_wins += 1
                tok_n, mean_nlp, fin = _rollout_entropy_and_len(run)
                if tok_n is not None:
                    toks_all.append(tok_n)
                if mean_nlp is not None:
                    lps_all.append(mean_nlp)
                if fin == "length":
                    truncated += 1
            if rw_valid == 0:
                dropped_prompts += 1
                rate: float | None = None
            else:
                rate = rw_wins / rw_valid
                per_prompt_rates[pid] = rate
            if rw_wins > 0:
                prompts_any += 1
            per_prompt_detail.append(
                {
                    "problem_id": pid,
                    "wins": rw_wins,
                    "valid": rw_valid,
                    "rate": round(rate, 4) if rate is not None else None,
                }
            )

        pass_rate = (wins / valid) if valid > 0 else 0.0
        mean_tok = (sum(toks_all) / len(toks_all)) if toks_all else 0.0
        mean_nlp_all = (sum(lps_all) / len(lps_all)) if lps_all else 0.0
        trunc_rate = (truncated / valid) if valid > 0 else 0.0

        delta_vs_0: float | None = None
        boot_lo95: float | None = None
        paired_prompt_n = 0
        if step == 0:
            baseline_rates_holder["step0"] = dict(per_prompt_rates)
            delta_vs_0 = 0.0
            boot_lo95 = 0.0
            paired_prompt_n = len(per_prompt_rates)
        elif "step0" in baseline_rates_holder:
            b0_map = baseline_rates_holder["step0"]
            common_ids = sorted(set(b0_map) & set(per_prompt_rates))
            paired_prompt_n = len(common_ids)
            if common_ids:
                b0_list = [b0_map[pid] for pid in common_ids]
                cur_list = [per_prompt_rates[pid] for pid in common_ids]
                delta_vs_0 = (sum(cur_list) / len(cur_list)) - (sum(b0_list) / len(b0_list))
                boot_lo95 = _paired_prompt_bootstrap_lo95(b0_list, cur_list)

        record = {
            "step": step,
            "baseline_label": baseline_label,
            "baseline_available": "step0" in baseline_rates_holder,
            "pass_rate": round(pass_rate, 4),
            "wins": wins,
            "valid": valid,
            "dropped": dropped,
            "dropped_prompts": dropped_prompts,
            "paired_prompts": paired_prompt_n,
            "prompts_solved_any": prompts_any,
            "prompts_total": len(rows),
            "mean_completion_tokens": round(mean_tok, 1),
            "mean_neg_logprob": round(mean_nlp_all, 5),
            "truncated_rate": round(trunc_rate, 4),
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
            f"delta={d_str} boot_lo95={l_str} paired={paired_prompt_n}/{len(rows)} "
            f"any={prompts_any}/{len(rows)} tok={mean_tok:.0f} ent={mean_nlp_all:.4f} trunc={trunc_rate:.3f}",
            flush=True,
        )
        out_metrics: dict[str, float] = {
            "eval/pass_rate": round(pass_rate, 4),
            "eval/valid_rollouts": float(valid),
            "eval/dropped_rollouts": float(dropped),
            "eval/dropped_prompts": float(dropped_prompts),
            "eval/paired_prompts": float(paired_prompt_n),
            "eval/prompts_solved_any": float(prompts_any),
            "eval/mean_completion_tokens": round(mean_tok, 1),
            "eval/mean_neg_logprob": round(mean_nlp_all, 5),
            "eval/truncated_rate": round(trunc_rate, 4),
        }
        if delta_vs_0 is not None:
            out_metrics["eval/delta_vs_step0"] = round(delta_vs_0, 4)
        if boot_lo95 is not None:
            out_metrics["eval/paired_boot_lo95"] = round(boot_lo95, 4)
        return out_metrics

    return metrics_fn


def make_lean_rollout_fn(
    setup: Any,
    *,
    grader: TrustedGrader,
    max_lean_concurrency: int = 12,
    renderer_name: str = INKLING_RENDERER,
    reasoning_effort: float = 0.6,
    score_candidate_timeout_zero: bool = True,
    wins_jsonl: Path | None = None,
    all_rollouts_jsonl: Path | None = None,
) -> Any:
    from training.renderer import get_text_content
    from training.utils import build_renderer, prepare_sampling_messages
    from training.utils.rl.rollout import single_turn_renderer_rollout

    if abs(reasoning_effort - 0.9) < 1e-9:
        renderer = build_renderer(setup.tokenizer, setup.tokenizer_id, renderer_name, load_image_processor=False)
    else:
        from training.renderer.inkling2 import Inkling2Renderer

        renderer = Inkling2Renderer(setup.tokenizer, reasoning_effort=reasoning_effort)
    sampler = setup.sampler
    sem = asyncio.Semaphore(max(1, max_lean_concurrency))
    log_lock = asyncio.Lock()
    win_counts: dict[str, int] = {}

    async def rollout_fn(
        row: dict[str, Any],
        *,
        epoch: int | None = None,
        cursor_index: int | None = None,
        row_index: int | None = None,
        sample_index: int | None = None,
        evaluation: bool = False,
    ) -> Any:
        captured: dict[str, Any] = {}
        policy_model = str(getattr(sampler, "model", "") or "")

        async def grade(r: dict[str, Any], message: Any, parse_success: bool) -> float | None:
            text = get_text_content(message)
            async with sem:
                detail = await asyncio.to_thread(
                    lean_rlvr_grade_detail,
                    text,
                    r,
                    grader,
                    bool(parse_success),
                    score_candidate_timeout_zero=score_candidate_timeout_zero,
                )
            captured["detail"] = detail
            captured["message"] = message
            captured["parse_success"] = bool(parse_success)
            return detail["reward"]

        run = await single_turn_renderer_rollout(
            row,
            renderer=renderer,
            sample_with_prompt_tokens=sampler.sample_with_prompt_tokens,
            message_builder=lambda r: prepare_sampling_messages(r.get("messages", [])),
            reward_fn=grade,
            sample_kwargs=setup.sample_kwargs,
            tokenizer=setup.tokenizer,
        )
        detail = captured.get("detail") or {}
        message = captured.get("message")
        parse_success = bool(captured.get("parse_success", False))
        reward_opt = detail.get("reward")
        tok_n, mean_nlp, fin_reason = _rollout_entropy_and_len(run) if run is not None else (None, None, None)
        pid = str(row["problem_id"])

        async with log_lock:
            if all_rollouts_jsonl is not None:
                with all_rollouts_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "problem_id": pid,
                                "ground_truth": row["ground_truth"],
                                "imports": row["imports"],
                                "prelude_code": row["prelude_code"],
                                "target_statement": row["target_statement"],
                                "epoch": epoch,
                                "cursor_index": cursor_index,
                                "row_index": row_index,
                                "sample_index": sample_index,
                                "evaluation": bool(evaluation),
                                "policy_model": policy_model,
                                "parse_success": parse_success,
                                "finish_reason": fin_reason,
                                "completion_tokens": tok_n,
                                "mean_neg_logprob": mean_nlp,
                                "reward": reward_opt,
                                "infrastructure_failure": bool(detail.get("infrastructure_failure", False)),
                                "extraction_status": detail.get("extraction_status"),
                                "claim_mode": detail.get("claim_mode"),
                                "grade_outcome": detail.get("grade_outcome"),
                                "grade_error": detail.get("grade_error"),
                                "compiler_stderr": detail.get("compiler_stderr", ""),
                                "messages": row["messages"] + ([message] if message is not None else []),
                            },
                            default=str,
                        )
                        + "\n"
                    )
                    fh.flush()
            if (
                (not evaluation)
                and reward_opt is not None
                and reward_opt >= 0.99
                and wins_jsonl is not None
                and message is not None
                and win_counts.get(pid, 0) < 3
            ):
                win_counts[pid] = win_counts.get(pid, 0) + 1
                with wins_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "problem_id": pid,
                                "ground_truth": row["ground_truth"],
                                "imports": row["imports"],
                                "prelude_code": row["prelude_code"],
                                "target_statement": row["target_statement"],
                                "reward": reward_opt,
                                "messages": row["messages"] + [message],
                            },
                            default=str,
                        )
                        + "\n"
                    )
                    fh.flush()
        if run is not None:
            run.metadata = {
                "ground_truth": str(row["ground_truth"]).upper(),
                "problem_id": pid,
            }
        return run

    return rollout_fn


def main() -> int:
    ap = argparse.ArgumentParser(description="$0 Fireworks Free Serverless GRPO/RLVR with Lean 4.36.0 kernel oracle.")
    ap.add_argument("--run-name", required=True, help="Short run label, e.g. rlvr-v7")
    ap.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "train_analysis_v5_clean.jsonl")
    ap.add_argument(
        "--eval-jsonl",
        type=Path,
        action="append",
        default=None,
        help="Frozen/sealed eval JSONL(s) for fail-closed quarantine (repeatable; defaults to all 3 eval files).",
    )
    ap.add_argument(
        "--allow-eval-module-imports",
        action="store_true",
        help="Disable strict eval-family module import quarantine (NOT recommended for v7+).",
    )
    ap.add_argument("--init-from-checkpoint", default=None, help="Warm-start DCP path (starts fresh cursor at 0).")
    ap.add_argument("--resume-step-offset", type=int, default=0, help="Explicit step_offset for crash-resume (0 for warm-start).")
    ap.add_argument("--resume-rows-offset", type=int, default=None, help="Explicit resolved_rows_offset for crash-resume (0 for warm-start).")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--grad-clip-norm", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-rows", type=int, default=0, help="Max selected training rows after seeded shuffle (0 = all).")
    ap.add_argument("--proved-fraction", type=float, default=0.75, help="Target PROVED fraction for stratified selection.")
    ap.add_argument("--min-disproved-fraction", type=float, default=0.0, help="Fail-closed minimum realized DISPROVED fraction in selected train pool.")
    ap.add_argument("--max-disproved-fraction", type=float, default=1.0, help="Fail-closed maximum realized DISPROVED fraction in selected train pool.")
    ap.add_argument("--max-per-family", type=int, default=6, help="Max prompts per theorem_family (0 = uncapped).")
    ap.add_argument("--max-accepted-steps", type=int, default=0, help="Exact accepted optimizer update stop limit (0 = full epochs).")
    ap.add_argument("--prompt-groups-per-step", type=int, default=8)
    ap.add_argument("--completions-per-prompt", type=int, default=8)
    ap.add_argument("--max-completion-tokens", type=int, default=8192)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--reasoning-effort", type=float, default=0.6)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-concurrency", type=int, default=64)
    ap.add_argument("--max-lean-concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dcp-save-interval", type=int, default=8)
    ap.add_argument("--filter-mode", choices=("variance", "goedel"), default="goedel")
    ap.add_argument(
        "--score-candidate-timeout-zero",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Score candidate compile timeouts as reward=0.0 (instead of infra drop None) when Spec & sandbox succeeded.",
    )
    ap.add_argument("--max-step1-clip-frac", type=float, default=0.001, help="Abort immediately if step-1 ppo_clip_frac exceeds threshold (set <=0 to disable).")
    ap.add_argument("--eval-probe-jsonl", type=Path, default=None, help="Dedicated family-disjoint probe JSONL (e.g. data/probe_v7_32.jsonl).")
    ap.add_argument("--eval-probe-train-rows", action="store_true", help="Run periodic overlapped unfiltered evaluation probes on training rows (use --eval-probe-jsonl for large pools).")
    ap.add_argument("--eval-samples-per-row", type=int, default=8)
    ap.add_argument("--eval-interval", type=int, default=8)
    ap.add_argument("--eval-concurrency", type=int, default=32)
    ap.add_argument("--keep-all-train-rows", action="store_true", help="Keep all rows from --train-jsonl after per-family cap & seeded shuffle.")
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "fireworks-training-runs")
    args = ap.parse_args()

    if not os.environ.get("FIREWORKS_API_KEY"):
        raise RuntimeError("FIREWORKS_API_KEY is not set.")

    default_eval_paths = [REPO_ROOT / "data" / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]
    eval_paths: list[Path] = list(default_eval_paths)
    if args.eval_jsonl:
        seen_resolved = {p.resolve() for p in eval_paths}
        for ep in args.eval_jsonl:
            if ep.resolve() not in seen_resolved:
                eval_paths.append(ep)
                seen_resolved.add(ep.resolve())
    train_items = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Fail-closed quarantine across ALL frozen/fresh/sealed eval files BEFORE any remote API call!
    assert_jsonl_dataset_quarantine(
        train_items,
        eval_paths,
        allow_eval_module_imports=args.allow_eval_module_imports,
    )

    ordered = select_stratified_rl_rows(
        train_items,
        max_rows=args.max_rows,
        proved_fraction=args.proved_fraction,
        max_per_family=args.max_per_family,
        seed=args.seed,
        keep_all=args.keep_all_train_rows,
    )
    n_sel_proved = sum(1 for x in ordered if str(x.get("ground_truth", "")).upper() == "PROVED")
    n_sel_disproved = sum(1 for x in ordered if str(x.get("ground_truth", "")).upper() == "DISPROVED")
    sel_dis_frac = n_sel_disproved / max(1, len(ordered))
    print(
        f"[preflight] Selected train pool: n={len(ordered)} PROVED={n_sel_proved} DISPROVED={n_sel_disproved} "
        f"(disproved_fraction={sel_dis_frac:.3f})",
        flush=True,
    )
    if sel_dis_frac < args.min_disproved_fraction or sel_dis_frac > args.max_disproved_fraction:
        raise RuntimeError(
            f"Realized DISPROVED fraction {sel_dis_frac:.3f} ({n_sel_disproved}/{len(ordered)}) "
            f"outside required bounds [{args.min_disproved_fraction:.3f}, {args.max_disproved_fraction:.3f}]."
        )
    rl_rows = [build_rl_prompt_row(x) for x in ordered]

    probe_rows: list[dict[str, Any]] | None = None
    if args.eval_probe_jsonl is not None:
        probe_items = [json.loads(l) for l in args.eval_probe_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert_jsonl_dataset_quarantine(
            probe_items,
            eval_paths,
            allow_eval_module_imports=args.allow_eval_module_imports,
        )
        # Full cross-quarantine between selected training pool and dedicated probe (IDs, hashes, families, imports)!
        assert_jsonl_dataset_quarantine(
            ordered,
            [args.eval_probe_jsonl],
            allow_eval_module_imports=args.allow_eval_module_imports,
        )
        probe_rows = [build_rl_prompt_row(x) for x in probe_items]
    elif args.eval_probe_train_rows:
        probe_rows = list(rl_rows)

    run_tag = f"{args.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    out_dir = args.run_dir / run_tag
    out_dir.mkdir(parents=True, exist_ok=False)

    # Persist exact shuffled manifest & run config metadata before launching!
    (out_dir / "selected_train_ids.json").write_text(
        json.dumps(
            {
                "run_tag": run_tag,
                "train_jsonl": str(args.train_jsonl),
                "eval_quarantine_files": [str(p) for p in eval_paths],
                "eval_probe_jsonl": str(args.eval_probe_jsonl) if args.eval_probe_jsonl else None,
                "train_unembed": True,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "lr": args.lr,
                "warmup_steps": args.warmup_steps,
                "grad_clip_norm": args.grad_clip_norm,
                "max_accepted_steps": args.max_accepted_steps,
                "score_candidate_timeout_zero": args.score_candidate_timeout_zero,
                "seed": args.seed,
                "n_selected_train": len(ordered),
                "n_selected_proved": n_sel_proved,
                "n_selected_disproved": n_sel_disproved,
                "selected_disproved_fraction": round(sel_dis_frac, 4),
                "n_probe": len(probe_rows) if probe_rows is not None else 0,
                "selected_problem_ids": [x["problem_id"] for x in ordered],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # Pre-warm local Lean 4.36.0 Spec cache across workers BEFORE opening Fireworks session!
    grader = TrustedGrader(compile_timeout_s=35.0, verify_timeout_s=35.0, spec_timeout_s=45.0)
    warm_rows = list(rl_rows) + (list(probe_rows) if (probe_rows is not None and args.eval_probe_jsonl is not None) else [])
    print(f"[preflight] Warming local Lean 4.36.0 Spec cache for {len(warm_rows)} RL/probe prompts...", flush=True)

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
        for pid, err in ex.map(_warm, warm_rows):
            if err is not None:
                raise RuntimeError(f"RL prompt Spec failed preflight for {pid}: {err}")

    from fireworks.training.sdk.training_spec import ConstantSchedule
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
                        f"FAIL-FAST: Step-1 train/ppo_clip_frac={cf:.6f} exceeded threshold {args.max_step1_clip_frac:.6f}!"
                    )
                break

    def _maybe_stop_at_target_step() -> None:
        tgt = stop_state["target"]
        if tgt > 0 and stop_state["dcp_saved_at_target"] and stop_state["probe_done_at_target"]:
            raise MaxAcceptedStepsReached(tgt)

    direction_counts = {"accepted_proved": 0, "accepted_disproved": 0, "rejected_proved": 0, "rejected_disproved": 0}
    direction_log_path = out_dir / "direction_stats.jsonl"

    def _group_ground_truth(group: Any) -> str | None:
        for attr in ("row_meta", "row"):
            row_obj = getattr(group, attr, None)
            if isinstance(row_obj, dict) and row_obj.get("ground_truth"):
                return str(row_obj["ground_truth"]).upper()
        if isinstance(group, dict) and group.get("ground_truth"):
            return str(group["ground_truth"]).upper()
        run_meta = getattr(group, "run_metadata", None)
        if isinstance(run_meta, list):
            for rm in run_meta:
                if isinstance(rm, dict) and rm.get("ground_truth"):
                    return str(rm["ground_truth"]).upper()
        row_idx = getattr(group, "row_index", None)
        if isinstance(row_idx, int) and 0 <= row_idx < len(rl_rows):
            return str(rl_rows[row_idx].get("ground_truth", "")).upper()
        return None

    def guarded_dynamic_filter(group: Any) -> bool:
        _check_step1_clip_or_raise()
        _maybe_stop_at_target_step()
        accepted = bool(base_filter(group))
        gt = _group_ground_truth(group)
        if gt == "PROVED":
            direction_counts["accepted_proved" if accepted else "rejected_proved"] += 1
        elif gt == "DISPROVED":
            direction_counts["accepted_disproved" if accepted else "rejected_disproved"] += 1
        return accepted

    evaluation_fn = None
    probe_step_holder = {"step": 0}
    if probe_rows is not None:
        baseline_label = "init_ckpt" if args.init_from_checkpoint else "base"

        def _on_probe_recorded(p_step: int, _rec: dict[str, Any]) -> None:
            if stop_state["target"] > 0 and p_step >= stop_state["target"]:
                stop_state["probe_done_at_target"] = True

        probe_metrics_fn = make_probe_metrics_fn(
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

    total_est_steps = args.max_accepted_steps if args.max_accepted_steps > 0 else max(1, (len(rl_rows) * args.epochs) // args.prompt_groups_per_step)
    captured_session: list[str] = []
    with TerminalProgress(
        run_dir=out_dir,
        title="Coscientist 1",
        open_page=False,
    ) as progress:
        def _tracking_progress(event: str, /, **fields: Any) -> None:
            if event == "session_started" and fields.get("session"):
                captured_session.append(str(fields["session"]))
            if event == "step_finished":
                st = int(fields.get("step") or 0)
                stop_state["last_step"] = st
                ap_n = direction_counts["accepted_proved"]
                ad_n = direction_counts["accepted_disproved"]
                tot_acc = ap_n + ad_n
                dis_share = round(ad_n / tot_acc, 4) if tot_acc > 0 else None
                rec_dir = {
                    "step": st,
                    "accepted_proved": ap_n,
                    "accepted_disproved": ad_n,
                    "rejected_proved": direction_counts["rejected_proved"],
                    "rejected_disproved": direction_counts["rejected_disproved"],
                    "accepted_disproved_share": dis_share,
                }
                with direction_log_path.open("a", encoding="utf-8") as dfh:
                    dfh.write(json.dumps(rec_dir) + "\n")
                if tot_acc > 0:
                    print(
                        f"[direction step={st}] accepted_proved={ap_n} accepted_disproved={ad_n} "
                        f"disproved_share={ad_n/tot_acc:.1%}",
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
            # Do NOT raise MaxAcceptedStepsReached inside progress_fn because Fireworks' safe_progress
            # catches and disables progress reporting; guarded_dynamic_filter raises cleanly instead.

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
                    make_lean_rollout_fn,
                    grader=grader,
                    max_lean_concurrency=args.max_lean_concurrency,
                    renderer_name=INKLING_RENDERER,
                    reasoning_effort=args.reasoning_effort,
                    score_candidate_timeout_zero=args.score_candidate_timeout_zero,
                    wins_jsonl=out_dir / "harvested_wins.jsonl",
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
                "train_unembed": True,
                "session": captured_session[-1] if captured_session else None,
            }
            (out_dir / "result.json").write_text(json.dumps(stop_result, indent=2, default=str), encoding="utf-8")
            print(json.dumps(stop_result, indent=2, default=str), flush=True)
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
                        print(f"[cleanup] Deleted free RLVR session: {captured_session[-1]}", flush=True)
                    finally:
                        fw_clean.close()
                except Exception as clean_exc:
                    print(f"[cleanup] Session delete warning: {clean_exc}", file=sys.stderr, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
