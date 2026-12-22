#!/usr/bin/env python3
"""
Iteration 3+ — Real On-Policy Lean 4.36.0 Verifiable-Reward RL (Serverless GRPO / RLVR)
on `thinkingmachines/Inkling-2-Small` at $0 via Fireworks Free Serverless Training!

Features:
- Uses Fireworks cookbook's maintained `async_rl_loop_serverless` with `training_tier="free"` ($0)
  and automatic MoE R3 expert-route replay (`Inkling-2-Small` 594B/17B MoE).
- Supports `--init-from-checkpoint <dcp_path>` to continue directly from `sft-v2`'s LoRA DCP!
- Uses our real double-kernel-replaying Lean 4.36.0 `TrustedGrader` (with bounded 8-worker concurrency)
  as the exact verifiable reward oracle:
    +1.00 : kernel-verified PROVED (on true theorem) or DISPROVED (on false conjecture)
    -0.50 : anti-sycophancy penalty (attempting `Submission.proof` on a false conjecture)
    +0.10 : small structure bonus for valid `import Spec` single-claim Lean matching ground-truth direction
     0.00 : malformed / truncated / unextractable / wrong-mode submission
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


def lean_rlvr_grade_detail(completion: str, row: dict[str, Any], grader: TrustedGrader, parse_ok: bool) -> dict[str, Any]:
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
        return {
            "reward": None,
            "infrastructure_failure": True,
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
    baseline_rates_holder: dict[str, list[float]],
    step_holder: dict[str, int],
) -> Any:
    """Compute exact held-out / probe metrics plus paired prompt-bootstrap 95% CI vs step 0."""

    def metrics_fn(rows: Sequence[Mapping[str, Any]], runs_by_row: list[list[Any]]) -> dict[str, float]:
        step = int(step_holder.get("step", 0))
        valid = 0
        dropped = 0
        wins = 0
        truncated = 0
        prompts_any = 0
        lps_all: list[float] = []
        toks_all: list[int] = []
        per_prompt_rates: list[float] = []
        per_prompt_detail: list[dict[str, Any]] = []

        for row, runs in zip(rows, runs_by_row):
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
            rate = (rw_wins / rw_valid) if rw_valid > 0 else 0.0
            if rw_wins > 0:
                prompts_any += 1
            per_prompt_rates.append(rate)
            per_prompt_detail.append(
                {
                    "problem_id": str(row.get("problem_id", "")),
                    "wins": rw_wins,
                    "valid": rw_valid,
                    "rate": round(rate, 4),
                }
            )

        pass_rate = (wins / valid) if valid > 0 else 0.0
        mean_tok = (sum(toks_all) / len(toks_all)) if toks_all else 0.0
        mean_nlp_all = (sum(lps_all) / len(lps_all)) if lps_all else 0.0
        trunc_rate = (truncated / valid) if valid > 0 else 0.0

        if "step0" not in baseline_rates_holder:
            baseline_rates_holder["step0"] = list(per_prompt_rates)
            delta_vs_0 = 0.0
            boot_lo95 = 0.0
        else:
            b0 = baseline_rates_holder["step0"]
            delta_vs_0 = (sum(per_prompt_rates) / max(1, len(per_prompt_rates))) - (sum(b0) / max(1, len(b0)))
            boot_lo95 = _paired_prompt_bootstrap_lo95(b0, per_prompt_rates)

        record = {
            "step": step,
            "pass_rate": round(pass_rate, 4),
            "wins": wins,
            "valid": valid,
            "dropped": dropped,
            "prompts_solved_any": prompts_any,
            "prompts_total": len(rows),
            "mean_completion_tokens": round(mean_tok, 1),
            "mean_neg_logprob": round(mean_nlp_all, 5),
            "truncated_rate": round(trunc_rate, 4),
            "delta_vs_step0": round(delta_vs_0, 4),
            "paired_boot_lo95": round(boot_lo95, 4),
            "per_prompt": per_prompt_detail,
        }
        with probes_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
            fh.flush()
        print(
            f"[probe step={step}] pass={wins}/{valid} ({pass_rate:.3f}) "
            f"delta={delta_vs_0:+.3f} boot_lo95={boot_lo95:+.3f} "
            f"any={prompts_any}/{len(rows)} tok={mean_tok:.0f} ent={mean_nlp_all:.4f} trunc={trunc_rate:.3f}",
            flush=True,
        )
        return {
            "eval/pass_rate": round(pass_rate, 4),
            "eval/valid_rollouts": float(valid),
            "eval/dropped_rollouts": float(dropped),
            "eval/prompts_solved_any": float(prompts_any),
            "eval/mean_completion_tokens": round(mean_tok, 1),
            "eval/mean_neg_logprob": round(mean_nlp_all, 5),
            "eval/truncated_rate": round(trunc_rate, 4),
            "eval/delta_vs_step0": round(delta_vs_0, 4),
            "eval/paired_boot_lo95": round(boot_lo95, 4),
        }

    return metrics_fn


def make_lean_rollout_fn(
    setup: Any,
    *,
    grader: TrustedGrader,
    max_lean_concurrency: int = 12,
    renderer_name: str = INKLING_RENDERER,
    reasoning_effort: float = 0.6,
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
                detail = await asyncio.to_thread(lean_rlvr_grade_detail, text, r, grader, bool(parse_success))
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
        return run

    return rollout_fn


def main() -> int:
    ap = argparse.ArgumentParser(description="$0 Fireworks Free Serverless GRPO/RLVR with Lean 4.36.0 kernel oracle.")
    ap.add_argument("--run-name", required=True, help="Short run label, e.g. rlvr-v3")
    ap.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "train_analysis_v2.jsonl")
    ap.add_argument("--eval-jsonl", type=Path, default=REPO_ROOT / "data" / "eval_analysis_v1.jsonl")
    ap.add_argument("--init-from-checkpoint", default=None, help="Resumable DCP path from SFT v2.")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--grad-clip-norm", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-rows", type=int, default=96)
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
    ap.add_argument("--filter-mode", choices=("variance", "goedel"), default="variance")
    ap.add_argument("--max-step1-clip-frac", type=float, default=0.001, help="Abort immediately if step-1 ppo_clip_frac exceeds threshold (set <=0 to disable).")
    ap.add_argument("--eval-probe-train-rows", action="store_true", help="Run periodic overlapped unfiltered evaluation probes on the training prompts inside the same $0 session.")
    ap.add_argument("--eval-samples-per-row", type=int, default=8)
    ap.add_argument("--eval-interval", type=int, default=8)
    ap.add_argument("--eval-concurrency", type=int, default=32)
    ap.add_argument("--keep-all-train-rows", action="store_true", help="Keep all rows from --train-jsonl without 2:1 rebalancing.")
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "fireworks-training-runs")
    args = ap.parse_args()

    if not os.environ.get("FIREWORKS_API_KEY"):
        raise RuntimeError("FIREWORKS_API_KEY is not set.")

    eval_items = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [json.loads(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Strict quarantine assertion before any remote API call!
    eval_ids = {x["problem_id"] for x in eval_items}
    eval_hashes = {x["kernel_expr_sha256"] for x in eval_items}
    for it in train_items:
        if it["problem_id"] in eval_ids or it["kernel_expr_sha256"] in eval_hashes:
            raise RuntimeError(f"Quarantine violation: {it['problem_id']} overlaps frozen eval!")

    if args.keep_all_train_rows:
        ordered = list(train_items[: args.max_rows])
    else:
        # Balance PROVED & DISPROVED cleanly across training prompts
        pro = [x for x in train_items if x["ground_truth"] == "PROVED"]
        dis = [x for x in train_items if x["ground_truth"] == "DISPROVED"]
        ordered = []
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

    rl_rows = [build_rl_prompt_row(x) for x in ordered]
    run_tag = f"{args.run_name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    out_dir = args.run_dir / run_tag
    out_dir.mkdir(parents=True, exist_ok=False)

    # Pre-warm local Lean 4.36.0 Spec cache across 8 threads BEFORE opening Fireworks session!
    grader = TrustedGrader(compile_timeout_s=35.0, verify_timeout_s=35.0, spec_timeout_s=45.0)
    print(f"[preflight] Warming local Lean 4.36.0 Spec cache for {len(rl_rows)} RL training prompts...", flush=True)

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

    base_filter = has_reward_variance if args.filter_mode == "variance" else goedel_v2_dynamic_filter
    step1_clip_checked = {"done": False}
    metrics_path = out_dir / "metrics.jsonl"

    def guarded_dynamic_filter(group: Any) -> bool:
        if (not step1_clip_checked["done"]) and args.max_step1_clip_frac > 0 and metrics_path.is_file():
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
        return bool(base_filter(group))

    evaluation_fn = None
    probe_step_holder = {"step": 0}
    if args.eval_probe_train_rows:
        probe_metrics_fn = make_probe_metrics_fn(
            probes_jsonl=out_dir / "eval_probes.jsonl",
            baseline_rates_holder={},
            step_holder=probe_step_holder,
        )
        raw_eval_fn = make_heldout_evaluation(
            rl_rows,
            samples_per_row=args.eval_samples_per_row,
            metrics_fn=probe_metrics_fn,
            max_concurrency=args.eval_concurrency,
        )

        async def evaluation_fn(step: int, rollout_fn: Any) -> dict[str, float]:
            probe_step_holder["step"] = int(step)
            return await raw_eval_fn(step, rollout_fn)

    total_est_steps = max(1, (len(rl_rows) * args.epochs) // args.prompt_groups_per_step)
    captured_session: list[str] = []
    with TerminalProgress(
        run_dir=out_dir,
        title="Coscientist 1",
        open_page=False,
    ) as progress:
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
                    make_lean_rollout_fn,
                    grader=grader,
                    max_lean_concurrency=args.max_lean_concurrency,
                    renderer_name=INKLING_RENDERER,
                    reasoning_effort=args.reasoning_effort,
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
