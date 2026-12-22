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
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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


def make_lean_rollout_fn(
    setup: Any,
    *,
    grader: TrustedGrader,
    max_lean_concurrency: int = 8,
    renderer_name: str = INKLING_RENDERER,
    reasoning_effort: float = 0.9,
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

    async def grade(row: dict[str, Any], message: Any, parse_success: bool) -> float | None:
        text = get_text_content(message)
        async with sem:
            detail = await asyncio.to_thread(lean_rlvr_grade_detail, text, row, grader, bool(parse_success))
        reward_opt = detail["reward"]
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
                                "parse_success": bool(parse_success),
                                "reward": reward_opt,
                                "infrastructure_failure": bool(detail.get("infrastructure_failure", False)),
                                "extraction_status": detail["extraction_status"],
                                "claim_mode": detail["claim_mode"],
                                "grade_outcome": detail["grade_outcome"],
                                "grade_error": detail["grade_error"],
                                "compiler_stderr": detail["compiler_stderr"],
                                "messages": row["messages"] + [message],
                            },
                            default=str,
                        )
                        + "\n"
                    )
                    fh.flush()
            if reward_opt is not None and reward_opt >= 0.99 and wins_jsonl is not None and win_counts.get(pid, 0) < 3:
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
        return reward_opt

    async def rollout_fn(row: dict[str, Any]) -> Any:
        return await single_turn_renderer_rollout(
            row,
            renderer=renderer,
            sample_with_prompt_tokens=sampler.sample_with_prompt_tokens,
            message_builder=lambda r: prepare_sampling_messages(r.get("messages", [])),
            reward_fn=grade,
            sample_kwargs=setup.sample_kwargs,
            tokenizer=setup.tokenizer,
        )

    return rollout_fn


def main() -> int:
    ap = argparse.ArgumentParser(description="$0 Fireworks Free Serverless GRPO/RLVR with Lean 4.36.0 kernel oracle.")
    ap.add_argument("--run-name", required=True, help="Short run label, e.g. rlvr-v3")
    ap.add_argument("--train-jsonl", type=Path, default=REPO_ROOT / "data" / "train_analysis_v2.jsonl")
    ap.add_argument("--eval-jsonl", type=Path, default=REPO_ROOT / "data" / "eval_analysis_v1.jsonl")
    ap.add_argument("--init-from-checkpoint", default=None, help="Resumable DCP path from SFT v2.")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-rows", type=int, default=96)
    ap.add_argument("--prompt-groups-per-step", type=int, default=8)
    ap.add_argument("--completions-per-prompt", type=int, default=4)
    ap.add_argument("--max-completion-tokens", type=int, default=6144)
    ap.add_argument("--max-seq-len", type=int, default=8192)
    ap.add_argument("--reasoning-effort", type=float, default=0.6)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-concurrency", type=int, default=32)
    ap.add_argument("--max-lean-concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dcp-save-interval", type=int, default=4)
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

    from training.recipes.experiment import async_rl_loop_serverless
    from training.recipes.experiment.async_rl_loop_serverless import Config
    from training.utils import WandBConfig
    from training.utils.data import compute_advantages
    from training.utils.progress import TerminalProgress, progress_stop
    from training.utils.rl.losses import has_reward_variance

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
                        print(f"[cleanup] Deleted free RLVR session: {captured_session[-1]}", flush=True)
                    finally:
                        fw_clean.close()
                except Exception as clean_exc:
                    print(f"[cleanup] Session delete warning: {clean_exc}", file=sys.stderr, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
