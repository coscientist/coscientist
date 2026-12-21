#!/usr/bin/env python3
"""
Gate 3 — Zero-Dollar Active-Session `b0` Baseline & Natural-Stall Diagnostic Runner.

Default mode (`--plan-only` or omitting `--execute`) performs ZERO Fireworks mutations and
prints the resolved plan.
Execution (`--execute --approval-quote "..."`) creates a single `training_tier="free"`
session on `accounts/fireworks/models/inkling-2-small`, snapshots the zero-step adapter
`b0-<sid>`, and runs matched `ORDINARY` vs `PERSISTENT` harness diagnostics at $0 while
the free run is active, logging every natural stall, surrender intercept, and token-native
trajectory for Gate 4 Recovery SFT curation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from coscientist.benchmarks import build_gate3_diagnostic_seed_suite
from coscientist.contract import ComputeBudget, EpistemicStatus
from coscientist.fireworks_guard import (
    BillingGuardError,
    FireworksRunConfig,
    FreeSessionGuard,
    INKLING_BASE_MODEL,
    INKLING_RENDERER,
    INKLING_TOKENIZER_MODEL,
)
from coscientist.fireworks_solver import GuardedFreeSessionSolver
from coscientist.grader import TrustedGrader
from coscientist.harness import HarnessMode, OrchestrationHarness


def build_gate3_plan(cfg: FireworksRunConfig, *, max_turns: int, max_tokens: int) -> dict[str, Any]:
    cfg.assert_fail_closed_billing(require_free_only=True)
    cases = build_gate3_diagnostic_seed_suite()
    return {
        "gate": "Gate 3 — Zero-Dollar Active-Session b0 Baseline & Natural-Stall Diagnosis",
        "account_id": cfg.account_id,
        "surface": "Fireworks Serverless Training API (active-session b0 checkpoint sampling)",
        "training_tier": "free",
        "base_model": cfg.base_model,
        "tokenizer_model": cfg.tokenizer_model,
        "renderer_name": cfg.renderer_name,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "train_unembed": cfg.train_unembed,
        "checkpoint": "b0 (zero-step adapter snapshot owned by active free run)",
        "seed_problems": len(cases),
        "ground_truth_split": {
            "PROVED": sum(1 for c in cases if c.ground_truth == "PROVED"),
            "DISPROVED": sum(1 for c in cases if c.ground_truth == "DISPROVED"),
        },
        "matched_budget_per_problem": {
            "max_tokens": max_tokens,
            "max_verifications": max_turns,
            "max_turns": max_turns,
            "max_wall_clock_s": 300.0,
        },
        "estimated_cost_usd": "$0 (active-session sampling of free run's own `b0` checkpoint; local Lean 4.36.0 grading)",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 3 zero-dollar active-session b0 diagnostic baseline.")
    parser.add_argument("--account-id", default="sunghyuncho")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--approval-quote", default="")
    parser.add_argument("--run-dir", type=Path, default=Path("fireworks-training-runs/gate3-baseline"))
    args = parser.parse_args()

    if args.plan_only and args.execute:
        print("ERROR: --plan-only and --execute are mutually exclusive.", file=sys.stderr)
        return 2

    cfg = FireworksRunConfig(
        account_id=args.account_id,
        base_model=INKLING_BASE_MODEL,
        tokenizer_model=INKLING_TOKENIZER_MODEL,
        renderer_name=INKLING_RENDERER,
        training_tier="free",
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        train_unembed=False,
    )

    if not args.execute or args.plan_only:
        print(json.dumps(build_gate3_plan(cfg, max_turns=args.max_turns, max_tokens=args.max_tokens), indent=2))
        return 0

    if not args.approval_quote.strip():
        print("ERROR: --execute requires --approval-quote recording explicit user approval.", file=sys.stderr)
        return 2

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        print("ERROR: FIREWORKS_API_KEY is not set.", file=sys.stderr)
        return 2

    from fireworks.training import tinker
    from fireworks.training.sdk import FireworksClient, FiretitanServiceClient
    from training.renderer import get_text_content
    from training.utils.supervised import build_renderer
    from training.utils.tokenizers import load_tokenizer

    run_tag = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    out_dir = args.run_dir / run_tag
    out_dir.mkdir(parents=True, exist_ok=False)

    fw = FireworksClient(api_key=api_key)
    service = None
    solver = None
    session_name = None
    try:
        if fw.account_id != cfg.account_id:
            raise BillingGuardError(f"Account mismatch: {fw.account_id!r} != {cfg.account_id!r}")

        tok = load_tokenizer(cfg.tokenizer_model)
        renderer = build_renderer(tok, cfg.tokenizer_model, cfg.renderer_name)

        session_id = f"ts-cosci-g3-{uuid.uuid4().hex[:10]}"
        marker = f"cosci-g3-{run_tag}"
        session_name = f"accounts/{cfg.account_id}/trainingSessions/{session_id}"
        (out_dir / "session_intent.json").write_text(
            json.dumps({"session_name": session_name, "display_name": marker, "approval_quote": args.approval_quote}, indent=2),
            encoding="utf-8",
        )
        fw.reserve_training_session(session_id, display_name=marker)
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
        run_id = tc.run_id
        client_sid = tc.session_id

        def _probe() -> bool:
            if tc.run_id != run_id or service.training_session_name != session_name:
                return False
            if not service._owns_serverless_run(run_id):
                return False
            sess = fw.get_training_session(session_name)
            if not isinstance(sess, dict) or sess.get("name") != session_name:
                return False
            return str(sess.get("state") or "").upper() in ("READY", "ACTIVE", "RUNNING")

        guard = FreeSessionGuard(
            config=cfg,
            training_session_name=session_name,
            run_id=run_id,
            client_session_id=client_sid,
            session_active_probe=_probe,
        )
        b0_path = tc.save_weights_for_sampler("b0").result().path
        guard.register_sampler_checkpoint("b0", b0_path)

        solver = GuardedFreeSessionSolver(
            guard=guard,
            service=service,
            checkpoint_path=b0_path,
            tokenizer=tok,
            renderer=renderer,
            tinker_module=tinker,
            get_text_content_fn=get_text_content,
            temperature=0.0,
        )
        grader = TrustedGrader()
        budget = ComputeBudget(
            max_tokens=args.max_tokens,
            max_verifications=args.max_turns,
            max_turns=args.max_turns,
            max_wall_clock_s=300.0,
        )
        h_ord = OrchestrationHarness(
            grader=grader,
            mode=HarnessMode.ORDINARY,
            prompt_token_counter=solver.count_prompt_tokens,
        )
        h_per = OrchestrationHarness(
            grader=grader,
            mode=HarnessMode.PERSISTENT,
            prompt_token_counter=solver.count_prompt_tokens,
        )

        cases = build_gate3_diagnostic_seed_suite()
        rows: list[dict[str, Any]] = []
        for case in cases:
            d_ord = h_ord.solve(spec=case.spec, model=solver, budget=budget)
            d_per = h_per.solve(spec=case.spec, model=solver, budget=budget)
            row = {
                "problem_id": case.spec.problem_id,
                "ground_truth": case.ground_truth,
                "category": case.category,
                "ordinary": d_ord.model_dump(mode="json"),
                "persistent": d_per.model_dump(mode="json"),
            }
            rows.append(row)
            with (out_dir / "results.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        summary = {
            "run_dir": str(out_dir),
            "b0_path": b0_path,
            "n_problems": len(rows),
            "ordinary_solved": sum(
                1 for r in rows if r["ordinary"]["status"] == r["ground_truth"]
            ),
            "persistent_solved": sum(
                1 for r in rows if r["persistent"]["status"] == r["ground_truth"]
            ),
            "ordinary_premature_stops": sum(
                1 for r in rows if r["ordinary"]["status"] == EpistemicStatus.PREMATURE_STOP
            ),
            "persistent_surrender_intercepts": sum(
                r["persistent"]["surrender_intercepts"] for r in rows
            ),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        if solver is not None:
            try:
                solver.close()
            except Exception:
                pass
        if service is not None:
            try:
                service.delete_training_session()
            except Exception:
                pass
            try:
                service.close()
            except Exception:
                pass
        elif session_name is not None:
            try:
                fw.delete_training_session(session_name)
            except Exception:
                pass
        try:
            fw.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
