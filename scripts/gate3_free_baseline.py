#!/usr/bin/env python3
"""
Gate 3 — Zero-Dollar Active-Session `b0` Baseline & Natural-Stall Diagnostic Runner.

Default mode (`--plan-only` or omitting `--execute`) performs ZERO Fireworks mutations and
prints the resolved plan.
Execution (`--execute --approval-quote "..."`) validates ALL local preflight invariants FIRST
(billing guard, compute budget, TrustedGrader, diagnostic seed suite), then creates a single
`training_tier="free"` session on `accounts/fireworks/models/inkling-2-small`, snapshots the
zero-step adapter `b0-<sid>`, and runs matched `ORDINARY` vs `PERSISTENT` harness diagnostics
at $0 while the free run is active—persisting full token-native trajectories (`prompt_token_ids`,
`completion_token_ids`, `completion_logprobs`), infrastructure exclusions, and teardown audit.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from coscientist.benchmarks import AnalysisBenchmarkCase, build_gate3_diagnostic_seed_suite
from coscientist.contract import ComputeBudget, EpistemicStatus, TerminationReason
from coscientist.fireworks_guard import (
    BillingGuardError,
    FireworksRunConfig,
    FreeSessionGuard,
    INKLING_BASE_MODEL,
    INKLING_RENDERER,
    INKLING_TOKENIZER_MODEL,
    build_active_free_session_probe,
    future_result_once,
    redact_secrets,
)
from coscientist.fireworks_solver import GuardedFreeSessionSolver
from coscientist.grader import TrustedGrader
from coscientist.harness import HarnessMode, OrchestrationHarness


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _run_with_deadline(
    fn: Callable[[], Any],
    timeout_s: float,
    label: str,
    *,
    future_sink: list[concurrent.futures.Future[Any]] | None = None,
) -> Any:
    if timeout_s <= 0:
        raise TimeoutError(f"Deadline already expired before {label}.")
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(fn)
    if future_sink is not None:
        future_sink.append(fut)
    try:
        return fut.result(timeout=timeout_s)
    except concurrent.futures.TimeoutError as exc:
        raise TimeoutError(f"Operation '{label}' exceeded deadline ({timeout_s:.3f}s).") from exc
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def build_gate3_plan(
    cfg: FireworksRunConfig,
    *,
    max_turns: int,
    max_tokens: int,
    max_wall_clock_s: float = 300.0,
) -> dict[str, Any]:
    cfg.assert_fail_closed_billing(require_free_only=True)
    budget = ComputeBudget(
        max_tokens=max_tokens,
        max_verifications=max_turns,
        max_turns=max_turns,
        max_wall_clock_s=max_wall_clock_s,
    )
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
        "matched_budget_per_problem": budget.model_dump(mode="json"),
        "estimated_cost_usd": "$0 (active-session sampling of free run's own `b0` checkpoint; local Lean 4.36.0 grading)",
    }


def execute_gate3_baseline(
    cfg: FireworksRunConfig,
    run_root: Path,
    approval_quote: str,
    *,
    max_turns: int = 4,
    max_tokens: int = 16384,
    max_wall_clock_s: float = 300.0,
    op_timeout_s: float = 180.0,
    cleanup_timeout_s: float = 30.0,
    grader: TrustedGrader | None = None,
    cases: list[AnalysisBenchmarkCase] | None = None,
    sdk_factory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute Gate 3 zero-dollar active-session `b0` baseline.
    Performs ALL preflight checks (billing config, budget, TrustedGrader, cases) BEFORE
    opening any Fireworks client or reserving any remote training session (closes Astra Gate 3 blockers).
    """
    # 1. STRICT LOCAL PREFLIGHT BEFORE ANY REMOTE CALL OR RESOURCE CREATION!
    cfg.assert_fail_closed_billing(require_free_only=True)
    if not approval_quote or not approval_quote.strip():
        raise BillingGuardError("execute_gate3_baseline requires a non-blank approval_quote.")

    budget = ComputeBudget(
        max_tokens=max_tokens,
        max_verifications=max_turns,
        max_turns=max_turns,
        max_wall_clock_s=max_wall_clock_s,
    )
    active_cases = cases if cases is not None else build_gate3_diagnostic_seed_suite()
    if not active_cases:
        raise ValueError("Diagnostic suite must be non-empty.")

    active_grader = grader if grader is not None else TrustedGrader()

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key and sdk_factory is None:
        raise RuntimeError("FIREWORKS_API_KEY is not set.")

    if sdk_factory is None:
        from fireworks.training import tinker
        from fireworks.training.sdk import FireworksClient, FiretitanServiceClient
        from training.renderer import get_text_content
        from training.utils.supervised import build_renderer
        from training.utils.tokenizers import load_tokenizer
    else:
        tinker = sdk_factory["tinker"]
        FireworksClient = sdk_factory["FireworksClient"]
        FiretitanServiceClient = sdk_factory["FiretitanServiceClient"]
        get_text_content = sdk_factory["get_text_content"]
        build_renderer = sdk_factory["build_renderer"]
        load_tokenizer = sdk_factory["load_tokenizer"]

    run_tag = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    out_dir = run_root / run_tag
    out_dir.mkdir(parents=True, exist_ok=False)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.json"

    cleanup_errors: list[str] = []
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "run_dir": str(out_dir),
        "training_session_name": None,
        "run_id": None,
        "client_session_id": None,
        "b0_path": None,
        "n_problems": len(active_cases),
        "completed_problems": 0,
        "valid_problems": 0,
        "invalid_problems": 0,
        "prompt_budget_exceeded_problems": 0,
        "ordinary_solved": 0,
        "persistent_solved": 0,
        "ordinary_premature_stops": 0,
        "ordinary_malformed_stops": 0,
        "persistent_surrender_intercepts": 0,
        "ordinary_infra_failures": 0,
        "persistent_infra_failures": 0,
        "total_infra_failures": 0,
        "session_deleted": False,
        "session_delete_fallback_used": False,
        "service_closed": False,
        "solver_closed": False,
        "fw_closed": False,
        "cleanup_errors": cleanup_errors,
        "summary_write_error": None,
        "error": None,
        "gate_passed": False,
    }

    fw: Any = None
    service: Any = None
    solver: GuardedFreeSessionSolver | None = None
    guard: FreeSessionGuard | None = None
    session_name: str | None = None
    marker: str | None = None
    reservation_attempted = False
    reserve_fut: concurrent.futures.Future[Any] | None = None

    try:
        fw = _run_with_deadline(lambda: FireworksClient(api_key=api_key), op_timeout_s, "init_fireworks_client")
        resolved_acct = _run_with_deadline(lambda: getattr(fw, "account_id", None), op_timeout_s, "resolve_account_id")
        if resolved_acct != cfg.account_id:
            raise BillingGuardError(f"Account mismatch: {resolved_acct!r} != {cfg.account_id!r}")

        tok = _run_with_deadline(lambda: load_tokenizer(cfg.tokenizer_model), op_timeout_s, "load_tokenizer")
        renderer = _run_with_deadline(
            lambda: build_renderer(tok, cfg.tokenizer_model, cfg.renderer_name),
            op_timeout_s,
            "build_renderer",
        )

        # Preflight prompt-budget fit check BEFORE reserving ANY remote Fireworks session (closes Astra Pass 4)!
        def _exact_prompt_len(messages: list[dict[str, str]]) -> int:
            prompt = renderer.build_generation_prompt(messages)
            if hasattr(prompt, "length"):
                return int(prompt.length)
            if hasattr(prompt, "to_ints"):
                return len(prompt.to_ints())
            if isinstance(prompt, list):
                return len(prompt)
            raise TypeError(f"Cannot determine exact token length from rendered prompt type {type(prompt).__name__}")

        pre_ord = OrchestrationHarness(grader=active_grader, mode=HarnessMode.ORDINARY, prompt_token_counter=_exact_prompt_len)
        pre_per = OrchestrationHarness(grader=active_grader, mode=HarnessMode.PERSISTENT, prompt_token_counter=_exact_prompt_len)
        for case in active_cases:
            for mode_name, h_chk in (("ordinary", pre_ord), ("persistent", pre_per)):
                p_len = _exact_prompt_len(h_chk._build_initial_messages(case.spec))
                if p_len >= budget.max_tokens:
                    raise ValueError(
                        f"Preflight rejected before session reservation: {mode_name} initial prompt for "
                        f"{case.spec.problem_id!r} requires {p_len} tokens >= max_tokens ({budget.max_tokens})."
                    )

        session_id = f"ts-cosci-g3-{uuid.uuid4().hex[:10]}"
        marker = f"cosci-g3-{run_tag}"
        session_name = f"accounts/{cfg.account_id}/trainingSessions/{session_id}"
        summary["training_session_name"] = session_name

        # Durable pre-reservation persistence (fails before any remote session reservation if IO fails).
        _atomic_write_json(
            out_dir / "session_intent.json",
            {"session_name": session_name, "display_name": marker, "approval_quote": approval_quote.strip()},
        )

        reservation_attempted = True
        reserve_sink: list[concurrent.futures.Future[Any]] = []
        try:
            _run_with_deadline(
                lambda: fw.reserve_training_session(session_id, display_name=marker),
                op_timeout_s,
                "reserve_training_session",
                future_sink=reserve_sink,
            )
        finally:
            if reserve_sink:
                reserve_fut = reserve_sink[0]
        service = _run_with_deadline(
            lambda: FiretitanServiceClient.from_reserved_training_session(
                session_name,
                expected_display_name=marker,
                api_key=api_key,
            ),
            op_timeout_s,
            "open_reserved_training_session",
        )
        actual_session_name = getattr(service, "training_session_name", None) or session_name
        summary["training_session_name"] = actual_session_name

        tc = _run_with_deadline(
            lambda: service.create_lora_training_client(
                base_model=cfg.base_model,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                train_unembed=cfg.train_unembed,
                training_tier="free",
            ),
            op_timeout_s,
            "create_lora_training_client",
        )
        run_id = getattr(tc, "run_id", None)
        client_sid = getattr(tc, "session_id", None)
        summary["run_id"] = run_id
        summary["client_session_id"] = client_sid
        if not run_id or not client_sid:
            raise BillingGuardError(f"Incomplete server identity: run_id={run_id!r}, client_sid={client_sid!r}")

        # Shared fail-closed active-free-session admission probe (closes Astra CRITICAL C1)!
        probe = build_active_free_session_probe(
            cfg=cfg,
            fw=fw,
            service=service,
            tc=tc,
            session_name=actual_session_name,
            run_id=run_id,
            client_session_id=client_sid,
            run_bounded=lambda fn, lbl: _run_with_deadline(fn, min(30.0, op_timeout_s), lbl),
        )

        guard = FreeSessionGuard(
            config=cfg,
            training_session_name=actual_session_name,
            run_id=run_id,
            client_session_id=client_sid,
            session_active_probe=probe,
        )

        b0_res = _run_with_deadline(
            lambda: future_result_once(tc.save_weights_for_sampler("b0"), op_timeout_s),
            op_timeout_s,
            "save_b0",
        )
        b0_path = b0_res.path
        guard.register_sampler_checkpoint("b0", b0_path)
        summary["b0_path"] = b0_path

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

        h_ord = OrchestrationHarness(
            grader=active_grader,
            mode=HarnessMode.ORDINARY,
            prompt_token_counter=solver.count_prompt_tokens,
        )
        h_per = OrchestrationHarness(
            grader=active_grader,
            mode=HarnessMode.PERSISTENT,
            prompt_token_counter=solver.count_prompt_tokens,
        )

        for case in active_cases:
            d_ord = h_ord.solve(spec=case.spec, model=solver, budget=budget)
            d_per = h_per.solve(spec=case.spec, model=solver, budget=budget)

            ord_infra = d_ord.usage.infrastructure_failures > 0 or d_ord.termination_reason == TerminationReason.INFRASTRUCTURE_FAILURE
            per_infra = d_per.usage.infrastructure_failures > 0 or d_per.termination_reason == TerminationReason.INFRASTRUCTURE_FAILURE
            ord_zero = d_ord.termination_reason == TerminationReason.PROMPT_EXCEEDS_BUDGET or d_ord.usage.turns_used == 0
            per_zero = d_per.termination_reason == TerminationReason.PROMPT_EXCEEDS_BUDGET or d_per.usage.turns_used == 0
            pair_valid = not (ord_infra or per_infra or ord_zero or per_zero)

            row = {
                "problem_id": case.spec.problem_id,
                "ground_truth": case.ground_truth,
                "category": case.category,
                "pair_valid": pair_valid,
                "prompt_budget_exceeded": bool(ord_zero or per_zero),
                "ordinary": d_ord.model_dump(mode="json"),
                "persistent": d_per.model_dump(mode="json"),
            }
            rows.append(row)
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())

        summary["completed_problems"] = len(rows)
        summary["valid_problems"] = sum(1 for r in rows if r["pair_valid"])
        summary["invalid_problems"] = sum(1 for r in rows if not r["pair_valid"])
        summary["prompt_budget_exceeded_problems"] = sum(1 for r in rows if r["prompt_budget_exceeded"])
        summary["ordinary_infra_failures"] = sum(r["ordinary"]["usage"]["infrastructure_failures"] for r in rows)
        summary["persistent_infra_failures"] = sum(r["persistent"]["usage"]["infrastructure_failures"] for r in rows)
        summary["total_infra_failures"] = summary["ordinary_infra_failures"] + summary["persistent_infra_failures"]
        summary["ordinary_solved"] = sum(
            1 for r in rows if r["pair_valid"] and r["ordinary"]["status"] == r["ground_truth"]
        )
        summary["persistent_solved"] = sum(
            1 for r in rows if r["pair_valid"] and r["persistent"]["status"] == r["ground_truth"]
        )
        summary["ordinary_premature_stops"] = sum(
            1
            for r in rows
            if r["pair_valid"]
            and r["ordinary"]["status"] == EpistemicStatus.PREMATURE_STOP
            and r["ordinary"]["termination_reason"] == TerminationReason.PREMATURE_SURRENDER
        )
        summary["ordinary_malformed_stops"] = sum(
            1
            for r in rows
            if r["pair_valid"] and r["ordinary"]["termination_reason"] == TerminationReason.MALFORMED_OUTPUT
        )
        summary["persistent_surrender_intercepts"] = sum(
            r["persistent"]["surrender_intercepts"] for r in rows if r["pair_valid"]
        )
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
    finally:
        if guard is not None:
            guard.mark_session_closed()

        reserve_settled = True
        if reserve_fut is not None and not reserve_fut.done():
            try:
                reserve_fut.result(timeout=cleanup_timeout_s)
            except concurrent.futures.TimeoutError:
                reserve_settled = False
                cleanup_errors.append(
                    f"reserve_training_session did not settle within cleanup timeout ({cleanup_timeout_s:.1f}s)."
                )
            except Exception:
                pass

        if solver is not None:
            try:
                _run_with_deadline(
                    lambda: solver.close(timeout_s=cleanup_timeout_s),
                    cleanup_timeout_s + 2.0,
                    "close_solver",
                )
                summary["solver_closed"] = True
            except Exception as exc:
                summary["solver_closed"] = False
                cleanup_errors.append(f"solver.close: {type(exc).__name__}: {redact_secrets(str(exc))}")
        else:
            summary["solver_closed"] = True

        if service is not None:
            target_sname = getattr(service, "training_session_name", None) or session_name
            try:
                _run_with_deadline(lambda: service.delete_training_session(), cleanup_timeout_s, "delete_training_session")
                summary["session_deleted"] = True
            except Exception as svc_exc:
                svc_err = f"{type(svc_exc).__name__}: {redact_secrets(str(svc_exc))}"
                del_rest = getattr(fw, "delete_training_session", None) if fw is not None else None
                if target_sname and callable(del_rest):
                    try:
                        _run_with_deadline(
                            lambda: del_rest(target_sname),
                            cleanup_timeout_s,
                            "delete_training_session_rest_fallback",
                        )
                        summary["session_deleted"] = True
                        summary["session_delete_fallback_used"] = True
                    except Exception as rest_exc:
                        summary["session_deleted"] = False
                        cleanup_errors.append(
                            f"delete_training_session: service={svc_err}; rest_fallback={type(rest_exc).__name__}: {redact_secrets(str(rest_exc))}"
                        )
                else:
                    summary["session_deleted"] = False
                    cleanup_errors.append(f"delete_training_session: {svc_err}")

            try:
                _run_with_deadline(lambda: service.close(), cleanup_timeout_s, "close_service")
                summary["service_closed"] = True
            except Exception as exc:
                summary["service_closed"] = False
                cleanup_errors.append(f"service.close: {type(exc).__name__}: {redact_secrets(str(exc))}")
        else:
            if not reservation_attempted:
                summary["session_deleted"] = True
            elif not reserve_settled:
                summary["session_deleted"] = False
            elif session_name and fw is not None:
                get_sess = getattr(fw, "get_training_session", None)
                del_rest = getattr(fw, "delete_training_session", None)
                can_delete = False
                if callable(get_sess):
                    try:
                        existing = _run_with_deadline(
                            lambda: get_sess(session_name),
                            cleanup_timeout_s,
                            "verify_reserved_session_owner",
                        )
                        if existing is None:
                            summary["session_deleted"] = True
                        elif isinstance(existing, dict) and (existing.get("displayName") or existing.get("display_name")) == marker:
                            can_delete = True
                        else:
                            cleanup_errors.append("Refusing to delete unconfirmed session whose displayName does not match marker.")
                    except Exception as exc:
                        cleanup_errors.append(f"ownership_check: {type(exc).__name__}: {redact_secrets(str(exc))}")
                else:
                    cleanup_errors.append("Cannot verify session ownership without get_training_session.")
                if can_delete and callable(del_rest):
                    try:
                        _run_with_deadline(lambda: del_rest(session_name), cleanup_timeout_s, "delete_reserved_session")
                        summary["session_deleted"] = True
                    except Exception as exc:
                        cleanup_errors.append(f"delete_reserved_session: {type(exc).__name__}: {redact_secrets(str(exc))}")
            summary["service_closed"] = True

        if fw is not None:
            close_fw = getattr(fw, "close", None)
            if callable(close_fw):
                try:
                    _run_with_deadline(lambda: close_fw(), cleanup_timeout_s, "close_fw")
                    summary["fw_closed"] = True
                except Exception as exc:
                    summary["fw_closed"] = False
                    cleanup_errors.append(f"fw.close: {type(exc).__name__}: {redact_secrets(str(exc))}")
            else:
                summary["fw_closed"] = True
        else:
            summary["fw_closed"] = True

        summary["gate_passed"] = (
            summary["error"] is None
            and summary["completed_problems"] == len(active_cases)
            and summary["valid_problems"] == len(active_cases)
            and summary["invalid_problems"] == 0
            and summary["session_deleted"] is True
            and summary["service_closed"] is True
            and summary["solver_closed"] is True
            and summary["fw_closed"] is True
            and len(cleanup_errors) == 0
        )
        try:
            _atomic_write_json(summary_path, summary)
        except Exception as exc:
            summary["summary_write_error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
            summary["gate_passed"] = False

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 3 zero-dollar active-session b0 diagnostic baseline.")
    parser.add_argument("--account-id", default="sunghyuncho")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-wall-clock-s", type=float, default=300.0)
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
        print(
            json.dumps(
                build_gate3_plan(
                    cfg,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    max_wall_clock_s=args.max_wall_clock_s,
                ),
                indent=2,
            )
        )
        return 0

    if not args.approval_quote.strip():
        print("ERROR: --execute requires --approval-quote recording explicit user approval.", file=sys.stderr)
        return 2

    try:
        summary = execute_gate3_baseline(
            cfg,
            args.run_dir,
            args.approval_quote,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            max_wall_clock_s=args.max_wall_clock_s,
        )
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {redact_secrets(str(exc))}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    return 0 if summary.get("gate_passed") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
