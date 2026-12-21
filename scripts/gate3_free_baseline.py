#!/usr/bin/env python3
"""
Gate 3 — Zero-Dollar Active-Session `b0` Baseline & Natural-Stall Diagnostic Runner.

Default mode (`--plan-only` or omitting `--execute`) performs ZERO Fireworks mutations and
prints the resolved plan.
Execution (`--execute --approval-quote "..."`) validates ALL local preflight invariants FIRST
(billing guard, compute budget, TrustedGrader, unique diagnostic seed suite, prompt-budget fit),
then creates a single `training_tier="free"` session on `accounts/fireworks/models/inkling-2-small`,
snapshots the zero-step adapter `b0-<sid>`, and runs matched `ORDINARY` vs `PERSISTENT` harness
diagnostics at $0 while the free run is active—persisting full token-native trajectories,
strict pair-validity accounting, and race-free teardown.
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
    ServiceCloseIncompleteError,
    build_active_free_session_probe,
    cancel_sdk_future,
    close_service_synchronously,
    future_result_once,
    redact_secrets,
    wait_sdk_future_settled,
)
from coscientist.fireworks_solver import GuardedFreeSessionSolver
from coscientist.grader import ProblemSpec, TrustedGrader
from coscientist.harness import HarnessMode, OrchestrationHarness
from coscientist.quarantine import statement_fingerprint


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _run_with_deadline(
    fn: Callable[[], Any],
    timeout_s: float,
    label: str,
    *,
    future_sink: list[tuple[str, concurrent.futures.Future[Any]]] | None = None,
) -> Any:
    """Bound blocking calls and preserve settled TimeoutError messages verbatim (Astra Pass 10 L10.4)."""
    if timeout_s <= 0:
        raise TimeoutError(f"Deadline already expired before {label}.")
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(fn)
    if future_sink is not None:
        future_sink.append((label, fut))
    try:
        done_set, _ = concurrent.futures.wait([fut], timeout=timeout_s)
        if fut not in done_set:
            raise TimeoutError(f"Operation '{label}' exceeded deadline ({timeout_s:.3f}s).")
        return fut.result()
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


def _recompute_row_summary(summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """Recompute all diagnostic counters directly from persisted `rows` (never stale on mid-run errors — Astra Pass 5 M5)."""
    summary["completed_problems"] = len(rows)
    summary["valid_problems"] = sum(1 for r in rows if r["pair_valid"])
    summary["invalid_problems"] = sum(1 for r in rows if not r["pair_valid"])
    summary["prompt_budget_exceeded_problems"] = sum(1 for r in rows if r.get("prompt_budget_exceeded"))
    summary["spec_error_problems"] = sum(1 for r in rows if r.get("spec_error"))
    summary["budget_overrun_problems"] = sum(1 for r in rows if r.get("budget_overrun"))
    summary["ground_truth_contradiction_problems"] = sum(1 for r in rows if r.get("ground_truth_contradiction"))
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
    Performs ALL local preflight checks BEFORE opening any Fireworks client or reserving any session.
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

    # Reject duplicate problem IDs, duplicate target statement fingerprints, mismatched quarantine metadata,
    # AND incomplete quarantine dependency extraction fail-closed BEFORE any remote calls (Astra Pass 5 H7, Pass 8 H8.7 & Pass 9 H9.4)!
    seen_ids: set[str] = set()
    seen_fps: dict[str, str] = {}
    for c in active_cases:
        if c.spec.problem_id in seen_ids:
            raise ValueError(f"Duplicate problem_id {c.spec.problem_id!r} in Gate 3 diagnostic suite.")
        seen_ids.add(c.spec.problem_id)
        if c.ground_truth not in ("PROVED", "DISPROVED"):
            raise ValueError(
                f"Preflight rejected evaluation case {c.spec.problem_id!r}: "
                f"unsupported ground_truth label {c.ground_truth!r} (expected 'PROVED' or 'DISPROVED')."
            )
        if not c.quarantine_item.dependency_extraction_complete:
            raise ValueError(
                f"Preflight rejected evaluation case {c.spec.problem_id!r}: "
                "quarantine_item.dependency_extraction_complete must be True."
            )
        if c.quarantine_item.item_id != c.spec.problem_id:
            raise ValueError(
                f"Preflight rejected evaluation case {c.spec.problem_id!r}: "
                f"quarantine_item.item_id ({c.quarantine_item.item_id!r}) does not match spec.problem_id."
            )
        spec_fp = statement_fingerprint(c.spec.target_statement)
        quarantine_fp = statement_fingerprint(c.quarantine_item.statement)
        if spec_fp != quarantine_fp:
            raise ValueError(
                f"Preflight rejected evaluation case {c.spec.problem_id!r}: "
                "quarantine_item.statement does not match spec.target_statement."
            )
        if spec_fp in seen_fps:
            raise ValueError(
                f"Preflight rejected duplicate equivalent target statement in Gate 3 suite: "
                f"{c.spec.problem_id!r} collides with {seen_fps[spec_fp]!r}."
            )
        seen_fps[spec_fp] = c.spec.problem_id

    active_grader = grader if grader is not None else TrustedGrader()

    # Preflight compile/validate EVERY locked Spec locally AND enforce Lean-kernel de Bruijn Expr
    # equivalence for quarantine metadata and duplicate detection BEFORE reserving any session (Astra Pass 6 H5 & Pass 10 H10.2/H10.3)!
    seen_kernel_fps: dict[str, str] = {}
    for c in active_cases:
        prepared = active_grader.prepare_locked_spec(c.spec, verify_cached_audit=True)
        if prepared.error is not None or prepared.timed_out or prepared.infrastructure_failure or not prepared.target_expr_sha256:
            raise ValueError(
                f"Preflight rejected invalid/uncompilable Spec for {c.spec.problem_id!r}: {prepared.error}"
            )
        if (
            c.quarantine_item.kernel_expr_sha256 is not None
            and c.quarantine_item.kernel_expr_sha256 != prepared.target_expr_sha256
        ):
            raise ValueError(
                f"Preflight rejected evaluation case {c.spec.problem_id!r}: "
                f"supplied quarantine_item.kernel_expr_sha256 ({c.quarantine_item.kernel_expr_sha256!r}) "
                f"does not match kernel-audited Spec.TargetStatement digest ({prepared.target_expr_sha256!r})."
            )
        if c.quarantine_item.statement != c.spec.target_statement:
            q_spec = ProblemSpec(
                problem_id=f"qchk_{c.spec.problem_id}"[:128],
                imports=c.spec.imports,
                prelude_code=c.spec.prelude_code,
                target_statement=c.quarantine_item.statement,
                spec_provenance_reviewed=c.spec.spec_provenance_reviewed,
            )
            q_prep = active_grader.prepare_locked_spec(q_spec, verify_cached_audit=True)
            if q_prep.error is not None or not q_prep.target_expr_sha256 or q_prep.target_expr_sha256 != prepared.target_expr_sha256:
                raise ValueError(
                    f"Preflight rejected evaluation case {c.spec.problem_id!r}: "
                    "Lean-elaborated quarantine_item.statement does not match Spec.TargetStatement."
                )
        if prepared.target_expr_sha256 in seen_kernel_fps:
            raise ValueError(
                f"Preflight rejected duplicate Lean-equivalent target statement in Gate 3 suite: "
                f"{c.spec.problem_id!r} collides with {seen_kernel_fps[prepared.target_expr_sha256]!r} in kernel Expr."
            )
        seen_kernel_fps[prepared.target_expr_sha256] = c.spec.problem_id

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
    in_flight_remote: list[tuple[str, concurrent.futures.Future[Any]]] = []
    active_sdk_futures: list[tuple[str, Any]] = []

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
        "spec_error_problems": 0,
        "budget_overrun_problems": 0,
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
        "session_identity_drift": False,
        "pending_work_before_delete": False,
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
    session_id: str | None = None
    session_name: str | None = None
    marker: str | None = None
    reservation_attempted = False
    service_session_verified = False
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

        # Preflight prompt-budget fit check BEFORE reserving ANY remote Fireworks session (Astra Pass 4)!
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
        # Bound total preflight prompt counting with exact `op_timeout_s` (no 10ms floor — Astra Pass 9 M9.3 & Pass 10 L10.2)!
        if op_timeout_s <= 0:
            raise TimeoutError(f"Invalid non-positive op_timeout_s ({op_timeout_s}).")
        preflight_deadline = time.monotonic() + op_timeout_s
        for case in active_cases:
            for mode_name, h_chk in (("ordinary", pre_ord), ("persistent", pre_per)):
                rem_pre = preflight_deadline - time.monotonic()
                if rem_pre <= 0:
                    raise TimeoutError(
                        f"Preflight prompt counting exceeded op_timeout_s ({op_timeout_s:.3f}s) before session reservation."
                    )
                p_len = _run_with_deadline(
                    lambda h=h_chk, s=case.spec: _exact_prompt_len(h._build_initial_messages(s)),
                    rem_pre,
                    f"preflight_prompt_count_{case.spec.problem_id}_{mode_name}",
                )
                if time.monotonic() > preflight_deadline:
                    raise TimeoutError(
                        f"Preflight prompt counting exceeded op_timeout_s ({op_timeout_s:.3f}s) before session reservation."
                    )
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
        reserve_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
        try:
            _run_with_deadline(
                lambda: fw.reserve_training_session(session_id, display_name=marker),
                op_timeout_s,
                "reserve_training_session",
                future_sink=reserve_sink,
            )
        finally:
            if reserve_sink:
                reserve_fut = reserve_sink[0][1]

        service = _run_with_deadline(
            lambda: FiretitanServiceClient.from_reserved_training_session(
                session_name,
                expected_display_name=marker,
                api_key=api_key,
            ),
            op_timeout_s,
            "open_reserved_training_session",
            future_sink=in_flight_remote,
        )
        # Independently bind reserved session identity (closes Astra Pass 5 H5)!
        bound_sname = getattr(service, "training_session_name", None)
        if bound_sname != session_name:
            raise BillingGuardError(
                f"Reserved session identity mismatch: reserved {session_name!r}, but service bound to {bound_sname!r}."
            )
        service_session_verified = True
        summary["training_session_name"] = bound_sname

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
            future_sink=in_flight_remote,
        )
        if getattr(service, "training_session_name", None) != session_name:
            service_session_verified = False
            raise BillingGuardError(
                f"Session identity drifted after create_lora_training_client: expected {session_name!r}, "
                f"got {getattr(service, 'training_session_name', None)!r}."
            )

        run_id = getattr(tc, "run_id", None)
        client_sid = getattr(tc, "session_id", None)
        summary["run_id"] = run_id
        summary["client_session_id"] = client_sid
        if not run_id or not client_sid:
            raise BillingGuardError(f"Incomplete server identity: run_id={run_id!r}, client_sid={client_sid!r}")

        # Shared fail-closed active-free-session admission probe (Astra C1 & Pass 6 M1: track probe futures!).
        probe = build_active_free_session_probe(
            cfg=cfg,
            fw=fw,
            service=service,
            tc=tc,
            session_name=session_name,
            run_id=run_id,
            client_session_id=client_sid,
            run_bounded=lambda fn, lbl: _run_with_deadline(
                fn, min(30.0, op_timeout_s), lbl, future_sink=in_flight_remote
            ),
        )

        guard = FreeSessionGuard(
            config=cfg,
            training_session_name=session_name,
            run_id=run_id,
            client_session_id=client_sid,
            session_active_probe=probe,
        )

        def _save_b0() -> Any:
            sf = tc.save_weights_for_sampler("b0")
            active_sdk_futures.append(("save_b0", sf))
            try:
                return future_result_once(sf, op_timeout_s)
            except Exception:
                cancel_sdk_future(sf)
                raise

        b0_res = _run_with_deadline(_save_b0, op_timeout_s, "save_b0", future_sink=in_flight_remote)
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
            ord_prompt = d_ord.termination_reason == TerminationReason.PROMPT_EXCEEDS_BUDGET
            per_prompt = d_per.termination_reason == TerminationReason.PROMPT_EXCEEDS_BUDGET
            ord_spec_err = d_ord.termination_reason == TerminationReason.SPEC_ERROR
            per_spec_err = d_per.termination_reason == TerminationReason.SPEC_ERROR
            ord_overrun = bool(d_ord.usage.budget_overrun)
            per_overrun = bool(d_per.usage.budget_overrun)
            ord_zero_turns = (d_ord.usage.turns_used == 0) and not ord_infra and not ord_prompt
            per_zero_turns = (d_per.usage.turns_used == 0) and not per_infra and not per_prompt
            # A kernel-verified verdict directly contradicting the benchmark ground-truth label invalidates the pair (Astra Pass 11 M11.3)!
            label_contradiction = (
                (
                    case.ground_truth == "PROVED"
                    and (d_ord.status == EpistemicStatus.DISPROVED or d_per.status == EpistemicStatus.DISPROVED)
                )
                or (
                    case.ground_truth == "DISPROVED"
                    and (d_ord.status == EpistemicStatus.PROVED or d_per.status == EpistemicStatus.PROVED)
                )
            )

            pair_valid = not (
                ord_infra
                or per_infra
                or ord_prompt
                or per_prompt
                or ord_spec_err
                or per_spec_err
                or ord_overrun
                or per_overrun
                or ord_zero_turns
                or per_zero_turns
                or label_contradiction
            )

            row = {
                "problem_id": case.spec.problem_id,
                "ground_truth": case.ground_truth,
                "category": case.category,
                "pair_valid": pair_valid,
                "prompt_budget_exceeded": bool(ord_prompt or per_prompt),
                "spec_error": bool(ord_spec_err or per_spec_err),
                "budget_overrun": bool(ord_overrun or per_overrun),
                "ground_truth_contradiction": bool(label_contradiction),
                "ordinary": d_ord.model_dump(mode="json"),
                "persistent": d_per.model_dump(mode="json"),
            }
            encoded = json.dumps(row, allow_nan=False)
            with results_path.open("a", encoding="utf-8") as f:
                f.write(encoded + "\n")
                f.flush()
                # Record row as persisted once flushed to results.jsonl so an fsync error does not desync count (Astra Pass 6 L1)!
                rows.append(row)
                os.fsync(f.fileno())
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
    finally:
        # Always compute row counts from persisted `rows` (even on mid-run errors — Astra Pass 5 M5)!
        _recompute_row_summary(summary, rows)

        if guard is not None:
            guard.mark_session_closed()

        teardown_deadline = time.monotonic() + max(0.01, cleanup_timeout_s)
        unsafe_to_delete = False

        # 1. Close solver synchronously with tracked deadline; NEVER delete session if close is still running (Astra Pass 5 H3 & Pass 12 H12.1)!
        if solver is not None:
            close_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
            try:
                _run_with_deadline(
                    lambda: solver.close(timeout_s=cleanup_timeout_s),
                    max(0.02, cleanup_timeout_s + 0.05),
                    "close_solver",
                    future_sink=close_sink,
                )
                summary["solver_closed"] = True
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                summary["solver_closed"] = False
                cleanup_errors.append(f"solver.close: {type(exc).__name__}: {redact_secrets(str(exc))}")
                if (close_sink and not close_sink[0][1].done()) or solver.has_pending_work():
                    unsafe_to_delete = True
                    summary["pending_work_before_delete"] = True
        else:
            summary["solver_closed"] = True

        # 2. Settle reservation, all in-flight remote operations (`create_lora`, `save_b0`), and wrapped SDK futures!
        #    Uses `concurrent.futures.wait()` BEFORE `.result()` so completed futures storing built-in
        #    `TimeoutError` are NEVER misclassified as still-pending (closes Astra Pass 8 H8.5 & H8.6!).
        reserve_settled = True
        if reserve_fut is not None and not reserve_fut.done():
            done_res, _ = concurrent.futures.wait(
                [reserve_fut], timeout=max(0.05, teardown_deadline - time.monotonic())
            )
            if reserve_fut not in done_res:
                reserve_settled = False
                unsafe_to_delete = True
                summary["pending_work_before_delete"] = True
                cleanup_errors.append(
                    f"reserve_training_session did not settle within cleanup timeout ({cleanup_timeout_s:.1f}s)."
                )

        late_service_close_failed = False
        unsettled_service_open = False
        late_services_closed: set[int] = set()
        for lbl, inf_fut in in_flight_remote:
            if not inf_fut.done():
                rem_td = max(0.01, teardown_deadline - time.monotonic())
                done_inf, _ = concurrent.futures.wait([inf_fut], timeout=rem_td)
                if inf_fut not in done_inf:
                    unsafe_to_delete = True
                    summary["pending_work_before_delete"] = True
                    cleanup_errors.append(f"in-flight operation '{lbl}' did not settle before cleanup timeout.")
                    if lbl == "open_reserved_training_session":
                        unsettled_service_open = True

                        def _close_post_teardown_svc(done_f: concurrent.futures.Future[Any]) -> None:
                            if done_f.cancelled():
                                return
                            try:
                                svc_obj = done_f.result()
                            except Exception:
                                return
                            if svc_obj is not None:
                                try:
                                    close_service_synchronously(svc_obj)
                                except Exception:
                                    pass

                        inf_fut.add_done_callback(_close_post_teardown_svc)
                    continue

            try:
                inf_res = inf_fut.result()
            except Exception:
                continue

            if (
                lbl == "open_reserved_training_session"
                and inf_res is not None
                and inf_res is not service
                and id(inf_res) not in late_services_closed
            ):
                late_services_closed.add(id(inf_res))
                close_late_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
                try:
                    _run_with_deadline(
                        lambda s=inf_res: close_service_synchronously(s),
                        max(0.05, teardown_deadline - time.monotonic()),
                        "close_late_service",
                        future_sink=close_late_sink,
                    )
                except Exception as exc:
                    late_service_close_failed = True
                    if isinstance(exc, ServiceCloseIncompleteError) or (
                        close_late_sink and not close_late_sink[0][1].done()
                    ):
                        unsafe_to_delete = True
                        summary["pending_work_before_delete"] = True
                    cleanup_errors.append(
                        f"late_service.close: {type(exc).__name__}: {redact_secrets(str(exc))}"
                    )

        for lbl, sf in active_sdk_futures:
            rem_td = max(0.0, teardown_deadline - time.monotonic())
            if not wait_sdk_future_settled(sf, rem_td):
                unsafe_to_delete = True
                summary["pending_work_before_delete"] = True
                cleanup_errors.append(f"SDK future '{lbl}' did not settle before cleanup timeout.")

        # LIVE reservation identity check RIGHT BEFORE teardown (Astra CRITICAL C1 Pass 6, Pass 7, Pass 8 L8.1 & Pass 9 C9.1)!
        live_service_sname = getattr(service, "training_session_name", None) if service is not None else None
        live_service_sid = getattr(service, "training_session_id", None) if service is not None else None
        if service is not None and session_name is not None and (
            live_service_sname != session_name
            or (session_id is not None and live_service_sid != session_id)
        ):
            service_session_verified = False
            summary["session_identity_drift"] = True
            drift_msg = (
                f"Session identity drifted before teardown: reserved {session_name!r}, "
                f"service currently reports name={live_service_sname!r}, id={live_service_sid!r}."
            )
            cleanup_errors.append(drift_msg)
            if summary["error"] is None:
                summary["error"] = f"BillingGuardError: {drift_msg}"

        if service is not None:
            close_svc_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
            try:
                _run_with_deadline(
                    lambda: close_service_synchronously(service),
                    cleanup_timeout_s,
                    "close_service",
                    future_sink=close_svc_sink,
                )
                summary["service_closed"] = (not late_service_close_failed) and (not unsettled_service_open)
            except Exception as exc:
                if isinstance(exc, ServiceCloseIncompleteError) or (
                    close_svc_sink and not close_svc_sink[0][1].done()
                ):
                    unsafe_to_delete = True
                    summary["pending_work_before_delete"] = True
                summary["service_closed"] = False
                cleanup_errors.append(f"service.close: {type(exc).__name__}: {redact_secrets(str(exc))}")
        else:
            summary["service_closed"] = (not late_service_close_failed) and (not unsettled_service_open)

        # IMMUTABLE DELETION TARGETING (closes Astra Pass 7 CRITICAL C1!):
        # Always delete the immutable `session_name` directly via `fw.delete_training_session(session_name)`,
        # NEVER via `service.delete_training_session()` which re-reads mutable holder state at dispatch time!
        if not reservation_attempted:
            summary["session_deleted"] = True
        elif unsafe_to_delete or not reserve_settled:
            summary["session_deleted"] = False
            cleanup_errors.append(
                "Refusing to delete training session while solver shutdown or remote training operations remain active."
            )
        elif session_name and fw is not None:
            del_rest = getattr(fw, "delete_training_session", None)
            can_delete_reserved = service_session_verified
            if not can_delete_reserved:
                get_sess = getattr(fw, "get_training_session", None)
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
                            can_delete_reserved = True
                        else:
                            cleanup_errors.append("Refusing to delete unconfirmed session whose displayName does not match marker.")
                    except Exception as exc:
                        cleanup_errors.append(f"ownership_check: {type(exc).__name__}: {redact_secrets(str(exc))}")
                else:
                    cleanup_errors.append("Cannot verify session ownership without get_training_session.")
            if can_delete_reserved and callable(del_rest):
                rest_del_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
                try:
                    _run_with_deadline(
                        lambda: del_rest(session_name),
                        cleanup_timeout_s,
                        "delete_reserved_session_immutable",
                        future_sink=rest_del_sink,
                    )
                    summary["session_deleted"] = True
                except Exception as exc:
                    if rest_del_sink and not rest_del_sink[0][1].done():
                        summary["pending_work_before_delete"] = True
                    summary["session_deleted"] = False
                    cleanup_errors.append(
                        f"delete_reserved_session: {type(exc).__name__}: {redact_secrets(str(exc))}"
                    )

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
            and summary.get("ground_truth_contradiction_problems", 0) == 0
            and summary["session_deleted"] is True
            and summary["session_identity_drift"] is False
            and summary["pending_work_before_delete"] is False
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

    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary.get("gate_passed") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
