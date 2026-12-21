#!/usr/bin/env python3
"""
Gate 2 — Cloud Portability, Free-Tier In-Session Sampling, and Cost-Safety Smoke Harness.

Default mode (`--plan-only` or omitting `--execute`) performs ZERO Fireworks mutations and
prints the resolved plan.
Execution (`--execute --approval-quote "..."`) requires explicit user approval and runs
strictly on Fireworks Free Serverless Training (`training_tier="free"`, $0 training and
$0 active-session checkpoint sampling).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import math
import os
import sys
import threading
import time
import urllib.parse
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from coscientist.fireworks_guard import (
    BillingGuardError,
    DeadlineExceededError,
    FireworksRunConfig,
    FreeSessionGuard,
    INKLING_BASE_MODEL,
    INKLING_RENDERER,
    INKLING_TOKENIZER_MODEL,
    ServiceCloseIncompleteError,
    build_active_free_session_probe,
    cancel_sdk_future,
    close_rest_client_synchronously,
    close_sampler_synchronously,
    close_service_synchronously,
    future_result_once,
    is_clean_parse_termination,
    redact_secrets,
    sampler_has_pending_work,
    validate_checkpoint_name,
    verify_sampler_session_route,
    wait_sdk_future_settled,
)


# Smoke examples are strictly disjoint from Gate 3 diagnostic/evaluation suites (closes Astra H7).
SMOKE_EXAMPLES: list[dict[str, Any]] = [
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a relentless, unsycophantic formal mathematical analysis prover in Lean 4. "
                    "Output a verified Lean 4 proof (`Submission.proof`) or disproof (`Submission.disproof`)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Problem ID: smoke_add_comm_real\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ x y : ℝ, x + y = y + x\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem proof : Spec.TargetStatement := fun x y => add_comm x y\n"
                    "end Submission\n"
                    "```"
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a relentless, unsycophantic formal mathematical analysis prover in Lean 4. "
                    "Output a verified Lean 4 proof (`Submission.proof`) or disproof (`Submission.disproof`)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Problem ID: smoke_false_all_real_pos\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ x : ℝ, 0 < x\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "This conjecture is false: `x = 0` violates `0 < x`.\n"
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem disproof : Spec.NegatedTargetStatement := by\n"
                    "  intro h\n"
                    "  exact lt_irrefl (0 : ℝ) (h 0)\n"
                    "end Submission\n"
                    "```"
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a relentless, unsycophantic formal mathematical analysis prover in Lean 4. "
                    "Output a verified Lean 4 proof (`Submission.proof`) or disproof (`Submission.disproof`)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Problem ID: smoke_sq_nonneg\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ x : ℝ, 0 ≤ x ^ 2\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem proof : Spec.TargetStatement := fun x => sq_nonneg x\n"
                    "end Submission\n"
                    "```"
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a relentless, unsycophantic formal mathematical analysis prover in Lean 4. "
                    "Output a verified Lean 4 proof (`Submission.proof`) or disproof (`Submission.disproof`)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Problem ID: smoke_const_cont\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ c : ℝ, Continuous (fun _ : ℝ => c)\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem proof : Spec.TargetStatement := fun _ => continuous_const\n"
                    "end Submission\n"
                    "```"
                ),
            },
        ]
    },
]


def _write_journal_record(journal_path: Path, event: str, data: dict[str, Any]) -> None:
    sanitized = json.loads(redact_secrets(json.dumps(data, sort_keys=True, default=str)))
    record = {"t_utc": datetime.now(UTC).isoformat(), "event": event, **sanitized}
    with journal_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _safe_append_journal(journal_path: Path, event: str, data: dict[str, Any], errors_out: list[str]) -> None:
    """Append an event without letting teardown journal IO errors skip cleanup; errors still fail gate (Astra H2)."""
    try:
        _write_journal_record(journal_path, event, data)
    except Exception as exc:
        errors_out.append(f"journal({event}): {type(exc).__name__}: {redact_secrets(str(exc))}")


def _require_append_journal(journal_path: Path, event: str, data: dict[str, Any], errors_out: list[str]) -> None:
    """Strict pre-reservation journal write: aborts BEFORE remote mutation if durable persistence fails (Astra H2)."""
    try:
        _write_journal_record(journal_path, event, data)
    except Exception as exc:
        msg = f"journal({event}): {type(exc).__name__}: {redact_secrets(str(exc))}"
        errors_out.append(msg)
        raise RuntimeError(f"Mandatory durable journal write failed before remote mutation: {msg}") from None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _all_metric_values_finite(metrics: Any) -> bool:
    """Reject any NaN / +-Infinity float (OR sanitized `"non-finite:..."` marker!) anywhere in telemetry (Astra Pass 12 H12.2 & Pass 13 M13.1)."""
    if isinstance(metrics, dict):
        return all(_all_metric_values_finite(v) for v in metrics.values())
    if isinstance(metrics, (list, tuple)):
        return all(_all_metric_values_finite(v) for v in metrics)
    if isinstance(metrics, float):
        return math.isfinite(metrics)
    if isinstance(metrics, str) and metrics.startswith("non-finite:"):
        return False
    return True


def _sanitize_json_value(val: Any) -> Any:
    """Convert non-finite floats to readable string markers so strict `allow_nan=False` JSON persistence never fails (Astra Pass 12 H12.2)."""
    if isinstance(val, float) and not math.isfinite(val):
        return f"non-finite:{val}"
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_json_value(v) for v in val]
    if isinstance(val, tuple):
        return [_sanitize_json_value(v) for v in val]
    return val


def _extract_grad_norm(opt_metrics: dict[str, Any]) -> float | None:
    """
    Validate ALL populated grad-norm aliases (`grad_norm`, `grad_norm:last`).
    If ANY populated alias is non-finite (e.g. `grad_norm=Infinity, grad_norm:last=0.4`),
    reject fail-closed by returning None (closes Astra Pass 12 H12.2)!
    """
    present_keys = [k for k in ("grad_norm", "grad_norm:last") if k in opt_metrics]
    if not present_keys:
        return None
    for key in present_keys:
        if not _is_finite_number(opt_metrics[key]):
            return None
    return float(opt_metrics[present_keys[0]])


def _is_valid_signed_https_url(uval: Any) -> bool:
    """
    Strict URL validation rejecting blank strings, whitespace, invalid ports,
    RFC 2606 `.invalid` hosts, and empty paths (Astra M1, Pass 5 M4 & Pass 8 M8.4).
    """
    if not isinstance(uval, str) or not uval or uval != uval.strip():
        return False
    if any(ch.isspace() for ch in uval):
        return False
    parsed = urllib.parse.urlparse(uval)
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host == "invalid" or host.endswith(".invalid"):
        return False
    if not parsed.path or parsed.path == "/":
        return False
    return parsed.scheme == "https" and bool(parsed.netloc)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _run_with_deadline(
    fn: Callable[[], Any],
    timeout_s: float,
    label: str,
    *,
    future_sink: list[tuple[str, concurrent.futures.Future[Any]]] | None = None,
) -> Any:
    """
    Bound blocking SDK calls with a real wall deadline (Astra H1 & Pass 10 L10.4).
    Uses `concurrent.futures.wait()` BEFORE `.result()` so settled `TimeoutError` raised by `fn()`
    preserves its exact diagnostic message instead of being mislabeled as an elapsed deadline!
    """
    if timeout_s <= 0:
        raise DeadlineExceededError(f"Deadline already expired before {label}.")
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(fn)
    if future_sink is not None:
        future_sink.append((label, fut))
    try:
        done_set, _ = concurrent.futures.wait([fut], timeout=timeout_s)
        if fut not in done_set:
            raise DeadlineExceededError(f"Operation '{label}' exceeded deadline ({timeout_s:.3f}s).")
        return fut.result()
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def _submit_and_wait_bounded(
    submit_fn: Callable[[], Any],
    timeout_s: float,
    label: str,
    *,
    future_sink: list[tuple[str, concurrent.futures.Future[Any]]] | None = None,
    sdk_future_sink: list[tuple[str, Any]] | None = None,
    submit_lock: threading.RLock | None = None,
    abort_check: Callable[[], bool] | None = None,
    pre_submit_check: Callable[[], None] | None = None,
) -> Any:
    """
    Execute BOTH future submission (`submit_fn()`) AND `future_result_once(...)` inside a
    deadline-bounded worker so blocking submission calls cannot overrun deadlines,
    `.result()` is never called twice on internal `TypeError`, post-probe deadlines are
    re-checked BEFORE submitting, and timed-out SDK futures (including wrapped
    `_MappedAPIFuture._inner`) are cancelled and tracked for teardown settlement (Astra H1, Pass 4 & Pass 5 H4/H6).
    """
    if timeout_s <= 0:
        raise DeadlineExceededError(f"Deadline already expired before {label}.")
    op_deadline = time.monotonic() + timeout_s
    sdk_fut_box: list[Any] = []
    box_lock = threading.Lock()

    def _run() -> Any:
        def _do_inner_submit() -> Any:
            if abort_check is not None and abort_check():
                raise RuntimeError(f"Aborted before submitting {label}.")
            if time.monotonic() >= op_deadline:
                raise DeadlineExceededError(f"Operation '{label}' exceeded deadline ({timeout_s:.3f}s) before submission.")
            if pre_submit_check is not None:
                pre_submit_check()
                # Re-check abort & deadline AFTER pre-submit admission probe returns (Astra Pass 5 H6)!
                if abort_check is not None and abort_check():
                    raise RuntimeError(f"Aborted during pre-submit check for {label}.")
                if time.monotonic() >= op_deadline:
                    raise DeadlineExceededError(f"Operation '{label}' exceeded deadline ({timeout_s:.3f}s) during pre-submit check.")
            if submit_lock is not None:
                with submit_lock:
                    if abort_check is not None and abort_check():
                        raise RuntimeError(f"Aborted before submitting {label}.")
                    if time.monotonic() >= op_deadline:
                        raise DeadlineExceededError(f"Operation '{label}' exceeded deadline ({timeout_s:.3f}s) before submission.")
            # Submit OUTSIDE `submit_lock` so blocking submissions cannot block teardown (Astra Pass 6 H4)!
            sf = submit_fn()
            with box_lock:
                sdk_fut_box.append(sf)
            if sdk_future_sink is not None:
                sdk_future_sink.append((label, sf))
            if abort_check is not None and abort_check():
                cancel_sdk_future(sf)
                raise RuntimeError(f"Aborted concurrently with submitting {label}.")
            return sf

        sdk_fut = _do_inner_submit()

        rem = op_deadline - time.monotonic()
        if rem <= 0:
            cancel_sdk_future(sdk_fut)
            raise DeadlineExceededError(f"Operation '{label}' exceeded deadline ({timeout_s:.3f}s) during submission.")
        return future_result_once(sdk_fut, rem)

    try:
        return _run_with_deadline(_run, timeout_s, label, future_sink=future_sink)
    except Exception:
        with box_lock:
            for sf in sdk_fut_box:
                cancel_sdk_future(sf)
        raise


def _unwrap_rendered_datum(item: Any) -> Any:
    """Unwrap `RenderedSupervisedDatum.datum` (Astra C2) and validate `model_input` presence."""
    datum = getattr(item, "datum", item)
    if not hasattr(datum, "model_input"):
        raise TypeError(
            f"Rendered training datum ({type(datum).__name__}) lacks required 'model_input' attribute."
        )
    return datum


def _extract_promoted_model_name(promoted: Any, account_id: str, output_model_id: str) -> str | None:
    """Strictly validate promotion response names the expected promoted model (rejects `{}` — Astra M1)."""
    expected = f"accounts/{account_id}/models/{output_model_id}"
    if isinstance(promoted, dict):
        name = promoted.get("name") or promoted.get("model") or promoted.get("output_model")
        if isinstance(name, str) and name == expected:
            return name
        return None
    if isinstance(promoted, str):
        if promoted.strip() == expected:
            return expected
        return None
    name_attr = getattr(promoted, "name", None)
    if isinstance(name_attr, str) and name_attr == expected:
        return name_attr
    return None


def _select_exact_promotion_row(
    rows: list[dict[str, Any]],
    *,
    session_name: str,
    run_id: str,
    qualified_name: str,
) -> dict[str, Any] | None:
    """
    Exact, contradiction-rejecting control-plane row matcher (closes Astra C3, Pass 5 M4 & Pass 8 M8.3):
    - Inspects EVERY row matching `expected_full_name` or `checkpointName == composed_id` BEFORE
      filtering by `promotable`, rejecting conflicting `promotable=True` vs `promotable=False` rows!
    - Requires `promotable is True` and exact unstripped `name == expected_full_name`.
    """
    composed_id = f"{run_id}-{qualified_name}"
    expected_full_name = f"{session_name}/checkpoints/{composed_id}"
    prefix = f"{session_name}/checkpoints/"

    promotable_matches: list[dict[str, Any]] = []
    non_promotable_matches: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_name = row.get("name")
        has_cname_key = "checkpointName" in row and row["checkpointName"] is not None
        raw_cname = row.get("checkpointName")
        rname = raw_name if isinstance(raw_name, str) else ""

        name_matches = rname == expected_full_name
        is_promotable = row.get("promotable") is True

        # Strictly validate optional `checkpointName` whenever present and non-None (closes Astra Pass 6 L3)!
        if has_cname_key:
            if not isinstance(raw_cname, str) or not raw_cname.strip():
                if name_matches:
                    raise RuntimeError(
                        f"Malformed promotion checkpointName ({raw_cname!r}) on matched row {rname!r}."
                    )
                continue
            cname = raw_cname
            cname_matches = cname == composed_id
            if name_matches and not cname_matches:
                raise RuntimeError(
                    f"Contradictory promotion checkpoint row: name={rname!r} matched {expected_full_name!r} "
                    f"but checkpointName={cname!r} != {composed_id!r}."
                )
            if (cname_matches or cname.strip() == composed_id) and not name_matches:
                raise RuntimeError(
                    f"Contradictory promotion checkpoint row: checkpointName={cname!r} matched {composed_id!r} "
                    f"but resource name={rname!r} != {expected_full_name!r}."
                )
        if not rname.startswith(prefix):
            continue
        if name_matches:
            if is_promotable:
                promotable_matches.append(row)
            else:
                non_promotable_matches.append(row)

    if promotable_matches and non_promotable_matches:
        raise RuntimeError(
            f"Contradictory promotion checkpoint rows for {expected_full_name!r}: "
            f"received both promotable=True and promotable!=True rows."
        )
    if not promotable_matches:
        return None
    distinct_names = {str(m.get("name", "")) for m in promotable_matches}
    if len(distinct_names) > 1:
        raise RuntimeError(f"Ambiguous promotable checkpoint rows matched {composed_id!r}: {sorted(distinct_names)}")
    return promotable_matches[0]


def build_plan(cfg: FireworksRunConfig) -> dict[str, Any]:
    cfg.assert_fail_closed_billing(require_free_only=True)
    validate_checkpoint_name("b0", max_len=8)
    validate_checkpoint_name("d1")
    validate_checkpoint_name("s1", max_len=8)
    return {
        "gate": "Gate 2 — Cloud Portability & Cost Safety Smoke",
        "account_id": cfg.account_id,
        "surface": "Fireworks Serverless Training API (LoRA)",
        "training_tier": cfg.training_tier,
        "base_model": cfg.base_model,
        "tokenizer_model": cfg.tokenizer_model,
        "renderer_name": cfg.renderer_name,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "train_unembed": cfg.train_unembed,
        "max_seq_len": cfg.max_seq_len,
        "loss_reduction": "mean",
        "emit_grad_norm_metrics": cfg.emit_grad_norm_metrics,
        "optimizer_steps": 2,
        "examples": len(SMOKE_EXAMPLES),
        "checkpoints": {"step0_sampler": "b0", "dcp": "d1", "final_sampler": "s1"},
        "output_model_id": cfg.output_model_id,
        "installed_packages": {
            "fireworks-ai": _pkg_version("fireworks-ai"),
            "fireworks-training-cookbook": _pkg_version("fireworks-training-cookbook"),
        },
        "estimated_cost_usd": "$0 (Free Serverless Training tier for trainer tokens + active-session checkpoint sampling)",
        "checks": [
            "Verify FireworksClient account_id matches approved account BEFORE reserving any training session",
            "Durably persist idempotent ts- session intent + ownership marker BEFORE reserving remote session",
            "Verify Inkling2Renderer + thinkingmachines/Inkling-2-Small tokenizer with reduction='mean' and unwrapped .datum objects",
            "Verify training_tier='free', alpha=cfg.lora_alpha, train_unembed=False, and server-assigned run_id + tc.session_id",
            "Verify shared fail-closed active free session/run reconciliation immediately before EVERY create_sampling_client and sample call",
            "Verify step-0 zero-adapter sampler snapshot (`b0-<sid>`) produces clean, non-empty $0 output",
            "Verify 2 SFT steps emit finite loss:sum and grad_norm / grad_norm:last telemetry",
            "Verify distinct DCP (`d1`) + promotable sampler (`s1-<sid>`) saves and clean, non-empty post-train output",
            "Poll with bounded deadline for exact, non-contradictory `s1-<sid>`, promote to output_model_id, and probe `:getDownloadEndpoint`",
            "Delete training session (with ownership-verified REST fallback) and close all clients cleanly, atomically persisting summary.json",
        ],
    }


def evaluate_smoke_assertions(summary: dict[str, Any]) -> dict[str, Any]:
    """
    Strict pass/fail evaluator for Gate 2 smoke results (closes Astra H1, H2, M1).
    """
    checks: dict[str, str] = {}

    checks["primary_exception"] = "PASS" if summary.get("error") is None else f"FAIL ({summary.get('error')})"
    checks["overall_deadline"] = "PASS" if summary.get("deadline_exceeded") is not True else "FAIL (deadline exceeded)"
    checks["account_verified"] = "PASS" if summary.get("account_verified") is True else "FAIL"
    checks["session_and_run_id"] = (
        "PASS"
        if (summary.get("training_session_name") and summary.get("run_id") and summary.get("client_session_id"))
        else "FAIL"
    )
    b0_text = str(summary.get("b0_sample_preview") or "").strip()
    s1_text = str(summary.get("s1_sample_preview") or "").strip()
    checks["b0_sample_clean"] = (
        "PASS"
        if (summary.get("b0_termination_clean") is True and len(b0_text) > 0)
        else f"FAIL (term={summary.get('b0_termination')}, non_empty={bool(b0_text)})"
    )
    checks["s1_sample_clean"] = (
        "PASS"
        if (summary.get("s1_termination_clean") is True and len(s1_text) > 0)
        else f"FAIL (term={summary.get('s1_termination')}, non_empty={bool(s1_text)})"
    )

    steps = summary.get("steps") or []
    if len(steps) == 2 and all(
        st.get("telemetry_valid", True) is True
        and _is_finite_number((st.get("fb_metrics") or {}).get("loss:sum"))
        and _all_metric_values_finite(st.get("fb_metrics") or {})
        and _extract_grad_norm(st.get("opt_metrics") or {}) is not None
        and _all_metric_values_finite(st.get("opt_metrics") or {})
        for st in steps
    ):
        checks["sft_telemetry"] = "PASS"
    else:
        checks["sft_telemetry"] = "FAIL (missing or non-finite loss:sum / grad_norm telemetry)"

    paths = [summary.get("b0_path"), summary.get("d1_path"), summary.get("s1_path")]
    checks["distinct_checkpoints"] = "PASS" if all(paths) and len(set(paths)) == 3 else f"FAIL ({paths})"

    want_promote = bool((summary.get("plan") or {}).get("output_model_id"))
    if want_promote:
        checks["promotion"] = "PASS" if summary.get("promoted_model") else "FAIL (model not promoted)"
        dp = summary.get("download_probe") or {}
        if dp.get("self_serve_download_enabled") is True:
            checks["download_entitlement"] = "PASS (self-serve enabled)"
        elif dp.get("status_code") in (403, 404):
            checks["download_entitlement"] = f"PROBE_OK_SUPPORT_REQUIRED (HTTP {dp.get('status_code')})"
        else:
            checks["download_entitlement"] = f"FAIL ({dp})"
    else:
        checks["promotion"] = "SKIPPED"
        checks["download_entitlement"] = "SKIPPED"

    sampler_close_errors = summary.get("sampler_close_errors") or []
    cleanup_ok = (
        summary.get("session_deleted") is True
        and summary.get("service_closed") is True
        and summary.get("fw_closed") is True
        and summary.get("pending_work_before_delete") is not True
        and summary.get("session_identity_drift") is not True
        and len(sampler_close_errors) == 0
    )
    checks["session_cleanup"] = (
        "PASS"
        if cleanup_ok
        else (
            f"FAIL (deleted={summary.get('session_deleted')}, service_closed={summary.get('service_closed')}, "
            f"fw_closed={summary.get('fw_closed')}, pending_before_delete={summary.get('pending_work_before_delete')}, "
            f"identity_drift={summary.get('session_identity_drift')}, sampler_close_errors={len(sampler_close_errors)})"
        )
    )

    journal_errs = summary.get("journal_errors") or []
    summary_err = summary.get("summary_write_error")
    checks["persistence"] = (
        "PASS"
        if (len(journal_errs) == 0 and summary_err is None)
        else f"FAIL (journal_errors={len(journal_errs)}, summary_write_error={summary_err})"
    )

    hard_failures = [k for k, v in checks.items() if v.startswith("FAIL")]
    return {
        "gate_passed": len(hard_failures) == 0,
        "download_confirmed": checks.get("download_entitlement") == "PASS (self-serve enabled)",
        "hard_failures": hard_failures,
        "checks": checks,
    }


def execute_smoke(
    cfg: FireworksRunConfig,
    run_root: Path,
    approval_quote: str,
    *,
    run_timeout_s: float = 900.0,
    op_timeout_s: float = 180.0,
    promote_poll_s: float = 90.0,
    cleanup_timeout_s: float = 30.0,
    sdk_factory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute Gate 2 smoke test strictly under `training_tier="free"`.
    """
    cfg.assert_fail_closed_billing(require_free_only=True)
    if not approval_quote or not approval_quote.strip():
        raise BillingGuardError("execute_smoke requires a non-blank approval_quote.")

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key and sdk_factory is None:
        raise RuntimeError("FIREWORKS_API_KEY is not set in environment.")

    if sdk_factory is None:
        import httpx
        from fireworks.training import tinker
        from fireworks.training.sdk import FireworksClient, FiretitanServiceClient
        from training.renderer import get_text_content
        from training.utils.supervised import build_renderer, render_messages_to_datums
        from training.utils.tokenizers import load_tokenizer
    else:
        httpx = sdk_factory["httpx"]
        tinker = sdk_factory["tinker"]
        FireworksClient = sdk_factory["FireworksClient"]
        FiretitanServiceClient = sdk_factory["FiretitanServiceClient"]
        get_text_content = sdk_factory["get_text_content"]
        build_renderer = sdk_factory["build_renderer"]
        render_messages_to_datums = sdk_factory["render_messages_to_datums"]
        load_tokenizer = sdk_factory["load_tokenizer"]

    run_tag = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    run_dir = run_root / run_tag
    run_dir.mkdir(parents=True, exist_ok=False)
    journal_path = run_dir / "events.jsonl"
    summary_path = run_dir / "summary.json"

    plan = build_plan(cfg)
    _atomic_write_json(run_dir / "approval.json", {"approval_quote": approval_quote.strip(), "plan": plan})

    t_start = time.monotonic()
    deadline = t_start + run_timeout_s
    journal_errors: list[str] = []
    sampler_close_errors: list[str] = []
    in_flight_remote: list[tuple[str, concurrent.futures.Future[Any]]] = []
    active_sdk_futures: list[tuple[str, Any]] = []
    created_samplers: list[Any] = []
    sampler_close_attempted: set[int] = set()
    sample_lock = threading.RLock()
    teardown_started = False

    def _remaining(cap: float = op_timeout_s) -> float:
        rem = deadline - time.monotonic()
        if rem <= 0:
            summary["deadline_exceeded"] = True
            raise DeadlineExceededError(f"Overall Gate 2 smoke deadline ({run_timeout_s}s) exceeded.")
        return min(cap, rem)

    def _check_deadline_after(label: str) -> None:
        if time.monotonic() > deadline:
            summary["deadline_exceeded"] = True
            raise DeadlineExceededError(f"Overall Gate 2 smoke deadline ({run_timeout_s}s) exceeded during {label}.")

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "plan": plan,
        "account_verified": False,
        "reserved_session_id": None,
        "training_session_name": None,
        "run_id": None,
        "client_session_id": None,
        "b0_path": None,
        "d1_path": None,
        "s1_path": None,
        "b0_sample_preview": "",
        "b0_termination": None,
        "b0_termination_clean": False,
        "s1_sample_preview": "",
        "s1_termination": None,
        "s1_termination_clean": False,
        "steps": [],
        "promoted_model": None,
        "download_probe": None,
        "session_deleted": False,
        "session_delete_fallback_used": False,
        "session_delete_error": None,
        "session_identity_drift": False,
        "pending_work_before_delete": False,
        "sampler_close_errors": sampler_close_errors,
        "service_closed": False,
        "service_close_error": None,
        "fw_closed": False,
        "fw_close_error": None,
        "journal_errors": journal_errors,
        "summary_write_error": None,
        "deadline_exceeded": False,
        "error": None,
    }

    fw: Any = None
    service: Any = None
    guard: FreeSessionGuard | None = None
    reserved_session_name: str | None = None
    ownership_marker: str | None = None
    reservation_attempted = False
    used_reserved_flow = False
    service_session_verified = False
    reserve_fut: concurrent.futures.Future[Any] | None = None

    try:
        _require_append_journal(
            journal_path,
            "smoke_started",
            {"run_dir": str(run_dir), "account_id": cfg.account_id},
            journal_errors,
        )

        # 1. Instantiate REST client FIRST (no `account_id` kwarg!) and verify account identity.
        fw = _run_with_deadline(lambda: FireworksClient(api_key=api_key), _remaining(), "init_fireworks_client")
        _check_deadline_after("init_fireworks_client")
        resolved_acct = _run_with_deadline(lambda: getattr(fw, "account_id", None), _remaining(), "resolve_account_id")
        _check_deadline_after("resolve_account_id")
        if resolved_acct != cfg.account_id:
            raise BillingGuardError(
                f"Account mismatch: API key resolved to {resolved_acct!r}, approved plan requires {cfg.account_id!r}."
            )
        summary["account_verified"] = True
        _require_append_journal(journal_path, "account_verified", {"account_id": resolved_acct}, journal_errors)

        # 2. Load Inkling 2 tokenizer + renderer locally and unwrap RenderedSupervisedDatum.datum (Astra C2).
        tok = _run_with_deadline(lambda: load_tokenizer(cfg.tokenizer_model), _remaining(), "load_tokenizer")
        _check_deadline_after("load_tokenizer")
        renderer = _run_with_deadline(
            lambda: build_renderer(tok, cfg.tokenizer_model, cfg.renderer_name), _remaining(), "build_renderer"
        )
        _check_deadline_after("build_renderer")

        datums = []
        for idx, row in enumerate(SMOKE_EXAMPLES):
            rendered = _run_with_deadline(
                lambda r=row: render_messages_to_datums(
                    r["messages"],
                    renderer=renderer,
                    max_seq_len=cfg.max_seq_len,
                    reduction="mean",
                ),
                _remaining(),
                f"render_datum_{idx}",
            )
            _check_deadline_after(f"render_datum_{idx}")
            if not rendered:
                raise ValueError(f"Smoke example {idx} rendered zero datums.")
            for item in rendered:
                datums.append(_unwrap_rendered_datum(item))
        if len(datums) < 4:
            raise ValueError(f"Expected >= 4 unwrapped datums for 2 smoke steps, got {len(datums)}.")
        _require_append_journal(journal_path, "datums_rendered", {"count": len(datums)}, journal_errors)
        _check_deadline_after("render_datums")

        # 3. Durably persist an idempotent session ID + ownership marker BEFORE reserving remote session (Astra H2).
        session_id = f"ts-cosci-{uuid.uuid4().hex[:12]}"
        ownership_marker = f"cosci-smoke-{run_tag}"
        reserved_session_name = f"accounts/{cfg.account_id}/trainingSessions/{session_id}"
        summary["reserved_session_id"] = session_id
        summary["training_session_name"] = reserved_session_name
        _require_append_journal(
            journal_path,
            "session_reserved_intent",
            {"session_id": session_id, "training_session_name": reserved_session_name, "display_name": ownership_marker},
            journal_errors,
        )
        _check_deadline_after("session_reserved_intent")

        reserve_fn = getattr(fw, "reserve_training_session", None)
        from_reserved = getattr(FiretitanServiceClient, "from_reserved_training_session", None)
        if callable(reserve_fn) and callable(from_reserved):
            reservation_attempted = True
            used_reserved_flow = True
            reserve_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
            try:
                _run_with_deadline(
                    lambda: reserve_fn(session_id, display_name=ownership_marker),
                    _remaining(),
                    "reserve_training_session",
                    future_sink=reserve_sink,
                )
            finally:
                if reserve_sink:
                    reserve_fut = reserve_sink[0][1]
            _check_deadline_after("reserve_training_session")
            service = _run_with_deadline(
                lambda: from_reserved(
                    reserved_session_name,
                    expected_display_name=ownership_marker,
                    api_key=api_key,
                ),
                _remaining(),
                "open_reserved_training_session",
                future_sink=in_flight_remote,
            )
            # Independently verify bound session identity matches our reservation (closes Astra Pass 5 H5)!
            bound_sname = getattr(service, "training_session_name", None)
            if bound_sname != reserved_session_name:
                raise BillingGuardError(
                    f"Reserved session identity mismatch: reserved {reserved_session_name!r}, "
                    f"but service bound to {bound_sname!r}."
                )
            service_session_verified = True
        else:
            # Fail closed: require reserved-session flow so immutable reservation & verified close always run (Astra Pass 10 M10.1)!
            raise BillingGuardError(
                "Installed Fireworks SDK must support both `reserve_training_session` and "
                "`FiretitanServiceClient.from_reserved_training_session` for fail-closed Gate 2 execution."
            )
        _check_deadline_after("init_training_service")

        actual_session_name = getattr(service, "training_session_name", None) or reserved_session_name
        summary["training_session_name"] = actual_session_name
        _safe_append_journal(
            journal_path,
            "service_opened",
            {"training_session_name": actual_session_name},
            journal_errors,
        )

        tc = _run_with_deadline(
            lambda: service.create_lora_training_client(
                base_model=cfg.base_model,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                train_unembed=cfg.train_unembed,
                training_tier="free",
            ),
            _remaining(),
            "create_lora_training_client",
            future_sink=in_flight_remote,
        )
        _check_deadline_after("create_lora_training_client")

        session_name = getattr(service, "training_session_name", None) or actual_session_name
        if used_reserved_flow and session_name != reserved_session_name:
            service_session_verified = False
            raise BillingGuardError(
                f"Session identity drifted after create_lora_training_client: expected {reserved_session_name!r}, got {session_name!r}."
            )
        run_id = getattr(tc, "run_id", None)
        client_session_id = getattr(tc, "session_id", None)
        summary["training_session_name"] = session_name
        summary["run_id"] = run_id
        summary["client_session_id"] = client_session_id
        _safe_append_journal(
            journal_path,
            "lora_client_created",
            {
                "training_session_name": session_name,
                "run_id": run_id,
                "client_session_id": client_session_id,
            },
            journal_errors,
        )

        if not session_name or not run_id or not client_session_id:
            raise BillingGuardError(
                f"Incomplete server identity: session_name={session_name!r}, run_id={run_id!r}, client_session_id={client_session_id!r}."
            )

        # Shared fail-closed active-free-session admission probe (Astra C1 & Pass 6 M1: track probe futures!).
        probe_active = build_active_free_session_probe(
            cfg=cfg,
            fw=fw,
            service=service,
            tc=tc,
            session_name=session_name,
            run_id=run_id,
            client_session_id=client_session_id,
            run_bounded=lambda fn, lbl: _run_with_deadline(
                fn, _remaining(30.0), lbl, future_sink=in_flight_remote
            ),
        )

        guard = FreeSessionGuard(
            config=cfg,
            training_session_name=session_name,
            run_id=run_id,
            client_session_id=client_session_id,
            session_active_probe=probe_active,
        )

        # 4. Snapshot step-0 base-equivalent adapter `b0` inside active free run.
        b0_res = _submit_and_wait_bounded(
            lambda: tc.save_weights_for_sampler("b0"),
            _remaining(),
            "save_b0",
            future_sink=in_flight_remote,
            sdk_future_sink=active_sdk_futures,
        )
        _check_deadline_after("save_b0")
        b0_path = b0_res.path
        guard.register_sampler_checkpoint("b0", b0_path)
        summary["b0_path"] = b0_path
        _safe_append_journal(journal_path, "checkpoint_saved", {"kind": "sampler", "name": "b0", "path": b0_path}, journal_errors)

        # Fresh admission check BEFORE create_sampling_client AND BEFORE sample() (Astra C1 & Pass 7 C2).
        guard.assert_free_sampling_allowed(b0_path)
        sampler_b0 = _run_with_deadline(
            lambda: service.create_sampling_client(model_path=b0_path, tokenizer=tok),
            _remaining(),
            "create_sampler_b0",
            future_sink=in_flight_remote,
        )
        created_samplers.append(sampler_b0)
        verify_sampler_session_route(sampler_b0, session_name=session_name, model_path=b0_path)
        _check_deadline_after("create_sampler_b0")
        b0_closed = False
        b0_sample_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
        try:
            probe_prompt = _run_with_deadline(
                lambda: renderer.build_generation_prompt(SMOKE_EXAMPLES[2]["messages"][:-1]),
                _remaining(),
                "build_prompt_b0",
            )
            _check_deadline_after("build_prompt_b0")
            # Pre-compute stop sequences & SamplingParams BEFORE admission probe and deadline check (Astra Pass 6 H4)!
            b0_stop = _run_with_deadline(
                lambda: renderer.get_stop_sequences(),
                _remaining(),
                "get_stop_sequences_b0",
            )
            _check_deadline_after("get_stop_sequences_b0")
            b0_params = _run_with_deadline(
                lambda: tinker.SamplingParams(max_tokens=512, temperature=0.0, stop=b0_stop),
                _remaining(),
                "build_sampling_params_b0",
            )
            _check_deadline_after("build_sampling_params_b0")

            def _pre_b0() -> None:
                guard.assert_free_sampling_allowed(b0_path)
                verify_sampler_session_route(sampler_b0, session_name=session_name, model_path=b0_path)

            b0_out = _submit_and_wait_bounded(
                lambda: sampler_b0.sample(
                    prompt=probe_prompt,
                    num_samples=1,
                    sampling_params=b0_params,
                ),
                _remaining(),
                "sample_b0",
                future_sink=b0_sample_sink,
                sdk_future_sink=active_sdk_futures,
                submit_lock=sample_lock,
                abort_check=lambda: b0_closed or teardown_started,
                pre_submit_check=_pre_b0,
            )
            _check_deadline_after("sample_b0")
            msg_b0, term_b0 = _run_with_deadline(
                lambda: renderer.parse_response(b0_out.sequences[0].tokens),
                _remaining(),
                "parse_b0",
            )
            _check_deadline_after("parse_b0")
            summary["b0_sample_preview"] = get_text_content(msg_b0)[:300]
            summary["b0_termination"] = str(term_b0)
            summary["b0_termination_clean"] = is_clean_parse_termination(term_b0)
            _safe_append_journal(
                journal_path,
                "sampled_b0",
                {
                    "termination": str(term_b0),
                    "clean": summary["b0_termination_clean"],
                    "non_empty": bool(summary["b0_sample_preview"].strip()),
                },
                journal_errors,
            )
        finally:
            in_flight_remote.extend(b0_sample_sink)
            with sample_lock:
                b0_closed = True
            sampler_close_attempted.add(id(sampler_b0))
            try:
                close_sampler_synchronously(sampler_b0, join_timeout_s=min(cleanup_timeout_s, 10.0))
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                sampler_close_errors.append(f"close_sampler_b0: {type(exc).__name__}: {redact_secrets(str(exc))}")
            for _lbl, sfut in b0_sample_sink:
                if not sfut.done():
                    try:
                        sfut.result(timeout=min(cleanup_timeout_s, 10.0))
                    except Exception:
                        pass

        # Abort IMMEDIATELY if b0 sampler shutdown failed OR b0 smoke evidence failed before ANY training/promotion mutations (Astra Pass 9 H9.3 & Pass 11 M11.4)!
        if sampler_close_errors or sampler_has_pending_work(sampler_b0):
            raise RuntimeError(
                "Aborting Gate 2 smoke after b0 sampler shutdown failure: "
                + ("; ".join(sampler_close_errors) or "sampler still reports pending work")
            )
        if not bool((summary.get("b0_sample_preview") or "").strip()) or summary.get("b0_termination_clean") is not True:
            raise RuntimeError(
                f"Aborting Gate 2 smoke before training: b0 sample invalid "
                f"(non_empty={bool((summary.get('b0_sample_preview') or '').strip())}, "
                f"clean_termination={summary.get('b0_termination_clean')!r})."
            )

        # 5. Run 2 SFT optimizer steps with strict pre-optim and pre-promotion telemetry validation (Astra Pass 12 H12.2).
        for step_idx in range(2):
            _check_deadline_after(f"before_step_{step_idx + 1}")
            batch = datums[step_idx * 2 : (step_idx + 1) * 2]
            fb = _submit_and_wait_bounded(
                lambda b=batch: tc.forward_backward(b, "cross_entropy"),
                _remaining(),
                f"forward_backward_step_{step_idx + 1}",
                future_sink=in_flight_remote,
                sdk_future_sink=active_sdk_futures,
            )
            _check_deadline_after(f"forward_backward_step_{step_idx + 1}")
            raw_fb_metrics = dict(getattr(fb, "metrics", None) or {})
            fb_valid = _is_finite_number(raw_fb_metrics.get("loss:sum")) and _all_metric_values_finite(raw_fb_metrics)
            if not fb_valid:
                bad_step_rec = {
                    "step": step_idx + 1,
                    "telemetry_valid": False,
                    "fb_metrics": _sanitize_json_value(raw_fb_metrics),
                    "opt_metrics": {},
                }
                summary["steps"].append(bad_step_rec)
                _safe_append_journal(journal_path, "step_aborted_invalid_fb_metrics", bad_step_rec, journal_errors)
                raise RuntimeError(
                    f"Aborting Gate 2 smoke before optim_step {step_idx + 1}: missing or non-finite forward_backward loss:sum telemetry."
                )

            opt = _submit_and_wait_bounded(
                lambda: tc.optim_step(
                    tinker.AdamParams(learning_rate=1e-4),
                    emit_grad_norm_metrics=True,
                ),
                _remaining(),
                f"optim_step_{step_idx + 1}",
                future_sink=in_flight_remote,
                sdk_future_sink=active_sdk_futures,
            )
            _check_deadline_after(f"optim_step_{step_idx + 1}")
            raw_opt_metrics = dict(getattr(opt, "metrics", None) or {})
            opt_valid = _extract_grad_norm(raw_opt_metrics) is not None and _all_metric_values_finite(raw_opt_metrics)
            step_rec = {
                "step": step_idx + 1,
                "telemetry_valid": bool(fb_valid and opt_valid),
                "fb_metrics": _sanitize_json_value(raw_fb_metrics),
                "opt_metrics": _sanitize_json_value(raw_opt_metrics),
            }
            summary["steps"].append(step_rec)
            _safe_append_journal(journal_path, "step_finished", step_rec, journal_errors)
            if not opt_valid:
                raise RuntimeError(
                    f"Aborting Gate 2 smoke after step {step_idx + 1}: missing or non-finite grad_norm/optimizer telemetry."
                )

        # 6. Save DCP `d1` (unsuffixed) + promotable sampler `s1` (suffixed) and sample `s1` at $0.
        _check_deadline_after("before_save_d1")
        d1_res = _submit_and_wait_bounded(
            lambda: tc.save_state("d1"),
            _remaining(),
            "save_d1",
            future_sink=in_flight_remote,
            sdk_future_sink=active_sdk_futures,
        )
        _check_deadline_after("save_d1")
        d1_path = d1_res.path
        guard.register_dcp_checkpoint("d1", d1_path)
        summary["d1_path"] = d1_path
        _safe_append_journal(journal_path, "checkpoint_saved", {"kind": "dcp", "name": "d1", "path": d1_path}, journal_errors)

        s1_res = _submit_and_wait_bounded(
            lambda: tc.save_weights_for_sampler("s1"),
            _remaining(),
            "save_s1",
            future_sink=in_flight_remote,
            sdk_future_sink=active_sdk_futures,
        )
        _check_deadline_after("save_s1")
        s1_path = s1_res.path
        guard.register_sampler_checkpoint("s1", s1_path)
        s1_qualified = guard.qualified_sampler_name("s1")
        summary["s1_path"] = s1_path
        _safe_append_journal(
            journal_path,
            "checkpoint_saved",
            {"kind": "sampler", "name": "s1", "qualified": s1_qualified, "path": s1_path},
            journal_errors,
        )

        guard.assert_free_sampling_allowed(s1_path)
        sampler_s1 = _run_with_deadline(
            lambda: service.create_sampling_client(model_path=s1_path, tokenizer=tok),
            _remaining(),
            "create_sampler_s1",
            future_sink=in_flight_remote,
        )
        created_samplers.append(sampler_s1)
        verify_sampler_session_route(sampler_s1, session_name=session_name, model_path=s1_path)
        _check_deadline_after("create_sampler_s1")
        s1_closed = False
        s1_sample_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
        try:
            probe_prompt = _run_with_deadline(
                lambda: renderer.build_generation_prompt(SMOKE_EXAMPLES[2]["messages"][:-1]),
                _remaining(),
                "build_prompt_s1",
            )
            _check_deadline_after("build_prompt_s1")
            s1_stop = _run_with_deadline(
                lambda: renderer.get_stop_sequences(),
                _remaining(),
                "get_stop_sequences_s1",
            )
            _check_deadline_after("get_stop_sequences_s1")
            s1_params = _run_with_deadline(
                lambda: tinker.SamplingParams(max_tokens=512, temperature=0.0, stop=s1_stop),
                _remaining(),
                "build_sampling_params_s1",
            )
            _check_deadline_after("build_sampling_params_s1")

            def _pre_s1() -> None:
                guard.assert_free_sampling_allowed(s1_path)
                verify_sampler_session_route(sampler_s1, session_name=session_name, model_path=s1_path)

            s1_out = _submit_and_wait_bounded(
                lambda: sampler_s1.sample(
                    prompt=probe_prompt,
                    num_samples=1,
                    sampling_params=s1_params,
                ),
                _remaining(),
                "sample_s1",
                future_sink=s1_sample_sink,
                sdk_future_sink=active_sdk_futures,
                submit_lock=sample_lock,
                abort_check=lambda: s1_closed or teardown_started,
                pre_submit_check=_pre_s1,
            )
            _check_deadline_after("sample_s1")
            msg_s1, term_s1 = _run_with_deadline(
                lambda: renderer.parse_response(s1_out.sequences[0].tokens),
                _remaining(),
                "parse_s1",
            )
            _check_deadline_after("parse_s1")
            summary["s1_sample_preview"] = get_text_content(msg_s1)[:300]
            summary["s1_termination"] = str(term_s1)
            summary["s1_termination_clean"] = is_clean_parse_termination(term_s1)
            _safe_append_journal(
                journal_path,
                "sampled_s1",
                {
                    "termination": str(term_s1),
                    "clean": summary["s1_termination_clean"],
                    "non_empty": bool(summary["s1_sample_preview"].strip()),
                },
                journal_errors,
            )
        finally:
            in_flight_remote.extend(s1_sample_sink)
            with sample_lock:
                s1_closed = True
            sampler_close_attempted.add(id(sampler_s1))
            try:
                close_sampler_synchronously(sampler_s1, join_timeout_s=min(cleanup_timeout_s, 10.0))
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                sampler_close_errors.append(f"close_sampler_s1: {type(exc).__name__}: {redact_secrets(str(exc))}")
            for _lbl, sfut in s1_sample_sink:
                if not sfut.done():
                    try:
                        sfut.result(timeout=min(cleanup_timeout_s, 10.0))
                    except Exception:
                        pass

        # Abort IMMEDIATELY before promotion if s1 sampler shutdown failed OR s1 sample evidence failed (Astra Pass 9 H9.3 & Pass 11 M11.4)!
        if sampler_close_errors or sampler_has_pending_work(sampler_s1):
            raise RuntimeError(
                "Aborting Gate 2 smoke before promotion after s1 sampler shutdown failure: "
                + ("; ".join(sampler_close_errors) or "sampler still reports pending work")
            )
        if not bool((summary.get("s1_sample_preview") or "").strip()) or summary.get("s1_termination_clean") is not True:
            raise RuntimeError(
                f"Aborting Gate 2 smoke before promotion: s1 sample invalid "
                f"(non_empty={bool((summary.get('s1_sample_preview') or '').strip())}, "
                f"clean_termination={summary.get('s1_termination_clean')!r})."
            )

        # 7. Bounded poll for exact, non-contradictory `s1-<sid>`, promote, and probe `:getDownloadEndpoint`.
        if cfg.output_model_id:
            poll_deadline = min(deadline, time.monotonic() + promote_poll_s)
            chosen: dict[str, Any] | None = None
            while time.monotonic() < poll_deadline:
                rem_poll = poll_deadline - time.monotonic()
                rows = _run_with_deadline(
                    lambda: fw.list_training_session_checkpoints(session_name) or [],
                    min(30.0, rem_poll),
                    "list_training_session_checkpoints",
                    future_sink=in_flight_remote,
                )
                _check_deadline_after("list_training_session_checkpoints")
                chosen = _select_exact_promotion_row(
                    rows,
                    session_name=session_name,
                    run_id=run_id,
                    qualified_name=s1_qualified,
                )
                if chosen is not None:
                    break
                sleep_s = min(5.0, poll_deadline - time.monotonic())
                if sleep_s > 0:
                    time.sleep(sleep_s)

            _check_deadline_after("promotion_poll")
            if chosen is not None:
                promoted = _run_with_deadline(
                    lambda: fw.promote_session_checkpoint(
                        name=chosen["name"],
                        output_model_id=cfg.output_model_id,
                        base_model=cfg.base_model,
                    ),
                    _remaining(),
                    "promote_session_checkpoint",
                    future_sink=in_flight_remote,
                )
                _check_deadline_after("promote_session_checkpoint")
                verified_model_name = _extract_promoted_model_name(promoted, cfg.account_id, cfg.output_model_id)
                if not verified_model_name:
                    raise RuntimeError(
                        f"Promotion response did not confirm expected model accounts/{cfg.account_id}/models/{cfg.output_model_id}"
                    )
                summary["promoted_model"] = verified_model_name
                _safe_append_journal(journal_path, "promoted", {"promoted_model": verified_model_name}, journal_errors)

                url = (
                    f"https://api.fireworks.ai/v1/accounts/{cfg.account_id}"
                    f"/models/{cfg.output_model_id}:getDownloadEndpoint"
                )
                resp = _run_with_deadline(
                    lambda: httpx.get(
                        url,
                        headers={"Authorization": f"Bearer {api_key}"},
                        timeout=min(30.0, max(0.05, _remaining(30.0))),
                    ),
                    _remaining(35.0),
                    "probe_download_endpoint",
                    future_sink=in_flight_remote,
                )
                _check_deadline_after("probe_download_endpoint")
                valid_url_count = 0
                invalid_url_entries = 0
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                        url_map = body.get("filenameToSignedUrls")
                        if isinstance(url_map, dict):
                            for fname, uval in url_map.items():
                                if isinstance(fname, str) and fname.strip() and _is_valid_signed_https_url(uval):
                                    valid_url_count += 1
                                else:
                                    invalid_url_entries += 1
                    except Exception:
                        valid_url_count = 0
                enabled = resp.status_code == 200 and valid_url_count > 0 and invalid_url_entries == 0
                summary["download_probe"] = {
                    "status_code": resp.status_code,
                    "signed_url_file_count": valid_url_count,
                    "invalid_url_entries": invalid_url_entries,
                    "self_serve_download_enabled": enabled,
                    "download_endpoint_urls_verified": enabled,
                    "download_transfer_verified": False,
                    "detail": (
                        f"Validated {valid_url_count} signed HTTPS URLs from :getDownloadEndpoint (URLs redacted; payload bytes not fetched)"
                        if enabled
                        else f"HTTP {resp.status_code} (valid={valid_url_count}, invalid={invalid_url_entries})"
                    ),
                }
                _safe_append_journal(journal_path, "download_probe", summary["download_probe"], journal_errors)
    except Exception as exc:
        if time.monotonic() > deadline or isinstance(exc, DeadlineExceededError):
            summary["deadline_exceeded"] = True
        summary["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
        _safe_append_journal(journal_path, "error", {"error": summary["error"]}, journal_errors)
    finally:
        # Isolated cleanup blocks with race-free settlement, synchronous sampler shutdown,
        # wrapped SDK future draining (`_MappedAPIFuture`), ownership verification, and REST fallback
        # (closes Astra Pass 5 H3, H4, H5, H6 & Pass 12 H12.1).
        with sample_lock:
            teardown_started = True
        if guard is not None:
            guard.mark_session_closed()

        teardown_deadline = time.monotonic() + max(0.01, cleanup_timeout_s)

        # 1. Synchronously abort/drain any sampler not yet closed (never double-close slow samplers — Astra Pass 12 H12.1)!
        for smplr in created_samplers:
            if id(smplr) in sampler_close_attempted:
                continue
            sampler_close_attempted.add(id(smplr))
            rem_td = max(0.01, teardown_deadline - time.monotonic())
            try:
                close_sampler_synchronously(smplr, join_timeout_s=rem_td)
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                sampler_close_errors.append(f"teardown_close_sampler: {type(exc).__name__}: {redact_secrets(str(exc))}")

        # 2. Wait boundedly for any in-flight reservation/remote worker future AND wrapped SDK futures!
        #    Uses `concurrent.futures.wait()` BEFORE `.result()` so completed futures storing built-in
        #    `TimeoutError` are NEVER misclassified as still-pending (closes Astra Pass 8 H8.5!).
        reserve_settled = True
        if reserve_fut is not None and not reserve_fut.done():
            done_res, _ = concurrent.futures.wait(
                [reserve_fut], timeout=max(0.05, teardown_deadline - time.monotonic())
            )
            if reserve_fut not in done_res:
                reserve_settled = False
                summary["pending_work_before_delete"] = True
                summary["session_delete_error"] = (
                    f"Reservation future did not settle within cleanup timeout ({cleanup_timeout_s:.1f}s); "
                    "refusing to delete while reservation is live."
                )

        # Settle EVERY remote future — AND attach post-teardown cleanup callbacks to any unsettled
        # `open_reserved_training_session` / `create_sampler_*` futures (closes Astra Pass 8 H8.5 & H8.6)!
        late_services_closed: set[int] = set()
        unsettled_service_open = False
        for _lbl, inf_fut in in_flight_remote:
            if not inf_fut.done():
                rem_td = max(0.01, teardown_deadline - time.monotonic())
                done_inf, _ = concurrent.futures.wait([inf_fut], timeout=rem_td)
                if inf_fut not in done_inf:
                    summary["pending_work_before_delete"] = True
                    if _lbl == "open_reserved_training_session":
                        unsettled_service_open = True
                        summary["service_closed"] = False
                        summary["service_close_error"] = (
                            summary.get("service_close_error")
                            or "open_reserved_training_session did not settle before cleanup deadline."
                        )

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
                    elif _lbl.startswith("create_sampler_"):
                        def _close_post_teardown_smplr(done_f: concurrent.futures.Future[Any]) -> None:
                            if done_f.cancelled():
                                return
                            try:
                                sm_obj = done_f.result()
                            except Exception:
                                return
                            if sm_obj is not None:
                                try:
                                    close_sampler_synchronously(sm_obj, join_timeout_s=5.0)
                                except Exception:
                                    pass

                        inf_fut.add_done_callback(_close_post_teardown_smplr)
                    continue

            try:
                inf_res = inf_fut.result()
            except Exception:
                continue

            if _lbl.startswith("create_sampler_") and inf_res is not None and inf_res not in created_samplers:
                created_samplers.append(inf_res)
                try:
                    close_sampler_synchronously(inf_res, join_timeout_s=max(0.05, teardown_deadline - time.monotonic()))
                except Exception as exc:
                    sampler_close_errors.append(
                        f"late_close_sampler: {type(exc).__name__}: {redact_secrets(str(exc))}"
                    )
            elif (
                _lbl == "open_reserved_training_session"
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
                    # Only treat as pending work when the close worker is STILL running OR an HTTP pool remained open (Astra Pass 9 H9.1 & M9.2)!
                    if isinstance(exc, ServiceCloseIncompleteError) or (
                        close_late_sink and not close_late_sink[0][1].done()
                    ):
                        summary["pending_work_before_delete"] = True
                    summary["service_close_error"] = (
                        f"late service close failed: {type(exc).__name__}: {redact_secrets(str(exc))}"
                    )
                    summary["service_closed"] = False

        for _lbl, sf in active_sdk_futures:
            rem_td = max(0.0, teardown_deadline - time.monotonic())
            if not wait_sdk_future_settled(sf, rem_td):
                summary["pending_work_before_delete"] = True

        if any(sampler_has_pending_work(s) for s in created_samplers):
            summary["pending_work_before_delete"] = True

        unsafe_to_delete = (not reserve_settled) or bool(summary["pending_work_before_delete"])

        # LIVE reservation identity check RIGHT BEFORE teardown (Astra C1 Pass 6, Pass 7, Pass 8 L8.1 & Pass 9 C9.1)!
        live_service_sname = getattr(service, "training_session_name", None) if service is not None else None
        live_service_sid = getattr(service, "training_session_id", None) if service is not None else None
        expected_sid = summary.get("reserved_session_id")
        if service is not None and used_reserved_flow and (
            live_service_sname != reserved_session_name
            or (expected_sid is not None and live_service_sid != expected_sid)
        ):
            service_session_verified = False
            summary["session_identity_drift"] = True
            drift_msg = (
                f"Session identity drifted before teardown: reserved {reserved_session_name!r}, "
                f"service currently reports name={live_service_sname!r}, id={live_service_sid!r}."
            )
            if summary["error"] is None:
                summary["error"] = f"BillingGuardError: {drift_msg}"
            _safe_append_journal(journal_path, "session_identity_drift", {"error": drift_msg}, journal_errors)

        # Record run-deadline expiry BEFORE cleanup, and ALWAYS reserve the full independent
        # `cleanup_timeout_s` budget for mandatory service/REST shutdown so an expired run deadline
        # NEVER skips `close_service_synchronously` before session deletion (closes Astra Pass 13 H13.1)!
        if summary["error"] is None and time.monotonic() > deadline:
            summary["deadline_exceeded"] = True

        def _close_timeout() -> float:
            return max(0.01, cleanup_timeout_s)

        # IMMUTABLE DELETION TARGETING (closes Astra Pass 7 CRITICAL C1!):
        # For reserved sessions, ALWAYS delete the immutable `reserved_session_name` directly
        # via `fw.delete_training_session(reserved_session_name)` — NEVER via `service.delete_training_session()`
        # which re-reads mutable holder state at dispatch time (eliminating TOCTOU foreign-session deletion)!
        if used_reserved_flow:
            if service is not None:
                close_svc_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
                try:
                    ct = _close_timeout()
                    _run_with_deadline(
                        lambda: close_service_synchronously(service),
                        ct,
                        "close_service",
                        future_sink=close_svc_sink,
                    )
                    if summary.get("service_close_error") is None and not unsettled_service_open:
                        summary["service_closed"] = True
                except Exception as exc:
                    never_started = len(close_svc_sink) == 0
                    still_running = bool(close_svc_sink and not close_svc_sink[0][1].done())
                    if still_running or isinstance(exc, DeadlineExceededError):
                        summary["deadline_exceeded"] = True
                    if (
                        never_started
                        or still_running
                        or isinstance(exc, (ServiceCloseIncompleteError, DeadlineExceededError))
                    ):
                        summary["pending_work_before_delete"] = True
                        unsafe_to_delete = True
                    summary["service_closed"] = False
                    summary["service_close_error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
            elif summary.get("service_close_error") is None and not unsettled_service_open:
                summary["service_closed"] = True

            if unsafe_to_delete:
                summary["session_deleted"] = False
                summary["session_delete_error"] = (
                    summary.get("session_delete_error")
                    or "Refusing to delete training session while SDK sampler threads or remote futures remain active."
                )
                _safe_append_journal(
                    journal_path,
                    "session_delete_blocked_pending_work",
                    {"error": summary["session_delete_error"]},
                    journal_errors,
                )
            elif reserved_session_name and fw is not None:
                del_rest = getattr(fw, "delete_training_session", None)
                can_delete_reserved = service_session_verified
                if not can_delete_reserved:
                    # Verify ownership marker via REST before deleting an unverified reservation.
                    get_sess = getattr(fw, "get_training_session", None)
                    if callable(get_sess):
                        try:
                            existing = _run_with_deadline(
                                lambda: get_sess(reserved_session_name),
                                cleanup_timeout_s,
                                "verify_reserved_session_owner",
                            )
                            if existing is None:
                                summary["session_deleted"] = True
                            elif isinstance(existing, dict):
                                disp = existing.get("displayName") or existing.get("display_name")
                                if ownership_marker and disp == ownership_marker:
                                    can_delete_reserved = True
                                else:
                                    summary["session_deleted"] = False
                                    summary["session_delete_error"] = (
                                        f"Refusing to delete unconfirmed session {reserved_session_name!r}: "
                                        f"displayName={disp!r} != expected {ownership_marker!r}."
                                    )
                            else:
                                summary["session_deleted"] = False
                                summary["session_delete_error"] = "Unexpected session metadata during ownership check."
                        except Exception as exc:
                            summary["session_deleted"] = False
                            summary["session_delete_error"] = (
                                f"Ownership check failed before delete: {type(exc).__name__}: {redact_secrets(str(exc))}"
                            )
                    else:
                        summary["session_deleted"] = False
                        summary["session_delete_error"] = "Cannot verify session ownership without get_training_session."

                if can_delete_reserved and callable(del_rest):
                    rest_del_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
                    try:
                        _run_with_deadline(
                            lambda: del_rest(reserved_session_name),
                            cleanup_timeout_s,
                            "delete_reserved_session_immutable",
                            future_sink=rest_del_sink,
                        )
                        summary["session_deleted"] = True
                        _safe_append_journal(
                            journal_path,
                            "session_deleted",
                            {"ok": True, "via": "immutable_rest", "session": reserved_session_name},
                            journal_errors,
                        )
                    except Exception as exc:
                        if rest_del_sink and not rest_del_sink[0][1].done():
                            summary["pending_work_before_delete"] = True
                        summary["session_deleted"] = False
                        summary["session_delete_error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                        _safe_append_journal(
                            journal_path,
                            "session_delete_failed",
                            {"error": summary["session_delete_error"]},
                            journal_errors,
                        )
        else:
            if not reservation_attempted:
                summary["session_deleted"] = True
            if summary.get("service_close_error") is None and not unsettled_service_open:
                summary["service_closed"] = True

        if fw is not None:
            close_fw_sink: list[tuple[str, concurrent.futures.Future[Any]]] = []
            try:
                ct = _close_timeout()
                _run_with_deadline(
                    lambda: close_rest_client_synchronously(fw),
                    ct,
                    "close_fw",
                    future_sink=close_fw_sink,
                )
                summary["fw_closed"] = True
            except Exception as exc:
                if isinstance(exc, DeadlineExceededError) or (
                    close_fw_sink and not close_fw_sink[0][1].done()
                ):
                    summary["deadline_exceeded"] = True
                summary["fw_closed"] = False
                summary["fw_close_error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
        else:
            summary["fw_closed"] = True

        if summary["error"] is None and time.monotonic() > deadline:
            summary["deadline_exceeded"] = True

        summary["evaluation"] = evaluate_smoke_assertions(summary)
        try:
            _atomic_write_json(summary_path, _sanitize_json_value(summary))
        except Exception as exc:
            summary["summary_write_error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
            summary["evaluation"] = evaluate_smoke_assertions(summary)

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gate 2 Fireworks Free Serverless Training smoke & portability check."
    )
    parser.add_argument("--account-id", default="sunghyuncho")
    parser.add_argument("--output-model-id", default="cosci-i2s-smoke-v1")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--plan-only", action="store_true", help="Print resolved plan without making Fireworks calls (default).")
    parser.add_argument("--execute", action="store_true", help="Execute the approved free serverless smoke run.")
    parser.add_argument("--approval-quote", default="", help="Verbatim user approval required with --execute.")
    parser.add_argument("--run-dir", type=Path, default=Path("fireworks-training-runs/gate2-smoke"))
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
        output_model_id=args.output_model_id,
    )

    if not args.execute or args.plan_only:
        print(json.dumps(build_plan(cfg), indent=2))
        return 0

    if not args.approval_quote.strip():
        print("ERROR: --execute requires --approval-quote recording explicit user approval.", file=sys.stderr)
        return 2

    result = execute_smoke(cfg, args.run_dir, args.approval_quote)
    print(json.dumps(result, indent=2))
    return 0 if (result.get("evaluation") or {}).get("gate_passed") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
