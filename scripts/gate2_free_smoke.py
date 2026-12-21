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
import json
import math
import os
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from coscientist.fireworks_guard import (
    BillingGuardError,
    FireworksRunConfig,
    FreeSessionGuard,
    INKLING_BASE_MODEL,
    INKLING_RENDERER,
    INKLING_TOKENIZER_MODEL,
    validate_checkpoint_name,
)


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
                    "Problem ID: smoke_archimedean\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → (1 : ℝ) / ((n : ℝ) + 1) < ε\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem proof : Spec.TargetStatement := by\n"
                    "  intro ε hε\n"
                    "  obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)\n"
                    "  refine ⟨N, fun n hn => ?_⟩\n"
                    "  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity\n"
                    "  rw [div_lt_iff₀ hpos]\n"
                    "  have hNn : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn\n"
                    "  have h1 : 1 / ε < (n : ℝ) + 1 := by linarith\n"
                    "  have h2 := (div_lt_iff₀ hε).mp h1\n"
                    "  linarith\n"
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
                    "Problem ID: smoke_abs_not_diff\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ f : ℝ → ℝ, Continuous f → DifferentiableAt ℝ f 0\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "This conjecture is false: `fun x => |x|` is continuous on `ℝ` but not differentiable at `0`.\n"
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem disproof : Spec.NegatedTargetStatement := by\n"
                    "  intro h\n"
                    "  exact not_differentiableAt_abs_zero (h (fun x => |x|) continuous_abs)\n"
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


def _append_journal(journal_path: Path, event: str, data: dict[str, Any]) -> None:
    record = {"t_utc": datetime.now(UTC).isoformat(), "event": event, **data}
    with journal_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _extract_grad_norm(opt_metrics: dict[str, Any]) -> float | None:
    for key in ("grad_norm", "grad_norm:last"):
        if key in opt_metrics and _is_finite_number(opt_metrics[key]):
            return float(opt_metrics[key])
    return None


def _is_clean_termination(term: Any) -> bool:
    if hasattr(term, "is_clean"):
        return bool(term.is_clean)
    text = str(term).lower()
    return ("clean" in text or "stop" in text) and "malformed" not in text and "length" not in text


def build_plan(cfg: FireworksRunConfig) -> dict[str, Any]:
    cfg.assert_fail_closed_billing(require_free_only=True)
    validate_checkpoint_name("b0")
    validate_checkpoint_name("d1")
    validate_checkpoint_name("s1")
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
        "max_seq_len": cfg.max_seq_len,
        "loss_reduction": "mean",
        "emit_grad_norm_metrics": cfg.emit_grad_norm_metrics,
        "optimizer_steps": 2,
        "examples": len(SMOKE_EXAMPLES),
        "checkpoints": {"step0_sampler": "b0", "dcp": "d1", "final_sampler": "s1"},
        "output_model_id": cfg.output_model_id,
        "estimated_cost_usd": "$0 (Free Serverless Training tier for trainer tokens + active-session checkpoint sampling)",
        "checks": [
            "Verify FireworksClient account_id matches approved account BEFORE opening any training session",
            "Verify Inkling2Renderer + thinkingmachines/Inkling-2-Small tokenizer parity with reduction='mean'",
            "Verify training_tier='free' + alpha=cfg.lora_alpha session creation with server-assigned run_id",
            "Verify step-0 zero-adapter sampler snapshot (`b0`) supports clean $0 active-session sampling",
            "Verify 2 SFT steps emit finite loss:sum and grad_norm / grad_norm:last telemetry",
            "Verify distinct DCP (`d1`) + promotable sampler (`s1`) saves and clean post-train sampling",
            "Poll with bounded deadline for run-qualified promotable `s1`, promote to output_model_id, and probe `:getDownloadEndpoint` (checking non-empty filenameToSignedUrls without logging URLs)",
            "Delete training session and close all clients in outer finally block, atomically persisting summary.json",
        ],
    }


def evaluate_smoke_assertions(summary: dict[str, Any]) -> dict[str, Any]:
    """
    Strict pass/fail evaluator for Gate 2 smoke results.
    Prevents false-positive exit code 0 when telemetry, terminations, promotion, or cleanup failed.
    """
    checks: dict[str, str] = {}

    checks["primary_exception"] = "PASS" if summary.get("error") is None else f"FAIL ({summary.get('error')})"
    checks["account_verified"] = "PASS" if summary.get("account_verified") is True else "FAIL"
    checks["session_and_run_id"] = (
        "PASS" if (summary.get("training_session_name") and summary.get("run_id")) else "FAIL"
    )
    checks["b0_sample_clean"] = (
        "PASS" if summary.get("b0_termination_clean") is True else f"FAIL ({summary.get('b0_termination')})"
    )
    checks["s1_sample_clean"] = (
        "PASS" if summary.get("s1_termination_clean") is True else f"FAIL ({summary.get('s1_termination')})"
    )

    steps = summary.get("steps") or []
    if len(steps) == 2 and all(
        _is_finite_number((st.get("fb_metrics") or {}).get("loss:sum"))
        and _extract_grad_norm(st.get("opt_metrics") or {}) is not None
        for st in steps
    ):
        checks["sft_telemetry"] = "PASS"
    else:
        checks["sft_telemetry"] = "FAIL (missing finite loss:sum or grad_norm/grad_norm:last)"

    paths = [summary.get("b0_path"), summary.get("d1_path"), summary.get("s1_path")]
    checks["distinct_checkpoints"] = (
        "PASS" if all(paths) and len(set(paths)) == 3 else f"FAIL ({paths})"
    )

    want_promote = bool((summary.get("plan") or {}).get("output_model_id"))
    if want_promote:
        checks["promotion"] = "PASS" if summary.get("promoted_model") else "FAIL (model not promoted)"
        dp = summary.get("download_probe") or {}
        if dp.get("self_serve_download_enabled") is True:
            checks["download_entitlement"] = "PASS (self-serve enabled)"
        elif dp.get("status_code") in (403, 404):
            # Support-gated download is an expected documented Fireworks state, recorded explicitly as INCONCLUSIVE/SUPPORT_REQUIRED.
            checks["download_entitlement"] = f"INCONCLUSIVE (HTTP {dp.get('status_code')}: support ticket required)"
        else:
            checks["download_entitlement"] = f"FAIL ({dp})"
    else:
        checks["promotion"] = "SKIPPED"
        checks["download_entitlement"] = "SKIPPED"

    checks["session_cleanup"] = "PASS" if summary.get("session_deleted") is True else "FAIL"

    hard_failures = [k for k, v in checks.items() if v.startswith("FAIL")]
    return {
        "gate_passed": len(hard_failures) == 0,
        "hard_failures": hard_failures,
        "checks": checks,
    }


def _future_result(fut: Any, timeout_s: float) -> Any:
    try:
        return fut.result(timeout=max(1.0, timeout_s))
    except TypeError:
        return fut.result()


def execute_smoke(
    cfg: FireworksRunConfig,
    run_root: Path,
    approval_quote: str,
    *,
    run_timeout_s: float = 900.0,
    op_timeout_s: float = 180.0,
    promote_poll_s: float = 90.0,
    sdk_factory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Execute Gate 2 smoke test strictly under `training_tier="free"`.
    `sdk_factory` allows dependency injection for deterministic offline failure-path unit testing.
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

    deadline = time.monotonic() + run_timeout_s

    def _op_timeout() -> float:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Overall Gate 2 smoke deadline ({run_timeout_s}s) exceeded.")
        return min(op_timeout_s, rem)

    summary: dict[str, Any] = {
        "run_dir": str(run_dir),
        "plan": plan,
        "account_verified": False,
        "training_session_name": None,
        "run_id": None,
        "b0_path": None,
        "d1_path": None,
        "s1_path": None,
        "b0_termination": None,
        "b0_termination_clean": False,
        "s1_termination": None,
        "s1_termination_clean": False,
        "steps": [],
        "promoted_model": None,
        "download_probe": None,
        "session_deleted": False,
        "session_delete_error": None,
        "error": None,
    }
    _append_journal(journal_path, "smoke_started", {"run_dir": str(run_dir), "account_id": cfg.account_id})

    fw: Any = None
    service: Any = None
    guard: FreeSessionGuard | None = None

    try:
        # 1. Instantiate REST client FIRST (no `account_id` kwarg in fireworks-ai==1.2.47!)
        #    and verify account identity BEFORE creating any training session.
        fw = FireworksClient(api_key=api_key)
        resolved_acct = getattr(fw, "account_id", None)
        if resolved_acct != cfg.account_id:
            raise BillingGuardError(
                f"Account mismatch: API key resolved to {resolved_acct!r}, approved plan requires {cfg.account_id!r}."
            )
        summary["account_verified"] = True
        _append_journal(journal_path, "account_verified", {"account_id": resolved_acct})

        # 2. Load Inkling 2 tokenizer + renderer locally and render with cookbook-parity reduction='mean'.
        tok = load_tokenizer(cfg.tokenizer_model)
        renderer = build_renderer(tok, cfg.tokenizer_model, cfg.renderer_name)
        datums = []
        for row in SMOKE_EXAMPLES:
            rendered = render_messages_to_datums(
                row["messages"],
                renderer=renderer,
                max_seq_len=cfg.max_seq_len,
                reduction="mean",
            )
            datums.extend(rendered)
        _append_journal(journal_path, "datums_rendered", {"count": len(datums)})

        # 3. Construct training service INSIDE managed try/finally scope so cleanup ALWAYS runs.
        service = FiretitanServiceClient(
            api_key=api_key,
            base_url="https://api.fireworks.ai/training/v1/serverless",
        )
        tc = service.create_lora_training_client(
            base_model=cfg.base_model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            train_unembed=False,  # Inkling 2 live merge loads only attention + shared-outer routed-expert LoRA.
            training_tier="free",
        )
        session_name = getattr(service, "training_session_name", None)
        run_id = getattr(tc, "run_id", None)
        summary["training_session_name"] = session_name
        summary["run_id"] = run_id
        _append_journal(journal_path, "session_created", {"training_session_name": session_name, "run_id": run_id})

        if not session_name or not run_id:
            raise BillingGuardError(
                f"Server did not return authoritative session_name ({session_name!r}) and run_id ({run_id!r})."
            )

        def _probe_active() -> bool:
            # Reconcile local client ownership + SDK session routing + server session state when available.
            if getattr(tc, "run_id", None) != run_id:
                return False
            if getattr(service, "training_session_name", None) != session_name:
                return False
            owns_fn = getattr(service, "_owns_serverless_run", None)
            if callable(owns_fn) and not owns_fn(run_id):
                return False
            get_sess = getattr(fw, "get_training_session", None)
            if callable(get_sess):
                sess_obj = get_sess(session_name)
                state = str(
                    sess_obj.get("state") if isinstance(sess_obj, dict) else getattr(sess_obj, "state", "")
                ).upper()
                if state and state not in ("ACTIVE", "READY", "RUNNING", "STATE_UNSPECIFIED"):
                    return False
            return True

        guard = FreeSessionGuard(
            config=cfg,
            training_session_name=session_name,
            run_id=run_id,
            session_active_probe=_probe_active,
        )

        # 4. Snapshot step-0 base-equivalent adapter `b0` inside active free run.
        b0_path = _future_result(tc.save_weights_for_sampler("b0"), _op_timeout()).path
        guard.register_sampler_checkpoint("b0", b0_path)
        summary["b0_path"] = b0_path
        _append_journal(journal_path, "checkpoint_saved", {"kind": "sampler", "name": "b0", "path": b0_path})

        guard.assert_free_sampling_allowed(b0_path)
        sampler_b0 = service.create_sampling_client(model_path=b0_path, tokenizer=tok)
        try:
            probe_prompt = renderer.build_generation_prompt(SMOKE_EXAMPLES[2]["messages"][:-1])
            b0_out = _future_result(
                sampler_b0.sample(
                    prompt=probe_prompt,
                    num_samples=1,
                    sampling_params=tinker.SamplingParams(
                        max_tokens=512,
                        temperature=0.0,
                        stop=renderer.get_stop_sequences(),
                    ),
                ),
                _op_timeout(),
            )
            msg_b0, term_b0 = renderer.parse_response(b0_out.sequences[0].tokens)
            summary["b0_sample_preview"] = get_text_content(msg_b0)[:300]
            summary["b0_termination"] = str(term_b0)
            summary["b0_termination_clean"] = _is_clean_termination(term_b0)
            _append_journal(
                journal_path,
                "sampled_b0",
                {"termination": str(term_b0), "clean": summary["b0_termination_clean"]},
            )
        finally:
            sampler_b0.close()

        # 5. Run 2 SFT optimizer steps with grad norm telemetry (never blindly retry ambiguous optim_step).
        for step_idx in range(2):
            batch = datums[step_idx * 2 : (step_idx + 1) * 2]
            fb = _future_result(tc.forward_backward(batch, "cross_entropy"), _op_timeout())
            opt = _future_result(
                tc.optim_step(
                    tinker.AdamParams(learning_rate=1e-4),
                    emit_grad_norm_metrics=True,
                ),
                _op_timeout(),
            )
            step_rec = {
                "step": step_idx + 1,
                "fb_metrics": dict(getattr(fb, "metrics", None) or {}),
                "opt_metrics": dict(getattr(opt, "metrics", None) or {}),
            }
            summary["steps"].append(step_rec)
            _append_journal(journal_path, "step_finished", step_rec)

        # 6. Save DCP `d1` + promotable sampler `s1` and sample `s1` in-session at $0.
        d1_path = _future_result(tc.save_state("d1"), _op_timeout()).path
        guard.register_dcp_checkpoint("d1", d1_path)
        summary["d1_path"] = d1_path
        _append_journal(journal_path, "checkpoint_saved", {"kind": "dcp", "name": "d1", "path": d1_path})

        s1_path = _future_result(tc.save_weights_for_sampler("s1"), _op_timeout()).path
        guard.register_sampler_checkpoint("s1", s1_path)
        summary["s1_path"] = s1_path
        _append_journal(journal_path, "checkpoint_saved", {"kind": "sampler", "name": "s1", "path": s1_path})

        guard.assert_free_sampling_allowed(s1_path)
        sampler_s1 = service.create_sampling_client(model_path=s1_path, tokenizer=tok)
        try:
            probe_prompt = renderer.build_generation_prompt(SMOKE_EXAMPLES[2]["messages"][:-1])
            s1_out = _future_result(
                sampler_s1.sample(
                    prompt=probe_prompt,
                    num_samples=1,
                    sampling_params=tinker.SamplingParams(
                        max_tokens=512,
                        temperature=0.0,
                        stop=renderer.get_stop_sequences(),
                    ),
                ),
                _op_timeout(),
            )
            msg_s1, term_s1 = renderer.parse_response(s1_out.sequences[0].tokens)
            summary["s1_sample_preview"] = get_text_content(msg_s1)[:300]
            summary["s1_termination"] = str(term_s1)
            summary["s1_termination_clean"] = _is_clean_termination(term_s1)
            _append_journal(
                journal_path,
                "sampled_s1",
                {"termination": str(term_s1), "clean": summary["s1_termination_clean"]},
            )
        finally:
            sampler_s1.close()

        # 7. Poll with bounded deadline for exact run-qualified promotable `s1`, promote, and probe download endpoint.
        if cfg.output_model_id:
            poll_deadline = min(deadline, time.monotonic() + promote_poll_s)
            chosen: dict[str, Any] | None = None
            while time.monotonic() < poll_deadline:
                rows = fw.list_training_session_checkpoints(session_name) or []
                matching = [
                    r
                    for r in rows
                    if r.get("promotable") is True
                    and (
                        r.get("path") == s1_path
                        or (run_id in str(r.get("name", "")) and str(r.get("checkpointName", "")).endswith("s1"))
                    )
                ]
                if matching:
                    chosen = max(matching, key=lambda r: str(r.get("createTime", "")))
                    break
                time.sleep(min(5.0, max(0.05, poll_deadline - time.monotonic())))

            if chosen is not None:
                promoted = fw.promote_session_checkpoint(
                    name=chosen["name"],
                    output_model_id=cfg.output_model_id,
                    base_model=cfg.base_model,
                )
                summary["promoted_model"] = str(promoted)
                _append_journal(journal_path, "promoted", {"output_model_id": cfg.output_model_id})

                url = (
                    f"https://api.fireworks.ai/v1/accounts/{cfg.account_id}"
                    f"/models/{cfg.output_model_id}:getDownloadEndpoint"
                )
                resp = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30.0)
                file_count = 0
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                        url_map = body.get("filenameToSignedUrls") or {}
                        if isinstance(url_map, dict):
                            file_count = len(url_map)
                    except Exception:
                        file_count = 0
                summary["download_probe"] = {
                    "status_code": resp.status_code,
                    "signed_url_file_count": file_count,
                    "self_serve_download_enabled": resp.status_code == 200 and file_count > 0,
                    "detail": (
                        f"Signed URLs returned for {file_count} files (URLs redacted)"
                        if (resp.status_code == 200 and file_count > 0)
                        else f"HTTP {resp.status_code} (file_count={file_count})"
                    ),
                }
                _append_journal(journal_path, "download_probe", summary["download_probe"])
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        _append_journal(journal_path, "error", {"error": summary["error"]})
    finally:
        if guard is not None:
            guard.mark_session_closed()
        if service is not None:
            try:
                service.delete_training_session()
                summary["session_deleted"] = True
                _append_journal(journal_path, "session_deleted", {"ok": True})
            except Exception as exc:
                summary["session_deleted"] = False
                summary["session_delete_error"] = f"{type(exc).__name__}: {exc}"
                _append_journal(journal_path, "session_delete_failed", {"error": summary["session_delete_error"]})
            try:
                service.close()
            except Exception:
                pass
        if fw is not None:
            close_fw = getattr(fw, "close", None)
            if callable(close_fw):
                try:
                    close_fw()
                except Exception:
                    pass
        summary["evaluation"] = evaluate_smoke_assertions(summary)
        _atomic_write_json(summary_path, summary)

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
