#!/usr/bin/env python3
"""
Fail-closed Fireworks <-> Capy Custom Endpoint deployment planner, smoke-tester, and teardown helper.

Strictly `--plan-only` (read-only, $0) by default.
Hard invariants:
- NEVER creates a Fireworks deployment or sends paid inference requests without explicit
  `--deploy --confirm-paid-spend` (or `--smoke-test --confirm-paid-spend`) AFTER user notification.
- Enforces the user's `$100` hard spend cap (computes exact max runtime at $60/hr on-demand or
  $30/hr preemptible and prints mandatory teardown / scale-to-zero safeguards).
- Requires a passing `PromotionGateReport` JSON before deploying a candidate generation.
- Integrates with `SlotLeaseStore` to refuse teardown while Capy threads are still pinned to a
  draining generation (unless `--force-teardown` is explicitly passed to stop emergency spend).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from coscientist.rsi.models import PromotionGateReport
from coscientist.rsi.provenance_guard import DEFAULT_RSI_STORE_DIR
from coscientist.rsi.slot_state import SlotLeaseStore

DEFAULT_ACCOUNT_ID = "sunghyuncho"
DEFAULT_BASE_MODEL = "accounts/fireworks/models/inkling-2-small"
DEFAULT_MULTI_LORA_SHAPE = "accounts/fireworks/deploymentShapes/pah0hvj9"
DEFAULT_LIVE_MERGE_SHAPE = "accounts/fireworks/deploymentShapes/pah0hvj9"
FIREWORKS_INFERENCE_BASE_URL = "https://api.fireworks.ai/inference/v1"

# Live verified Fireworks pricing (https://fireworks.ai/pricing, 2026-12-22)
B300_ON_DEMAND_PER_GPU_HR = 15.0
B300_PREEMPTIBLE_PER_GPU_HR = 7.5
SHAPE_GPU_COUNT = 4


def compute_budget_envelope(
    *,
    budget_cap_usd: float,
    mode: str,
    preemptible: bool = False,
) -> dict[str, Any]:
    if budget_cap_usd <= 0:
        raise ValueError("budget_cap_usd must be positive.")
    if mode == "smi":
        return {
            "mode": "smi",
            "billing_model": "serverless_pay_per_token",
            "preemptible": False,
            "gpu_shape": "Fireworks Serverless Model Inference (SMI, $0/hr idle, zero preemptions)",
            "hourly_rate_usd": 0.0,
            "budget_cap_usd": budget_cap_usd,
            "max_runtime_hours": None,
            "max_runtime_minutes": None,
            "estimated_token_rates_usd_per_1m": {"input": 0.30, "cached_input": 0.03, "output": 1.00},
        }
    hourly_rate = SHAPE_GPU_COUNT * (B300_PREEMPTIBLE_PER_GPU_HR if preemptible else B300_ON_DEMAND_PER_GPU_HR)
    max_hours = budget_cap_usd / hourly_rate
    return {
        "mode": mode,
        "billing_model": "dedicated_hourly",
        "preemptible": preemptible,
        "gpu_shape": f"{SHAPE_GPU_COUNT}x NVIDIA_B300_288GB (FP4, 262K ctx)",
        "hourly_rate_usd": hourly_rate,
        "budget_cap_usd": budget_cap_usd,
        "max_runtime_hours": round(max_hours, 2),
        "max_runtime_minutes": int(max_hours * 60),
    }


def format_capy_model_id(
    *,
    account_id: str,
    model_id: str,
    deployment_id: str,
    mode: str = "multi_lora",
) -> str:
    full_model = model_id if model_id.startswith("accounts/") else f"accounts/{account_id}/models/{model_id}"
    if mode == "smi":
        return full_model
    full_dep = (
        deployment_id
        if deployment_id.startswith("accounts/")
        else f"accounts/{account_id}/deployments/{deployment_id}"
    )
    return f"{full_model}#{full_dep}"


def validate_gate_report_or_raise(gate_report_path: Path | None) -> PromotionGateReport:
    if gate_report_path is None or not gate_report_path.is_file():
        raise RuntimeError(
            "Deployment blocked (fail-closed): missing passing PromotionGateReport JSON. "
            "Run all 5 promotion gates first and pass --gate-report <path>."
        )
    report = PromotionGateReport.model_validate(json.loads(gate_report_path.read_text(encoding="utf-8")))
    if not report.passed:
        raise RuntimeError(
            f"Deployment blocked (fail-closed): PromotionGateReport FAILED with reasons: {report.blocking_reasons}"
        )
    return report


def check_teardown_drain_guard(
    *,
    store_dir: Path,
    generation: str | None,
    force_teardown: bool,
) -> tuple[bool, list[str]]:
    """Prevent yanking an endpoint while Capy leads are still pinned to `generation`."""
    store = SlotLeaseStore(store_dir)
    state = store.load()
    if generation is None:
        return True, []
    pinned = sorted(jid for jid, gen in state.pinned_threads.items() if gen == generation)
    if pinned and not force_teardown:
        return False, pinned
    return True, pinned


def build_plan(
    *,
    account_id: str,
    model_id: str,
    deployment_id: str,
    mode: str,
    budget_cap_usd: float,
    preemptible: bool,
    gate_report_path: Path | None,
) -> dict[str, Any]:
    full_model = model_id if model_id.startswith("accounts/") else f"accounts/{account_id}/models/{model_id}"
    full_dep = None if mode == "smi" else f"accounts/{account_id}/deployments/{deployment_id}"
    capy_model_id = format_capy_model_id(
        account_id=account_id,
        model_id=full_model,
        deployment_id=deployment_id,
        mode=mode,
    )
    envelope = compute_budget_envelope(budget_cap_usd=budget_cap_usd, mode=mode, preemptible=preemptible)

    gate_status = "MISSING"
    if gate_report_path and gate_report_path.is_file():
        try:
            rep = PromotionGateReport.model_validate(json.loads(gate_report_path.read_text(encoding="utf-8")))
            gate_status = "PASSED" if rep.passed else f"FAILED: {rep.blocking_reasons}"
        except Exception as exc:
            gate_status = f"INVALID: {exc}"

    if mode == "smi":
        firectl_cmds = [
            f"firectl model get {model_id.rsplit('/', 1)[-1]} -a {account_id}",
            f"firectl model load-lora {model_id.rsplit('/', 1)[-1]} --serverless -a {account_id}",
        ]
        playground_url = f"https://app.fireworks.ai/playground?model={full_model}"
    elif mode == "multi_lora":
        firectl_cmds = [
            (
                f"firectl deployment create {DEFAULT_BASE_MODEL} -a {account_id} "
                f"--deployment-id {deployment_id} --deployment-shape {DEFAULT_MULTI_LORA_SHAPE} "
                f"--enable-addons --min-replica-count 0 --max-replica-count 1"
                + (" --preemptible" if preemptible else "")
                + " --wait"
            ),
            f"firectl model load-lora {model_id.rsplit('/', 1)[-1]} --deployment {deployment_id} -a {account_id} --wait",
        ]
        playground_url = None
    else:
        firectl_cmds = [
            (
                f"firectl deployment create {full_model} -a {account_id} "
                f"--deployment-id {deployment_id} --deployment-shape {DEFAULT_LIVE_MERGE_SHAPE} "
                f"--min-replica-count 0 --max-replica-count 1"
                + (" --preemptible" if preemptible else "")
                + " --wait"
            )
        ]
        playground_url = f"https://app.fireworks.ai/playground?model={full_dep}"

    return {
        "status": "PLAN_ONLY_NO_SPEND",
        "account_id": account_id,
        "model": full_model,
        "deployment": full_dep,
        "deployment_shape": "SERVERLESS_SMI" if mode == "smi" else (DEFAULT_MULTI_LORA_SHAPE if mode == "multi_lora" else DEFAULT_LIVE_MERGE_SHAPE),
        "gate_report_status": gate_status,
        "budget_envelope": envelope,
        "capy_custom_endpoint": {
            "settings_url": "https://capy.ai/settings/models",
            "connection_type": "Custom endpoint (OpenAI-compatible)",
            "base_url": FIREWORKS_INFERENCE_BASE_URL,
            "api_key_source": "FIREWORKS_API_KEY (from your account, never printed)",
            "model_id": capy_model_id,
        },
        "gen0_already_live_in_capy": {
            "model_id": "thinkingmachines/inkling-2-small",
            "billing": "Your Fireworks key ($0.30/1M in, $0.03/1M cached, $1.00/1M out; $0 idle)",
        },
        "playground_url": playground_url,
        "user_firectl_commands": firectl_cmds,
        "teardown_command": (
            "None required (SMI scales to $0/hr idle automatically)"
            if mode == "smi"
            else f"firectl deployment delete {deployment_id} -a {account_id} --ignore-checks"
        ),
        "prerequisites_before_deploy": [
            f"1. Confirm Fireworks Console monthly spend limit is set to <= ${budget_cap_usd:.0f}.",
            "2. Confirm target candidate passed all 5 gates in PromotionGateReport.",
            "3. Confirm explicit user approval right before routing any billable traffic.",
        ],
    }


def check_smi_readiness(*, api_key: str, account_id: str, model_id: str) -> dict[str, Any]:
    """Read-only ($0) probe of Fireworks base `inkling-2-small` and candidate model SMI status."""
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}

    def _get(url: str) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, {"error": exc.read().decode("utf-8", errors="replace")[:300]}

    full_model = model_id if model_id.startswith("accounts/") else f"accounts/{account_id}/models/{model_id}"
    st_base, base = _get(f"https://api.fireworks.ai/v1/{DEFAULT_BASE_MODEL}")
    st_mod, mod = _get(f"https://api.fireworks.ai/v1/{full_model}")
    base_refs = base.get("deployedModelRefs") or []
    mod_refs = mod.get("deployedModelRefs") or []
    smi_base_ready = bool(base.get("supportsServerless")) and len(base_refs) > 0
    smi_lora_deployed = bool(mod.get("supportsServerless")) and any(
        "serverless" in str(r).lower() for r in mod_refs if isinstance(r, dict)
    )
    return {
        "base_http": st_base,
        "base_model": DEFAULT_BASE_MODEL,
        "base_supports_serverless": base.get("supportsServerless"),
        "base_deployed_model_refs_count": len(base_refs),
        "smi_base_live": smi_base_ready,
        "candidate_http": st_mod,
        "candidate_model": full_model,
        "candidate_state": mod.get("state"),
        "candidate_supports_serverless": mod.get("supportsServerless"),
        "candidate_deployed_model_refs_count": len(mod_refs),
        "smi_candidate_deployed": smi_lora_deployed,
    }


def run_smoke_test(*, api_key: str, capy_model_id: str, timeout_s: int = 120) -> dict[str, Any]:
    """Verify HTTP 200 and valid OpenAI tool-call JSON response before pointing any Capy seat at it."""
    payload = {
        "model": capy_model_id,
        "max_tokens": 1024,
        "temperature": 0.0,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "ping_archive",
                    "description": "Verify tool-call schema emission.",
                    "parameters": {
                        "type": "object",
                        "properties": {"source": {"type": "string"}},
                        "required": ["source"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "Call the ping_archive tool with source='oakland_tribune'."},
            {"role": "user", "content": "Run the archive connectivity check now."},
        ],
    }
    req = urllib.request.Request(
        f"{FIREWORKS_INFERENCE_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        status_code = resp.status
    elapsed_s = round(time.monotonic() - t0, 2)
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    tool_calls = msg.get("tool_calls") or []
    valid_tool_call = False
    if tool_calls:
        fn = (tool_calls[0] or {}).get("function") or {}
        if fn.get("name") == "ping_archive":
            try:
                args = json.loads(fn.get("arguments") or "{}")
                valid_tool_call = isinstance(args, dict) and args.get("source") == "oakland_tribune"
            except json.JSONDecodeError:
                valid_tool_call = False
    return {
        "http_status": status_code,
        "elapsed_s": elapsed_s,
        "finish_reason": choice.get("finish_reason"),
        "tool_calls_count": len(tool_calls),
        "valid_tool_call_json": valid_tool_call,
        "usage": body.get("usage"),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Fail-closed Fireworks <-> Capy deployment planner & verifier.")
    p.add_argument("--account-id", default=DEFAULT_ACCOUNT_ID)
    p.add_argument("--model-id", default="cosci-i2s-analysis-v4-rlvr")
    p.add_argument("--deployment-id", default="zodiac-i2s-canary")
    p.add_argument("--mode", choices=["smi", "multi_lora", "live_merge"], default="smi")
    p.add_argument("--budget-cap-usd", type=float, default=100.0)
    p.add_argument("--preemptible", action="store_true")
    p.add_argument("--gate-report", type=Path, default=None)
    p.add_argument("--store-dir", type=Path, default=DEFAULT_RSI_STORE_DIR)
    p.add_argument("--generation", default=None)
    p.add_argument("--plan-only", action="store_true", default=True)
    p.add_argument("--check-smi-ready", action="store_true")
    p.add_argument("--deploy", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--teardown", action="store_true")
    p.add_argument("--confirm-paid-spend", action="store_true")
    p.add_argument("--force-teardown", action="store_true")
    args = p.parse_args()

    if not (args.deploy or args.smoke_test or args.teardown or args.check_smi_ready):
        plan = build_plan(
            account_id=args.account_id,
            model_id=args.model_id,
            deployment_id=args.deployment_id,
            mode=args.mode,
            budget_cap_usd=args.budget_cap_usd,
            preemptible=args.preemptible,
            gate_report_path=args.gate_report,
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    load_dotenv(REPO_ROOT / ".env")
    api_key = os.environ.get("FIREWORKS_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("FIREWORKS_API_KEY not found in environment/.env.")

    if args.check_smi_ready:
        status = check_smi_readiness(api_key=api_key, account_id=args.account_id, model_id=args.model_id)
        print(json.dumps(status, indent=2, sort_keys=True))
        return 0

    if args.teardown:
        ok, pinned = check_teardown_drain_guard(
            store_dir=args.store_dir,
            generation=args.generation,
            force_teardown=args.force_teardown,
        )
        if not ok:
            raise SystemExit(
                f"Teardown blocked: {len(pinned)} Capy threads still pinned to {args.generation}: {pinned}. "
                "Wait for drain or pass --force-teardown."
            )
        from fireworks import Fireworks

        client = Fireworks(api_key=api_key, account_id=args.account_id, timeout=60)
        client.deployments.delete(args.deployment_id, ignore_checks=True)
        print(json.dumps({"action": "teardown_requested", "deployment_id": args.deployment_id}, indent=2))
        return 0

    if not args.confirm_paid_spend:
        raise SystemExit(
            "Refusing billable action without --confirm-paid-spend (user requires explicit notification before any paid spend)."
        )

    capy_model_id = format_capy_model_id(
        account_id=args.account_id,
        model_id=args.model_id,
        deployment_id=args.deployment_id,
        mode=args.mode,
    )

    if args.smoke_test:
        res = run_smoke_test(api_key=api_key, capy_model_id=capy_model_id)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res["http_status"] == 200 and res["valid_tool_call_json"] else 1

    # --deploy path: requires passing 5-gate PromotionGateReport and refuses preemptible via SDK (user firectl only)
    validate_gate_report_or_raise(args.gate_report)
    if args.preemptible:
        raise SystemExit(
            "Preemptible deployments are only exposed via user-run `firectl deployment create --preemptible`; "
            "run --plan-only to get the exact firectl command."
        )

    from fireworks import Fireworks

    client = Fireworks(api_key=api_key, account_id=args.account_id, timeout=120)
    full_model = (
        args.model_id
        if args.model_id.startswith("accounts/")
        else f"accounts/{args.account_id}/models/{args.model_id}"
    )
    if args.mode == "multi_lora":
        client.deployments.create(
            base_model=DEFAULT_BASE_MODEL,
            deployment_id=args.deployment_id,
            deployment_shape=DEFAULT_MULTI_LORA_SHAPE,
            enable_addons=True,
            min_replica_count=0,
            max_replica_count=1,
        )
    else:
        client.deployments.create(
            base_model=full_model,
            deployment_id=args.deployment_id,
            deployment_shape=DEFAULT_LIVE_MERGE_SHAPE,
            min_replica_count=0,
            max_replica_count=1,
        )
    print(
        json.dumps(
            {
                "action": "deployment_created",
                "deployment_id": args.deployment_id,
                "mode": args.mode,
                "capy_model_id": capy_model_id,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
