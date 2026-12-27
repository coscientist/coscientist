from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

from coscientist.rsi.models import PromotionGateReport, SlotLeaseState
from coscientist.rsi.slot_state import SlotLeaseStore

_DEPLOY_SPEC = importlib.util.spec_from_file_location(
    "deploy_fireworks_for_capy",
    Path(__file__).resolve().parents[2] / "scripts" / "rsi" / "deploy_fireworks_for_capy.py",
)
assert _DEPLOY_SPEC and _DEPLOY_SPEC.loader
_DEPLOY = importlib.util.module_from_spec(_DEPLOY_SPEC)
_DEPLOY_SPEC.loader.exec_module(_DEPLOY)


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def test_budget_envelope_and_plan_only_output() -> None:
    env_od = _DEPLOY.compute_budget_envelope(budget_cap_usd=100.0, mode="multi_lora", preemptible=False)
    assert env_od["hourly_rate_usd"] == 60.0
    assert env_od["max_runtime_minutes"] == 100

    env_pre = _DEPLOY.compute_budget_envelope(budget_cap_usd=100.0, mode="multi_lora", preemptible=True)
    assert env_pre["hourly_rate_usd"] == 30.0
    assert env_pre["max_runtime_minutes"] == 200

    env_smi = _DEPLOY.compute_budget_envelope(budget_cap_usd=100.0, mode="smi", preemptible=False)
    assert env_smi["hourly_rate_usd"] == 0.0
    assert env_smi["billing_model"] == "serverless_pay_per_token"
    assert env_smi["preemptible"] is False

    plan_smi = _DEPLOY.build_plan(
        account_id="sunghyuncho",
        model_id="coscientist-1p0",
        deployment_id="unused",
        mode="smi",
        budget_cap_usd=100.0,
        preemptible=False,
        gate_report_path=None,
    )
    assert plan_smi["deployment"] is None
    assert plan_smi["deployment_shape"] == "SERVERLESS_SMI"
    assert plan_smi["capy_custom_endpoint"]["model_id"] == "accounts/sunghyuncho/models/coscientist-1p0"

    plan = _DEPLOY.build_plan(
        account_id="sunghyuncho",
        model_id="zodiac-i2s-gen1",
        deployment_id="zodiac-i2s-canary",
        mode="multi_lora",
        budget_cap_usd=100.0,
        preemptible=False,
        gate_report_path=None,
    )
    assert plan["status"] == "PLAN_ONLY_NO_SPEND"
    assert plan["gate_report_status"] == "MISSING"
    assert plan["capy_custom_endpoint"]["base_url"] == "https://api.fireworks.ai/inference/v1"
    assert (
        plan["capy_custom_endpoint"]["model_id"]
        == "accounts/sunghyuncho/models/zodiac-i2s-gen1#accounts/sunghyuncho/deployments/zodiac-i2s-canary"
    )


def test_fail_closed_gate_and_teardown_drain_guard(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="missing passing PromotionGateReport"):
        _DEPLOY.validate_gate_report_or_raise(None)

    failed = PromotionGateReport(
        candidate_generation="zodiac-i2s-gen1",
        incumbent_generation="gen0-base",
        adapter_sha256=_sha("a"),
        dataset_sha256=_sha("d"),
        evaluator_revision="v1",
        serving_config_sha256=_sha("s"),
        gate_results={},
        passed=False,
        blocking_reasons=["Gate1 failed"],
    )
    fail_path = tmp_path / "failed_gate.json"
    fail_path.write_text(failed.model_dump_json(), encoding="utf-8")
    with pytest.raises(RuntimeError, match="FAILED"):
        _DEPLOY.validate_gate_report_or_raise(fail_path)

    store = SlotLeaseStore(tmp_path / "rsi_store")
    store.initialize_if_missing(SlotLeaseState(active_serving_gen="zodiac-i2s-gen1"))
    store.pin_thread_to_active_gen("jam_01ACTIVE0000000000000001")

    ok, pinned = _DEPLOY.check_teardown_drain_guard(
        store_dir=tmp_path / "rsi_store",
        generation="zodiac-i2s-gen1",
        force_teardown=False,
    )
    assert not ok
    assert pinned == ["jam_01ACTIVE0000000000000001"]

    ok_force, _ = _DEPLOY.check_teardown_drain_guard(
        store_dir=tmp_path / "rsi_store",
        generation="zodiac-i2s-gen1",
        force_teardown=True,
    )
    assert ok_force
