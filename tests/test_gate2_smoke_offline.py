from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from coscientist.fireworks_guard import BillingGuardError, FireworksRunConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gate2_free_smoke  # noqa: E402


def test_real_fireworks_client_signature_has_no_account_id_kwarg() -> None:
    """Guard against regression of Astra's CRITICAL constructor finding."""
    from fireworks.training.sdk import FireworksClient

    sig = inspect.signature(FireworksClient.__init__)
    assert "account_id" not in sig.parameters
    assert "api_key" in sig.parameters


def _make_fake_sdk(
    *,
    account_id: str = "sunghyuncho",
    fail_on_fb: bool = False,
    malformed_termination: bool = False,
    empty_metrics: bool = False,
    delete_fails: bool = False,
    download_status: int = 403,
    download_body: dict | None = None,
):
    events = {"service_constructed": False, "session_deleted": False, "service_closed": False, "fw_closed": False}
    run_id = "run-0123456789abcdef0123456789abcdef"
    session_name = f"accounts/{account_id}/trainingSessions/ts-mock123"

    class _Fut:
        def __init__(self, val):
            self._val = val

        def result(self, timeout=None):
            return self._val

    class _FakeFW:
        def __init__(self, api_key=None, base_url="https://api.fireworks.ai"):
            self.account_id = account_id

        def list_training_session_checkpoints(self, sname):
            return [
                {
                    "name": f"{sname}/checkpoints/{run_id}-s1",
                    "checkpointName": "s1",
                    "path": f"{account_id}/{run_id}/s1",
                    "promotable": True,
                    "createTime": "2026-12-22T00:00:00Z",
                }
            ]

        def promote_session_checkpoint(self, *, name, output_model_id, base_model):
            return f"accounts/{account_id}/models/{output_model_id}"

        def close(self):
            events["fw_closed"] = True

    class _FakeSampler:
        def sample(self, **kwargs):
            return _Fut(SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2, 3])]))

        def close(self):
            pass

    class _FakeTC:
        def __init__(self):
            self.run_id = run_id

        def save_weights_for_sampler(self, name):
            return _Fut(SimpleNamespace(path=f"{account_id}/{run_id}/{name}"))

        def save_state(self, name):
            return _Fut(SimpleNamespace(path=f"{account_id}/{run_id}/{name}"))

        def forward_backward(self, batch, loss_name):
            if fail_on_fb:
                raise RuntimeError("injected forward_backward failure")
            metrics = {} if empty_metrics else {"loss:sum": 0.42}
            return _Fut(SimpleNamespace(metrics=metrics))

        def optim_step(self, params, emit_grad_norm_metrics=False):
            assert emit_grad_norm_metrics is True
            metrics = {} if empty_metrics else {"grad_norm:last": 0.15}
            return _Fut(SimpleNamespace(metrics=metrics))

    class _FakeService:
        def __init__(self, api_key=None, base_url=None):
            events["service_constructed"] = True
            self.training_session_name = session_name
            self.created_kwargs = None

        def create_lora_training_client(self, **kwargs):
            assert kwargs["training_tier"] == "free"
            assert "alpha" in kwargs
            self.created_kwargs = kwargs
            return _FakeTC()

        def create_sampling_client(self, *, model_path, tokenizer):
            return _FakeSampler()

        def delete_training_session(self):
            if delete_fails:
                raise RuntimeError("delete failed")
            events["session_deleted"] = True

        def close(self):
            events["service_closed"] = True

    class _FakeRenderer:
        def build_generation_prompt(self, msgs):
            return msgs

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            term = SimpleNamespace(is_clean=not malformed_termination)
            return ({"content": "theorem proof := rfl"}, term)

    class _FakeResp:
        def __init__(self):
            self.status_code = download_status

        def json(self):
            return download_body if download_body is not None else {}

    fake_httpx = SimpleNamespace(get=lambda *a, **kw: _FakeResp())
    fake_tinker = SimpleNamespace(
        SamplingParams=lambda **kw: kw,
        AdamParams=lambda **kw: kw,
    )

    sdk = {
        "httpx": fake_httpx,
        "tinker": fake_tinker,
        "FireworksClient": _FakeFW,
        "FiretitanServiceClient": _FakeService,
        "get_text_content": lambda msg: msg["content"],
        "build_renderer": lambda tok, model, name: _FakeRenderer(),
        "render_messages_to_datums": lambda msgs, renderer, max_seq_len, reduction="mean": [
            {"msgs": msgs, "reduction": reduction}
        ],
        "load_tokenizer": lambda model: object(),
    }
    return sdk, events


def test_smoke_account_mismatch_aborts_before_creating_session(tmp_path: Path) -> None:
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, events = _make_fake_sdk(account_id="wrong_account")
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved for smoke", sdk_factory=sdk)
    assert events["service_constructed"] is False
    assert events["fw_closed"] is True
    assert res["evaluation"]["gate_passed"] is False
    assert "Account mismatch" in (res["error"] or "")
    # Summary and journal were still durably written.
    run_dir = Path(res["run_dir"])
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "events.jsonl").is_file()


def test_smoke_failure_mid_run_preserves_recovery_summary_and_cleans_up(tmp_path: Path) -> None:
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, events = _make_fake_sdk(fail_on_fb=True)
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved for smoke", sdk_factory=sdk)
    assert events["session_deleted"] is True
    assert events["service_closed"] is True
    assert events["fw_closed"] is True
    assert res["evaluation"]["gate_passed"] is False
    assert res["b0_path"] is not None
    assert (Path(res["run_dir"]) / "summary.json").is_file()


def test_smoke_rejects_malformed_empty_metrics_and_failed_cleanup(tmp_path: Path) -> None:
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, _ = _make_fake_sdk(malformed_termination=True, empty_metrics=True, delete_fails=True)
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved for smoke", sdk_factory=sdk)
    ev = res["evaluation"]
    assert ev["gate_passed"] is False
    assert set(ev["hard_failures"]) >= {"b0_sample_clean", "s1_sample_clean", "sft_telemetry", "session_cleanup"}


def test_smoke_clean_pass_and_redacts_signed_urls(tmp_path: Path) -> None:
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    secret_url = "https://storage.googleapis.com/secret-signed-url?Signature=DO_NOT_LOG"
    sdk, events = _make_fake_sdk(
        download_status=200,
        download_body={"filenameToSignedUrls": {"adapter_model.safetensors": secret_url}},
    )
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved for smoke", sdk_factory=sdk)
    assert res["evaluation"]["gate_passed"] is True
    assert res["download_probe"]["self_serve_download_enabled"] is True
    assert events["session_deleted"] is True
    # Signed URLs must NEVER appear in summary.json or events.jsonl.
    run_dir = Path(res["run_dir"])
    assert secret_url not in (run_dir / "summary.json").read_text(encoding="utf-8")
    assert secret_url not in (run_dir / "events.jsonl").read_text(encoding="utf-8")


def test_smoke_rejects_paid_config_and_supports_plan_only_cli(tmp_path: Path) -> None:
    paid_cfg = FireworksRunConfig(
        account_id="sunghyuncho",
        training_tier="paid",
        allow_paid_override=True,
        paid_approval_receipt="APPROVED-123",
    )
    with pytest.raises(BillingGuardError, match="free-only"):
        gate2_free_smoke.build_plan(paid_cfg)
    with pytest.raises(BillingGuardError, match="free-only"):
        gate2_free_smoke.execute_smoke(paid_cfg, tmp_path, "Approved")

    free_cfg = FireworksRunConfig(account_id="sunghyuncho")
    with pytest.raises(BillingGuardError, match="approval_quote"):
        gate2_free_smoke.execute_smoke(free_cfg, tmp_path, "   ")

    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "gate2_free_smoke.py"), "--plan-only"],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["training_tier"] == "free"
    assert plan["loss_reduction"] == "mean"
