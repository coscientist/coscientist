from __future__ import annotations

import inspect
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from coscientist.fireworks_guard import BillingGuardError, FireworksRunConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gate2_free_smoke  # noqa: E402


def test_real_fireworks_client_signature_and_sdk_validators() -> None:
    """Guard against regressions of Astra C2, C3, and Pass 1 constructor findings."""
    from fireworks.training import tinker
    from fireworks.training.sdk import FireworksClient
    from fireworks.training.sdk.client import qualify_snapshot_name

    sig = inspect.signature(FireworksClient.__init__)
    assert "account_id" not in sig.parameters
    assert "api_key" in sig.parameters
    assert qualify_snapshot_name("1234abcd", "b0") == "b0-1234abcd"
    assert hasattr(tinker, "Datum")


def _make_sdk_faithful_double(
    *,
    account_id: str = "sunghyuncho",
    session_state: str | None = "READY",
    session_lookup_returns_none: bool = False,
    omit_session_lookup: bool = False,
    run_tier: str = "FREE",
    fail_on_fb: bool = False,
    fail_on_create_lora: bool = False,
    malformed_termination: bool = False,
    empty_sample_text: bool = False,
    empty_metrics: bool = False,
    delete_fails: bool = False,
    close_fails: bool = False,
    promote_returns: object = "DEFAULT",
    list_delay_s: float = 0.0,
    tokenizer_delay_s: float = 0.0,
    download_status: int = 403,
    download_body: dict | None = None,
    include_others1_row: bool = False,
    raise_secret_url_error: bool = False,
):
    from fireworks.training.sdk.client import qualify_snapshot_name

    events: dict[str, object] = {
        "service_constructed": False,
        "lora_created": False,
        "reserved_sessions": [],
        "deleted_sessions": [],
        "service_closed": False,
        "fw_closed": False,
        "call_trace": [],
    }
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"

    class _Fut:
        def __init__(self, val):
            self._val = val

        def result(self, timeout=None):
            return self._val

    class _FakeDatum:
        def __init__(self):
            self.model_input = [1, 2, 3]
            self.loss_fn_inputs = {"weights": [0.0, 0.5, 0.5]}

    class _FakeRenderedWrapper:
        """Mirrors real `RenderedSupervisedDatum` wrapper (lacks `model_input`, exposes `.datum`)."""

        def __init__(self):
            self.datum = _FakeDatum()

    class _FakeFW:
        def __init__(self, api_key=None, base_url="https://api.fireworks.ai"):
            self.account_id = account_id
            self._reserved: dict[str, dict] = {}

        def reserve_training_session(self, session_id: str, *, display_name: str):
            sname = f"accounts/{account_id}/trainingSessions/{session_id}"
            self._reserved[sname] = {"name": sname, "displayName": display_name, "state": session_state}
            events["reserved_sessions"].append(sname)  # type: ignore[union-attr]
            return self._reserved[sname]

        def delete_training_session(self, name: str):
            if delete_fails:
                raise RuntimeError("delete failed")
            events["deleted_sessions"].append(name)  # type: ignore[union-attr]

        def get_training_session(self, name: str):
            events["call_trace"].append("probe")  # type: ignore[union-attr]
            if session_lookup_returns_none:
                return None
            return {"name": name, "state": session_state}

        def get_training_run(self, rid: str):
            return {"name": rid, "state": "ACTIVE", "trainingTier": run_tier}

        def list_training_session_checkpoints(self, sname: str):
            if list_delay_s > 0:
                time.sleep(list_delay_s)
            rows = []
            if include_others1_row:
                rows.append(
                    {
                        "name": f"{sname}/checkpoints/{run_id}-others1",
                        "checkpointName": f"{run_id}-others1",
                        "promotable": True,
                        "createTime": "2026-12-22T00:00:01Z",
                    }
                )
            s1_qual = qualify_snapshot_name(client_sid, "s1")
            rows.append(
                {
                    # Real control-plane schema: NO `path` field! (Astra C3)
                    "name": f"{sname}/checkpoints/{run_id}-{s1_qual}",
                    "checkpointName": f"{run_id}-{s1_qual}",
                    "promotable": True,
                    "createTime": "2026-12-22T00:00:00Z",
                }
            )
            return rows

        def promote_session_checkpoint(self, *, name, output_model_id, base_model):
            events["call_trace"].append(f"promote:{name}")  # type: ignore[union-attr]
            if promote_returns != "DEFAULT":
                return promote_returns
            return {"name": f"accounts/{account_id}/models/{output_model_id}"}

        def close(self):
            if close_fails:
                raise RuntimeError("fw close failed")
            events["fw_closed"] = True

    if omit_session_lookup:
        delattr(_FakeFW, "get_training_session")

    class _FakeSampler:
        def sample(self, **kwargs):
            events["call_trace"].append("sample")  # type: ignore[union-attr]
            return _Fut(SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2, 200006])]))

        def close(self):
            pass

    class _FakeTC:
        def __init__(self):
            self.run_id = run_id
            self.session_id = client_sid
            self._queue_state_logger = SimpleNamespace(free_tier=(run_tier == "FREE"))

        def save_weights_for_sampler(self, name: str):
            # Real SDK behavior: appends `-<tc.session_id>` (Astra C3)!
            qualified = qualify_snapshot_name(self.session_id, name)
            return _Fut(SimpleNamespace(path=f"{account_id}/{run_id}/{qualified}", snapshot_name=qualified))

        def save_state(self, name: str):
            return _Fut(SimpleNamespace(path=f"{account_id}/{run_id}/{name}"))

        def forward_backward(self, batch, loss_name):
            # Real SDK check: every element MUST have `.model_input` (Astra C2)!
            for d in batch:
                _ = d.model_input
            if raise_secret_url_error:
                raise RuntimeError("transport failed on https://storage.googleapis.com/obj?Signature=SECRET_DO_NOT_LEAK")
            if fail_on_fb:
                raise RuntimeError("injected forward_backward failure")
            metrics = {} if empty_metrics else {"loss:sum": 0.42}
            return _Fut(SimpleNamespace(metrics=metrics))

        def optim_step(self, params, emit_grad_norm_metrics=False):
            assert emit_grad_norm_metrics is True
            metrics = {} if empty_metrics else {"grad_norm:last": 0.15}
            return _Fut(SimpleNamespace(metrics=metrics))

    class _FakeService:
        def __init__(self, *, session_name: str):
            events["service_constructed"] = True
            self.training_session_name = session_name
            self._owned_runs: set[str] = set()

        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            return cls(session_name=name)

        def _owns_serverless_run(self, rid: str) -> bool:
            return rid in self._owned_runs

        def create_lora_training_client(self, **kwargs):
            assert kwargs["training_tier"] == "free"
            assert kwargs["train_unembed"] is False
            assert "alpha" in kwargs
            events["lora_created"] = True
            if fail_on_create_lora:
                raise RuntimeError("create_lora failed")
            tc = _FakeTC()
            self._owned_runs.add(tc.run_id)
            return tc

        def create_sampling_client(self, *, model_path, tokenizer):
            events["call_trace"].append("create_sampler")  # type: ignore[union-attr]
            return _FakeSampler()

        def delete_training_session(self):
            if delete_fails:
                raise RuntimeError("delete failed")
            events["deleted_sessions"].append(self.training_session_name)  # type: ignore[union-attr]

        def close(self):
            if close_fails:
                raise RuntimeError("service close failed")
            events["service_closed"] = True

    class _FakeRenderer:
        def build_generation_prompt(self, msgs):
            return msgs

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            term = SimpleNamespace(is_clean=not malformed_termination)
            content = "" if empty_sample_text else "theorem proof : Spec.TargetStatement := rfl"
            return ({"content": content}, term)

    class _FakeResp:
        def __init__(self):
            self.status_code = download_status

        def json(self):
            return download_body if download_body is not None else {}

    def _load_tok(model):
        if tokenizer_delay_s > 0:
            time.sleep(tokenizer_delay_s)
        return object()

    sdk = {
        "httpx": SimpleNamespace(get=lambda *a, **kw: _FakeResp()),
        "tinker": SimpleNamespace(SamplingParams=lambda **kw: kw, AdamParams=lambda **kw: kw),
        "FireworksClient": _FakeFW,
        "FiretitanServiceClient": _FakeService,
        "get_text_content": lambda msg: msg["content"],
        "build_renderer": lambda tok, model, name: _FakeRenderer(),
        "render_messages_to_datums": lambda msgs, renderer, max_seq_len, reduction="mean": [_FakeRenderedWrapper()],
        "load_tokenizer": _load_tok,
    }
    return sdk, events


def test_c1_c2_c3_clean_sdk_faithful_smoke_passes_with_double_probes(tmp_path: Path) -> None:
    """Full SDK-faithful pass: unwraps .datum, validates b0-<sid>/s1-<sid>, matches control-plane row, double-probes sampling."""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    secret_url = "https://storage.googleapis.com/secret-signed-url?Signature=DO_NOT_LOG"
    sdk, events = _make_sdk_faithful_double(
        download_status=200,
        download_body={"filenameToSignedUrls": {"adapter_model.safetensors": secret_url}},
        include_others1_row=True,  # Must ignore `others1` and select exact `<run_id>-s1-1234abcd`!
    )
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved for smoke", sdk_factory=sdk)
    assert res["evaluation"]["gate_passed"] is True, res
    assert res["evaluation"]["download_confirmed"] is True
    assert res["b0_path"].endswith("/b0-1234abcd")
    assert res["s1_path"].endswith("/s1-1234abcd")
    # Verify exact sequence: probe -> create_sampler -> probe -> sample (BOTH b0 and s1!)
    trace = events["call_trace"]
    assert trace[:8] == ["probe", "create_sampler", "probe", "sample", "probe", "create_sampler", "probe", "sample"]
    assert any("s1-1234abcd" in str(t) and "others1" not in str(t) for t in trace)
    run_dir = Path(res["run_dir"])
    assert secret_url not in (run_dir / "summary.json").read_text(encoding="utf-8")
    assert secret_url not in (run_dir / "events.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"session_lookup_returns_none": True},
        {"session_state": ""},
        {"session_state": "STATE_UNSPECIFIED"},
        {"session_state": "TRAINING_SESSION_STATE_UNSPECIFIED"},
        {"session_state": "EXPIRED"},
        {"omit_session_lookup": True},
        {"run_tier": "PAID"},
    ],
)
def test_c1_fail_closed_when_session_missing_unspecified_or_paid(tmp_path: Path, kwargs: dict) -> None:
    """Astra CRITICAL C1: missing (None), empty, unspecified, expired, or non-FREE run MUST block sampling!"""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, events = _make_sdk_faithful_double(**kwargs)
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk)
    assert res["evaluation"]["gate_passed"] is False
    assert "sample" not in events["call_trace"]


def test_h1_deadline_blocks_lora_creation_and_promotion(tmp_path: Path) -> None:
    """Astra HIGH H1: expired deadline after tokenizer delay must abort BEFORE create_lora."""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, events = _make_sdk_faithful_double(tokenizer_delay_s=0.06)
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", run_timeout_s=0.02, sdk_factory=sdk)
    assert events["lora_created"] is False
    assert res["evaluation"]["gate_passed"] is False
    assert res["deadline_exceeded"] is True


def test_h2_m2_recovery_session_persisted_before_lora_and_secret_redacted_in_errors(tmp_path: Path) -> None:
    """Astra HIGH H2 & MEDIUM M2: session name persisted even if create_lora+delete fail; secrets redacted in exceptions."""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, _ = _make_sdk_faithful_double(fail_on_create_lora=True, delete_fails=True)
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk)
    assert res["training_session_name"] is not None and "/trainingSessions/ts-" in res["training_session_name"]
    assert res["evaluation"]["gate_passed"] is False

    sdk2, _ = _make_sdk_faithful_double(raise_secret_url_error=True)
    res2 = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk2)
    run_dir = Path(res2["run_dir"])
    assert "SECRET_DO_NOT_LEAK" not in (run_dir / "summary.json").read_text(encoding="utf-8")
    assert "SECRET_DO_NOT_LEAK" not in (run_dir / "events.jsonl").read_text(encoding="utf-8")


def test_m1_rejects_empty_text_empty_promotion_null_url_and_close_failure(tmp_path: Path) -> None:
    """Astra MEDIUM M1 & H2: empty stop-only text, `{}` promotion, null URL, and close errors fail gate."""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    sdk_empty, _ = _make_sdk_faithful_double(empty_sample_text=True)
    r1 = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk_empty)
    assert r1["evaluation"]["gate_passed"] is False
    assert "b0_sample_clean" in r1["evaluation"]["hard_failures"]

    sdk_bad_prom, _ = _make_sdk_faithful_double(promote_returns={})
    r2 = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk_bad_prom)
    assert r2["evaluation"]["gate_passed"] is False

    sdk_null_url, _ = _make_sdk_faithful_double(
        download_status=200, download_body={"filenameToSignedUrls": {"a.safetensors": None}}
    )
    r3 = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk_null_url)
    assert r3["download_probe"]["self_serve_download_enabled"] is False
    assert r3["evaluation"]["gate_passed"] is False

    sdk_close_fail, _ = _make_sdk_faithful_double(close_fails=True)
    r4 = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk_close_fail)
    assert r4["evaluation"]["gate_passed"] is False
    assert "session_cleanup" in r4["evaluation"]["hard_failures"]


def test_l1_plan_only_cli_includes_train_unembed_and_versions(tmp_path: Path) -> None:
    paid_cfg = FireworksRunConfig(
        account_id="sunghyuncho",
        training_tier="paid",
        allow_paid_override=True,
        paid_approval_receipt="APPROVED-123",
    )
    with pytest.raises(BillingGuardError, match="free-only"):
        gate2_free_smoke.build_plan(paid_cfg)

    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "scripts" / "gate2_free_smoke.py"), "--plan-only"],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["training_tier"] == "free"
    assert plan["train_unembed"] is False
    assert plan["loss_reduction"] == "mean"
    assert "fireworks-ai" in plan["installed_packages"]
