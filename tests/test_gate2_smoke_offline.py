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
    omit_owns_method: bool = False,
    omit_queue_logger: bool = False,
    omit_run_lookup: bool = False,
    session_training_tier: str | None = None,
    session_base_model: str | None = None,
    run_id_returned_by_lookup: str | None = None,
    mutate_client_sid_after_b0: bool = False,
    run_tier: str = "FREE",
    fail_on_fb: bool = False,
    fail_on_create_lora: bool = False,
    fail_from_reserved: bool = False,
    foreign_display_name: str | None = None,
    malformed_termination: bool = False,
    empty_sample_text: bool = False,
    empty_metrics: bool = False,
    delete_fails: bool = False,
    service_delete_fails_only: bool = False,
    close_fails: bool = False,
    close_delay_s: float = 0.0,
    promote_returns: object = "DEFAULT",
    contradictory_promotion_row: str | None = None,
    list_delay_s: float = 0.0,
    tokenizer_delay_s: float = 0.0,
    reserve_delay_s: float = 0.0,
    parse_delay_s: float = 0.0,
    sample_submit_delay_s: float = 0.0,
    future_raises_typeerror_once: bool = False,
    download_status: int = 403,
    download_body: dict | None = None,
    include_others1_row: bool = False,
    raise_secret_url_error: bool = False,
    raise_amz_secret_error: bool = False,
):
    from fireworks.training.sdk.client import qualify_snapshot_name

    events: dict[str, object] = {
        "service_constructed": False,
        "lora_created": False,
        "fb_called": False,
        "reserved_sessions": [],
        "deleted_sessions": [],
        "service_closed": False,
        "fw_closed": False,
        "call_trace": [],
        "future_result_calls": 0,
    }
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"

    class _Fut:
        def __init__(self, val, *, raise_te: bool = False):
            self._val = val
            self._raise_te = raise_te

        def result(self, timeout=None):
            events["future_result_calls"] = int(events["future_result_calls"]) + 1
            if self._raise_te:
                self._raise_te = False
                raise TypeError("internal future TypeError")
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
            if reserve_delay_s > 0:
                time.sleep(reserve_delay_s)
            sname = f"accounts/{account_id}/trainingSessions/{session_id}"
            disp = foreign_display_name if foreign_display_name is not None else display_name
            self._reserved[sname] = {"name": sname, "displayName": disp, "state": session_state}
            events["reserved_sessions"].append(sname)  # type: ignore[union-attr]
            events["call_trace"].append("reserved")  # type: ignore[union-attr]
            return self._reserved[sname]

        def delete_training_session(self, name: str):
            if delete_fails:
                raise RuntimeError("delete failed")
            events["deleted_sessions"].append(name)  # type: ignore[union-attr]
            events["call_trace"].append("deleted")  # type: ignore[union-attr]

        def get_training_session(self, name: str):
            events["call_trace"].append("probe")  # type: ignore[union-attr]
            if session_lookup_returns_none:
                return None
            base = dict(self._reserved.get(name) or {"name": name, "state": session_state})
            base["name"] = name
            base["state"] = session_state
            if session_training_tier is not None:
                base["trainingTier"] = session_training_tier
            if session_base_model is not None:
                base["baseModel"] = session_base_model
            return base

        def get_training_run(self, rid: str):
            ret_id = run_id_returned_by_lookup if run_id_returned_by_lookup is not None else rid
            return {"name": ret_id, "state": "ACTIVE", "trainingTier": run_tier}

        def list_training_session_checkpoints(self, sname: str):
            if list_delay_s > 0:
                time.sleep(list_delay_s)
            rows = []
            s1_qual = qualify_snapshot_name(client_sid, "s1")
            if contradictory_promotion_row == "wrong_name_right_cname":
                rows.append(
                    {
                        "name": f"{sname}/checkpoints/{run_id}-others1",
                        "checkpointName": f"{run_id}-{s1_qual}",
                        "promotable": True,
                        "createTime": "2026-12-22T00:00:01Z",
                    }
                )
                return rows
            if contradictory_promotion_row == "right_name_wrong_cname":
                rows.append(
                    {
                        "name": f"{sname}/checkpoints/{run_id}-{s1_qual}",
                        "checkpointName": f"{run_id}-others1",
                        "promotable": True,
                        "createTime": "2026-12-22T00:00:01Z",
                    }
                )
                return rows
            if include_others1_row:
                rows.append(
                    {
                        "name": f"{sname}/checkpoints/{run_id}-others1",
                        "checkpointName": f"{run_id}-others1",
                        "promotable": True,
                        "createTime": "2026-12-22T00:00:01Z",
                    }
                )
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
            if close_delay_s > 0:
                time.sleep(close_delay_s)
            if close_fails:
                raise RuntimeError("fw close failed")
            events["fw_closed"] = True

    if omit_session_lookup:
        delattr(_FakeFW, "get_training_session")
    if omit_run_lookup:
        delattr(_FakeFW, "get_training_run")

    class _FakeSampler:
        def __init__(self, route: str = ""):
            self.deployment_sampler = SimpleNamespace(model=route)

        def sample(self, **kwargs):
            if sample_submit_delay_s > 0:
                time.sleep(sample_submit_delay_s)
            events["call_trace"].append("sample")  # type: ignore[union-attr]
            return _Fut(
                SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2, 200006])]),
                raise_te=future_raises_typeerror_once,
            )

        def close(self):
            pass

    class _FakeTC:
        def __init__(self):
            self.run_id = run_id
            self.session_id = client_sid
            if not omit_queue_logger:
                self._queue_state_logger = SimpleNamespace(free_tier=(run_tier == "FREE"))

        def save_weights_for_sampler(self, name: str):
            qualified = qualify_snapshot_name(self.session_id, name)
            res = _Fut(SimpleNamespace(path=f"{account_id}/{run_id}/{qualified}", snapshot_name=qualified))
            if mutate_client_sid_after_b0 and name == "b0":
                self.session_id = "deadbeef"
            return res

        def save_state(self, name: str):
            return _Fut(SimpleNamespace(path=f"{account_id}/{run_id}/{name}"))

        def forward_backward(self, batch, loss_name):
            events["fb_called"] = True
            for d in batch:
                _ = d.model_input
            if raise_amz_secret_error:
                raise RuntimeError(
                    "S3 upload failed: https://bucket.s3.amazonaws.com/x?X-Amz-Signature=SECRET_AMZ_TOKEN_999&X-Amz-Credential=abc"
                )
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
            self.training_session_id = session_name.rsplit("/", 1)[-1]
            self._owned_runs: set[str] = set()

        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            if fail_from_reserved:
                raise RuntimeError("ownership marker mismatch on reserved session")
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
            return _FakeSampler(route=f"{self.training_session_name}/checkpoints/{model_path}")

        def delete_training_session(self):
            if delete_fails or service_delete_fails_only:
                raise RuntimeError("service delete failed")
            events["deleted_sessions"].append(self.training_session_name)  # type: ignore[union-attr]
            events["call_trace"].append("deleted")  # type: ignore[union-attr]

        def close(self):
            if close_delay_s > 0:
                time.sleep(close_delay_s)
            if close_fails:
                raise RuntimeError("service close failed")
            events["service_closed"] = True

    if omit_owns_method:
        delattr(_FakeService, "_owns_serverless_run")

    class _FakeRenderer:
        def build_generation_prompt(self, msgs):
            return msgs

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            if parse_delay_s > 0:
                time.sleep(parse_delay_s)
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
    # Verify exact sequence: reserved -> probe -> create_sampler -> probe -> sample (BOTH b0 and s1!)
    trace = [t for t in events["call_trace"] if t != "reserved" and t != "deleted"]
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
        {"omit_owns_method": True},
        {"omit_queue_logger": True},
        {"run_tier": "PAID"},
        {"omit_run_lookup": True, "session_training_tier": "PAID"},
        {"omit_run_lookup": True, "session_base_model": "accounts/fireworks/models/unrelated"},
        {"run_id_returned_by_lookup": "run-ffffffffffffffffffffffffffffffff"},
        {"mutate_client_sid_after_b0": True},
    ],
)
def test_c1_fail_closed_when_session_missing_unspecified_or_paid(tmp_path: Path, kwargs: dict) -> None:
    """Astra CRITICAL C1 (Pass 2 & Pass 3): missing evidence, wrong run ID, paid tier, or sid drift MUST block sampling!"""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, events = _make_sdk_faithful_double(**kwargs)
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk)
    assert res["evaluation"]["gate_passed"] is False
    assert "sample" not in events["call_trace"]


@pytest.mark.parametrize("mode", ["wrong_name_right_cname", "right_name_wrong_cname"])
def test_pass3_c3_contradictory_promotion_row_rejected(tmp_path: Path, mode: str) -> None:
    """Astra CRITICAL C3 Pass 3: contradictory `name` vs `checkpointName` MUST NOT promote wrong checkpoint!"""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, events = _make_sdk_faithful_double(contradictory_promotion_row=mode)
    res = gate2_free_smoke.execute_smoke(cfg, tmp_path, "Approved", sdk_factory=sdk)
    assert res["evaluation"]["gate_passed"] is False
    assert not any(str(t).startswith("promote:") for t in events["call_trace"])


def test_pass3_h1_no_double_result_and_parser_sampler_close_deadlines(tmp_path: Path) -> None:
    """Astra HIGH H1 Pass 3: internal TypeError called ONCE; delayed parser/sampler/close bounded by deadline."""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) Internal TypeError in future.result() must NOT invoke `.result()` twice!
    sdk_te, ev_te = _make_sdk_faithful_double(future_raises_typeerror_once=True)
    r_te = gate2_free_smoke.execute_smoke(cfg, tmp_path / "te", "Approved", sdk_factory=sdk_te)
    assert r_te["evaluation"]["gate_passed"] is False
    assert "TypeError" in (r_te["error"] or "")
    # Exactly 2 future calls total: save_b0 (1) + sample_b0 (1, failed once, NEVER retried!)
    assert ev_te["future_result_calls"] == 2

    # (b) Delayed parse_response prevents forward_backward from starting after expiry!
    sdk_parse, ev_parse = _make_sdk_faithful_double(parse_delay_s=0.08)
    r_parse = gate2_free_smoke.execute_smoke(cfg, tmp_path / "parse", "Approved", run_timeout_s=0.04, sdk_factory=sdk_parse)
    assert ev_parse["fb_called"] is False
    assert r_parse["deadline_exceeded"] is True
    assert r_parse["evaluation"]["gate_passed"] is False

    # (c) Blocking sampler.sample() submission bounded by deadline!
    sdk_sub, _ = _make_sdk_faithful_double(sample_submit_delay_s=0.25)
    t0 = time.monotonic()
    r_sub = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "sub", "Approved", run_timeout_s=0.06, cleanup_timeout_s=0.1, sdk_factory=sdk_sub
    )
    assert r_sub["deadline_exceeded"] is True
    assert r_sub["evaluation"]["gate_passed"] is False
    assert time.monotonic() - t0 < 0.45

    # (d) Delayed close exceeding run_timeout_s must fail gate!
    sdk_close, _ = _make_sdk_faithful_double(close_delay_s=0.08)
    r_close = gate2_free_smoke.execute_smoke(cfg, tmp_path / "close", "Approved", run_timeout_s=0.04, sdk_factory=sdk_close)
    assert r_close["evaluation"]["gate_passed"] is False
    assert r_close["deadline_exceeded"] is True


def test_pass3_h2_reservation_race_ownership_fallback_and_mandatory_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra HIGH H2 Pass 3: no deleted->reserved race, ownership-checked delete, REST fallback, mandatory journal/summary."""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) Delayed reservation MUST settle `reserved` BEFORE `deleted` (never `deleted -> reserved`)!
    sdk_race, ev_race = _make_sdk_faithful_double(reserve_delay_s=0.08)
    r_race = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "race", "Approved", run_timeout_s=0.03, cleanup_timeout_s=2.0, sdk_factory=sdk_race
    )
    assert r_race["evaluation"]["gate_passed"] is False
    trace = [t for t in ev_race["call_trace"] if t in ("reserved", "deleted")]
    assert trace == ["reserved", "deleted"], f"Unexpected reservation cleanup order: {trace}"

    # (b) Failed from_reserved with mismatched foreign displayName MUST NOT delete foreign session!
    sdk_foreign, ev_foreign = _make_sdk_faithful_double(
        fail_from_reserved=True, foreign_display_name="somebody-elses-session"
    )
    r_foreign = gate2_free_smoke.execute_smoke(cfg, tmp_path / "foreign", "Approved", sdk_factory=sdk_foreign)
    assert ev_foreign["deleted_sessions"] == []
    assert r_foreign["session_deleted"] is False
    assert r_foreign["evaluation"]["gate_passed"] is False

    # (c) Reserved session ALWAYS deletes via immutable `fw.delete_training_session(reserved_session_name)` even if service delete fails!
    sdk_fb, ev_fb = _make_sdk_faithful_double(service_delete_fails_only=True)
    r_fb = gate2_free_smoke.execute_smoke(cfg, tmp_path / "fallback", "Approved", sdk_factory=sdk_fb)
    assert r_fb["session_deleted"] is True
    assert len(ev_fb["deleted_sessions"]) == 1

    # (d) Pre-reservation journal failure aborts BEFORE reserving remote session!
    sdk_jfail, ev_jfail = _make_sdk_faithful_double()
    def _boom_journal(*a, **kw):
        raise OSError("disk full")
    monkeypatch.setattr(gate2_free_smoke, "_write_journal_record", _boom_journal)
    r_jfail = gate2_free_smoke.execute_smoke(cfg, tmp_path / "jfail", "Approved", sdk_factory=sdk_jfail)
    assert ev_jfail["reserved_sessions"] == []
    assert r_jfail["evaluation"]["gate_passed"] is False
    assert "persistence" in r_jfail["evaluation"]["hard_failures"]
    monkeypatch.undo()

    # (e) Final summary.json write failure flips gate_passed to False!
    sdk_sfail, _ = _make_sdk_faithful_double()
    orig_write = gate2_free_smoke._atomic_write_json
    def _fail_summary(path: Path, payload: dict):
        if path.name == "summary.json":
            raise OSError("readonly summary")
        return orig_write(path, payload)
    monkeypatch.setattr(gate2_free_smoke, "_atomic_write_json", _fail_summary)
    r_sfail = gate2_free_smoke.execute_smoke(cfg, tmp_path / "sfail", "Approved", sdk_factory=sdk_sfail)
    assert r_sfail["summary_write_error"] is not None
    assert r_sfail["evaluation"]["gate_passed"] is False
    assert "persistence" in r_sfail["evaluation"]["hard_failures"]


def test_pass3_m1_m2_whitespace_url_and_amz_signature_redaction(tmp_path: Path) -> None:
    """Astra M1 & M2 Pass 3: 'https://     ' rejected; X-Amz-Signature redacted in summary & journal."""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk_ws, _ = _make_sdk_faithful_double(
        download_status=200,
        download_body={"filenameToSignedUrls": {"adapter.safetensors": "https://     "}},
    )
    r_ws = gate2_free_smoke.execute_smoke(cfg, tmp_path / "ws_url", "Approved", sdk_factory=sdk_ws)
    assert r_ws["download_probe"]["self_serve_download_enabled"] is False
    assert r_ws["evaluation"]["download_confirmed"] is False
    assert r_ws["evaluation"]["gate_passed"] is False

    sdk_amz, _ = _make_sdk_faithful_double(raise_amz_secret_error=True)
    r_amz = gate2_free_smoke.execute_smoke(cfg, tmp_path / "amz_err", "Approved", sdk_factory=sdk_amz)
    run_dir = Path(r_amz["run_dir"])
    assert "SECRET_AMZ_TOKEN_999" not in (run_dir / "summary.json").read_text(encoding="utf-8")
    assert "SECRET_AMZ_TOKEN_999" not in (run_dir / "events.jsonl").read_text(encoding="utf-8")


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


def test_pass4_c1_dual_alias_tier_and_cross_account_run_name_rejected(tmp_path: Path) -> None:
    """Astra Pass 4 C1: contradictory trainingTier+training_tier AND cross-account full run name MUST block sampling."""
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) Dual alias contradiction: trainingTier='FREE' AND training_tier='PAID'
    sdk1, ev1 = _make_sdk_faithful_double(omit_run_lookup=True)
    orig_fw1 = sdk1["FireworksClient"]

    class _DualTierFW(orig_fw1):  # type: ignore[valid-type,misc]
        def get_training_session(self, name: str):
            row = super().get_training_session(name)
            row["trainingTier"] = "FREE"
            row["training_tier"] = "PAID"
            return row

    sdk1["FireworksClient"] = _DualTierFW
    r1 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "dual_tier", "Approved", sdk_factory=sdk1)
    assert r1["evaluation"]["gate_passed"] is False
    assert "sample" not in ev1["call_trace"]

    # (b) Cross-account full run name ending in the same run_id
    other_acct_run = "accounts/evil-other-account/trainingRuns/run-0123456789abcdef0123456789abcdef"
    sdk2, ev2 = _make_sdk_faithful_double(run_id_returned_by_lookup=other_acct_run)
    r2 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "cross_acct", "Approved", sdk_factory=sdk2)
    assert r2["evaluation"]["gate_passed"] is False
    assert "sample" not in ev2["call_trace"]


def test_pass4_real_sdk_sampling_client_cleanup_zero_pending_at_delete(tmp_path: Path) -> None:
    """
    Astra Pass 4 cleanup race regression against the REAL installed `FiretitanSamplingClient`:
    When a sample hangs past the deadline, Gate 2 MUST call `close(drain_timeout_s=0.0)` and
    wait for all pending samples to cancel/terminate BEFORE `delete_training_session()` runs!
    """
    import asyncio
    from fireworks.training.sdk.client import FiretitanSamplingClient

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    sdk, events = _make_sdk_faithful_double()
    state = {"pending_at_delete": None, "post_delete_requests": 0, "deleted": False, "sampler": None}

    class _SlowDeploymentSampler:
        async def sample_async(self, *args, **kwargs):
            if state["deleted"]:
                state["post_delete_requests"] += 1
            await asyncio.sleep(30.0)
            raise AssertionError("Should have been cancelled by close(drain_timeout_s=0.0)")

        async def aclose(self):
            pass

        def close(self):
            pass

    real_sampler = FiretitanSamplingClient.__new__(FiretitanSamplingClient)
    real_sampler._closed = False
    real_sampler._pending_lock = __import__("threading").Lock()
    real_sampler._pending = set()
    real_sampler._loop = None
    real_sampler._loop_thread = None
    real_sampler._drain_thread = None
    real_sampler._loop_lock = __import__("threading").Lock()
    real_sampler.deployment_sampler = _SlowDeploymentSampler()
    real_sampler._check_topk_prompt_logprobs_supported = lambda *a, **kw: None
    real_sampler._aclose_sampler = real_sampler.deployment_sampler.aclose
    real_sampler._sample_async_impl = real_sampler.deployment_sampler.sample_async
    state["sampler"] = real_sampler

    orig_svc = sdk["FiretitanServiceClient"]
    orig_fw_race = sdk["FireworksClient"]

    class _RealSamplerSvc(orig_svc):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            real_sampler.deployment_sampler.model = f"{self.training_session_name}/checkpoints/{model_path}"
            return real_sampler

    class _RealSamplerFW(orig_fw_race):  # type: ignore[valid-type,misc]
        def delete_training_session(self, name: str):
            with real_sampler._pending_lock:
                state["pending_at_delete"] = sum(1 for f in real_sampler._pending if not f.done())
            state["deleted"] = True
            return super().delete_training_session(name)

    sdk["FiretitanServiceClient"] = _RealSamplerSvc
    sdk["FireworksClient"] = _RealSamplerFW

    res = gate2_free_smoke.execute_smoke(
        cfg,
        tmp_path / "real_sdk_race",
        "Approved",
        run_timeout_s=0.12,
        op_timeout_s=0.10,
        cleanup_timeout_s=5.0,
        sdk_factory=sdk,
    )
    assert res["deadline_exceeded"] is True
    assert res["session_deleted"] is True
    assert state["pending_at_delete"] == 0, f"Deleted with pending samples: {state}"
    assert state["post_delete_requests"] == 0, f"Sample hit backend after delete: {state}"


def test_pass5_gate2_h3_h4_h5_h6_m4_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 5 Gate 2 regressions:
      - H3: Blocked sampler thread refuses to call delete_training_session() while thread_alive!
      - H4: Real SDK `_MappedAPIFuture` wrapping slow future is settled (or blocks delete if unsettled)!
      - H5: Service binding to different session fails with BillingGuardError and does NOT delete foreign session!
      - H6: Sampler-close exceptions fail gate; slow second admission probe blocks sample submission!
      - M4: Whitespace-padded promotion name, out-of-prefix checkpointName contradiction, and invalid-port URL rejected!
    """
    import concurrent.futures
    import threading
    from fireworks.training.sdk.client import AwaitableConcurrentFuture, _MappedAPIFuture

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) H5: Service bound to a DIFFERENT same-account session MUST fail and NEVER delete foreign session!
    sdk_h5, ev_h5 = _make_sdk_faithful_double()
    orig_svc5 = sdk_h5["FiretitanServiceClient"]

    class _MisboundSvc(orig_svc5):  # type: ignore[valid-type,misc]
        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            return cls(session_name="accounts/sunghyuncho/trainingSessions/ts-different")

    sdk_h5["FiretitanServiceClient"] = _MisboundSvc
    r_h5 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h5", "Approved", sdk_factory=sdk_h5)
    assert r_h5["evaluation"]["gate_passed"] is False
    assert "ts-different" not in str(ev_h5["deleted_sessions"])
    assert len(ev_h5["deleted_sessions"]) == 1  # Original reserved session WAS safely cleaned up!

    # (b) H6a: Sampler close raising exception MUST fail gate (never suppressed)!
    sdk_h6a, _ = _make_sdk_faithful_double()
    orig_svc6a = sdk_h6a["FiretitanServiceClient"]

    class _RaiseCloseSvc(orig_svc6a):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            s.close = lambda: (_ for _ in ()).throw(RuntimeError("sampler close boom"))
            return s

    sdk_h6a["FiretitanServiceClient"] = _RaiseCloseSvc
    r_h6a = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h6a", "Approved", sdk_factory=sdk_h6a)
    assert r_h6a["evaluation"]["gate_passed"] is False
    assert len(r_h6a["sampler_close_errors"]) >= 1
    assert "session_cleanup" in r_h6a["evaluation"]["hard_failures"]

    # (c) H6b: Slow second admission probe exceeding op_timeout_s MUST NOT submit sample()!
    sdk_h6b, ev_h6b = _make_sdk_faithful_double()
    orig_fw6b = sdk_h6b["FireworksClient"]
    probe_n = {"i": 0}

    class _SlowSecondProbeFW(orig_fw6b):  # type: ignore[valid-type,misc]
        def get_training_session(self, name: str):
            probe_n["i"] += 1
            if probe_n["i"] == 2:
                time.sleep(0.12)
            return super().get_training_session(name)

    sdk_h6b["FireworksClient"] = _SlowSecondProbeFW
    r_h6b = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "h6b", "Approved", run_timeout_s=1.0, op_timeout_s=0.05, sdk_factory=sdk_h6b
    )
    assert r_h6b["evaluation"]["gate_passed"] is False
    assert "sample" not in ev_h6b["call_trace"]

    # (d) H3: Blocked sampler background thread MUST block delete_training_session()!
    sdk_h3, ev_h3 = _make_sdk_faithful_double()
    orig_svc3 = sdk_h3["FiretitanServiceClient"]
    release_bg = threading.Event()
    bg_thread = threading.Thread(target=lambda: release_bg.wait(timeout=5.0), daemon=True)
    bg_thread.start()

    class _BlockedLoopSvc(orig_svc3):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            s._loop_thread = bg_thread
            return s

    sdk_h3["FiretitanServiceClient"] = _BlockedLoopSvc
    try:
        r_h3 = gate2_free_smoke.execute_smoke(
            cfg, tmp_path / "h3", "Approved", cleanup_timeout_s=0.15, sdk_factory=sdk_h3
        )
        assert r_h3["pending_work_before_delete"] is True
        assert r_h3["session_deleted"] is False
        assert ev_h3["deleted_sessions"] == []
        assert r_h3["evaluation"]["gate_passed"] is False
    finally:
        release_bg.set()
        bg_thread.join(timeout=1.0)

    # (e) H4: Real SDK `_MappedAPIFuture` wrapping unsettled `concurrent.futures.Future` blocks delete until settled!
    sdk_h4, ev_h4 = _make_sdk_faithful_double()
    orig_svc4 = sdk_h4["FiretitanServiceClient"]
    release_fb = threading.Event()
    inner_cf: concurrent.futures.Future[object] = concurrent.futures.Future()
    inner_cf.set_running_or_notify_cancel()

    def _finish_fb():
        release_fb.wait(timeout=5.0)
        if not inner_cf.done():
            inner_cf.set_result(SimpleNamespace(metrics={"loss:sum": 0.4}))

    fb_thread = threading.Thread(target=_finish_fb, daemon=True)

    class _MappedFutureSvc(orig_svc4):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kwargs):
            tc = super().create_lora_training_client(**kwargs)

            def _slow_fb(batch, loss_name):
                fb_thread.start()
                return _MappedAPIFuture(AwaitableConcurrentFuture(inner_cf), lambda x: x)

            tc.forward_backward = _slow_fb
            return tc

    sdk_h4["FiretitanServiceClient"] = _MappedFutureSvc
    try:
        r_h4 = gate2_free_smoke.execute_smoke(
            cfg, tmp_path / "h4", "Approved", op_timeout_s=0.08, cleanup_timeout_s=0.15, sdk_factory=sdk_h4
        )
        assert r_h4["pending_work_before_delete"] is True
        assert r_h4["session_deleted"] is False
        assert ev_h4["deleted_sessions"] == []
        assert r_h4["evaluation"]["gate_passed"] is False
    finally:
        release_fb.set()
        fb_thread.join(timeout=1.0)

    # (f) M4: Whitespace-padded promotion name, out-of-prefix contradiction, and invalid-port URL rejected!
    sname = "accounts/sunghyuncho/trainingSessions/ts-abc"
    rid = "run-0123456789abcdef0123456789abcdef"
    qual = "s1-1234abcd"
    with pytest.raises(RuntimeError, match="Contradictory"):
        gate2_free_smoke._select_exact_promotion_row(
            [{"name": f" {sname}/checkpoints/{rid}-{qual} ", "checkpointName": f"{rid}-{qual}", "promotable": True}],
            session_name=sname,
            run_id=rid,
            qualified_name=qual,
        )
    with pytest.raises(RuntimeError, match="Contradictory"):
        gate2_free_smoke._select_exact_promotion_row(
            [{"name": f"accounts/other/trainingSessions/ts-x/checkpoints/{rid}-other", "checkpointName": f"{rid}-{qual}", "promotable": True}],
            session_name=sname,
            run_id=rid,
            qualified_name=qual,
        )
    assert gate2_free_smoke._is_valid_signed_https_url("https://example.com:99999/adapter.safetensors") is False
    assert gate2_free_smoke._is_valid_signed_https_url("https://example.com:443/adapter.safetensors") is True


def test_pass6_gate2_c1_h3_h4_m1_m2_l3_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 6 Gate 2 regressions:
      - C1: Late service session-identity drift during final sample MUST NOT delete foreign session and MUST fail gate!
      - H3: Real SDK `FiretitanSamplingClient` clearing `_loop_thread=None` while thread is alive, OR suppressing transport close exception, MUST fail gate & block delete!
      - H4: Delayed `get_stop_sequences()` exceeding deadline MUST NOT submit sample()!
      - M1/M2: Delayed `from_reserved` closed during teardown; blocked `service.delete_training_session()` MUST NOT spawn concurrent REST fallback!
      - L3: Whitespace-only or numeric `checkpointName` rejected!
    """
    import asyncio
    import threading
    from fireworks.training.sdk.client import FiretitanSamplingClient

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) C1: Service identity mutates to `ts-different` during final sample -> MUST NOT delete `ts-different`!
    sdk_c1, ev_c1 = _make_sdk_faithful_double()
    orig_svc_c1 = sdk_c1["FiretitanServiceClient"]
    sample_count = {"n": 0}

    class _DriftingSvc(orig_svc_c1):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            orig_sample = s.sample

            def _drift_sample(**kw):
                sample_count["n"] += 1
                res = orig_sample(**kw)
                if sample_count["n"] == 2:
                    self.training_session_name = "accounts/sunghyuncho/trainingSessions/ts-different"
                return res

            s.sample = _drift_sample
            return s

    sdk_c1["FiretitanServiceClient"] = _DriftingSvc
    r_c1 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "c1_drift", "Approved", sdk_factory=sdk_c1)
    assert r_c1["session_identity_drift"] is True
    assert r_c1["evaluation"]["gate_passed"] is False
    assert "ts-different" not in str(ev_c1["deleted_sessions"])

    # (b) H3a: Real SDK sampler whose `close(drain_timeout_s=0)` clears `_loop_thread=None` while thread stays alive!
    sdk_h3a, ev_h3a = _make_sdk_faithful_double()
    orig_svc_h3a = sdk_h3a["FiretitanServiceClient"]
    release_t = threading.Event()
    alive_t = threading.Thread(target=lambda: release_t.wait(timeout=5.0), daemon=True)
    alive_t.start()

    class _NullingCloseSampler:
        def __init__(self, inner):
            self._inner = inner
            self.deployment_sampler = inner.deployment_sampler
            self._loop_thread = alive_t
            self._pending_lock = threading.Lock()
            self._pending = set()

        def sample(self, **kw):
            return self._inner.sample(**kw)

        def close(self, drain_timeout_s=0.0):
            # Mimics FiretitanSamplingClient._shutdown_loop() clearing self._loop_thread = None even when alive!
            self._loop_thread = None

    class _NullingSvc(orig_svc_h3a):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            return _NullingCloseSampler(super().create_sampling_client(model_path=model_path, tokenizer=tokenizer))

    sdk_h3a["FiretitanServiceClient"] = _NullingSvc
    try:
        r_h3a = gate2_free_smoke.execute_smoke(
            cfg, tmp_path / "h3a", "Approved", cleanup_timeout_s=0.12, sdk_factory=sdk_h3a
        )
        assert r_h3a["pending_work_before_delete"] is True
        assert r_h3a["session_deleted"] is False
        assert ev_h3a["deleted_sessions"] == []
        assert r_h3a["evaluation"]["gate_passed"] is False
    finally:
        release_t.set()
        alive_t.join(timeout=1.0)

    # (c) H3b: Real `FiretitanSamplingClient` suppressing transport `aclose()` error MUST fail gate!
    sdk_h3b, _ = _make_sdk_faithful_double()

    class _FailingAcloseTransport:
        async def sample_async(self, *a, **kw):
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2, 200006])])

        async def aclose(self):
            raise RuntimeError("transport aclose failed inside SDK")

        def close(self):
            pass

    def _make_real_failing_close_sampler():
        rs = FiretitanSamplingClient.__new__(FiretitanSamplingClient)
        rs._closed = False
        rs._pending_lock = threading.Lock()
        rs._pending = set()
        rs._loop = None
        rs._loop_thread = None
        rs._drain_thread = None
        rs._loop_lock = threading.Lock()
        rs.deployment_sampler = _FailingAcloseTransport()
        rs._check_topk_prompt_logprobs_supported = lambda *a, **kw: None
        rs._aclose_sampler = rs.deployment_sampler.aclose
        rs._sample_async_impl = rs.deployment_sampler.sample_async
        return rs

    orig_svc_h3b = sdk_h3b["FiretitanServiceClient"]

    class _RealFailCloseSvc(orig_svc_h3b):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            rs = _make_real_failing_close_sampler()
            rs.deployment_sampler.model = f"{self.training_session_name}/checkpoints/{model_path}"
            return rs

    sdk_h3b["FiretitanServiceClient"] = _RealFailCloseSvc
    r_h3b = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h3b", "Approved", sdk_factory=sdk_h3b)
    assert len(r_h3b["sampler_close_errors"]) >= 1
    assert r_h3b["evaluation"]["gate_passed"] is False

    # (d) H4: Delayed `get_stop_sequences()` exceeding deadline MUST NOT call `sample()`!
    sdk_h4, ev_h4 = _make_sdk_faithful_double()
    orig_br = sdk_h4["build_renderer"]

    def _slow_stop_br(tok, model, name):
        r = orig_br(tok, model, name)
        def _slow_stops():
            time.sleep(0.12)
            return [200006]
        r.get_stop_sequences = _slow_stops
        return r

    sdk_h4["build_renderer"] = _slow_stop_br
    r_h4 = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "h4_stop", "Approved", run_timeout_s=0.08, op_timeout_s=0.05, sdk_factory=sdk_h4
    )
    assert "sample" not in ev_h4["call_trace"]
    assert r_h4["evaluation"]["gate_passed"] is False

    # (e) M2: Blocked immutable delete exceeding cleanup_timeout_s fails cleanly without spawning concurrent delete!
    sdk_m2, ev_m2 = _make_sdk_faithful_double()
    orig_fw_m2 = sdk_m2["FireworksClient"]
    release_del = threading.Event()

    class _BlockedDelFW(orig_fw_m2):  # type: ignore[valid-type,misc]
        def delete_training_session(self, name: str):
            release_del.wait(timeout=5.0)

    sdk_m2["FireworksClient"] = _BlockedDelFW
    try:
        r_m2 = gate2_free_smoke.execute_smoke(
            cfg, tmp_path / "m2_del", "Approved", cleanup_timeout_s=0.12, sdk_factory=sdk_m2
        )
        assert r_m2["session_deleted"] is False
        assert r_m2["pending_work_before_delete"] is True
        assert ev_m2["deleted_sessions"] == []
        assert r_m2["evaluation"]["gate_passed"] is False
    finally:
        release_del.set()

    # (f) L3: Whitespace-only and numeric `checkpointName` rejected alongside exact `name`!
    sname = "accounts/sunghyuncho/trainingSessions/ts-abc"
    rid = "run-0123456789abcdef0123456789abcdef"
    qual = "s1-1234abcd"
    for bad_cname in ("   ", 12345):
        with pytest.raises(RuntimeError, match="Malformed"):
            gate2_free_smoke._select_exact_promotion_row(
                [{"name": f"{sname}/checkpoints/{rid}-{qual}", "checkpointName": bad_cname, "promotable": True}],
                session_name=sname,
                run_id=rid,
                qualified_name=qual,
            )


def test_pass7_gate2_c1_c2_h3_m1_and_tracked_listing(tmp_path: Path) -> None:
    """
    Astra Pass 7 Gate 2 regressions:
      - C1: Immutable deletion targets ONLY our reserved session (never `service.delete_training_session()` TOCTOU!).
      - C2: Losing ownership or flipping `free_tier=False` DURING `get_training_session()` blocks sampling; standalone route rejected!
      - H3: With `logging.disable(logging.CRITICAL)`, real SDK `aclose()` error STILL fails gate!
      - M1: Already-completed late `from_reserved` service is closed during teardown!
      - Untracked listing: Blocked `list_training_session_checkpoints` blocks deletion!
    """
    import logging
    import threading
    from fireworks.training.sdk.client import FiretitanSamplingClient

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) C2: Flipping `free_tier=False` DURING `get_training_session()` blocks sampling!
    sdk_c2, ev_c2 = _make_sdk_faithful_double()
    orig_fw_c2 = sdk_c2["FireworksClient"]
    orig_svc_c2 = sdk_c2["FiretitanServiceClient"]
    tc_ref: list[object] = []

    class _CaptureTCSvc(orig_svc_c2):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kw):
            tc = super().create_lora_training_client(**kw)
            tc_ref.append(tc)
            return tc

    class _MidFlipFW(orig_fw_c2):  # type: ignore[valid-type,misc]
        def get_training_session(self, name: str):
            res = super().get_training_session(name)
            if tc_ref:
                tc_ref[0]._queue_state_logger.free_tier = False  # type: ignore[attr-defined]
            return res

    sdk_c2["FiretitanServiceClient"] = _CaptureTCSvc
    sdk_c2["FireworksClient"] = _MidFlipFW
    r_c2 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "c2_midflip", "Approved", sdk_factory=sdk_c2)
    assert "sample" not in ev_c2["call_trace"]
    assert r_c2["evaluation"]["gate_passed"] is False

    # (b) H3: Under `logging.disable(logging.CRITICAL)`, real SDK `aclose()` exception MUST STILL fail gate!
    sdk_h3, _ = _make_sdk_faithful_double()

    class _FailingAclose:
        async def sample_async(self, *a, **kw):
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2, 200006])])

        async def aclose(self):
            raise RuntimeError("aclose boom under disabled logging")

        def close(self):
            pass

    def _mk_rs():
        rs = FiretitanSamplingClient.__new__(FiretitanSamplingClient)
        rs._closed = False
        rs._pending_lock = threading.Lock()
        rs._pending = set()
        rs._loop = None
        rs._loop_thread = None
        rs._drain_thread = None
        rs._loop_lock = threading.Lock()
        rs.deployment_sampler = _FailingAclose()
        rs._check_topk_prompt_logprobs_supported = lambda *a, **kw: None
        rs._aclose_sampler = rs.deployment_sampler.aclose
        rs._sample_async_impl = rs.deployment_sampler.sample_async
        return rs

    orig_svc_h3 = sdk_h3["FiretitanServiceClient"]

    class _FailCloseSvc(orig_svc_h3):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            rs = _mk_rs()
            rs.deployment_sampler.model = f"{self.training_session_name}/checkpoints/{model_path}"
            return rs

    sdk_h3["FiretitanServiceClient"] = _FailCloseSvc
    logging.disable(logging.CRITICAL)
    try:
        r_h3 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h3_nolog", "Approved", sdk_factory=sdk_h3)
    finally:
        logging.disable(logging.NOTSET)
    assert len(r_h3["sampler_close_errors"]) >= 1
    assert r_h3["evaluation"]["gate_passed"] is False

    # (c) M1: Late `from_reserved` completing BEFORE teardown MUST still be closed!
    sdk_m1, _ = _make_sdk_faithful_double()
    orig_svc_m1 = sdk_m1["FiretitanServiceClient"]
    late_closed = {"flag": False}

    class _LateFromReservedSvc(orig_svc_m1):  # type: ignore[valid-type,misc]
        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            time.sleep(0.06)
            inst = cls(session_name=name)
            inst.close = lambda: late_closed.__setitem__("flag", True)
            return inst

    sdk_m1["FiretitanServiceClient"] = _LateFromReservedSvc
    r_m1 = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "m1_late", "Approved", run_timeout_s=0.04, op_timeout_s=0.04, cleanup_timeout_s=2.0, sdk_factory=sdk_m1
    )
    assert late_closed["flag"] is True
    assert r_m1["evaluation"]["gate_passed"] is False

    # (d) Tracked checkpoint listing: blocked `list_training_session_checkpoints` blocks deletion!
    sdk_list, ev_list = _make_sdk_faithful_double()
    orig_fw_list = sdk_list["FireworksClient"]
    release_list = threading.Event()

    class _BlockedListFW(orig_fw_list):  # type: ignore[valid-type,misc]
        def list_training_session_checkpoints(self, sname: str):
            release_list.wait(timeout=5.0)
            return []

    sdk_list["FireworksClient"] = _BlockedListFW
    try:
        r_list = gate2_free_smoke.execute_smoke(
            cfg, tmp_path / "blocked_list", "Approved", promote_poll_s=0.08, cleanup_timeout_s=0.12, sdk_factory=sdk_list
        )
        assert r_list["pending_work_before_delete"] is True
        assert r_list["session_deleted"] is False
        assert ev_list["deleted_sessions"] == []
    finally:
        release_list.set()


def test_pass8_gate2_c81_h83_h85_h86_m83_m84_l81_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 8 Gate 2 regressions:
      - C8.1: Unloading `tc._unloading=True` AND session-only `fw` (missing run verification) FAIL CLOSED with 0 samples!
      - H8.3: `asyncio.CancelledError` during real SDK `aclose()` AND unclosed transport (`is_closed=False`) caught with logging disabled!
      - H8.5: Completed future raising built-in `TimeoutError` does NOT falsely mark `pending_work_before_delete=True`!
      - H8.6: Service completing AFTER teardown deadline reports `service_closed=False` AND is closed by post-teardown callback!
      - M8.3: Contradictory promotion rows (`promotable=True` + `promotable=False` for same checkpoint) REJECTED!
      - M8.4: `.invalid` host and empty-path URL rejected; `download_transfer_verified` is explicitly False!
      - L8.1: `service.training_session_id` mutating to `None` triggers `session_identity_drift=True`!
    """
    import asyncio
    import logging
    import threading
    from fireworks.training.sdk.client import FiretitanSamplingClient

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) C8.1a: Unloading training client (`_unloading = True`) MUST block sampling!
    sdk_unl, ev_unl = _make_sdk_faithful_double()
    orig_svc_unl = sdk_unl["FiretitanServiceClient"]

    class _UnloadingSvc(orig_svc_unl):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kw):
            tc = super().create_lora_training_client(**kw)
            tc._unloading = True
            return tc

    sdk_unl["FiretitanServiceClient"] = _UnloadingSvc
    r_unl = gate2_free_smoke.execute_smoke(cfg, tmp_path / "c81_unloading", "Approved", sdk_factory=sdk_unl)
    assert "sample" not in ev_unl["call_trace"]
    assert r_unl["evaluation"]["gate_passed"] is False

    # (b) C8.1b: Session-only FW client (neither `get_training_run` nor `_get`) MUST fail closed with 0 samples!
    sdk_norun, ev_norun = _make_sdk_faithful_double()
    orig_fw_norun = sdk_norun["FireworksClient"]

    class _SessionOnlyFW(orig_fw_norun):  # type: ignore[valid-type,misc]
        get_training_run = None  # type: ignore[assignment]

    sdk_norun["FireworksClient"] = _SessionOnlyFW
    r_norun = gate2_free_smoke.execute_smoke(cfg, tmp_path / "c81_session_only", "Approved", sdk_factory=sdk_norun)
    assert "sample" not in ev_norun["call_trace"]
    assert r_norun["evaluation"]["gate_passed"] is False

    # (b2) C8.1c: Real-SDK-shaped FW client (no `get_training_run`, uses `_get("/v1/.../trainingRuns/...")`)
    #             PASSES on HTTP 200 active FREE run, and FAILS CLOSED on HTTP 404 or PAID run!
    sdk_rest_ok, ev_rest_ok = _make_sdk_faithful_double()
    orig_fw_rest = sdk_rest_ok["FireworksClient"]
    rest_paths: list[str] = []

    class _RestRunOKFW(orig_fw_rest):  # type: ignore[valid-type,misc]
        get_training_run = None  # type: ignore[assignment]

        def _get(self, path: str, timeout: float = 30):
            rest_paths.append(path)
            rid = path.rsplit("/", 1)[-1]
            return SimpleNamespace(
                is_success=True,
                status_code=200,
                json=lambda: {
                    "name": f"accounts/sunghyuncho/trainingRuns/{rid}",
                    "state": "ACTIVE",
                    "trainingTier": "TRAINING_TIER_FREE",
                    "baseModel": cfg.base_model,
                },
            )

    sdk_rest_ok["FireworksClient"] = _RestRunOKFW
    r_rest_ok = gate2_free_smoke.execute_smoke(cfg, tmp_path / "c81_rest_ok", "Approved", sdk_factory=sdk_rest_ok)
    assert r_rest_ok["evaluation"]["gate_passed"] is True
    assert any("/trainingRuns/run-" in p for p in rest_paths)

    sdk_rest_404, ev_rest_404 = _make_sdk_faithful_double()
    orig_fw_404 = sdk_rest_404["FireworksClient"]

    class _RestRun404FW(orig_fw_404):  # type: ignore[valid-type,misc]
        get_training_run = None  # type: ignore[assignment]

        def _get(self, path: str, timeout: float = 30):
            return SimpleNamespace(is_success=False, status_code=404, json=lambda: {})

    sdk_rest_404["FireworksClient"] = _RestRun404FW
    r_rest_404 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "c81_rest_404", "Approved", sdk_factory=sdk_rest_404)
    assert "sample" not in ev_rest_404["call_trace"]
    assert r_rest_404["evaluation"]["gate_passed"] is False

    # (c) H8.3: `asyncio.CancelledError` during real SDK `aclose()` AND `is_closed=False` caught with logging disabled!
    sdk_h83, _ = _make_sdk_faithful_double()

    class _CancelledTransport:
        def __init__(self) -> None:
            self.is_closed = False
            self.model = ""

        async def sample_async(self, *a, **kw):
            return SimpleNamespace(sequences=[SimpleNamespace(tokens=[1, 2, 200006])])

        async def aclose(self):
            raise asyncio.CancelledError("cancelled during transport close")

        def close(self):
            pass

    orig_svc_h83 = sdk_h83["FiretitanServiceClient"]

    class _CancelledCloseSvc(orig_svc_h83):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            rs = FiretitanSamplingClient.__new__(FiretitanSamplingClient)
            rs._closed = False
            rs._pending_lock = threading.Lock()
            rs._pending = set()
            rs._loop = None
            rs._loop_thread = None
            rs._drain_thread = None
            rs._loop_lock = threading.Lock()
            t = _CancelledTransport()
            t.model = f"{self.training_session_name}/checkpoints/{model_path}"
            rs.deployment_sampler = t
            rs._check_topk_prompt_logprobs_supported = lambda *a, **kw: None
            rs._aclose_sampler = t.aclose
            rs._sample_async_impl = t.sample_async
            return rs

    sdk_h83["FiretitanServiceClient"] = _CancelledCloseSvc
    logging.disable(logging.CRITICAL)
    try:
        r_h83 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h83_cancelled", "Approved", sdk_factory=sdk_h83)
    finally:
        logging.disable(logging.NOTSET)
    assert len(r_h83["sampler_close_errors"]) >= 1
    assert r_h83["evaluation"]["gate_passed"] is False

    # (d) H8.5: Completed future immediately raising built-in `TimeoutError` does NOT block session deletion!
    sdk_h85, ev_h85 = _make_sdk_faithful_double()
    orig_svc_h85 = sdk_h85["FiretitanServiceClient"]

    class _InstantTimeoutSaveSvc(orig_svc_h85):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kw):
            tc = super().create_lora_training_client(**kw)
            tc.save_weights_for_sampler = lambda name: (_ for _ in ()).throw(TimeoutError("instant settled timeout"))
            return tc

    sdk_h85["FiretitanServiceClient"] = _InstantTimeoutSaveSvc
    r_h85 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h85_timeout_exc", "Approved", sdk_factory=sdk_h85)
    assert r_h85["pending_work_before_delete"] is False
    assert r_h85["session_deleted"] is True
    assert len(ev_h85["deleted_sessions"]) == 1

    # (e) H8.6: Service completing AFTER teardown expires reports `service_closed=False` AND is closed on completion!
    sdk_h86, _ = _make_sdk_faithful_double()
    orig_svc_h86 = sdk_h86["FiretitanServiceClient"]
    release_h86 = threading.Event()
    post_closed = threading.Event()

    class _VeryLateSvc(orig_svc_h86):  # type: ignore[valid-type,misc]
        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            release_h86.wait(timeout=5.0)
            inst = cls(session_name=name)
            inst.close = lambda: post_closed.set()
            return inst

    sdk_h86["FiretitanServiceClient"] = _VeryLateSvc
    try:
        r_h86 = gate2_free_smoke.execute_smoke(
            cfg, tmp_path / "h86_post_teardown", "Approved", run_timeout_s=0.04, op_timeout_s=0.04, cleanup_timeout_s=0.08, sdk_factory=sdk_h86
        )
        assert r_h86["service_closed"] is False
        assert r_h86["pending_work_before_delete"] is True
        assert r_h86["session_deleted"] is False
    finally:
        release_h86.set()
    assert post_closed.wait(timeout=2.0) is True

    # (f) M8.3: Conflicting promotable=True and promotable=False rows for the exact same checkpoint REJECTED!
    s_name = "accounts/sunghyuncho/trainingSessions/ts-m83"
    rid = "run-0123456789abcdef0123456789abcdef"
    full_ckpt = f"{s_name}/checkpoints/{rid}-s1-1234abcd"
    with pytest.raises(RuntimeError, match="Contradictory promotion"):
        gate2_free_smoke._select_exact_promotion_row(
            [
                {"name": full_ckpt, "checkpointName": f"{rid}-s1-1234abcd", "promotable": True},
                {"name": full_ckpt, "checkpointName": f"{rid}-s1-1234abcd", "promotable": False},
            ],
            session_name=s_name,
            run_id=rid,
            qualified_name="s1-1234abcd",
        )

    # (g) M8.4: `.invalid` host and empty-path URL rejected!
    assert gate2_free_smoke._is_valid_signed_https_url("https://example.invalid") is False
    assert gate2_free_smoke._is_valid_signed_https_url("https://storage.invalid/adapter.safetensors") is False
    assert gate2_free_smoke._is_valid_signed_https_url("https://storage.googleapis.com") is False
    assert gate2_free_smoke._is_valid_signed_https_url("https://storage.googleapis.com/bucket/adapter.safetensors") is True

    # (h) L8.1: `service.training_session_id` cleared to `None` triggers `session_identity_drift=True`!
    sdk_l81, _ = _make_sdk_faithful_double()
    orig_svc_l81 = sdk_l81["FiretitanServiceClient"]

    class _NullingSidSvc(orig_svc_l81):  # type: ignore[valid-type,misc]
        def close(self):
            super().close()

        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            orig_s = s.sample

            def _clear_sid(**kw):
                out = orig_s(**kw)
                self.training_session_id = None
                return out

            s.sample = _clear_sid
            return s

    sdk_l81["FiretitanServiceClient"] = _NullingSidSvc
    r_l81 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "l81_null_sid", "Approved", sdk_factory=sdk_l81)
    assert r_l81["session_identity_drift"] is True
    assert r_l81["evaluation"]["gate_passed"] is False


def test_pass9_gate2_c91_h91_h92_h93_m92_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 9 Gate 2 regressions:
      - C9.1: Wrong resource collection (`accounts/.../models/<run_id>`), deleted `training_session_id`
              attr, and `_service_closed=True` ALL fail closed with 0 samples!
      - H9.1: Service holder pool still active after `service.close()` returns MUST mark
              `service_closed=False`, `pending_work_before_delete=True`, and block deletion!
      - H9.2: Synchronous `asyncio.CancelledError` from `deployment_sampler.close()` MUST be
              caught, mark `sampler_has_pending_work=True`, record `sampler_close_errors`, and persist summary!
      - H9.3: Confirmed `b0` sampler shutdown failure MUST abort immediately BEFORE training or promotion!
      - M9.2: Settled `TimeoutError` from completed `service.close()` fails gate WITHOUT falsely blocking delete!
    """
    import asyncio
    import threading
    from coscientist.fireworks_guard import close_sampler_synchronously, sampler_has_pending_work

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) C9.1a: Wrong resource collection (`accounts/sunghyuncho/models/<run_id>`) blocked with 0 samples!
    sdk_col, ev_col = _make_sdk_faithful_double(
        run_id_returned_by_lookup="accounts/sunghyuncho/models/run-0123456789abcdef0123456789abcdef"
    )
    r_col = gate2_free_smoke.execute_smoke(cfg, tmp_path / "c91_wrong_col", "Approved", sdk_factory=sdk_col)
    assert "sample" not in ev_col["call_trace"]
    assert r_col["evaluation"]["gate_passed"] is False

    # (b) C9.1b: Missing `training_session_id` attribute AND `_service_closed=True` blocked with 0 samples!
    for label, mutator in (
        ("del_sid", lambda s: delattr(s, "training_session_id")),
        ("svc_closed", lambda s: setattr(s, "_service_closed", True)),
    ):
        sdk_c, ev_c = _make_sdk_faithful_double()
        orig_svc = sdk_c["FiretitanServiceClient"]

        class _MutSvc(orig_svc):  # type: ignore[valid-type,misc]
            def create_lora_training_client(self, **kw):
                tc = super().create_lora_training_client(**kw)
                mutator(self)
                return tc

        sdk_c["FiretitanServiceClient"] = _MutSvc
        rc = gate2_free_smoke.execute_smoke(cfg, tmp_path / f"c91_{label}", "Approved", sdk_factory=sdk_c)
        assert "sample" not in ev_c["call_trace"]
        assert rc["evaluation"]["gate_passed"] is False

    # (c) H9.1: Active SDK holder HTTP pool after `service.close()` returns MUST block deletion!
    sdk_h91, ev_h91 = _make_sdk_faithful_double()
    orig_svc_h91 = sdk_h91["FiretitanServiceClient"]
    release_pool = threading.Event()
    pool_loop = asyncio.new_event_loop()
    pool_thread = threading.Thread(target=pool_loop.run_forever, daemon=True)
    pool_thread.start()

    class _BlockingPool:
        async def close(self):
            while not release_pool.is_set():
                await asyncio.sleep(0.01)

    class _SlowPoolHolder:
        def __init__(self) -> None:
            self._client_pools = {"train": _BlockingPool()}
            self._auxiliary_pools: list[object] = []

        def close(self) -> None:
            fut = asyncio.run_coroutine_threadsafe(self._client_pools["train"].close(), pool_loop)
            try:
                fut.result(timeout=0.05)
            except Exception:
                # Mimics real SDK InternalClientHolder.close() logging warning and returning early!
                pass

    class _PoolSvc(orig_svc_h91):  # type: ignore[valid-type,misc]
        def __init__(self, *, session_name: str):
            super().__init__(session_name=session_name)
            self.holder = _SlowPoolHolder()

        def close(self):
            self.holder.close()
            super().close()

    sdk_h91["FiretitanServiceClient"] = _PoolSvc
    try:
        r_h91 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h91_pool", "Approved", sdk_factory=sdk_h91)
        assert r_h91["service_closed"] is False
        assert r_h91["pending_work_before_delete"] is True
        assert r_h91["session_deleted"] is False
        assert ev_h91["deleted_sessions"] == []
        assert r_h91["evaluation"]["gate_passed"] is False
    finally:
        release_pool.set()
        time.sleep(0.05)
        pool_loop.call_soon_threadsafe(pool_loop.stop)
        pool_thread.join(timeout=1.0)
        pool_loop.close()

    # (d) H9.2 & H9.3: Sync `CancelledError` in `b0` sampler close caught, marks pending, aborts BEFORE training/promotion!
    sdk_h92, ev_h92 = _make_sdk_faithful_double()
    orig_svc_h92 = sdk_h92["FiretitanServiceClient"]

    class _SyncCancelSampler:
        def __init__(self, inner, route: str):
            self._inner = inner
            self.deployment_sampler = SimpleNamespace(model=route, is_closed=False, close=self._boom)

        def _boom(self):
            raise asyncio.CancelledError("sync transport cancelled")

        def sample(self, **kw):
            return self._inner.sample(**kw)

        def close(self, drain_timeout_s=0.0):
            self.deployment_sampler.close()

    created_sync_cancel: list[object] = []

    class _SyncCancelSvc(orig_svc_h92):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            inner = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            s = _SyncCancelSampler(inner, f"{self.training_session_name}/checkpoints/{model_path}")
            created_sync_cancel.append(s)
            return s

    sdk_h92["FiretitanServiceClient"] = _SyncCancelSvc
    r_h92 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h92_h93_cancel", "Approved", sdk_factory=sdk_h92)
    assert len(r_h92["sampler_close_errors"]) >= 1
    assert r_h92["pending_work_before_delete"] is True
    assert r_h92["session_deleted"] is False
    assert ev_h92["fb_called"] is False  # H9.3: ZERO training steps after b0 shutdown failure!
    assert r_h92["promoted_model"] is None  # H9.3: ZERO promotion attempts after b0 shutdown failure!
    assert created_sync_cancel and sampler_has_pending_work(created_sync_cancel[0]) is True

    # (e) M9.2: Completed `service.close()` raising settled `TimeoutError` does NOT block session deletion!
    sdk_m92, ev_m92 = _make_sdk_faithful_double()
    orig_svc_m92 = sdk_m92["FiretitanServiceClient"]

    class _SettledTimeoutCloseSvc(orig_svc_m92):  # type: ignore[valid-type,misc]
        def close(self):
            raise TimeoutError("settled service close timeout")

    sdk_m92["FiretitanServiceClient"] = _SettledTimeoutCloseSvc
    r_m92 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "m92_close_timeout", "Approved", sdk_factory=sdk_m92)
    assert r_m92["service_closed"] is False
    assert r_m92["pending_work_before_delete"] is False
    assert r_m92["session_deleted"] is True
    assert len(ev_m92["deleted_sessions"]) == 1
    assert r_m92["evaluation"]["gate_passed"] is False


def test_pass10_gate2_h101_h105_m101_l101_l103_l104_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 10 Gate 2 regressions:
      - H10.1a: Blocked holder loop where `pool.close()` NEVER enters (`_transport_closed=False`, `_closed=False`) blocks delete & fails gate!
      - H10.1b: Underlying HTTP client `close()` raising inside `pool.close()` (`asyncio.gather(..., return_exceptions=True)`) blocks delete & fails gate!
      - H10.5: Opaque sampler exposing only `sample`/`close` fails closed with 0 samples!
      - M10.1: Missing `reserve_training_session` fails closed immediately (no legacy unreserved fallback)!
      - L10.1: Whitespace-padded run ID (`" run-..."`) rejected with 0 samples!
      - L10.3: Unrelated custom class named `SamplingClientClosedError` is NOT swallowed by loop exception handler!
      - L10.4: Settled `TimeoutError("custom settled error")` from `service.close()` preserves original message!
    """
    import asyncio
    from coscientist.fireworks_guard import close_sampler_synchronously

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) H10.1a: Pool close NEVER entered (`_transport_closed=False`, pool `_closed=False`) -> blocks delete!
    sdk_unentered, ev_unentered = _make_sdk_faithful_double()
    orig_svc_u = sdk_unentered["FiretitanServiceClient"]

    class _UnenteredPool:
        def __init__(self) -> None:
            self._closed = False
            self._clients = [SimpleNamespace(is_closed=lambda: False, close=lambda: None)]
            self._retired_clients: list[object] = []

        async def close(self):
            self._closed = True

    class _BlockedLoopHolder:
        def __init__(self) -> None:
            self._closed = True
            self._transport_closed = False
            self._client_pools = {"train": _UnenteredPool()}
            self._auxiliary_pools: list[object] = []

        def close(self) -> None:
            # Simulates 5s loop block where close_pools() never even ran!
            pass

    class _UnenteredSvc(orig_svc_u):  # type: ignore[valid-type,misc]
        def __init__(self, *, session_name: str):
            super().__init__(session_name=session_name)
            self.holder = _BlockedLoopHolder()

        def close(self):
            self.holder.close()
            super().close()

    sdk_unentered["FiretitanServiceClient"] = _UnenteredSvc
    r_u = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h101_unentered", "Approved", sdk_factory=sdk_unentered)
    assert r_u["service_closed"] is False
    assert r_u["pending_work_before_delete"] is True
    assert r_u["session_deleted"] is False
    assert ev_unentered["deleted_sessions"] == []

    # (b) H10.1b: Underlying HTTP client `close()` raises & is swallowed by `pool.close()` -> STILL caught & blocks delete!
    sdk_cboom, ev_cboom = _make_sdk_faithful_double()
    orig_svc_cb = sdk_cboom["FiretitanServiceClient"]

    class _BoomClient:
        def __init__(self) -> None:
            self._open = True

        def is_closed(self) -> bool:
            return not self._open

        async def close(self) -> None:
            raise RuntimeError("http client aclose exploded")

    class _SwallowingPool:
        def __init__(self) -> None:
            self._closed = False
            self._clients = [_BoomClient()]
            self._retired_clients: list[object] = []

        async def close(self) -> None:
            self._closed = True
            clients = [*self._clients, *self._retired_clients]
            self._clients = []
            self._retired_clients = []
            await asyncio.gather(*(c.close() for c in clients), return_exceptions=True)

    class _SwallowingHolder:
        def __init__(self) -> None:
            self._closed = False
            self._transport_closed = False
            self._client_pools = {"train": _SwallowingPool()}
            self._auxiliary_pools: list[object] = []

        def close(self) -> None:
            self._closed = True
            self._transport_closed = True
            asyncio.run(self._client_pools["train"].close())

    class _SwallowSvc(orig_svc_cb):  # type: ignore[valid-type,misc]
        def __init__(self, *, session_name: str):
            super().__init__(session_name=session_name)
            self.holder = _SwallowingHolder()

        def close(self):
            self.holder.close()
            super().close()

    sdk_cboom["FiretitanServiceClient"] = _SwallowSvc
    r_cb = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h101_client_boom", "Approved", sdk_factory=sdk_cboom)
    assert r_cb["service_closed"] is False
    assert r_cb["pending_work_before_delete"] is True
    assert r_cb["session_deleted"] is False
    assert ev_cboom["deleted_sessions"] == []

    # (c) H10.5: Opaque sampler without routing metadata blocked with 0 samples!
    sdk_op, ev_op = _make_sdk_faithful_double()
    orig_svc_op = sdk_op["FiretitanServiceClient"]

    class _OpaqueOnlySampler:
        def sample(self, **kw):
            events_op.append("sample")
            return SimpleNamespace(result=lambda timeout=None: SimpleNamespace(sequences=[SimpleNamespace(tokens=[1])]))

        def close(self):
            pass

    events_op: list[str] = []

    class _OpaqueSvc(orig_svc_op):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            return _OpaqueOnlySampler()

    sdk_op["FiretitanServiceClient"] = _OpaqueSvc
    r_op = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h105_opaque", "Approved", sdk_factory=sdk_op)
    assert events_op == []
    assert r_op["evaluation"]["gate_passed"] is False

    # (d) M10.1: Missing `reserve_training_session` fails closed immediately without legacy fallback!
    sdk_m101, ev_m101 = _make_sdk_faithful_double()
    orig_fw_m101 = sdk_m101["FireworksClient"]

    class _NoReserveFW(orig_fw_m101):  # type: ignore[valid-type,misc]
        reserve_training_session = None  # type: ignore[assignment]

    sdk_m101["FireworksClient"] = _NoReserveFW
    r_m101 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "m101_no_res", "Approved", sdk_factory=sdk_m101)
    assert r_m101["evaluation"]["gate_passed"] is False
    assert ev_m101["service_constructed"] is False

    # (e) L10.1: Whitespace-padded run ID rejected with 0 samples!
    sdk_l101, ev_l101 = _make_sdk_faithful_double(
        run_id_returned_by_lookup=" run-0123456789abcdef0123456789abcdef"
    )
    r_l101 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "l101_ws_rid", "Approved", sdk_factory=sdk_l101)
    assert "sample" not in ev_l101["call_trace"]
    assert r_l101["evaluation"]["gate_passed"] is False

    # (f) L10.3: Custom class named `SamplingClientClosedError` NOT swallowed by loop exception handler!
    class SamplingClientClosedError(Exception):
        pass

    received_by_prev: list[object] = []
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(lambda _lp, ctx: received_by_prev.append(ctx.get("exception")))

    class _FakeLoopSampler:
        def __init__(self):
            self._loop = loop

        def close(self, drain_timeout_s=0.0):
            # Trigger loop exception handler with an unrelated fake SamplingClientClosedError!
            loop.call_exception_handler({"exception": SamplingClientClosedError("unrelated")})
            loop.close()

    close_sampler_synchronously(_FakeLoopSampler())
    assert len(received_by_prev) == 1 and isinstance(received_by_prev[0], SamplingClientClosedError)

    # (g) L10.4: Settled TimeoutError from `service.close()` preserves original message (NOT "exceeded deadline")!
    sdk_l104, _ = _make_sdk_faithful_double()
    orig_svc_l104 = sdk_l104["FiretitanServiceClient"]

    class _MsgTimeoutSvc(orig_svc_l104):  # type: ignore[valid-type,misc]
        def close(self):
            raise TimeoutError("custom settled close timeout msg")

    sdk_l104["FiretitanServiceClient"] = _MsgTimeoutSvc
    r_l104 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "l104_msg", "Approved", sdk_factory=sdk_l104)
    assert "custom settled close timeout msg" in str(r_l104["service_close_error"])
    assert "exceeded deadline" not in str(r_l104["service_close_error"])


def test_pass11_gate2_h111_m114_l111_l112_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 11 Gate 2 regressions:
      - H11.1a: Telemetry HTTP pool lazily created DURING `holder.close()` whose HTTP client `close()`
                raises (swallowed by `pool.close()`) MUST block session deletion & fail gate!
      - H11.1b: Service exposing NO `close()` method MUST block session deletion & fail gate!
      - M11.4: Failed prerequisite evidence (empty `b0`, missing training metrics, empty `s1`)
               MUST abort BEFORE training / checkpoint promotion!
      - L11.1: Subclass of real SDK `SamplingClientClosedError` is NOT swallowed by loop exception handler!
      - L11.2: Immediately settled `TimeoutError` well before deadline does NOT mark `deadline_exceeded=True`!
    """
    import asyncio
    from fireworks.training.sdk.client import SamplingClientClosedError as RealSdkClosedErr
    from coscientist.fireworks_guard import close_sampler_synchronously

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) H11.1a: Pool lazily created DURING holder.close() (mimics SDK telemetry flush!) with failing HTTP client
    sdk_tel, ev_tel = _make_sdk_faithful_double()
    orig_svc_tel = sdk_tel["FiretitanServiceClient"]

    class _LateBoomClient:
        def is_closed(self) -> bool:
            return False

        async def close(self) -> None:
            raise RuntimeError("telemetry http aclose exploded")

    class _LateTelemetryPool:
        def __init__(self) -> None:
            self._closed = False
            self._clients = [_LateBoomClient()]
            self._retired_clients: list[object] = []

        async def close(self) -> None:
            self._closed = True
            clients = [*self._clients, *self._retired_clients]
            self._clients = []
            self._retired_clients = []
            await asyncio.gather(*(c.close() for c in clients), return_exceptions=True)

    class _TelemetryFlushHolder:
        def __init__(self) -> None:
            self._closed = False
            self._transport_closed = False
            self._client_pools: dict[str, object] = {}
            self._auxiliary_pools: list[object] = []

        def _create_client_connection_pool(self):
            return _LateTelemetryPool()

        def close(self) -> None:
            self._closed = True
            # Lazily creates telemetry pool DURING shutdown (after close_service_synchronously's initial scan)!
            p = self._create_client_connection_pool()
            self._client_pools["telemetry"] = p
            self._transport_closed = True
            asyncio.run(p.close())

    class _TelSvc(orig_svc_tel):  # type: ignore[valid-type,misc]
        def __init__(self, *, session_name: str):
            super().__init__(session_name=session_name)
            self.holder = _TelemetryFlushHolder()

        def close(self):
            self.holder.close()
            super().close()

    sdk_tel["FiretitanServiceClient"] = _TelSvc
    r_tel = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h111_tel", "Approved", sdk_factory=sdk_tel)
    assert r_tel["service_closed"] is False
    assert r_tel["pending_work_before_delete"] is True
    assert r_tel["session_deleted"] is False
    assert ev_tel["deleted_sessions"] == []
    assert r_tel["evaluation"]["gate_passed"] is False

    # (b) H11.1b: Service exposing NO `close` method blocks deletion & fails gate!
    sdk_noclose, ev_noclose = _make_sdk_faithful_double()
    orig_svc_nc = sdk_noclose["FiretitanServiceClient"]

    class _NoCloseSvc(orig_svc_nc):  # type: ignore[valid-type,misc]
        close = None  # type: ignore[assignment]

    sdk_noclose["FiretitanServiceClient"] = _NoCloseSvc
    r_nc = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h111_noclose", "Approved", sdk_factory=sdk_noclose)
    assert r_nc["service_closed"] is False
    assert r_nc["pending_work_before_delete"] is True
    assert r_nc["session_deleted"] is False
    assert ev_noclose["deleted_sessions"] == []
    assert r_nc["evaluation"]["gate_passed"] is False

    # (c) M11.4: Failed prerequisites MUST abort BEFORE training / promotion!
    sdk_b0_empty, ev_b0_empty = _make_sdk_faithful_double(empty_sample_text=True)
    r_b0 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "m114_b0", "Approved", sdk_factory=sdk_b0_empty)
    assert ev_b0_empty["fb_called"] is False
    assert r_b0["promoted_model"] is None
    assert r_b0["evaluation"]["gate_passed"] is False

    # Missing training metrics -> aborts BEFORE promotion!
    sdk_no_metrics, ev_no_metrics = _make_sdk_faithful_double()
    orig_svc_nm = sdk_no_metrics["FiretitanServiceClient"]

    class _EmptyMetricsSvc(orig_svc_nm):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kw):
            tc = super().create_lora_training_client(**kw)
            orig_fb = tc.forward_backward

            def _empty_fb(data, loss_fn):
                orig_fb(data, loss_fn)
                return SimpleNamespace(result=lambda timeout=None: SimpleNamespace(metrics={}))

            tc.forward_backward = _empty_fb
            return tc

    sdk_no_metrics["FiretitanServiceClient"] = _EmptyMetricsSvc
    r_nm = gate2_free_smoke.execute_smoke(cfg, tmp_path / "m114_metrics", "Approved", sdk_factory=sdk_no_metrics)
    assert r_nm["promoted_model"] is None
    assert r_nm["evaluation"]["gate_passed"] is False

    # (d) L11.1: Subclass of real SDK SamplingClientClosedError is NOT swallowed!
    class _ClosedSubclass(RealSdkClosedErr):
        pass

    received: list[object] = []
    lp = asyncio.new_event_loop()
    lp.set_exception_handler(lambda _loop, ctx: received.append(ctx.get("exception")))

    class _FakeTask:
        def get_coro(self):
            return SimpleNamespace(__qualname__="FiretitanSamplingClient._sample_async")

    class _SubLoopSampler:
        def __init__(self) -> None:
            self._loop = lp

        def close(self, drain_timeout_s=0.0):
            lp.call_exception_handler({"exception": _ClosedSubclass("sub"), "future": _FakeTask()})
            lp.close()

    close_sampler_synchronously(_SubLoopSampler())
    assert len(received) == 1 and type(received[0]) is _ClosedSubclass

    # (e) L11.2: Immediately settled TimeoutError from sample() well before deadline -> deadline_exceeded=False!
    sdk_to, _ = _make_sdk_faithful_double()
    orig_svc_to = sdk_to["FiretitanServiceClient"]

    class _ImmediateTimeoutSvc(orig_svc_to):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)

            def _raise_to(**kw):
                return SimpleNamespace(result=lambda timeout=None: (_ for _ in ()).throw(TimeoutError("backend settled timeout")))

            s.sample = _raise_to
            return s

    sdk_to["FiretitanServiceClient"] = _ImmediateTimeoutSvc
    r_to = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "l112_settled", "Approved", run_timeout_s=30.0, op_timeout_s=10.0, sdk_factory=sdk_to
    )
    assert r_to["deadline_exceeded"] is False
    assert "backend settled timeout" in str(r_to["error"])
    assert r_to["evaluation"]["gate_passed"] is False


def test_pass12_gate2_h121_h122_l112_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 12 Gate 2 regressions:
      - H12.1a: Sampler lacking callable `close()` OR remaining explicitly open (`_closed=False`) blocks delete & fails gate!
      - H12.1b: Holder with non-callable pool `close` method blocks delete & fails gate!
      - H12.1c: Slow 280ms `sampler.close()` under 50ms cleanup allowance is bounded and runs ONCE (< 250ms total)!
      - H12.2a: `grad_norm=Infinity` with finite `grad_norm:last=0.4` aborts BEFORE promotion AND persists valid JSON!
      - H12.2b: Missing/non-finite `loss:sum` aborts BEFORE calling `optim_step` AND persists valid JSON!
      - L11.2a: Immediate settled `TimeoutError("upstream exceeded deadline")` keeps `deadline_exceeded=False`!
      - L11.2b: Immediate settled `TimeoutError` from `fw.close()` keeps `deadline_exceeded=False`!
    """
    import json
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) H12.1a: Sampler with no callable close() AND sampler staying explicitly open (_closed=False)
    for mode in ("no_close", "stays_open"):
        sdk_s, ev_s = _make_sdk_faithful_double()
        orig_svc_s = sdk_s["FiretitanServiceClient"]

        class _BadSamplerSvc(orig_svc_s):  # type: ignore[valid-type,misc]
            def create_sampling_client(self, *, model_path, tokenizer):
                inner = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
                if mode == "no_close":
                    inner.close = None
                else:
                    inner._closed = False
                    inner.close = lambda *a, **kw: None
                return inner

        sdk_s["FiretitanServiceClient"] = _BadSamplerSvc
        r_s = gate2_free_smoke.execute_smoke(cfg, tmp_path / f"h121_{mode}", "Approved", sdk_factory=sdk_s)
        assert r_s["pending_work_before_delete"] is True, mode
        assert r_s["session_deleted"] is False, mode
        assert ev_s["deleted_sessions"] == [], mode
        assert r_s["evaluation"]["gate_passed"] is False, mode

    # (b) H12.1b: Holder with non-callable pool `close` method blocks delete & fails gate!
    sdk_ncp, ev_ncp = _make_sdk_faithful_double()
    orig_svc_ncp = sdk_ncp["FiretitanServiceClient"]

    class _NonCallablePool:
        _closed = False
        _clients: list[object] = []
        _retired_clients: list[object] = []
        close = "not-callable"

    class _NonCallablePoolHolder:
        def __init__(self) -> None:
            self._closed = False
            self._transport_closed = False
            self._client_pools = {"telemetry": _NonCallablePool()}
            self._auxiliary_pools: list[object] = []

        def close(self) -> None:
            self._closed = True
            self._transport_closed = True

    class _NonCallablePoolSvc(orig_svc_ncp):  # type: ignore[valid-type,misc]
        def __init__(self, *, session_name: str):
            super().__init__(session_name=session_name)
            self.holder = _NonCallablePoolHolder()

        def close(self):
            self.holder.close()
            super().close()

    sdk_ncp["FiretitanServiceClient"] = _NonCallablePoolSvc
    r_ncp = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h121_ncpool", "Approved", sdk_factory=sdk_ncp)
    assert r_ncp["service_closed"] is False
    assert r_ncp["pending_work_before_delete"] is True
    assert r_ncp["session_deleted"] is False
    assert ev_ncp["deleted_sessions"] == []

    # (c) H12.1c: Slow 280ms sampler.close() runs ONCE and is bounded by 50ms cleanup_timeout_s!
    sdk_slowc, ev_slowc = _make_sdk_faithful_double()
    orig_svc_slowc = sdk_slowc["FiretitanServiceClient"]
    close_calls = {"n": 0}

    class _SlowCloseSvc(orig_svc_slowc):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            inner = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)

            def _slow_close(*a, **kw):
                close_calls["n"] += 1
                time.sleep(0.28)

            inner.close = _slow_close
            return inner

    sdk_slowc["FiretitanServiceClient"] = _SlowCloseSvc
    t0 = time.monotonic()
    r_slowc = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "h121_slowclose", "Approved", run_timeout_s=0.12, cleanup_timeout_s=0.05, sdk_factory=sdk_slowc
    )
    elapsed = time.monotonic() - t0
    assert close_calls["n"] == 1
    assert elapsed < 0.24
    assert r_slowc["pending_work_before_delete"] is True
    assert r_slowc["session_deleted"] is False
    assert ev_slowc["deleted_sessions"] == []

    # (d) H12.2a: `grad_norm=Infinity` alongside `grad_norm:last=0.4` aborts BEFORE promotion & persists strict JSON!
    sdk_infg, _ = _make_sdk_faithful_double()
    orig_svc_infg = sdk_infg["FiretitanServiceClient"]

    class _InfGradSvc(orig_svc_infg):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kw):
            tc = super().create_lora_training_client(**kw)
            tc.optim_step = lambda *a, **kw: SimpleNamespace(
                result=lambda timeout=None: SimpleNamespace(metrics={"grad_norm": float("inf"), "grad_norm:last": 0.4})
            )
            return tc

    sdk_infg["FiretitanServiceClient"] = _InfGradSvc
    r_infg = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h122_infgrad", "Approved", sdk_factory=sdk_infg)
    assert r_infg["promoted_model"] is None
    assert r_infg["summary_write_error"] is None
    assert r_infg["evaluation"]["gate_passed"] is False
    persisted = json.loads((Path(r_infg["run_dir"]) / "summary.json").read_text(encoding="utf-8"))
    assert persisted["evaluation"]["gate_passed"] is False

    # (e) H12.2b: Non-finite loss:sum aborts BEFORE calling optim_step AND persists strict JSON!
    sdk_nanl, _ = _make_sdk_faithful_double()
    orig_svc_nanl = sdk_nanl["FiretitanServiceClient"]
    optim_calls = {"n": 0}

    class _NanLossSvc(orig_svc_nanl):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kw):
            tc = super().create_lora_training_client(**kw)
            tc.forward_backward = lambda *a, **kw: SimpleNamespace(
                result=lambda timeout=None: SimpleNamespace(metrics={"loss:sum": float("nan")})
            )
            orig_opt = tc.optim_step

            def _track_opt(*a, **kw):
                optim_calls["n"] += 1
                return orig_opt(*a, **kw)

            tc.optim_step = _track_opt
            return tc

    sdk_nanl["FiretitanServiceClient"] = _NanLossSvc
    r_nanl = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h122_nanloss", "Approved", sdk_factory=sdk_nanl)
    assert optim_calls["n"] == 0
    assert r_nanl["promoted_model"] is None
    assert r_nanl["summary_write_error"] is None
    assert r_nanl["evaluation"]["gate_passed"] is False

    # (f) L11.2a: Immediate settled TimeoutError whose message contains "exceeded deadline" -> deadline_exceeded=False!
    sdk_msg, _ = _make_sdk_faithful_double()
    orig_svc_msg = sdk_msg["FiretitanServiceClient"]

    class _DeceptiveTimeoutSvc(orig_svc_msg):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            s.sample = lambda **kw: SimpleNamespace(
                result=lambda timeout=None: (_ for _ in ()).throw(TimeoutError("upstream exceeded deadline"))
            )
            return s

    sdk_msg["FiretitanServiceClient"] = _DeceptiveTimeoutSvc
    r_msg = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "l112_deceptive_msg", "Approved", run_timeout_s=30.0, op_timeout_s=10.0, sdk_factory=sdk_msg
    )
    assert r_msg["deadline_exceeded"] is False
    assert "upstream exceeded deadline" in str(r_msg["error"])

    # (g) L11.2b: Immediate settled TimeoutError from fw.close() -> deadline_exceeded=False!
    sdk_fwc, _ = _make_sdk_faithful_double()
    orig_fw_c = sdk_fwc["FireworksClient"]

    class _TimeoutCloseFW(orig_fw_c):  # type: ignore[valid-type,misc]
        def close(self):
            raise TimeoutError("settled rest close timeout")

    sdk_fwc["FireworksClient"] = _TimeoutCloseFW
    r_fwc = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "l112_fw_close", "Approved", run_timeout_s=30.0, op_timeout_s=10.0, sdk_factory=sdk_fwc
    )
    assert r_fwc["deadline_exceeded"] is False
    assert r_fwc["fw_closed"] is False
    assert "settled rest close timeout" in str(r_fwc["fw_close_error"])


def test_pass13_gate2_h131_h132_h133_m131_l131_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 13 Gate 2 & Guard regressions:
      - H13.1: Run deadline expiring during final download-response processing MUST STILL close the
               service under independent `cleanup_timeout_s` BEFORE session deletion (never skip close)!
      - H13.2: REST client (`FireworksClient`) with missing `close`, no-op `close`, or open `_sync_client`
               after `close()` MUST set `fw_closed=False` and `gate_passed=False`!
      - H13.3a: Held `_pending_lock` (350ms) under 25ms `join_timeout_s` returns in < 120ms!
      - H13.3b: Blocked sampler close worker is a daemon thread and does NOT delay Python process exit!
      - H13.3c: Sequential successful `close_sampler_synchronously()` calls invoke `close()` ONCE!
      - M13.1: Non-finite auxiliary optimizer metric on step 2 marks `sft_telemetry` FAIL (NOT PASS)!
      - L13.1: Completed future raising empty-message `TimeoutError()` at 90% of timeout stays plain
               `TimeoutError` (NOT `DeadlineExceededError`)!
    """
    import concurrent.futures
    import subprocess
    import sys
    import threading
    import time
    from coscientist.fireworks_guard import (
        DeadlineExceededError,
        close_sampler_synchronously,
        future_result_once,
        sampler_has_pending_work,
    )

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) H13.1: Run deadline expires during download-response `.json()` processing (with summary["error"] is None!)
    #     -> service STILL closes cleanly under independent cleanup_timeout_s BEFORE session deletion!
    sdk_h131, ev_h131 = _make_sdk_faithful_double(download_status=200)
    orig_get = sdk_h131["httpx"].get
    svc_closed_before_delete = {"ok": False}
    svc_state = {"closed": False}
    orig_svc_131 = sdk_h131["FiretitanServiceClient"]
    orig_fw_131 = sdk_h131["FireworksClient"]

    class _TrackedCloseSvc(orig_svc_131):  # type: ignore[valid-type,misc]
        def close(self):
            svc_state["closed"] = True
            super().close()

    class _CheckOrderFW(orig_fw_131):  # type: ignore[valid-type,misc]
        def delete_training_session(self, name: str):
            svc_closed_before_delete["ok"] = svc_state["closed"]
            return super().delete_training_session(name)

    def _slow_json_download_get(*a, **kw):
        resp = orig_get(*a, **kw)
        orig_json = resp.json

        def _slow_json():
            time.sleep(0.18)
            return orig_json()

        return SimpleNamespace(status_code=resp.status_code, json=_slow_json)

    sdk_h131["FiretitanServiceClient"] = _TrackedCloseSvc
    sdk_h131["FireworksClient"] = _CheckOrderFW
    sdk_h131["httpx"] = SimpleNamespace(get=_slow_json_download_get)
    r_131 = gate2_free_smoke.execute_smoke(
        cfg, tmp_path / "h131_dl_expire", "Approved", run_timeout_s=0.12, cleanup_timeout_s=2.0, sdk_factory=sdk_h131
    )
    assert r_131["error"] is None
    assert r_131["deadline_exceeded"] is True
    assert r_131["service_closed"] is True
    assert svc_closed_before_delete["ok"] is True
    assert r_131["session_deleted"] is True
    assert r_131["evaluation"]["gate_passed"] is False

    # (b) H13.2: REST client absent close, no-op close leaving `_sync_client` open, or open `_async_client`!
    for label in ("no_close", "noop_sync_open", "open_async"):
        sdk_fw, _ = _make_sdk_faithful_double()
        orig_fw_x = sdk_fw["FireworksClient"]

        class _OpenRestFW(orig_fw_x):  # type: ignore[valid-type,misc]
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                if label == "noop_sync_open":
                    self._sync_client = SimpleNamespace(is_closed=False)
                elif label == "open_async":
                    self._sync_client = SimpleNamespace(is_closed=True)
                    self._async_client = SimpleNamespace(is_closed=False)

            if label == "no_close":
                close = None  # type: ignore[assignment]
            else:
                def close(self):
                    if label == "open_async":
                        self._async_client = None  # Mimics SDK _RestClient.close() nulling ref before failed aclose!

        sdk_fw["FireworksClient"] = _OpenRestFW
        r_fw = gate2_free_smoke.execute_smoke(cfg, tmp_path / f"h132_{label}", "Approved", sdk_factory=sdk_fw)
        assert r_fw["fw_closed"] is False, label
        assert r_fw["evaluation"]["gate_passed"] is False, label

    # (c) H13.3a: Held `_pending_lock` (350ms) under 25ms `join_timeout_s` returns promptly (< 120ms)!
    held_lock = threading.Lock()
    held_lock.acquire()

    class _LockBlockedSampler:
        def __init__(self) -> None:
            self._pending_lock = held_lock
            self._pending: set[object] = set()

        def close(self, drain_timeout_s=0.0):
            with self._pending_lock:
                pass

    lock_sampler = _LockBlockedSampler()
    try:
        t0 = time.monotonic()
        with pytest.raises(DeadlineExceededError):
            close_sampler_synchronously(lock_sampler, join_timeout_s=0.025)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.12
        assert sampler_has_pending_work(lock_sampler) is True
    finally:
        held_lock.release()

    # (d) H13.3b: Blocked sampler close worker is daemon and does NOT delay Python interpreter exit!
    sub_code = (
        "import time\n"
        "from coscientist.fireworks_guard import close_sampler_synchronously, DeadlineExceededError\n"
        "class S:\n"
        "    def close(self):\n"
        "        time.sleep(30.0)\n"
        "try:\n"
        "    close_sampler_synchronously(S(), join_timeout_s=0.02)\n"
        "except DeadlineExceededError:\n"
        "    pass\n"
    )
    t_sub = time.monotonic()
    proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True, timeout=10.0)
    assert proc.returncode == 0
    assert time.monotonic() - t_sub < 6.0

    # (e) H13.3c: Sequential successful close_sampler_synchronously calls invoke close() ONCE!
    seq_calls = {"n": 0}

    class _IdempotentSampler:
        def __init__(self) -> None:
            self._closed = False

        def close(self) -> None:
            seq_calls["n"] += 1
            self._closed = True

    s_idem = _IdempotentSampler()
    close_sampler_synchronously(s_idem)
    close_sampler_synchronously(s_idem)
    assert seq_calls["n"] == 1

    # (f) M13.1: Non-finite auxiliary optimizer metric on step 2 marks `sft_telemetry` FAIL!
    sdk_m131, _ = _make_sdk_faithful_double()
    orig_svc_m131 = sdk_m131["FiretitanServiceClient"]
    step_counter = {"n": 0}

    class _AuxInfSvc(orig_svc_m131):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kw):
            tc = super().create_lora_training_client(**kw)
            orig_opt = tc.optim_step

            def _opt_aux(*a, **kw):
                step_counter["n"] += 1
                if step_counter["n"] == 2:
                    return SimpleNamespace(
                        result=lambda timeout=None: SimpleNamespace(
                            metrics={"grad_norm": 0.3, "aux_metric": float("inf")}
                        )
                    )
                return orig_opt(*a, **kw)

            tc.optim_step = _opt_aux
            return tc

    sdk_m131["FiretitanServiceClient"] = _AuxInfSvc
    r_m131 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "m131_auxinf", "Approved", sdk_factory=sdk_m131)
    assert r_m131["promoted_model"] is None
    assert r_m131["evaluation"]["checks"]["sft_telemetry"].startswith("FAIL")
    assert r_m131["evaluation"]["gate_passed"] is False

    # (g) L13.1: Completed future raising empty-message TimeoutError() at 90% of allowance is NOT DeadlineExceededError!
    f_done: concurrent.futures.Future[object] = concurrent.futures.Future()

    def _settle_empty_timeout() -> None:
        time.sleep(0.09)
        f_done.set_exception(TimeoutError())

    th = threading.Thread(target=_settle_empty_timeout, daemon=True)
    th.start()
    try:
        future_result_once(f_done, 0.10)
        raise AssertionError("Expected TimeoutError")
    except TimeoutError as exc:
        assert not isinstance(exc, DeadlineExceededError)
    th.join(timeout=1.0)


def test_pass14_gate2_h141_h142_h143_h144_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Astra Pass 14 Gate 2 & Guard regressions:
      - H14.1: Thread-start failure on late-service close (and ordinary close) blocks session deletion!
      - H14.2: Real `FireworksClient` with real `httpx.AsyncClient` whose `_transport.aclose()` raises
               (after HTTPX already set `is_closed=True` and SDK suppressed exception) -> `fw_closed=False`, `gate_passed=False`!
      - H14.3: Blocking done-callback on pending future (`_discard_pending` contending on held `_pending_lock`)
               is bounded in BOTH Gate 2 submission AND direct `close_sampler_synchronously` (< 120ms vs 450ms lock)!
      - H14.4: Permanently blocked `service.close()` in Gate 2 does NOT delay Python subprocess exit!
    """
    import concurrent.futures
    import httpx
    import subprocess
    import sys
    import threading
    import time
    from fireworks.training.sdk import FireworksClient as RealFireworksClient
    from coscientist.fireworks_guard import (
        ServiceCloseIncompleteError,
        close_rest_client_synchronously,
        close_sampler_synchronously,
        sampler_has_pending_work,
    )

    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")

    # (a) H14.2: Real FireworksClient + real httpx.AsyncClient with failing AsyncBaseTransport.aclose()!
    class _FailingAsyncTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200)

        async def aclose(self) -> None:
            raise RuntimeError("real httpx async transport aclose exploded")

    real_fw = RealFireworksClient(api_key="fw_test_offline_dummy")
    real_fw._async_client = httpx.AsyncClient(transport=_FailingAsyncTransport())
    with pytest.raises(ServiceCloseIncompleteError, match="exploded"):
        close_rest_client_synchronously(real_fw)

    # Also verify through Gate 2 runner end-to-end!
    sdk_h142, _ = _make_sdk_faithful_double()
    orig_fw_142 = sdk_h142["FireworksClient"]

    class _RealAsyncFailFW(orig_fw_142):  # type: ignore[valid-type,misc]
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._async_client = httpx.AsyncClient(transport=_FailingAsyncTransport())

        def close(self):
            ac = self._async_client
            self._async_client = None
            if ac is not None:
                import asyncio

                try:
                    asyncio.run(ac.aclose())
                except Exception:
                    pass
            super().close()

    sdk_h142["FireworksClient"] = _RealAsyncFailFW
    r_142 = gate2_free_smoke.execute_smoke(cfg, tmp_path / "h142_g2", "Approved", sdk_factory=sdk_h142)
    assert r_142["fw_closed"] is False
    assert r_142["evaluation"]["gate_passed"] is False

    # (b) H14.1: Thread-start failure on `close_late_service` blocks session deletion!
    sdk_h141, ev_h141 = _make_sdk_faithful_double()
    orig_svc_141 = sdk_h141["FiretitanServiceClient"]
    release_open = threading.Event()

    class _DelayedOpenSvc(orig_svc_141):  # type: ignore[valid-type,misc]
        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            release_open.wait(timeout=0.06)
            return cls(session_name=name)

    sdk_h141["FiretitanServiceClient"] = _DelayedOpenSvc
    orig_rwd = gate2_free_smoke._run_with_deadline

    def _fail_late_close(fn, timeout_s, label, *, future_sink=None):
        if label == "close_late_service":
            raise RuntimeError("can't start new thread")
        return orig_rwd(fn, timeout_s, label, future_sink=future_sink)

    monkeypatch.setattr(gate2_free_smoke, "_run_with_deadline", _fail_late_close)
    try:
        r_141 = gate2_free_smoke.execute_smoke(
            cfg, tmp_path / "h141_late_startfail", "Approved", op_timeout_s=0.02, cleanup_timeout_s=0.5, sdk_factory=sdk_h141
        )
    finally:
        release_open.set()
        monkeypatch.undo()
    assert r_141["service_closed"] is False
    assert r_141["pending_work_before_delete"] is True
    assert r_141["session_deleted"] is False
    assert ev_h141["deleted_sessions"] == []

    # (c) H14.3: Blocking done-callback on pending future bounded in BOTH direct close AND Gate 2 submission!
    cb_gate = threading.Event()
    fut_cb: concurrent.futures.Future[object] = concurrent.futures.Future()
    fut_cb.add_done_callback(lambda _f: cb_gate.wait(timeout=0.5))

    class _CbSampler:
        def __init__(self) -> None:
            self._pending_lock = threading.Lock()
            self._pending = {fut_cb}

        def close(self, drain_timeout_s=0.0) -> None:
            pass

    cb_s = _CbSampler()
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):
            close_sampler_synchronously(cb_s, join_timeout_s=0.03)
        assert time.monotonic() - t0 < 0.15
        assert sampler_has_pending_work(cb_s) is True
    finally:
        cb_gate.set()

    # (d) H14.4: Permanently blocked service.close() does NOT delay Python subprocess exit!
    sub_code = (
        "import time\n"
        "from coscientist.fireworks_guard import run_with_daemon_deadline, DeadlineExceededError\n"
        "try:\n"
        "    run_with_daemon_deadline(lambda: time.sleep(30.0), 0.02, 'blocked_svc_close')\n"
        "except DeadlineExceededError:\n"
        "    pass\n"
    )
    t_sub = time.monotonic()
    proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True, timeout=10.0)
    assert proc.returncode == 0
    assert time.monotonic() - t_sub < 6.0
