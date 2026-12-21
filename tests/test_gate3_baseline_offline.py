from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from coscientist.benchmarks import AnalysisBenchmarkCase
from coscientist.fireworks_guard import BillingGuardError, FireworksRunConfig
from coscientist.grader import ClaimMode, GradeOutcome, GradeResult, ProblemSpec, TrustedGrader
from coscientist.provenance import ProvenanceRecord, SourceKind
from coscientist.quarantine import BenchmarkItem

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gate3_free_baseline  # noqa: E402


def _make_gate3_case() -> AnalysisBenchmarkCase:
    spec = ProblemSpec(
        problem_id="g3_unit_add_zero",
        imports=("Init",),
        target_statement="∀ n : Nat, n + 0 = n",
        source="unit-test",
    )
    prov = ProvenanceRecord(
        record_id="unit-g3-1",
        problem_id=spec.problem_id,
        source_kind=SourceKind.PERMISSIVE_LEAN_REPO,
        source_uri="https://example.org/unit",
        source_commit_or_rev="unit@1",
        spdx_license="Apache-2.0",
        api_distillation_terms_cleared=True,
        content_sha256=ProvenanceRecord.hash_payload({"stmt": spec.target_statement}),
    )
    qitem = BenchmarkItem(
        item_id=spec.problem_id,
        project="unit",
        source_document="unit.lean",
        theorem_family="unit_nat",
        statement=spec.target_statement,
        dependency_extraction_complete=True,
    )
    return AnalysisBenchmarkCase(
        spec=spec,
        ground_truth="PROVED",
        category="unit_test",
        reference_solution="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n",
        provenance=prov,
        quarantine_item=qitem,
    )


def _make_gate3_sdk_double(
    *,
    account_id: str = "sunghyuncho",
    free_tier: bool = True,
    run_state: str = "ACTIVE",
    run_tier: str = "FREE",
    session_state: str = "READY",
    omit_owns_method: bool = False,
    omit_queue_logger: bool = False,
    response_text: str = "```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n```",
    malformed_termination: bool = False,
    service_delete_fails: bool = False,
    rest_delete_fails: bool = False,
    service_close_fails: bool = False,
    fw_close_fails: bool = False,
    probe_raises_bearer: bool = False,
):
    from fireworks.training.sdk.client import qualify_snapshot_name

    events: dict[str, object] = {
        "reserved_sessions": [],
        "deleted_sessions": [],
        "lora_created": False,
        "sample_calls": 0,
        "fw_closed": False,
        "service_closed": False,
    }
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "abcd1234"

    class _Fut:
        def __init__(self, val):
            self._val = val

        def result(self, timeout=None):
            return self._val

    class _FakeFW:
        def __init__(self, api_key=None):
            self.account_id = account_id
            self._reserved: dict[str, dict] = {}

        def reserve_training_session(self, session_id: str, *, display_name: str):
            sname = f"accounts/{account_id}/trainingSessions/{session_id}"
            self._reserved[sname] = {"name": sname, "displayName": display_name, "state": session_state}
            events["reserved_sessions"].append(sname)  # type: ignore[union-attr]
            return self._reserved[sname]

        def get_training_session(self, name: str):
            if probe_raises_bearer:
                raise RuntimeError("401 Bearer SECRET_G3_TOKEN_999")
            row = dict(self._reserved.get(name) or {"name": name, "state": session_state})
            row["state"] = session_state
            return row

        def get_training_run(self, rid: str):
            return {"name": rid, "state": run_state, "trainingTier": run_tier}

        def delete_training_session(self, name: str):
            if rest_delete_fails:
                raise RuntimeError("rest delete failed")
            events["deleted_sessions"].append(name)  # type: ignore[union-attr]

        def close(self):
            if fw_close_fails:
                raise RuntimeError("fw close failed")
            events["fw_closed"] = True

    class _FakeSampler:
        def __init__(self, route: str = ""):
            self.deployment_sampler = SimpleNamespace(model=route)

        def sample(self, **kwargs):
            events["sample_calls"] = int(events["sample_calls"]) + 1
            seq = SimpleNamespace(tokens=[10, 20, 200006], logprobs=[-0.1, -0.2, -0.05])
            return _Fut(SimpleNamespace(sequences=[seq]))

        def close(self):
            pass

    class _FakeTC:
        def __init__(self):
            self.run_id = run_id
            self.session_id = client_sid
            if not omit_queue_logger:
                self._queue_state_logger = SimpleNamespace(free_tier=free_tier)

        def save_weights_for_sampler(self, name: str):
            q = qualify_snapshot_name(self.session_id, name)
            return _Fut(SimpleNamespace(path=f"{account_id}/{run_id}/{q}"))

    class _FakeService:
        def __init__(self, name: str):
            self.training_session_name = name
            self.training_session_id = name.rsplit("/", 1)[-1]
            self._owned: set[str] = set()

        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            return cls(name)

        def _owns_serverless_run(self, rid: str) -> bool:
            return rid in self._owned

        def create_lora_training_client(self, **kwargs):
            events["lora_created"] = True
            tc = _FakeTC()
            self._owned.add(tc.run_id)
            return tc

        def create_sampling_client(self, *, model_path, tokenizer):
            return _FakeSampler(route=f"{self.training_session_name}/checkpoints/{model_path}")

        def delete_training_session(self):
            if service_delete_fails:
                raise RuntimeError("service delete failed")
            events["deleted_sessions"].append(self.training_session_name)  # type: ignore[union-attr]

        def close(self):
            if service_close_fails:
                raise RuntimeError("service close failed")
            events["service_closed"] = True

    if omit_owns_method:
        delattr(_FakeService, "_owns_serverless_run")

    class _FakeRenderer:
        def build_generation_prompt(self, msgs):
            return SimpleNamespace(to_ints=lambda: [1, 2, 3, 4])

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            return ({"content": response_text}, SimpleNamespace(is_clean=not malformed_termination))

    sdk = {
        "tinker": SimpleNamespace(SamplingParams=lambda **kw: kw),
        "FireworksClient": _FakeFW,
        "FiretitanServiceClient": _FakeService,
        "get_text_content": lambda msg: msg["content"],
        "build_renderer": lambda tok, model, name: _FakeRenderer(),
        "load_tokenizer": lambda model: object(),
    }
    return sdk, events


def test_gate3_preflight_blocks_bad_env_and_bad_budget_before_resource_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Astra Gate 3 blocker: conflicting env tier and max_turns=0 MUST fail BEFORE reserving/creating LoRA!"""
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    sdk, events = _make_gate3_sdk_double()

    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "paid")
    with pytest.raises(BillingGuardError, match="conflicts with fail-closed free tier"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "env_fail", "Approved", cases=[_make_gate3_case()], sdk_factory=sdk
        )
    assert events["reserved_sessions"] == [] and events["lora_created"] is False
    monkeypatch.delenv("FIREWORKS_TRAINING_TIER", raising=False)

    with pytest.raises(ValidationError):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "budget_fail", "Approved", max_turns=0, cases=[_make_gate3_case()], sdk_factory=sdk
        )
    assert events["reserved_sessions"] == [] and events["lora_created"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"free_tier": False, "run_tier": "PAID"},
        {"run_state": "ENDED", "session_state": "READY"},
        {"omit_owns_method": True},
        {"omit_queue_logger": True},
        {"session_state": "EXPIRED"},
    ],
)
def test_gate3_c1_blocks_paid_ended_or_unowned_run_with_zero_samples(tmp_path: Path, kwargs: dict) -> None:
    """Astra CRITICAL C1 on Gate 3: paid tier, ended run, or missing SDK ownership MUST execute 0 sample calls!"""
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    sdk, events = _make_gate3_sdk_double(**kwargs)
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache")
    res = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "run", "Approved", max_turns=2, grader=grader, cases=[_make_gate3_case()], sdk_factory=sdk
    )
    assert events["sample_calls"] == 0
    assert res["gate_passed"] is False


def test_gate3_persists_token_trajectories_malformed_classification_and_cleanup_audit(tmp_path: Path) -> None:
    """Astra Gate 3 blockers: token-native results.jsonl, malformed != surrender, infra exclusion, teardown audit."""
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache")
    case = _make_gate3_case()

    # (a) Clean pass persists prompt_token_ids, completion_token_ids, completion_logprobs!
    sdk_ok, _ = _make_gate3_sdk_double()
    r_ok = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "ok", "Approved", max_turns=2, grader=grader, cases=[case], sdk_factory=sdk_ok
    )
    assert r_ok["gate_passed"] is True, r_ok
    assert r_ok["ordinary_solved"] == 1 and r_ok["persistent_solved"] == 1
    lines = (Path(r_ok["run_dir"]) / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()
    row = json.loads(lines[0])
    trace0 = row["ordinary"]["turn_traces"][0]
    assert trace0["prompt_token_ids"] == [1, 2, 3, 4]
    assert trace0["completion_token_ids"] == [10, 20, 200006]
    assert trace0["completion_logprobs"] == [-0.1, -0.2, -0.05]

    # (b) Malformed "I give up" -> ordinary_malformed_stops=1, ordinary_premature_stops=0!
    sdk_mal, _ = _make_gate3_sdk_double(response_text="I give up", malformed_termination=True)
    r_mal = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "mal", "Approved", max_turns=2, grader=grader, cases=[case], sdk_factory=sdk_mal
    )
    assert r_mal["ordinary_malformed_stops"] == 1
    assert r_mal["ordinary_premature_stops"] == 0

    # (c) Grader infrastructure failures surfaced in summary and fail gate!
    infra_grade = GradeResult(
        problem_id=case.spec.problem_id,
        mode=ClaimMode.PROOF,
        outcome=GradeOutcome.SANDBOX_ERROR,
        verified=False,
        infrastructure_failure=True,
        toolchain_version="leanprover/lean4:v4.36.0",
        checker_binary_sha256="a" * 64,
        spec_sha256="b" * 64,
        candidate_sha256="c" * 64,
        error="simulated sandbox crash",
    )
    sdk_inf, _ = _make_gate3_sdk_double()
    with patch.object(grader, "grade", return_value=infra_grade):
        r_inf = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "inf", "Approved", max_turns=1, grader=grader, cases=[case], sdk_factory=sdk_inf
        )
    assert r_inf["invalid_problems"] == 1
    assert r_inf["valid_problems"] == 0
    assert r_inf["total_infra_failures"] >= 2
    assert r_inf["gate_passed"] is False

    # (d) Reserved session deletes via immutable `fw.delete_training_session(session_name)` cleanly even if service delete fails!
    sdk_fb, ev_fb = _make_gate3_sdk_double(service_delete_fails=True)
    r_fb = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "fb", "Approved", max_turns=2, grader=grader, cases=[case], sdk_factory=sdk_fb
    )
    assert r_fb["session_deleted"] is True
    assert len(ev_fb["deleted_sessions"]) == 1

    # (e) Simultaneous delete + close failures fail gate (never silently exit 0)!
    sdk_clean_fail, _ = _make_gate3_sdk_double(
        service_delete_fails=True, rest_delete_fails=True, service_close_fails=True, fw_close_fails=True
    )
    r_cf = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "cf", "Approved", max_turns=2, grader=grader, cases=[case], sdk_factory=sdk_clean_fail
    )
    assert r_cf["session_deleted"] is False
    assert r_cf["service_closed"] is False
    assert r_cf["fw_closed"] is False
    assert len(r_cf["cleanup_errors"]) >= 3
    assert r_cf["gate_passed"] is False

    # (f) Bearer secret in probe error is redacted!
    sdk_sec, _ = _make_gate3_sdk_double(probe_raises_bearer=True)
    r_sec = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "sec", "Approved", max_turns=1, grader=grader, cases=[case], sdk_factory=sdk_sec
    )
    assert "SECRET_G3_TOKEN_999" not in json.dumps(r_sec)


def test_pass4_gate3_one_token_budget_dual_tier_and_real_sdk_cleanup_race(tmp_path: Path) -> None:
    """
    Astra Pass 4 Gate 3 regressions:
    1. 1-token budget across all 6 default cases MUST be rejected before reservation with 0 valid problems!
    2. Dual alias `trainingTier='FREE'` + `training_tier='PAID'` AND cross-account run name MUST block sampling!
    3. Real `FiretitanSamplingClient` timeout across ordinary + persistent MUST drain to 0 pending samples
       BEFORE `delete_training_session()` AND send 0 new requests after deletion!
    """
    import asyncio
    import threading
    from fireworks.training.sdk.client import FiretitanSamplingClient

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache")

    # (1) One-token test across all 6 default seed cases -> rejected BEFORE session reservation!
    sdk_1tok, ev_1tok = _make_gate3_sdk_double()
    r_1tok = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "one_tok", "Approved", max_turns=2, max_tokens=1, grader=grader, sdk_factory=sdk_1tok
    )
    assert r_1tok["gate_passed"] is False
    assert r_1tok["valid_problems"] == 0
    assert ev_1tok["reserved_sessions"] == []
    assert ev_1tok["sample_calls"] == 0

    # (2) Dual alias contradiction + cross-account run name
    sdk_dual, ev_dual = _make_gate3_sdk_double()
    orig_fw = sdk_dual["FireworksClient"]

    class _DualFW(orig_fw):  # type: ignore[valid-type,misc]
        def get_training_session(self, name: str):
            row = super().get_training_session(name)
            row["trainingTier"] = "FREE"
            row["training_tier"] = "PAID"
            return row

    sdk_dual["FireworksClient"] = _DualFW
    r_dual = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "dual", "Approved", max_turns=1, grader=grader, cases=[_make_gate3_case()], sdk_factory=sdk_dual
    )
    assert r_dual["gate_passed"] is False
    assert ev_dual["sample_calls"] == 0

    # (3) REAL FiretitanSamplingClient cleanup race on BOTH timed-out harnesses!
    sdk_race, _ = _make_gate3_sdk_double()
    state = {"pending_at_delete": None, "post_delete_requests": 0, "deleted": False}

    class _SlowDeploymentSampler:
        async def sample_async(self, *args, **kwargs):
            if state["deleted"]:
                state["post_delete_requests"] += 1
            await asyncio.sleep(30.0)
            raise AssertionError("Should have been cancelled")

        async def aclose(self):
            pass

        def close(self):
            pass

    real_sampler = FiretitanSamplingClient.__new__(FiretitanSamplingClient)
    real_sampler._closed = False
    real_sampler._pending_lock = threading.Lock()
    real_sampler._pending = set()
    real_sampler._loop = None
    real_sampler._loop_thread = None
    real_sampler._drain_thread = None
    real_sampler._loop_lock = threading.Lock()
    real_sampler.deployment_sampler = _SlowDeploymentSampler()
    real_sampler._check_topk_prompt_logprobs_supported = lambda *a, **kw: None
    real_sampler._aclose_sampler = real_sampler.deployment_sampler.aclose
    real_sampler._sample_async_impl = real_sampler.deployment_sampler.sample_async

    orig_svc = sdk_race["FiretitanServiceClient"]
    orig_fw_race = sdk_race["FireworksClient"]

    class _RealRaceSvc(orig_svc):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            real_sampler.deployment_sampler.model = f"{self.training_session_name}/checkpoints/{model_path}"
            return real_sampler

    class _RealRaceFW(orig_fw_race):  # type: ignore[valid-type,misc]
        def delete_training_session(self, name: str):
            with real_sampler._pending_lock:
                state["pending_at_delete"] = sum(1 for f in real_sampler._pending if not f.done())
            state["deleted"] = True
            return super().delete_training_session(name)

    sdk_race["FiretitanServiceClient"] = _RealRaceSvc
    sdk_race["FireworksClient"] = _RealRaceFW

    r_race = gate3_free_baseline.execute_gate3_baseline(
        cfg,
        tmp_path / "g3_race",
        "Approved",
        max_turns=1,
        max_wall_clock_s=0.06,
        cleanup_timeout_s=5.0,
        grader=grader,
        cases=[_make_gate3_case()],
        sdk_factory=sdk_race,
    )
    assert r_race["session_deleted"] is True
    assert r_race["solver_closed"] is True
    assert r_race["invalid_problems"] == 1
    assert r_race["gate_passed"] is False
    assert state["pending_at_delete"] == 0, f"Gate 3 deleted with pending samples: {state}"
    assert state["post_delete_requests"] == 0, f"Gate 3 sent sample after delete: {state}"


def test_pass5_gate3_h3_h4_h5_h7_m5_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 5 Gate 3 regressions:
      - H3: Delayed transport closure prevents premature session deletion!
      - H4: Delayed LoRA creation / snapshot save settles or blocks delete with cleanup_errors!
      - H5: Misbound service session name rejected and foreign session untouched!
      - H7: Duplicate cases rejected; budget_overrun and SPEC_ERROR marked invalid (`gate_passed=False`)!
      - M5: Model timeouts do NOT increment `prompt_budget_exceeded_problems`; mid-run failure preserves `completed_problems=1`; NaN logprob fails gate!
    """
    import threading
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p5")
    case1 = _make_gate3_case()

    # (a) H7a: Duplicate supplied cases rejected BEFORE reserving any session!
    sdk_dup, ev_dup = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="Duplicate problem_id"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "dup", "Approved", grader=grader, cases=[case1, case1], sdk_factory=sdk_dup
        )
    assert ev_dup["reserved_sessions"] == []

    # (b) H7b: budget_overrun=True (5-token budget, 7 tokens returned) -> invalid_problems=1, gate_passed=False!
    sdk_over, _ = _make_gate3_sdk_double()
    r_over = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "overrun", "Approved", max_turns=1, max_tokens=5, grader=grader, cases=[case1], sdk_factory=sdk_over
    )
    assert r_over["budget_overrun_problems"] == 1
    assert r_over["valid_problems"] == 0
    assert r_over["invalid_problems"] == 1
    assert r_over["gate_passed"] is False

    # (c) H7c & Pass 6 H5: Malformed supplied Spec rejected in PREFLIGHT BEFORE reserving any session!
    bad_spec_case = AnalysisBenchmarkCase(
        spec=ProblemSpec(problem_id="g3_bad_spec", imports=("Init",), target_statement="UnknownSymbolNotAProp"),
        ground_truth="PROVED",
        category="unit_test",
        reference_solution="import Spec\n",
        provenance=case1.provenance,
        quarantine_item=BenchmarkItem(
            item_id="g3_bad_spec",
            project="proj",
            source_document="doc",
            theorem_family="fam",
            statement="UnknownSymbolNotAProp",
            dependency_closure=frozenset({"Init"}),
            dependency_extraction_complete=True,
        ),
    )
    sdk_spec, ev_spec = _make_gate3_sdk_double(response_text="No lean block here.")
    with pytest.raises(ValueError, match="Preflight rejected invalid/uncompilable Spec"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "spec_err", "Approved", max_turns=1, grader=grader, cases=[bad_spec_case], sdk_factory=sdk_spec
        )
    assert ev_spec["reserved_sessions"] == []

    # Also verify runtime SPEC_ERROR handling (defense-in-depth if grader returns SPEC_ERROR during solve).
    sdk_spec_rt, _ = _make_gate3_sdk_double()
    spec_err_grade = GradeResult(
        problem_id=case1.spec.problem_id,
        mode=ClaimMode.PROOF,
        outcome=GradeOutcome.SPEC_ERROR,
        verified=False,
        toolchain_version="leanprover/lean4:v4.36.0",
        checker_binary_sha256=grader.checker_binary_sha256,
        spec_sha256="b" * 64,
        candidate_sha256="c" * 64,
        error="simulated runtime spec error",
    )
    with patch.object(grader, "grade", return_value=spec_err_grade):
        r_spec = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "spec_err_rt", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_spec_rt
        )
    assert r_spec["spec_error_problems"] == 1
    assert r_spec["valid_problems"] == 0
    assert r_spec["gate_passed"] is False

    # (d) H5: Misbound service session name rejected and foreign session NOT deleted!
    sdk_h5, ev_h5 = _make_gate3_sdk_double()
    orig_svc5 = sdk_h5["FiretitanServiceClient"]

    class _MisboundG3Svc(orig_svc5):  # type: ignore[valid-type,misc]
        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            return cls("accounts/sunghyuncho/trainingSessions/ts-different")

    sdk_h5["FiretitanServiceClient"] = _MisboundG3Svc
    r_h5 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "h5", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_h5
    )
    assert r_h5["gate_passed"] is False
    assert "ts-different" not in str(ev_h5["deleted_sessions"])

    # (e) H4: Delayed create_lora exceeding op_timeout_s & cleanup_timeout_s blocks delete with cleanup_errors!
    sdk_h4, ev_h4 = _make_gate3_sdk_double()
    orig_svc4 = sdk_h4["FiretitanServiceClient"]
    release_lora = threading.Event()

    class _SlowLoraSvc(orig_svc4):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kwargs):
            release_lora.wait(timeout=5.0)
            return super().create_lora_training_client(**kwargs)

    sdk_h4["FiretitanServiceClient"] = _SlowLoraSvc
    try:
        r_h4 = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h4", "Approved", op_timeout_s=0.05, cleanup_timeout_s=0.12, grader=grader, cases=[case1], sdk_factory=sdk_h4
        )
        assert r_h4["session_deleted"] is False
        assert r_h4["pending_work_before_delete"] is True
        assert len(r_h4["cleanup_errors"]) >= 1
        assert ev_h4["deleted_sessions"] == []
    finally:
        release_lora.set()

    # (f) H3: Delayed transport closure in sampler.close() exceeding cleanup_timeout_s blocks premature deletion!
    sdk_h3, ev_h3 = _make_gate3_sdk_double()
    orig_svc3 = sdk_h3["FiretitanServiceClient"]
    release_close = threading.Event()

    class _SlowCloseSvc(orig_svc3):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            s.close = lambda: release_close.wait(timeout=5.0)
            return s

    sdk_h3["FiretitanServiceClient"] = _SlowCloseSvc
    try:
        r_h3 = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h3", "Approved", max_turns=1, cleanup_timeout_s=0.12, grader=grader, cases=[case1], sdk_factory=sdk_h3
        )
        assert r_h3["solver_closed"] is False
        assert r_h3["session_deleted"] is False
        assert ev_h3["deleted_sessions"] == []
    finally:
        release_close.set()

    # (g) M5a: Model timeouts MUST NOT increment prompt_budget_exceeded_problems!
    sdk_to, _ = _make_gate3_sdk_double()
    orig_svc_to = sdk_to["FiretitanServiceClient"]

    class _TimeoutSvc(orig_svc_to):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            def _to_sample(**kw):
                raise TimeoutError("simulated timeout")
            s.sample = _to_sample
            return s

    sdk_to["FiretitanServiceClient"] = _TimeoutSvc
    r_to = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "m5a", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_to
    )
    assert r_to["prompt_budget_exceeded_problems"] == 0
    assert r_to["total_infra_failures"] >= 2

    # (h) M5b: Mid-run transport failure after Problem 1 still reports completed_problems=1!
    case2 = AnalysisBenchmarkCase(
        spec=ProblemSpec(problem_id="g3_unit_add_zero_2", imports=("Init",), target_statement="∀ m : Nat, 0 + m = m"),
        ground_truth="PROVED",
        category="unit_test",
        reference_solution="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun m => Nat.zero_add m\nend Submission\n",
        provenance=case1.provenance,
        quarantine_item=BenchmarkItem(
            item_id="g3_unit_add_zero_2",
            project="proj",
            source_document="doc_m5b",
            theorem_family="fam_m5b",
            statement="∀ m : Nat, 0 + m = m",
            dependency_closure=frozenset({"Nat.zero_add"}),
            dependency_extraction_complete=True,
        ),
    )
    sdk_mid, _ = _make_gate3_sdk_double()
    orig_svc_mid = sdk_mid["FiretitanServiceClient"]
    scount = {"n": 0}

    class _MidFailSvc(orig_svc_mid):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            orig_s = s.sample
            def _mid_s(**kw):
                scount["n"] += 1
                if scount["n"] >= 3:
                    raise RuntimeError("mid-run transport crash")
                return orig_s(**kw)
            s.sample = _mid_s
            return s

    sdk_mid["FiretitanServiceClient"] = _MidFailSvc
    r_mid = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "m5b", "Approved", max_turns=1, grader=grader, cases=[case1, case2], sdk_factory=sdk_mid
    )
    assert r_mid["completed_problems"] == 1
    assert r_mid["valid_problems"] == 1
    assert r_mid["gate_passed"] is False

    # (i) M5c: Non-finite NaN logprob fails gate (never serialized as NaN)!
    sdk_nan, _ = _make_gate3_sdk_double()
    orig_svc_nan = sdk_nan["FiretitanServiceClient"]

    class _NanLogprobSvc(orig_svc_nan):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            s.sample = lambda **kw: SimpleNamespace(
                result=lambda timeout=None: SimpleNamespace(
                    sequences=[SimpleNamespace(tokens=[10, 20, 200006], logprobs=[-0.1, float("nan"), -0.05])]
                )
            )
            return s

    sdk_nan["FiretitanServiceClient"] = _NanLogprobSvc
    r_nan = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "m5c", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_nan
    )
    assert r_nan["gate_passed"] is False
    assert r_nan["error"] is not None and "non-finite" in r_nan["error"].lower()


def test_pass6_gate3_c1_h3_m2_l1_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Astra Pass 6 Gate 3 regressions:
      - C1: Late service session-identity drift during final sample MUST NOT delete foreign session and MUST fail gate!
      - H3: Real SDK clearing `_loop_thread=None` while thread stays alive MUST block delete & fail gate!
      - M2: Blocked `service.delete_training_session()` MUST NOT run concurrent REST fallback!
      - L1: `os.fsync` failure after flushing row 2 keeps `completed_problems=2` matching readable JSONL rows and fails gate!
    """
    import os
    import threading

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p6")
    case1 = _make_gate3_case()

    # (a) C1: Service identity mutates to `ts-different` during final sample -> MUST NOT delete `ts-different`!
    sdk_c1, ev_c1 = _make_gate3_sdk_double()
    orig_svc = sdk_c1["FiretitanServiceClient"]
    scount = {"n": 0}

    class _DriftG3Svc(orig_svc):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            orig_s = s.sample
            def _drift(**kw):
                scount["n"] += 1
                out = orig_s(**kw)
                if scount["n"] == 2:
                    self.training_session_name = "accounts/sunghyuncho/trainingSessions/ts-different"
                return out
            s.sample = _drift
            return s

    sdk_c1["FiretitanServiceClient"] = _DriftG3Svc
    r_c1 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "c1", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_c1
    )
    assert r_c1["session_identity_drift"] is True
    assert r_c1["gate_passed"] is False
    assert "ts-different" not in str(ev_c1["deleted_sessions"])

    # (b) H3: Sampler clearing `_loop_thread=None` while thread stays alive blocks delete & fails gate!
    sdk_h3, ev_h3 = _make_gate3_sdk_double()
    orig_svc3 = sdk_h3["FiretitanServiceClient"]
    release_t = threading.Event()
    alive_t = threading.Thread(target=lambda: release_t.wait(timeout=5.0), daemon=True)
    alive_t.start()

    class _NullingSampler:
        def __init__(self, inner):
            self._inner = inner
            self.deployment_sampler = inner.deployment_sampler
            self._loop_thread = alive_t
            self._pending_lock = threading.Lock()
            self._pending = set()

        def sample(self, **kw):
            return self._inner.sample(**kw)

        def close(self, drain_timeout_s=0.0):
            self._loop_thread = None

    class _NullG3Svc(orig_svc3):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            return _NullingSampler(super().create_sampling_client(model_path=model_path, tokenizer=tokenizer))

    sdk_h3["FiretitanServiceClient"] = _NullG3Svc
    try:
        r_h3 = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h3", "Approved", max_turns=1, cleanup_timeout_s=0.12, grader=grader, cases=[case1], sdk_factory=sdk_h3
        )
        assert r_h3["solver_closed"] is False
        assert r_h3["session_deleted"] is False
        assert ev_h3["deleted_sessions"] == []
        assert r_h3["gate_passed"] is False
    finally:
        release_t.set()
        alive_t.join(timeout=1.0)

    # (c) M2: Blocked immutable delete fails cleanly without spawning concurrent delete!
    sdk_m2, ev_m2 = _make_gate3_sdk_double()
    orig_fw2 = sdk_m2["FireworksClient"]
    release_del = threading.Event()

    class _BlockedDelG3FW(orig_fw2):  # type: ignore[valid-type,misc]
        def delete_training_session(self, name: str):
            release_del.wait(timeout=5.0)

    sdk_m2["FireworksClient"] = _BlockedDelG3FW
    try:
        r_m2 = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "m2", "Approved", max_turns=1, cleanup_timeout_s=0.12, grader=grader, cases=[case1], sdk_factory=sdk_m2
        )
        assert r_m2["session_deleted"] is False
        assert r_m2["pending_work_before_delete"] is True
        assert ev_m2["deleted_sessions"] == []
        assert r_m2["gate_passed"] is False
    finally:
        release_del.set()

    # (d) L1: fsync failure on row 2 still aligns completed_problems=2 with readable JSONL rows and fails gate!
    case2 = AnalysisBenchmarkCase(
        spec=ProblemSpec(problem_id="g3_unit_add_zero_p6_2", imports=("Init",), target_statement="∀ m : Nat, 0 + m = m"),
        ground_truth="PROVED",
        category="unit_test",
        reference_solution="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun m => Nat.zero_add m\nend Submission\n",
        provenance=case1.provenance,
        quarantine_item=BenchmarkItem(
            item_id="g3_unit_add_zero_p6_2",
            project="proj",
            source_document="doc2",
            theorem_family="fam2",
            statement="∀ m : Nat, 0 + m = m",
            dependency_closure=frozenset({"Nat.zero_add"}),
            dependency_extraction_complete=True,
        ),
    )
    sdk_l1, _ = _make_gate3_sdk_double()
    orig_fsync = os.fsync
    fsync_calls = {"n": 0}

    def _fail_third_fsync(fd: int):
        # fsync 1 = session_intent.json, fsync 2 = row 1, fsync 3 = row 2!
        fsync_calls["n"] += 1
        if fsync_calls["n"] == 3:
            raise OSError("simulated fsync EIO")
        return orig_fsync(fd)

    monkeypatch.setattr(os, "fsync", _fail_third_fsync)
    r_l1 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "l1_fsync", "Approved", max_turns=1, grader=grader, cases=[case1, case2], sdk_factory=sdk_l1
    )
    monkeypatch.undo()
    jsonl_lines = (Path(r_l1["run_dir"]) / "results.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 2
    assert r_l1["completed_problems"] == 2
    assert r_l1["gate_passed"] is False


def test_pass7_gate3_h5_native_decide_preflight_and_c1_immutable_delete(tmp_path: Path) -> None:
    """Astra Pass 7 Gate 3: `native_decide` Spec rejected in preflight BEFORE reserving; immutable delete ignores service holder mutation!"""
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p7")
    case1 = _make_gate3_case()

    # (a) H5: Spec with `native_decide` rejected in preflight with ZERO reserved sessions!
    nd_case = AnalysisBenchmarkCase(
        spec=ProblemSpec(
            problem_id="g3_nd_spec",
            imports=("Init",),
            prelude_code="theorem nd : 1 + 1 = 2 := by native_decide",
            target_statement="True",
        ),
        ground_truth="PROVED",
        category="unit_test",
        reference_solution="import Spec\n",
        provenance=case1.provenance,
        quarantine_item=BenchmarkItem(
            item_id="g3_nd_spec",
            project="proj",
            source_document="doc_nd",
            theorem_family="fam_nd",
            statement="True",
            dependency_closure=frozenset({"True"}),
            dependency_extraction_complete=True,
        ),
    )
    sdk_nd, ev_nd = _make_gate3_sdk_double(response_text="prose only")
    with pytest.raises(ValueError, match="Preflight rejected invalid/uncompilable Spec"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "nd_pre", "Approved", max_turns=1, grader=grader, cases=[nd_case], sdk_factory=sdk_nd
        )
    assert ev_nd["reserved_sessions"] == []

    # (b) C1: Even if `service.delete_training_session()` would delete `ts-foreign`, Gate 3 deletes ONLY immutable `session_name`!
    sdk_c1, ev_c1 = _make_gate3_sdk_double()
    orig_svc = sdk_c1["FiretitanServiceClient"]

    class _PoisonSvcDelete(orig_svc):  # type: ignore[valid-type,misc]
        def delete_training_session(self):
            raise AssertionError("Gate 3 must delete via immutable fw.delete_training_session(session_name), never service.delete_training_session()!")

    sdk_c1["FiretitanServiceClient"] = _PoisonSvcDelete
    r_c1 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "c1_imm", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_c1
    )
    assert r_c1["gate_passed"] is True
    assert len(ev_c1["deleted_sessions"]) == 1
    assert ev_c1["deleted_sessions"][0] == r_c1["training_session_name"]


def test_pass8_gate3_c81_h85_h86_h87_l81_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 8 Gate 3 regressions:
      - C8.1: Session-only FW client (no run lookup) fails closed with 0 samples; unloading TC fails closed!
      - H8.5: Completed future raising built-in `TimeoutError` does NOT falsely mark `pending_work_before_delete=True`!
      - H8.6: Post-teardown `from_reserved` completion reports `service_closed=False` AND closes service on arrival!
      - H8.7: Externally supplied case with `dependency_extraction_complete=False` rejected in preflight before reservation!
      - L8.1: `service.training_session_id` becoming `None` triggers `session_identity_drift=True`!
    """
    import threading

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p8")
    case1 = _make_gate3_case()

    # (a) H8.7: `dependency_extraction_complete=False` rejected BEFORE reservation!
    incomplete_q = BenchmarkItem(
        item_id="g3_incomplete_dep",
        project="proj",
        source_document="doc",
        theorem_family="fam",
        statement=case1.spec.target_statement,
        dependency_closure=frozenset(),
        dependency_extraction_complete=False,
    )
    bad_case = AnalysisBenchmarkCase(
        spec=case1.spec,
        ground_truth="PROVED",
        category="unit_test",
        reference_solution=case1.reference_solution,
        provenance=case1.provenance,
        quarantine_item=incomplete_q,
    )
    sdk_dep, ev_dep = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="dependency_extraction_complete"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h87_dep", "Approved", max_turns=1, grader=grader, cases=[bad_case], sdk_factory=sdk_dep
        )
    assert ev_dep["reserved_sessions"] == []

    # (b) C8.1: Session-only FW client (no `get_training_run` and no `_get`) blocks sampling fail-closed!
    sdk_norun, ev_norun = _make_gate3_sdk_double()
    orig_fw = sdk_norun["FireworksClient"]

    class _NoRunFW(orig_fw):  # type: ignore[valid-type,misc]
        get_training_run = None  # type: ignore[assignment]

    sdk_norun["FireworksClient"] = _NoRunFW
    r_norun = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "c81_norun", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_norun
    )
    assert ev_norun["sample_calls"] == 0
    assert r_norun["gate_passed"] is False

    # (c) H8.5: Instant settled `TimeoutError` in `save_weights_for_sampler` does NOT block deletion!
    sdk_h85, ev_h85 = _make_gate3_sdk_double()
    orig_svc_h85 = sdk_h85["FiretitanServiceClient"]

    class _InstantTimeoutSvc(orig_svc_h85):  # type: ignore[valid-type,misc]
        def create_lora_training_client(self, **kw):
            tc = super().create_lora_training_client(**kw)
            tc.save_weights_for_sampler = lambda name: (_ for _ in ()).throw(TimeoutError("settled timeout"))
            return tc

    sdk_h85["FiretitanServiceClient"] = _InstantTimeoutSvc
    r_h85 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "h85_settled", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_h85
    )
    assert r_h85["pending_work_before_delete"] is False
    assert r_h85["session_deleted"] is True
    assert len(ev_h85["deleted_sessions"]) == 1

    # (d) H8.6: Service completing after teardown deadline reports `service_closed=False` and closes via callback!
    sdk_h86, _ = _make_gate3_sdk_double()
    orig_svc_h86 = sdk_h86["FiretitanServiceClient"]
    release_h86 = threading.Event()
    post_closed = threading.Event()

    class _PostTeardownSvc(orig_svc_h86):  # type: ignore[valid-type,misc]
        @classmethod
        def from_reserved_training_session(cls, name: str, *, expected_display_name: str, api_key=None):
            release_h86.wait(timeout=5.0)
            inst = cls(name)
            inst.close = lambda: post_closed.set()
            return inst

    sdk_h86["FiretitanServiceClient"] = _PostTeardownSvc
    try:
        r_h86 = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h86_late", "Approved", max_turns=1, op_timeout_s=0.04, cleanup_timeout_s=0.08, grader=grader, cases=[case1], sdk_factory=sdk_h86
        )
        assert r_h86["service_closed"] is False
        assert r_h86["pending_work_before_delete"] is True
        assert r_h86["session_deleted"] is False
    finally:
        release_h86.set()
    assert post_closed.wait(timeout=2.0) is True

    # (e) L8.1: `service.training_session_id` cleared to `None` triggers `session_identity_drift=True`!
    sdk_l81, _ = _make_gate3_sdk_double()
    orig_svc_l81 = sdk_l81["FiretitanServiceClient"]

    class _NullSidSvc(orig_svc_l81):  # type: ignore[valid-type,misc]
        def __init__(self, name: str):
            super().__init__(name)
            self.training_session_id: str | None = name.rsplit("/", 1)[-1]

        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            orig_s = s.sample

            def _null_sid(**kw):
                out = orig_s(**kw)
                self.training_session_id = None
                return out

            s.sample = _null_sid
            return s

    sdk_l81["FiretitanServiceClient"] = _NullSidSvc
    r_l81 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "l81_null_sid", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_l81
    )
    assert r_l81["session_identity_drift"] is True
    assert r_l81["gate_passed"] is False


def test_pass9_gate3_c91_h91_h92_h94_m92_m93_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 9 Gate 3 regressions:
      - H9.4: Duplicate target statement with distinct IDs OR mismatched quarantine metadata rejected in preflight!
      - M9.3: Slow preflight prompt counting exceeding `op_timeout_s` aborts BEFORE session reservation!
      - H9.2: Synchronous `CancelledError` during solver close caught, blocks delete, and persists summary!
      - M9.2: Completed `service.close()` raising settled `TimeoutError` does NOT block session deletion!
    """
    import asyncio
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p9")
    case1 = _make_gate3_case()

    # (a) H9.4a: Mismatched quarantine item_id rejected BEFORE reservation!
    mismatch_q = BenchmarkItem(
        item_id="different_item_id",
        project="proj",
        source_document="doc",
        theorem_family="fam",
        statement=case1.spec.target_statement,
        dependency_closure=frozenset({"Nat.add_zero"}),
        dependency_extraction_complete=True,
    )
    bad_q_case = AnalysisBenchmarkCase(
        spec=case1.spec,
        ground_truth="PROVED",
        category="unit_test",
        reference_solution=case1.reference_solution,
        provenance=case1.provenance,
        quarantine_item=mismatch_q,
    )
    sdk_q, ev_q = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="quarantine_item.item_id"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h94_q", "Approved", max_turns=1, grader=grader, cases=[bad_q_case], sdk_factory=sdk_q
        )
    assert ev_q["reserved_sessions"] == []

    # (b) H9.4b: Two distinct problem IDs with equivalent target statements rejected BEFORE reservation!
    spec2 = ProblemSpec(
        problem_id="g3_dup_stmt_id2",
        imports=("Init",),
        target_statement="∀ k : Nat, k + 0 = k",
    )
    q2 = BenchmarkItem(
        item_id="g3_dup_stmt_id2",
        project="proj2",
        source_document="doc2",
        theorem_family="fam2",
        statement=spec2.target_statement,
        dependency_closure=frozenset({"Nat.add_zero"}),
        dependency_extraction_complete=True,
    )
    case2 = AnalysisBenchmarkCase(
        spec=spec2,
        ground_truth="PROVED",
        category="unit_test",
        reference_solution=case1.reference_solution,
        provenance=case1.provenance,
        quarantine_item=q2,
    )
    sdk_dup, ev_dup = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="duplicate equivalent target statement"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h94_dup", "Approved", max_turns=1, grader=grader, cases=[case1, case2], sdk_factory=sdk_dup
        )
    assert ev_dup["reserved_sessions"] == []

    # (c) M9.3: Slow preflight prompt counting exceeding `op_timeout_s` aborts BEFORE session reservation!
    sdk_slow_pre, ev_slow_pre = _make_gate3_sdk_double()
    orig_br = sdk_slow_pre["build_renderer"]

    def _slow_build_renderer(tok, model, rname):
        r = orig_br(tok, model, rname)
        orig_bgp = r.build_generation_prompt

        def _slow_bgp(msgs):
            time.sleep(0.85)
            return orig_bgp(msgs)

        r.build_generation_prompt = _slow_bgp
        return r

    sdk_slow_pre["build_renderer"] = _slow_build_renderer
    assert grader.prepare_locked_spec(case1.spec).error is None  # Warm Spec cache before timing preflight prompt count!
    t0 = time.monotonic()
    r_pre = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "m93_pre", "Approved", max_turns=1, op_timeout_s=0.05, grader=grader, cases=[case1], sdk_factory=sdk_slow_pre
    )
    assert ev_slow_pre["reserved_sessions"] == []
    assert r_pre["gate_passed"] is False
    assert time.monotonic() - t0 < 0.75

    # (d) H9.2: Synchronous `CancelledError` from solver sampler close caught cleanly & persisted!
    sdk_h92, ev_h92 = _make_gate3_sdk_double()
    orig_svc_h92 = sdk_h92["FiretitanServiceClient"]

    class _CancelSampler:
        def __init__(self, inner, route: str):
            self._inner = inner
            self.deployment_sampler = SimpleNamespace(model=route, is_closed=False, close=self._cancel)

        def _cancel(self):
            raise asyncio.CancelledError("sync cancel")

        def sample(self, **kw):
            return self._inner.sample(**kw)

        def close(self, drain_timeout_s=0.0):
            self.deployment_sampler.close()

    class _CancelSvc(orig_svc_h92):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            inner = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            return _CancelSampler(inner, f"{self.training_session_name}/checkpoints/{model_path}")

    sdk_h92["FiretitanServiceClient"] = _CancelSvc
    r_h92 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "h92_g3_cancel", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_h92
    )
    assert r_h92["solver_closed"] is False
    assert r_h92["pending_work_before_delete"] is True
    assert r_h92["session_deleted"] is False
    assert ev_h92["deleted_sessions"] == []
    assert (Path(r_h92["run_dir"]) / "summary.json").is_file()

    # (e) M9.2: Completed `service.close()` raising settled `TimeoutError` does NOT block deletion!
    sdk_m92, ev_m92 = _make_gate3_sdk_double()
    orig_svc_m92 = sdk_m92["FiretitanServiceClient"]

    class _SettledCloseTimeoutSvc(orig_svc_m92):  # type: ignore[valid-type,misc]
        def close(self):
            raise TimeoutError("settled close timeout")

    sdk_m92["FiretitanServiceClient"] = _SettledCloseTimeoutSvc
    r_m92 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "m92_g3_close", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_m92
    )
    assert r_m92["service_closed"] is False
    assert r_m92["pending_work_before_delete"] is False
    assert r_m92["session_deleted"] is True
    assert len(ev_m92["deleted_sessions"]) == 1
    assert r_m92["gate_passed"] is False


def test_pass10_gate3_h102_h103_l102_l104_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 10 Gate 3 regressions:
      - H10.2: Mismatched bounded-quantifier quarantine (`∀ x y : Nat, x = 0 → ∀ n < x, False` vs `... n < y`)
               rejected BEFORE session reservation!
      - H10.3: Curried equivalent duplicate (`∀ x y : Nat, x + y = y + x` vs `∀ a : Nat, ∀ b : Nat, a + b = b + a`)
               rejected BEFORE session reservation!
      - L10.2: Sub-10ms `op_timeout_s=0.002` is NOT enlarged to 10ms!
      - L10.4: Settled `TimeoutError` from `service.close()` preserves original message!
    """
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p10")
    case1 = _make_gate3_case()

    # (a) H10.2: Bounded-quantifier mismatch rejected in preflight BEFORE reservation!
    b_spec = ProblemSpec(
        problem_id="p10_bounded_x",
        imports=("Init",),
        target_statement="∀ x y : Nat, x = 0 → ∀ n < x, False",
    )
    b_bad_q = BenchmarkItem(
        item_id="p10_bounded_x",
        project="proj",
        source_document="doc",
        theorem_family="fam",
        statement="∀ x y : Nat, x = 0 → ∀ n < y, False",
        dependency_closure=frozenset({"Init"}),
        dependency_extraction_complete=True,
    )
    b_case = AnalysisBenchmarkCase(
        spec=b_spec,
        ground_truth="PROVED",
        category="unit_test",
        reference_solution="import Spec\n",
        provenance=case1.provenance,
        quarantine_item=b_bad_q,
    )
    sdk_b, ev_b = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="quarantine_item.statement does not match"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h102_bounded", "Approved", max_turns=1, grader=grader, cases=[b_case], sdk_factory=sdk_b
        )
    assert ev_b["reserved_sessions"] == []

    # (b) H10.3: Curried duplicate statements rejected BEFORE reservation!
    s_cur1 = ProblemSpec(problem_id="p10_cur1", imports=("Init",), target_statement="∀ x y : Nat, x + y = y + x")
    s_cur2 = ProblemSpec(problem_id="p10_cur2", imports=("Init",), target_statement="∀ a : Nat, ∀ b : Nat, a + b = b + a")
    c_cur1 = AnalysisBenchmarkCase(
        spec=s_cur1,
        ground_truth="PROVED",
        category="unit_test",
        reference_solution="import Spec\n",
        provenance=case1.provenance,
        quarantine_item=BenchmarkItem(
            item_id="p10_cur1", project="p1", source_document="d1", theorem_family="f1",
            statement=s_cur1.target_statement, dependency_closure=frozenset({"Nat.add_comm"}), dependency_extraction_complete=True,
        ),
    )
    c_cur2 = AnalysisBenchmarkCase(
        spec=s_cur2,
        ground_truth="PROVED",
        category="unit_test",
        reference_solution="import Spec\n",
        provenance=case1.provenance,
        quarantine_item=BenchmarkItem(
            item_id="p10_cur2", project="p2", source_document="d2", theorem_family="f2",
            statement=s_cur2.target_statement, dependency_closure=frozenset({"Nat.add_comm"}), dependency_extraction_complete=True,
        ),
    )
    sdk_cur, ev_cur = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="duplicate"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h103_curried", "Approved", max_turns=1, grader=grader, cases=[c_cur1, c_cur2], sdk_factory=sdk_cur
        )
    assert ev_cur["reserved_sessions"] == []

    # (c) L10.2: 2ms `op_timeout_s` with 6ms prompt counter rejects BEFORE reservation!
    sdk_2ms, ev_2ms = _make_gate3_sdk_double()
    orig_br2 = sdk_2ms["build_renderer"]

    def _br_6ms(tok, m, rn):
        r = orig_br2(tok, m, rn)
        orig_p = r.build_generation_prompt

        def _p6(msgs):
            time.sleep(0.006)
            return orig_p(msgs)

        r.build_generation_prompt = _p6
        return r

    sdk_2ms["build_renderer"] = _br_6ms
    assert grader.prepare_locked_spec(case1.spec).error is None
    r_2ms = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "l102_2ms", "Approved", max_turns=1, op_timeout_s=0.002, grader=grader, cases=[case1], sdk_factory=sdk_2ms
    )
    assert ev_2ms["reserved_sessions"] == []
    assert r_2ms["gate_passed"] is False

    # (d) L10.4: Settled TimeoutError from `service.close()` preserves original message!
    sdk_l104, _ = _make_gate3_sdk_double()
    orig_svc_l104 = sdk_l104["FiretitanServiceClient"]

    class _SettledMsgSvc(orig_svc_l104):  # type: ignore[valid-type,misc]
        def close(self):
            raise TimeoutError("g3 custom settled timeout")

    sdk_l104["FiretitanServiceClient"] = _SettledMsgSvc
    r_l104 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "l104_g3_msg", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_l104
    )
    assert any("g3 custom settled timeout" in e for e in r_l104["cleanup_errors"])
    assert not any("exceeded deadline" in e for e in r_l104["cleanup_errors"])


def test_pass11_gate3_h111_m111_m113_l112_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 11 Gate 3 regressions:
      - H11.1: Telemetry HTTP pool lazily created during `holder.close()` with failing HTTP `close()`
               AND service with no `close()` method BOTH block deletion & fail gate!
      - M11.1: Tampering cached `meta.json` (1-hex-char flip OR consistent fake `target_canonical_expr`
               + `target_expr_sha256`) CANNOT bypass Gate 3 duplicate rejection!
      - M11.3: Provable case labeled `ground_truth="DISPROVED"` yielding kernel-verified `PROVED`
               invalidates the diagnostic pair (`ground_truth_contradiction_problems=1`, `gate_passed=False`)!
      - L11.2: Immediately settled `TimeoutError` from sampler does NOT get misreported as deadline overrun!
    """
    import asyncio
    import hashlib
    import json
    import os

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p11")
    case1 = _make_gate3_case()

    # (a) H11.1a: Telemetry pool lazily created during holder.close() with failing HTTP client
    sdk_tel, ev_tel = _make_gate3_sdk_double()
    orig_svc_tel = sdk_tel["FiretitanServiceClient"]

    class _LateFailClient:
        def is_closed(self) -> bool:
            return False

        async def close(self) -> None:
            raise RuntimeError("g3 telemetry http aclose failed")

    class _LateTelPool:
        def __init__(self) -> None:
            self._closed = False
            self._clients = [_LateFailClient()]
            self._retired_clients: list[object] = []

        async def close(self) -> None:
            self._closed = True
            cs = [*self._clients, *self._retired_clients]
            self._clients = []
            self._retired_clients = []
            await asyncio.gather(*(c.close() for c in cs), return_exceptions=True)

    class _LateTelHolder:
        def __init__(self) -> None:
            self._closed = False
            self._transport_closed = False
            self._client_pools: dict[str, object] = {}
            self._auxiliary_pools: list[object] = []

        def _create_client_connection_pool(self):
            return _LateTelPool()

        def close(self) -> None:
            self._closed = True
            p = self._create_client_connection_pool()
            self._client_pools["telemetry"] = p
            self._transport_closed = True
            asyncio.run(p.close())

    class _TelSvcG3(orig_svc_tel):  # type: ignore[valid-type,misc]
        def __init__(self, session_name: str):
            super().__init__(session_name)
            self.holder = _LateTelHolder()

        def close(self):
            self.holder.close()
            super().close()

    sdk_tel["FiretitanServiceClient"] = _TelSvcG3
    r_tel = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "h111_g3_tel", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_tel
    )
    assert r_tel["service_closed"] is False
    assert r_tel["pending_work_before_delete"] is True
    assert r_tel["session_deleted"] is False
    assert ev_tel["deleted_sessions"] == []
    assert r_tel["gate_passed"] is False

    # (b) H11.1b: Service exposing NO `close()` method blocks deletion & fails gate!
    sdk_nc, ev_nc = _make_gate3_sdk_double()
    orig_svc_nc = sdk_nc["FiretitanServiceClient"]

    class _NoCloseG3Svc(orig_svc_nc):  # type: ignore[valid-type,misc]
        close = None  # type: ignore[assignment]

    sdk_nc["FiretitanServiceClient"] = _NoCloseG3Svc
    r_nc = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "h111_g3_nc", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_nc
    )
    assert r_nc["service_closed"] is False
    assert r_nc["pending_work_before_delete"] is True
    assert r_nc["session_deleted"] is False
    assert ev_nc["deleted_sessions"] == []
    assert r_nc["gate_passed"] is False

    # (c) M11.1: Tampering cached `meta.json` (both target_canonical_expr + target_expr_sha256)
    #     CANNOT defeat Gate 3 duplicate rejection!
    s_dup1 = ProblemSpec(problem_id="p11_dup1", imports=("Init",), target_statement="∀ x y : Nat, x + y = y + x")
    s_dup2 = ProblemSpec(problem_id="p11_dup2", imports=("Init",), target_statement="∀ a : Nat, ∀ b : Nat, a + b = b + a")
    p_dup2 = grader.prepare_locked_spec(s_dup2)
    assert p_dup2.error is None
    meta_dup2 = p_dup2.spec_dir / "meta.json"
    os.chmod(p_dup2.spec_dir, 0o700)
    os.chmod(meta_dup2, 0o600)
    mdata = json.loads(meta_dup2.read_text(encoding="utf-8"))
    fake_expr = "(forged_distinct_expr)"
    mdata["target_canonical_expr"] = fake_expr
    mdata["target_expr_sha256"] = hashlib.sha256(fake_expr.encode("utf-8")).hexdigest()
    meta_dup2.write_text(json.dumps(mdata), encoding="utf-8")

    c_dup1 = AnalysisBenchmarkCase(
        spec=s_dup1, ground_truth="PROVED", category="unit_test", reference_solution="import Spec\n",
        provenance=case1.provenance,
        quarantine_item=BenchmarkItem(
            item_id="p11_dup1", project="p1", source_document="d1", theorem_family="f1",
            statement=s_dup1.target_statement, dependency_closure=frozenset({"Nat.add_comm"}), dependency_extraction_complete=True,
        ),
    )
    c_dup2 = AnalysisBenchmarkCase(
        spec=s_dup2, ground_truth="PROVED", category="unit_test", reference_solution="import Spec\n",
        provenance=case1.provenance,
        quarantine_item=BenchmarkItem(
            item_id="p11_dup2", project="p2", source_document="d2", theorem_family="f2",
            statement=s_dup2.target_statement, dependency_closure=frozenset({"Nat.add_comm"}), dependency_extraction_complete=True,
        ),
    )
    sdk_m111, ev_m111 = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="duplicate"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "m111_g3_tamper", "Approved", max_turns=1, grader=grader, cases=[c_dup1, c_dup2], sdk_factory=sdk_m111
        )
    assert ev_m111["reserved_sessions"] == []

    # (d) M11.3: Provable case mislabeled `DISPROVED` returning kernel-verified `PROVED` invalidates pair!
    mislabeled_case = AnalysisBenchmarkCase(
        spec=case1.spec,
        ground_truth="DISPROVED",
        category="unit_test",
        reference_solution=case1.reference_solution,
        provenance=case1.provenance,
        quarantine_item=case1.quarantine_item,
    )
    proof_resp = (
        "```lean\nimport Spec\nnamespace Submission\n"
        "theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\n"
        "end Submission\n```"
    )
    sdk_m113, _ = _make_gate3_sdk_double(response_text=proof_resp)
    r_m113 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "m113_contra", "Approved", max_turns=1, grader=grader, cases=[mislabeled_case], sdk_factory=sdk_m113
    )
    assert r_m113["ground_truth_contradiction_problems"] == 1
    assert r_m113["valid_problems"] == 0
    assert r_m113["invalid_problems"] == 1
    assert r_m113["gate_passed"] is False

    # (e) L11.2: Immediately settled TimeoutError from sampler preserves settled error (not budget_overrun)!
    sdk_l112, _ = _make_gate3_sdk_double()
    orig_svc_l112 = sdk_l112["FiretitanServiceClient"]

    class _SettledSampleTimeoutSvc(orig_svc_l112):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)

            def _raise_settled(**kw):
                return SimpleNamespace(result=lambda timeout=None: (_ for _ in ()).throw(TimeoutError("g3 immediate backend timeout")))

            s.sample = _raise_settled
            return s

    sdk_l112["FiretitanServiceClient"] = _SettledSampleTimeoutSvc
    r_l112 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "l112_g3_settled", "Approved", max_turns=1, max_wall_clock_s=30.0, grader=grader, cases=[case1], sdk_factory=sdk_l112
    )
    assert r_l112["budget_overrun_problems"] == 0
    assert r_l112["total_infra_failures"] >= 2
    assert r_l112["gate_passed"] is False


def test_pass12_gate3_h121_h123_preflight_regressions(tmp_path: Path) -> None:
    """
    Astra Pass 12 Gate 3 regressions:
      - H12.1: Sampler without callable `close()` OR remaining explicitly open (`_closed=False`)
               blocks deletion & fails Gate 3!
      - H12.3: Settled TimeoutError containing a synthetic Bearer secret is redacted in persisted JSONL!
      - Preflight additions: Unsupported `ground_truth="UNKNOWN"` AND inconsistent supplied
                             `quarantine_item.kernel_expr_sha256` are BOTH rejected BEFORE reservation!
    """
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p12")
    case1 = _make_gate3_case()

    # (a) H12.1: Sampler missing callable close() or remaining open blocks deletion!
    for mode in ("no_close", "stays_open"):
        sdk_s, ev_s = _make_gate3_sdk_double()
        orig_svc_s = sdk_s["FiretitanServiceClient"]

        class _BadG3SamplerSvc(orig_svc_s):  # type: ignore[valid-type,misc]
            def create_sampling_client(self, *, model_path, tokenizer):
                s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
                if mode == "no_close":
                    s.close = None
                else:
                    s._closed = False
                    s.close = lambda *a, **kw: None
                return s

        sdk_s["FiretitanServiceClient"] = _BadG3SamplerSvc
        r_s = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / f"h121_g3_{mode}", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_s
        )
        assert r_s["solver_closed"] is False, mode
        assert r_s["pending_work_before_delete"] is True, mode
        assert r_s["session_deleted"] is False, mode
        assert ev_s["deleted_sessions"] == [], mode
        assert r_s["gate_passed"] is False, mode

    # (b) H12.3: Bearer token in settled TimeoutError is redacted in persisted results.jsonl!
    secret_marker = "Bearer fw_secret_pass12_leak_check_99999999"
    sdk_sec, _ = _make_gate3_sdk_double()
    orig_svc_sec = sdk_sec["FiretitanServiceClient"]

    class _SecretTimeoutSvc(orig_svc_sec):  # type: ignore[valid-type,misc]
        def create_sampling_client(self, *, model_path, tokenizer):
            s = super().create_sampling_client(model_path=model_path, tokenizer=tokenizer)
            s.sample = lambda **kw: SimpleNamespace(
                result=lambda timeout=None: (_ for _ in ()).throw(TimeoutError(f"auth failed: {secret_marker}"))
            )
            return s

    sdk_sec["FiretitanServiceClient"] = _SecretTimeoutSvc
    r_sec = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "h123_g3_redact", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_sec
    )
    persisted_jsonl = (Path(r_sec["run_dir"]) / "results.jsonl").read_text(encoding="utf-8")
    assert "fw_secret_pass12_leak_check_99999999" not in persisted_jsonl
    assert "[REDACTED]" in persisted_jsonl

    # (c) Gate 3 preflight: unsupported `ground_truth="UNKNOWN"` rejected BEFORE reservation!
    unknown_gt_case = AnalysisBenchmarkCase(
        spec=case1.spec,
        ground_truth="UNKNOWN",  # type: ignore[arg-type]
        category="unit_test",
        reference_solution=case1.reference_solution,
        provenance=case1.provenance,
        quarantine_item=case1.quarantine_item,
    )
    sdk_ugt, ev_ugt = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="unsupported ground_truth"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "p12_ugt", "Approved", max_turns=1, grader=grader, cases=[unknown_gt_case], sdk_factory=sdk_ugt
        )
    assert ev_ugt["reserved_sessions"] == []

    # (d) Gate 3 preflight: inconsistent supplied `quarantine_item.kernel_expr_sha256` rejected BEFORE reservation!
    bad_kfp_q = case1.quarantine_item.model_copy(update={"kernel_expr_sha256": "0" * 64})
    bad_kfp_case = AnalysisBenchmarkCase(
        spec=case1.spec,
        ground_truth=case1.ground_truth,
        category="unit_test",
        reference_solution=case1.reference_solution,
        provenance=case1.provenance,
        quarantine_item=bad_kfp_q,
    )
    sdk_kfp, ev_kfp = _make_gate3_sdk_double()
    with pytest.raises(ValueError, match="kernel_expr_sha256"):
        gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "p12_badkfp", "Approved", max_turns=1, grader=grader, cases=[bad_kfp_case], sdk_factory=sdk_kfp
        )
    assert ev_kfp["reserved_sessions"] == []


def test_pass13_gate3_h132_open_rest_client_fails_gate(tmp_path: Path) -> None:
    """
    Astra Pass 13 H13.2: Gate 3 MUST set `fw_closed=False` and `gate_passed=False` when REST
    client lacks callable `close()`, leaves `_sync_client` open, or leaves `_async_client` open!
    """
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p13")
    case1 = _make_gate3_case()

    for label in ("no_close", "noop_sync_open", "open_async"):
        sdk_fw, _ = _make_gate3_sdk_double()
        orig_fw_x = sdk_fw["FireworksClient"]

        class _OpenG3FW(orig_fw_x):  # type: ignore[valid-type,misc]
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
                        self._async_client = None

        sdk_fw["FireworksClient"] = _OpenG3FW
        r_fw = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / f"h132_g3_{label}", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_fw
        )
        assert r_fw["fw_closed"] is False, label
        assert r_fw["gate_passed"] is False, label


def test_pass14_gate3_h141_h142_h143_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Astra Pass 14 Gate 3 regressions:
      - H14.1: Thread-start failure on `close_service` (ordinary) AND `close_late_service` blocks deletion!
      - H14.2: Real `httpx.AsyncClient` with failing `_transport.aclose()` -> `fw_closed=False`, `gate_passed=False`!
      - H14.3: Blocking done-callback on pending SDK future during `solver.close(timeout_s=0.03)` stays bounded (< 0.15s)!
    """
    import concurrent.futures
    import httpx
    import threading
    import time
    from coscientist.fireworks_guard import FreeSessionGuard
    from coscientist.fireworks_solver import GuardedFreeSessionSolver

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    grader = TrustedGrader(spec_cache_dir=tmp_path / "cache_p14")
    case1 = _make_gate3_case()

    # (a) H14.1: Thread-start failure on ordinary `close_service` blocks session deletion!
    sdk_141, ev_141 = _make_gate3_sdk_double()
    orig_rwd = gate3_free_baseline._run_with_deadline

    def _fail_svc_close(fn, timeout_s, label, *, future_sink=None):
        if label == "close_service":
            raise RuntimeError("can't start new thread")
        return orig_rwd(fn, timeout_s, label, future_sink=future_sink)

    monkeypatch.setattr(gate3_free_baseline, "_run_with_deadline", _fail_svc_close)
    try:
        r_141 = gate3_free_baseline.execute_gate3_baseline(
            cfg, tmp_path / "h141_g3_ord", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_141
        )
    finally:
        monkeypatch.undo()
    assert r_141["service_closed"] is False
    assert r_141["pending_work_before_delete"] is True
    assert r_141["session_deleted"] is False
    assert ev_141["deleted_sessions"] == []

    # (b) H14.2: Real httpx.AsyncClient with failing transport aclose -> fw_closed=False, gate_passed=False!
    class _FailG3AsyncTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200)

        async def aclose(self) -> None:
            raise RuntimeError("g3 async transport aclose exploded")

    sdk_142, _ = _make_gate3_sdk_double()
    orig_fw_142 = sdk_142["FireworksClient"]

    class _FailAsyncG3FW(orig_fw_142):  # type: ignore[valid-type,misc]
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._async_client = httpx.AsyncClient(transport=_FailG3AsyncTransport())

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

    sdk_142["FireworksClient"] = _FailAsyncG3FW
    r_142 = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "h142_g3", "Approved", max_turns=1, grader=grader, cases=[case1], sdk_factory=sdk_142
    )
    assert r_142["fw_closed"] is False
    assert r_142["gate_passed"] is False

    # (c) H14.3: Solver close with blocking callback on active SDK future stays bounded (< 0.15s vs 0.5s block)!
    cb_gate = threading.Event()
    blocking_fut: concurrent.futures.Future[object] = concurrent.futures.Future()
    blocking_fut.add_done_callback(lambda _f: cb_gate.wait(timeout=0.5))
    run_id = "run-0123456789abcdef0123456789abcdef"
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-h143",
        run_id=run_id,
        client_session_id="1234abcd",
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-1234abcd")
    solver = GuardedFreeSessionSolver(
        guard=guard,
        service=SimpleNamespace(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=SimpleNamespace(),
        tinker_module=SimpleNamespace(),
        get_text_content_fn=lambda m: "",
    )
    solver._register_sdk_future(blocking_fut)
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):
            solver.close(timeout_s=0.03)
        assert time.monotonic() - t0 < 0.15
    finally:
        cb_gate.set()
