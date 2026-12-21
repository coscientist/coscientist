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
            return _FakeSampler()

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

    # (d) Service delete failure triggers REST fallback!
    sdk_fb, ev_fb = _make_gate3_sdk_double(service_delete_fails=True)
    r_fb = gate3_free_baseline.execute_gate3_baseline(
        cfg, tmp_path / "fb", "Approved", max_turns=2, grader=grader, cases=[case], sdk_factory=sdk_fb
    )
    assert r_fb["session_deleted"] is True
    assert r_fb["session_delete_fallback_used"] is True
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
