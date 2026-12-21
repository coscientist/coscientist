from __future__ import annotations

from pathlib import Path

import pytest

from coscientist.contract import (
    BudgetUsage,
    ComputeBudget,
    EpistemicDecision,
    EpistemicStatus,
    detect_premature_surrender,
)
from coscientist.fireworks_guard import (
    BillingGuardError,
    FireworksRunConfig,
    FreeSessionGuard,
    INKLING_BASE_MODEL,
    INKLING_TOKENIZER_MODEL,
    validate_checkpoint_name,
)
from coscientist.grader import ClaimMode, ProblemSpec, TrustedGrader
from coscientist.harness import HarnessMode, ModelTurnOutput, OrchestrationHarness
from coscientist.provenance import (
    ProvenanceLedger,
    ProvenancePolicyError,
    ProvenanceRecord,
    SourceKind,
    validate_record_for_training,
)
from coscientist.quarantine import BenchmarkItem, DependencyAwareQuarantine


# ---------------------------------------------------------------------------
# Provenance & License Hygiene (Section 6)
# ---------------------------------------------------------------------------


def _sample_record(**overrides) -> ProvenanceRecord:
    base = dict(
        record_id="rec-001",
        problem_id="teorth_ch3_1",
        source_kind=SourceKind.PERMISSIVE_LEAN_REPO,
        source_uri="https://github.com/teorth/analysis",
        source_commit_or_rev="main@2026-11-29",
        spdx_license="Apache-2.0",
        content_sha256=ProvenanceRecord.hash_payload({"stmt": "∀ x : ℝ, x = x"}),
    )
    base.update(overrides)
    return ProvenanceRecord(**base)


def test_provenance_accepts_apache_clean_and_open_teachers(tmp_path: Path) -> None:
    ledger = ProvenanceLedger(tmp_path / "ledger.jsonl", require_apache_clean=True)
    ledger.append(_sample_record())
    ledger.append(
        _sample_record(
            record_id="rec-002",
            source_kind=SourceKind.OPEN_WEIGHT_TEACHER,
            teacher_model="PrincetonPLI/Goedel-Prover-V3",
            teacher_weights_license="Apache-2.0",
        )
    )
    ledger.append(
        _sample_record(
            record_id="rec-003",
            source_kind=SourceKind.OPEN_WEIGHT_TEACHER,
            teacher_model="deepseek-ai/DeepSeek-V4.1-Flash-1214",
            teacher_weights_license="MIT",
        )
    )
    assert len(ledger.load_all()) == 3


@pytest.mark.parametrize("bad_license", ["CC-BY-SA-4.0", "CC-BY-NC-4.0", "GPL-3.0", "Unknown"])
def test_provenance_rejects_encumbered_licenses(bad_license: str) -> None:
    rec = _sample_record(spdx_license=bad_license)
    with pytest.raises(ProvenancePolicyError):
        validate_record_for_training(rec, require_apache_clean=True)


def test_provenance_rejects_proprietary_api_and_uncleared_private_data() -> None:
    prop = _sample_record(source_kind=SourceKind.PROPRIETARY_API)
    with pytest.raises(ProvenancePolicyError, match="proprietary"):
        validate_record_for_training(prop)

    priv = _sample_record(is_private_unpublished=True, residency_cleared_for_serverless=False)
    with pytest.raises(ProvenancePolicyError, match="residency"):
        validate_record_for_training(priv, target_surface="fireworks_serverless")
    # Local surface is permitted for private unpublished research data.
    validate_record_for_training(priv, target_surface="local")


# ---------------------------------------------------------------------------
# Dependency-Aware Benchmark Quarantine (Section 5.4)
# ---------------------------------------------------------------------------


def test_quarantine_blocks_statement_doc_family_and_dependency_leaks() -> None:
    eval_items = [
        BenchmarkItem(
            item_id="eval_1",
            project="carleson",
            source_document="Carleson/ForestOperator/PointwiseEstimate.lean",
            theorem_family="carleson_forest_pointwise",
            lean_const_name="Carleson.forest_pointwise_bound",
            statement="∀ x : ℝ, 0 ≤ x → x * x ≥ 0",
            dependency_closure={"Mathlib.Data.Real.Basic", "Carleson.PrivateHelper.tile_sum"},
        )
    ]
    q = DependencyAwareQuarantine(eval_items)

    # 1. Exact statement collision (even with whitespace/comment changes)
    v1 = q.check_candidate(
        BenchmarkItem(
            item_id="cand_stmt",
            project="other",
            source_document="Other.lean",
            theorem_family="other_family",
            statement="∀ x : ℝ, -- comment\n 0 ≤ x → x * x ≥ 0",
        )
    )
    assert len(v1) == 1

    # 2. Same source document
    v2 = q.check_candidate(
        BenchmarkItem(
            item_id="cand_doc",
            project="carleson",
            source_document="Carleson/ForestOperator/PointwiseEstimate.lean",
            theorem_family="different_family",
            statement="∀ n : ℕ, n = n",
        )
    )
    assert len(v2) == 1

    # 3. Same theorem family (mutated/reformulated)
    v3 = q.check_candidate(
        BenchmarkItem(
            item_id="cand_fam",
            project="synth",
            source_document="Synth.lean",
            theorem_family="carleson_forest_pointwise",
            statement="∀ n : ℕ, n + 0 = n",
        )
    )
    assert len(v3) == 1

    # 4. Circular retrieval leak referencing eval constant or domain-private helper
    v4 = q.check_candidate(
        BenchmarkItem(
            item_id="cand_dep",
            project="other",
            source_document="Other.lean",
            theorem_family="other_fam",
            statement="∀ n : ℕ, n + 1 > 0",
            dependency_closure={"Carleson.PrivateHelper.tile_sum"},
        ),
        referenced_constants_in_proof={"Carleson.forest_pointwise_bound"},
    )
    assert len(v4) == 2

    # 5. Clean item sharing only Mathlib.Data.Real.Basic passes
    v5 = q.check_candidate(
        BenchmarkItem(
            item_id="cand_clean",
            project="teorth_analysis",
            source_document="Analysis/Section_3_1.lean",
            theorem_family="set_union_comm",
            statement="∀ n : ℕ, n + 0 = n",
            dependency_closure={"Mathlib.Data.Real.Basic"},
        )
    )
    assert v5 == []


# ---------------------------------------------------------------------------
# Epistemic Contract & 2x2 Persistent vs Ordinary Harness (Sections 3 & 4)
# ---------------------------------------------------------------------------


def test_epistemic_contract_forbids_premature_unresolved() -> None:
    budget = ComputeBudget(max_tokens=10_000, max_verifications=5, max_turns=5, max_wall_clock_s=120.0)
    usage = BudgetUsage(tokens_used=100, verifications_used=1, turns_used=1, wall_clock_s=2.0)
    with pytest.raises(ValueError, match="budget exhaustion"):
        EpistemicDecision(
            problem_id="p1",
            status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
            budget=budget,
            usage=usage,
            exact_obstructions=["gave up early"],
        )


def test_detect_premature_surrender() -> None:
    assert detect_premature_surrender("I give up, this proof is too complex to formalize.", has_lean_attempt=False)
    assert not detect_premature_surrender("I cannot prove directly, trying another lemma:", has_lean_attempt=True)


class _ScriptedSurrenderThenSolveModel:
    """Turn 1 surrenders in prose; Turn 2 submits a valid Lean proof."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, messages: list[dict[str, str]], *, remaining_tokens: int) -> ModelTurnOutput:
        self.calls += 1
        if self.calls == 1:
            return ModelTurnOutput(
                text="I give up. This problem appears impossible to complete.",
                prompt_tokens=100,
                completion_tokens=20,
                stopped_voluntarily=True,
            )
        return ModelTurnOutput(
            text=(
                "Pivoting strategy:\n```lean\n"
                "import Spec\nnamespace Submission\n"
                "theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\n"
                "end Submission\n```"
            ),
            prompt_tokens=120,
            completion_tokens=40,
            claimed_mode=ClaimMode.PROOF,
        )


def test_2x2_causal_separation_persistent_beats_ordinary_on_surrender() -> None:
    grader = TrustedGrader()
    spec = ProblemSpec(problem_id="init_surrender_probe", imports=["Init"], target_statement="∀ n : Nat, n + 0 = n")
    budget = ComputeBudget(max_tokens=5000, max_verifications=4, max_turns=4, max_wall_clock_s=60.0)

    ordinary = OrchestrationHarness(grader=grader, mode=HarnessMode.ORDINARY)
    res_ord = ordinary.solve(spec=spec, model=_ScriptedSurrenderThenSolveModel(), budget=budget)
    assert res_ord.status == EpistemicStatus.UNRESOLVED_WITH_EVIDENCE

    persistent = OrchestrationHarness(grader=grader, mode=HarnessMode.PERSISTENT)
    res_per = persistent.solve(spec=spec, model=_ScriptedSurrenderThenSolveModel(), budget=budget)
    assert res_per.status == EpistemicStatus.PROVED
    assert res_per.surrender_intercepts == 1
    assert res_per.grade_result is not None and res_per.grade_result.verified is True


# ---------------------------------------------------------------------------
# Fail-Closed Fireworks Free-Tier Billing Guard (Section 8 / Gate 2)
# ---------------------------------------------------------------------------


def test_fireworks_guard_blocks_silent_paid_and_unowned_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = FireworksRunConfig(
        account_id="sunghyuncho",
        base_model=INKLING_BASE_MODEL,
        tokenizer_model=INKLING_TOKENIZER_MODEL,
        training_tier="free",
        output_model_id="inkling-smoke-v1",
    )
    cfg.assert_fail_closed_billing()

    # Env drift to `paid` fails closed.
    monkeypatch.setenv("FIREWORKS_TRAINING_TIER", "paid")
    with pytest.raises(BillingGuardError, match="conflicts with fail-closed free tier"):
        cfg.assert_fail_closed_billing()
    monkeypatch.delenv("FIREWORKS_TRAINING_TIER")

    # Paid tier without approval receipt fails closed.
    paid_cfg = FireworksRunConfig(
        account_id="sunghyuncho",
        training_tier="paid",
    )
    with pytest.raises(BillingGuardError, match="paid_approval_receipt"):
        paid_cfg.assert_fail_closed_billing()

    # Checkpoint name > 17 chars fails closed.
    with pytest.raises(BillingGuardError, match="17"):
        validate_checkpoint_name("this-checkpoint-name-is-way-too-long")

    # Free session ownership guard blocks base-model sampling, DCP sampling, foreign runs, and post-close sampling.
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-1234",
        run_id="run-0123456789abcdef0123456789abcdef",
    )
    b0 = guard.register_sampler_checkpoint("b0", "sunghyuncho/run-0123456789abcdef0123456789abcdef/b0")
    dcp = guard.register_dcp_checkpoint("s10", "sunghyuncho/run-0123456789abcdef0123456789abcdef/s10")
    guard.assert_free_sampling_allowed(b0)

    with pytest.raises(BillingGuardError, match="Direct base-model sampling"):
        guard.assert_free_sampling_allowed(INKLING_BASE_MODEL)
    with pytest.raises(BillingGuardError, match="DCP resumable"):
        guard.assert_free_sampling_allowed(dcp)
    with pytest.raises(BillingGuardError, match="not an owned sampler checkpoint"):
        guard.assert_free_sampling_allowed("sunghyuncho/run-ffffffffffffffffffffffffffffffff/b0")

    guard.mark_session_closed()
    with pytest.raises(BillingGuardError, match="closed/expired"):
        guard.assert_free_sampling_allowed(b0)
