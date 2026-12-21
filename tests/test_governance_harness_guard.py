from __future__ import annotations

import time
from pathlib import Path

import pytest

from coscientist.contract import (
    BudgetUsage,
    ComputeBudget,
    EpistemicDecision,
    EpistemicStatus,
    TerminationReason,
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
from coscientist.grader import ClaimMode, GradeOutcome, GradeResult, ProblemSpec, TrustedGrader
from coscientist.harness import (
    ExtractionStatus,
    HarnessMode,
    ModelTurnOutput,
    OrchestrationHarness,
    extract_lean_submission,
    run_2x2_factorial,
)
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


def _sample_record(payload: dict | None = None, **overrides) -> ProvenanceRecord:
    p = payload if payload is not None else {"stmt": "∀ x : ℝ, x = x"}
    base = dict(
        record_id="rec-001",
        problem_id="teorth_ch3_1",
        source_kind=SourceKind.PERMISSIVE_LEAN_REPO,
        source_uri="https://github.com/teorth/analysis",
        source_commit_or_rev="main@2026-11-29",
        spdx_license="Apache-2.0",
        api_distillation_terms_cleared=True,
        content_sha256=ProvenanceRecord.hash_payload(p),
    )
    base.update(overrides)
    return ProvenanceRecord(**base)


def test_provenance_accepts_apache_clean_and_open_teachers(tmp_path: Path) -> None:
    ledger = ProvenanceLedger(tmp_path / "ledger.jsonl", require_apache_clean=True)
    payload = {"stmt": "∀ x : ℝ, x = x"}
    ledger.append(_sample_record(payload=payload), payload=payload)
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

    # Duplicate record_id rejected.
    with pytest.raises(ProvenancePolicyError, match="Duplicate"):
        ledger.append(_sample_record(record_id="rec-001"))


def test_provenance_hardened_fail_closed_checks(tmp_path: Path) -> None:
    """Astra findings: default distillation flag False, missing teacher metadata, blank override, payload hash, reload revalidation."""
    # Default api_distillation_terms_cleared is False
    rec_default = ProvenanceRecord(
        record_id="rec-def",
        problem_id="p1",
        source_kind=SourceKind.PERMISSIVE_LEAN_REPO,
        source_uri="https://github.com/teorth/analysis",
        source_commit_or_rev="abc",
        spdx_license="Apache-2.0",
        content_sha256=ProvenanceRecord.hash_payload({"a": 1}),
    )
    with pytest.raises(ProvenancePolicyError, match="api_distillation_terms_cleared"):
        validate_record_for_training(rec_default)

    # OPEN_WEIGHT_TEACHER without teacher_model/license rejected
    rec_no_teacher = _sample_record(source_kind=SourceKind.OPEN_WEIGHT_TEACHER)
    with pytest.raises(ProvenancePolicyError, match="teacher_model"):
        validate_record_for_training(rec_no_teacher)

    # Whitespace legal_override_id rejected
    rec_blank_override = _sample_record(spdx_license="CC-BY-SA-4.0", legal_override_id="   ")
    with pytest.raises(ProvenancePolicyError, match="legal_override_id"):
        validate_record_for_training(rec_blank_override)

    # Payload hash mismatch rejected
    with pytest.raises(ProvenancePolicyError, match="content_sha256 mismatch"):
        validate_record_for_training(_sample_record(payload={"stmt": "A"}), payload={"stmt": "B"})

    # load_all revalidates policy against target surface
    ledger_path = tmp_path / "tampered.jsonl"
    priv_rec = _sample_record(record_id="rec-priv", is_private_unpublished=True, residency_cleared_for_serverless=False)
    ledger = ProvenanceLedger(ledger_path)
    ledger.append(priv_rec, target_surface="local")
    assert len(ledger.load_all(revalidate_for_surface="local")) == 1
    with pytest.raises(ProvenancePolicyError, match="residency"):
        ledger.load_all(revalidate_for_surface="fireworks_serverless")


@pytest.mark.parametrize("bad_license", ["CC-BY-SA-4.0", "CC-BY-NC-4.0", "GPL-3.0", "Unknown"])
def test_provenance_rejects_encumbered_licenses(bad_license: str) -> None:
    rec = _sample_record(spdx_license=bad_license)
    with pytest.raises(ProvenancePolicyError):
        validate_record_for_training(rec, require_apache_clean=True)


# ---------------------------------------------------------------------------
# Dependency-Aware Benchmark Quarantine (Section 5.4)
# ---------------------------------------------------------------------------


def test_quarantine_blocks_reverse_deps_alpha_rename_and_incomplete_extraction() -> None:
    eval_items = [
        BenchmarkItem(
            item_id="eval_1",
            project="carleson",
            source_document="Carleson/ForestOperator/PointwiseEstimate.lean",
            theorem_family="carleson_forest_pointwise",
            lean_const_name="Carleson.forest_pointwise_bound",
            statement="∀ (x : ℝ), 0 ≤ x → x * x ≥ 0",
            dependency_closure=frozenset({"Mathlib.Data.Real.Basic", "E.helper"}),
        )
    ]
    q = DependencyAwareQuarantine(eval_items)

    # 1. Reverse dependency leak (Astra finding): candidate DEFINES `E.helper`!
    rev_cand = BenchmarkItem(
        item_id="cand_rev",
        project="other_proj",
        source_document="Other.lean",
        theorem_family="other_fam",
        lean_const_name="E.helper",
        statement="∀ n : ℕ, n = n",
    )
    clean, violations = q.filter_training_set([rev_cand])
    assert clean == []
    assert any("Reverse dependency leak" in v.reason for v in violations)

    # 2. Alpha-renamed statement collision (`x` -> `z`)
    v_alpha = q.check_candidate(
        BenchmarkItem(
            item_id="cand_alpha",
            project="other",
            source_document="Other.lean",
            theorem_family="other_family",
            statement="∀ (z : ℝ), 0 ≤ z → z * z ≥ 0",
        )
    )
    assert len(v_alpha) == 1

    # 3. Proof-referenced constant checked inside filter_training_set()
    proof_leak = BenchmarkItem(
        item_id="cand_proof_ref",
        project="other",
        source_document="Other.lean",
        theorem_family="other_fam",
        statement="∀ n : ℕ, n + 1 > 0",
        proof_referenced_constants=frozenset({"Carleson.forest_pointwise_bound"}),
    )
    clean2, viol2 = q.filter_training_set([proof_leak])
    assert clean2 == []
    assert any("Circular dependency leak" in v.reason for v in viol2)

    # 4. Incomplete extraction fails closed
    incomplete = BenchmarkItem(
        item_id="cand_unextracted",
        project="other",
        source_document="Other.lean",
        theorem_family="other_fam",
        statement="∀ n : ℕ, n + 0 = n",
        dependency_extraction_complete=False,
    )
    assert len(q.check_candidate(incomplete)) == 1

    # 5. Clean item passes
    v_clean = q.check_candidate(
        BenchmarkItem(
            item_id="cand_clean",
            project="teorth_analysis",
            source_document="Analysis/Section_3_1.lean",
            theorem_family="set_union_comm",
            statement="∀ n : ℕ, n + 0 = n",
            dependency_closure=frozenset({"Mathlib.Data.Real.Basic"}),
        )
    )
    assert v_clean == []


# ---------------------------------------------------------------------------
# Epistemic Contract & Evidence Binding (Section 3)
# ---------------------------------------------------------------------------


def test_epistemic_contract_binds_evidence_strictly() -> None:
    """Astra finding: GradeResult with mismatched problem_id or mode=DISPROOF must NOT validate PROVED."""
    budget = ComputeBudget(max_tokens=10_000, max_verifications=5, max_turns=5, max_wall_clock_s=120.0)
    usage = BudgetUsage(tokens_used=100, verifications_used=1, turns_used=1, wall_clock_s=2.0)

    wrong_grade = GradeResult(
        problem_id="OTHER_PROBLEM",
        mode=ClaimMode.DISPROOF,
        outcome=GradeOutcome.PROVED,
        verified=True,
        toolchain_version="leanprover/lean4:v4.36.0",
        checker_binary_sha256="a" * 64,
        spec_sha256="b" * 64,
        candidate_sha256="c" * 64,
    )
    with pytest.raises(ValueError, match="Evidence binding violation"):
        EpistemicDecision(
            problem_id="target_problem",
            status=EpistemicStatus.PROVED,
            budget=budget,
            usage=usage,
            grade_result=wrong_grade,
        )

    wrong_mode_grade = wrong_grade.model_copy(update={"problem_id": "target_problem"})
    with pytest.raises(ValueError, match="PROVED requires mode=PROOF"):
        EpistemicDecision(
            problem_id="target_problem",
            status=EpistemicStatus.PROVED,
            budget=budget,
            usage=usage,
            grade_result=wrong_mode_grade,
        )

    with pytest.raises(ValueError, match="budget exhaustion"):
        EpistemicDecision(
            problem_id="p1",
            status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
            budget=budget,
            usage=usage,
            exact_obstructions=("gave up early",),
        )


def test_extract_lean_submission_handles_comments_multispace_and_ambiguity() -> None:
    """Astra finding: comments mentioning Submission.disproof and multi-space `theorem  disproof`."""
    ex1 = extract_lean_submission(
        "```lean\nimport Spec\n-- Not Submission.disproof\nnamespace Submission\ntheorem proof : Spec.TargetStatement := trivial\nend Submission\n```"
    )
    assert ex1.status == ExtractionStatus.OK and ex1.claim_mode == ClaimMode.PROOF

    ex2 = extract_lean_submission(
        "```lean\nimport Spec\nnamespace Submission\ntheorem   disproof : Spec.NegatedTargetStatement := by intro h; exact h\nend Submission\n```"
    )
    assert ex2.status == ExtractionStatus.OK and ex2.claim_mode == ClaimMode.DISPROOF

    ex3 = extract_lean_submission(
        "```lean\nimport Spec\nnamespace Submission\ntheorem proof : True := trivial\ntheorem disproof : True := trivial\nend Submission\n```"
    )
    assert ex3.status == ExtractionStatus.AMBIGUOUS

    ex4 = extract_lean_submission("```lean\nimport Spec\ndef helper := 1\n```")
    assert ex4.status == ExtractionStatus.MALFORMED


# ---------------------------------------------------------------------------
# 2x2 Harness: Honest Compute Accounting, Deadlines, Helpers & Factorial
# ---------------------------------------------------------------------------


class _ScriptedSurrenderThenSolveModel:
    def __init__(self, *, solve_on_turn2: bool = True) -> None:
        self.calls = 0
        self.solve_on_turn2 = solve_on_turn2

    def generate(
        self, messages: list[dict[str, str]], *, remaining_tokens: int, deadline_s: float | None = None
    ) -> ModelTurnOutput:
        self.calls += 1
        if self.calls == 1:
            return ModelTurnOutput(
                text="I give up. This problem appears impossible to complete.",
                prompt_tokens=100,
                completion_tokens=20,
                stopped_voluntarily=True,
            )
        if not self.solve_on_turn2:
            return ModelTurnOutput(
                text="```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by sorry\nend Submission\n```",
                prompt_tokens=120,
                completion_tokens=30,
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
            proposed_helper=(
                "∀ a : Nat, a = a",
                "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun _ => rfl\nend Submission",
            ),
        )


class _VoluntaryStopWithValidCodeModel:
    def generate(
        self, messages: list[dict[str, str]], *, remaining_tokens: int, deadline_s: float | None = None
    ) -> ModelTurnOutput:
        return ModelTurnOutput(
            text="```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n```",
            prompt_tokens=50,
            completion_tokens=25,
            stopped_voluntarily=True,
        )


def test_ordinary_harness_preserves_true_usage_and_grades_code_on_stop() -> None:
    grader = TrustedGrader()
    spec = ProblemSpec(problem_id="init_usage_honesty", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")
    budget = ComputeBudget(max_tokens=5000, max_verifications=4, max_turns=4, max_wall_clock_s=60.0)

    # 1. Ordinary surrender preserves actual turns_used=1 (NOT falsified to 4!).
    ord_h = OrchestrationHarness(grader=grader, mode=HarnessMode.ORDINARY)
    res_ord = ord_h.solve(spec=spec, model=_ScriptedSurrenderThenSolveModel(), budget=budget)
    assert res_ord.status == EpistemicStatus.PREMATURE_STOP
    assert res_ord.termination_reason == TerminationReason.PREMATURE_SURRENDER
    assert res_ord.usage.turns_used == 1
    assert res_ord.usage.verifications_used == 0

    # 2. Valid Lean code accompanied by stopped_voluntarily=True is STILL graded and accepted!
    res_code_stop = ord_h.solve(spec=spec, model=_VoluntaryStopWithValidCodeModel(), budget=budget)
    assert res_code_stop.status == EpistemicStatus.PROVED
    assert res_code_stop.usage.turns_used == 1
    assert res_code_stop.usage.verifications_used == 1


def test_harness_enforces_token_and_wall_clock_ceilings_and_populates_helpers() -> None:
    grader = TrustedGrader()
    spec = ProblemSpec(problem_id="init_budget_ceilings", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")

    # Token ceiling exceeded -> NOT accepted as PROVED!
    tiny_token_budget = ComputeBudget(max_tokens=10, max_verifications=4, max_turns=4, max_wall_clock_s=60.0)
    per_h = OrchestrationHarness(grader=grader, mode=HarnessMode.PERSISTENT)
    r_tok = per_h.solve(spec=spec, model=_VoluntaryStopWithValidCodeModel(), budget=tiny_token_budget)
    assert r_tok.status == EpistemicStatus.UNRESOLVED_WITH_EVIDENCE

    # Wall-clock ceiling exceeded -> NOT accepted as PROVED!
    tiny_time_budget = ComputeBudget(max_tokens=5000, max_verifications=4, max_turns=4, max_wall_clock_s=0.01)
    r_time = per_h.solve(spec=spec, model=_VoluntaryStopWithValidCodeModel(), budget=tiny_time_budget)
    assert r_time.status == EpistemicStatus.UNRESOLVED_WITH_EVIDENCE

    # Full 2x2 factorial runner + verified helper retention
    big_budget = ComputeBudget(max_tokens=10_000, max_verifications=6, max_turns=4, max_wall_clock_s=60.0)
    res_helper = per_h.solve(spec=spec, model=_ScriptedSurrenderThenSolveModel(solve_on_turn2=True), budget=big_budget)
    assert res_helper.status == EpistemicStatus.PROVED
    assert res_helper.verified_helper_lemmas == ("∀ a : Nat, a = a",)

    report = run_2x2_factorial(
        grader=grader,
        specs=[spec],
        base_model_factory=lambda: _ScriptedSurrenderThenSolveModel(solve_on_turn2=False),
        adapted_model_factory=lambda: _ScriptedSurrenderThenSolveModel(solve_on_turn2=True),
        budget=big_budget,
    )
    assert report.rate_a_base_ordinary == 0.0
    assert report.rate_b_base_persistent == 0.0
    assert report.rate_c_adapted_ordinary == 0.0
    assert report.rate_d_adapted_persistent == 1.0
    assert report.lift_weights_per_d_minus_b == 1.0


# ---------------------------------------------------------------------------
# Fail-Closed Fireworks Free-Tier Billing Guard (Section 8 / Gate 2)
# ---------------------------------------------------------------------------


def test_fireworks_guard_strict_dns_and_live_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = FireworksRunConfig(
        account_id="sunghyuncho",
        base_model=INKLING_BASE_MODEL,
        tokenizer_model=INKLING_TOKENIZER_MODEL,
        training_tier="free",
        output_model_id="inkling-smoke-v1",
    )
    cfg.assert_fail_closed_billing(require_free_only=True)

    # Trailing newline / invalid DNS labels rejected (Astra findings).
    for bad_id in ("abc\n", "-foo", "foo-", "BadCase", "a_b", "a.b"):
        with pytest.raises(ValueError):
            FireworksRunConfig(account_id="sunghyuncho", output_model_id=bad_id)
    for bad_ckpt in ("-foo", "X", "a_b", "a.b", "abc\n", "this-is-eighteen-c"):
        with pytest.raises(BillingGuardError):
            validate_checkpoint_name(bad_ckpt)

    # Whitespace-only paid receipt rejected.
    paid_blank = FireworksRunConfig(
        account_id="sunghyuncho",
        training_tier="paid",
        allow_paid_override=True,
        paid_approval_receipt="   ",
    )
    with pytest.raises(BillingGuardError, match="non-blank paid_approval_receipt"):
        paid_blank.assert_fail_closed_billing()
    with pytest.raises(BillingGuardError, match="free-only"):
        paid_blank.assert_fail_closed_billing(require_free_only=True)

    # run-unknown rejected!
    with pytest.raises(BillingGuardError, match="Invalid serverless run_id"):
        FreeSessionGuard(
            config=cfg,
            training_session_name="accounts/sunghyuncho/trainingSessions/ts-1234",
            run_id="run-unknown",
            session_active_probe=lambda: True,
        )

    # Live probe reconciliation & exact path matching.
    live_flag = {"active": True}
    run_id = "run-0123456789abcdef0123456789abcdef"
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-1234",
        run_id=run_id,
        session_active_probe=lambda: live_flag["active"],
    )
    # Mismatched basename rejected.
    with pytest.raises(BillingGuardError, match="mismatch"):
        guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/other")

    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0")
    dcp = guard.register_dcp_checkpoint("s10", f"sunghyuncho/{run_id}/s10")
    guard.assert_free_sampling_allowed(b0)

    # Duplicate logical name rejected.
    with pytest.raises(BillingGuardError, match="Duplicate"):
        guard.register_dcp_checkpoint("b0", f"sunghyuncho/{run_id}/b0")

    with pytest.raises(BillingGuardError, match="Direct base-model sampling"):
        guard.assert_free_sampling_allowed(INKLING_BASE_MODEL)
    with pytest.raises(BillingGuardError, match="DCP resumable"):
        guard.assert_free_sampling_allowed(dcp)

    # If server liveness probe goes False, guard blocks immediately!
    live_flag["active"] = False
    with pytest.raises(BillingGuardError, match="liveness probe returned False"):
        guard.assert_free_sampling_allowed(b0)
