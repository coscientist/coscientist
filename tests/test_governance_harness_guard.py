from __future__ import annotations

import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from coscientist.contract import (
    BudgetUsage,
    ComputeBudget,
    EpistemicDecision,
    EpistemicStatus,
    TerminationReason,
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
from coscientist.quarantine import BenchmarkItem, DependencyAwareQuarantine, statement_fingerprint


# ---------------------------------------------------------------------------
# Provenance & License Hygiene (Astra H14)
# ---------------------------------------------------------------------------


def _sample_record(payload: dict | None = None, **overrides) -> tuple[ProvenanceRecord, dict]:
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
    return ProvenanceRecord(**base), p


def test_h14_provenance_blocks_all_zero_blank_fields_and_unknown_surface(tmp_path: Path) -> None:
    # All-zero digest rejected
    with pytest.raises(ValidationError):
        _sample_record(content_sha256="0" * 64)

    # Whitespace-only source metadata rejected
    with pytest.raises(ValidationError):
        _sample_record(source_uri="   ")
    with pytest.raises(ValidationError):
        _sample_record(source_commit_or_rev="   ")

    # Unknown surface spelling rejected fail-closed
    rec, payload = _sample_record(is_private_unpublished=True, residency_cleared_for_serverless=False)
    with pytest.raises(ProvenancePolicyError, match="Unknown target_surface"):
        validate_record_for_training(rec, target_surface="fireworks-serverless", payload=payload)  # type: ignore[arg-type]

    # Ledger requires payload verification on append & detects tampered payload on reload
    ledger = ProvenanceLedger(tmp_path / "ledger.jsonl")
    clean_rec, clean_payload = _sample_record()
    ledger.append(clean_rec, payload=clean_payload)
    assert len(ledger.load_all(payloads_by_record_id={"rec-001": clean_payload})) == 1
    with pytest.raises(ProvenancePolicyError, match="content_sha256 mismatch"):
        ledger.load_all(payloads_by_record_id={"rec-001": {"stmt": "TAMPERED"}})


# ---------------------------------------------------------------------------
# Dependency-Aware Quarantine (Astra H8)
# ---------------------------------------------------------------------------


def test_h8_quarantine_defaults_incomplete_and_catches_unicode_unparenthesized_renames() -> None:
    # Default BenchmarkItem has dependency_extraction_complete=False!
    default_item = BenchmarkItem(
        item_id="e_default",
        project="p",
        source_document="d",
        theorem_family="f",
        statement="∀ x : ℝ, x = x",
    )
    assert default_item.dependency_extraction_complete is False

    # Eval item marked incomplete fails closed at Quarantine construction!
    with pytest.raises(ValueError, match="dependency_extraction_complete=False"):
        DependencyAwareQuarantine([default_item])

    # Unparenthesized & Greek/Unicode alpha-renaming produce identical fingerprints!
    assert statement_fingerprint("∀ f : ℝ → ℝ, Continuous f → DifferentiableAt ℝ f 0") == statement_fingerprint(
        "∀ g : ℝ → ℝ, Continuous g → DifferentiableAt ℝ g 0"
    )
    assert statement_fingerprint("∀ x : ℝ, x = x") == statement_fingerprint("∀ z : ℝ, z = z")
    assert statement_fingerprint("∀ ε : ℝ, 0 < ε → ε > 0") == statement_fingerprint("∀ δ : ℝ, 0 < δ → δ > 0")
    assert statement_fingerprint("∀ (x : ℝ) (y : ℝ), x + y = y + x") == statement_fingerprint(
        "∀ (a : ℝ) (b : ℝ), a + b = b + a"
    )


# ---------------------------------------------------------------------------
# Epistemic Contract & Evidence Binding (Astra H10)
# ---------------------------------------------------------------------------


def test_h10_contract_rejects_missing_expected_hashes_short_digests_infra_failure_and_mutable_usage() -> None:
    budget = ComputeBudget(max_tokens=10_000, max_verifications=5, max_turns=5, max_wall_clock_s=120.0)
    usage = BudgetUsage(tokens_used=100, verifications_used=1, turns_used=1, wall_clock_s=2.0)

    # Nested BudgetUsage is immutable!
    with pytest.raises(ValidationError):
        usage.tokens_used = -1  # type: ignore[misc]

    bad_grade = GradeResult(
        problem_id="p1",
        mode=ClaimMode.PROOF,
        outcome=GradeOutcome.PROVED,
        verified=True,
        infrastructure_failure=True,
        toolchain_version="leanprover/lean4:v4.36.0",
        checker_binary_sha256="z",
        spec_sha256="x",
        candidate_sha256="y",
    )
    with pytest.raises(ValueError):
        EpistemicDecision(
            problem_id="p1",
            status=EpistemicStatus.PROVED,
            termination_reason=TerminationReason.PROVED,
            budget=budget,
            usage=usage,
            grade_result=bad_grade,
        )


# ---------------------------------------------------------------------------
# Harness Extraction, Deadlines, Helper Priority, and Infra-Safe Factorial (Astra H11-H13, M5)
# ---------------------------------------------------------------------------


def test_m5_extract_handles_attributes_inline_comments_and_explicit_ambiguity() -> None:
    e1 = extract_lean_submission(
        "```lean\nimport Spec\nnamespace Submission\n@[simp] theorem Submission.proof : Spec.TargetStatement := rfl\nend Submission\n```"
    )
    assert e1.status == ExtractionStatus.OK and e1.claim_mode == ClaimMode.PROOF

    e2 = extract_lean_submission(
        "```lean\nimport Spec\nnamespace Submission\ntheorem/- hi -/Submission.proof : Spec.TargetStatement := rfl\nend Submission\n```"
    )
    assert e2.status == ExtractionStatus.OK and e2.claim_mode == ClaimMode.PROOF

    # Unfenced complete Lean files (`import Spec ... end Submission`) must extract cleanly (v5 fix).
    e3 = extract_lean_submission(
        "import Spec\n\nnamespace Submission\n\ntheorem disproof : Spec.NegatedTargetStatement := by\n  intro h\n  exact h\n\nend Submission"
    )
    assert e3.status == ExtractionStatus.OK and e3.claim_mode == ClaimMode.DISPROOF
    assert e3.code is not None and e3.code.startswith("import Spec") and e3.code.endswith("end Submission")

    # Prose-wrapped unfenced Lean uses the LAST `import Spec` through `end Submission` and trims trailing prose.
    e4 = extract_lean_submission(
        "First draft:\nimport Spec\n-- incomplete\nFinal file:\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := trivial\nend Submission\nDone!"
    )
    assert e4.status == ExtractionStatus.OK and e4.claim_mode == ClaimMode.PROOF
    assert e4.code is not None and "incomplete" not in e4.code and "Done!" not in e4.code

    # Prose without fences or `import Spec ... end Submission` still returns NO_CODE_BLOCK.
    e5 = extract_lean_submission("I cannot prove this right now.")
    assert e5.status == ExtractionStatus.NO_CODE_BLOCK

    # Unfenced file declaring both proof and disproof is still rejected as AMBIGUOUS.
    e6 = extract_lean_submission(
        "import Spec\nnamespace Submission\ntheorem proof : True := trivial\ntheorem disproof : False := by sorry\nend Submission"
    )
    assert e6.status == ExtractionStatus.AMBIGUOUS

    # Explicit lean_code declaring BOTH proof and disproof must still be rejected as AMBIGUOUS!
    grader = TrustedGrader()
    spec = ProblemSpec(problem_id="m5_ambig", imports=("Init",), target_statement="True")
    budget = ComputeBudget(max_tokens=5000, max_verifications=2, max_turns=2, max_wall_clock_s=30.0)

    class _AmbigModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            return ModelTurnOutput(
                text="",
                prompt_tokens=10,
                completion_tokens=10,
                lean_code="import Spec\nnamespace Submission\ntheorem proof : True := trivial\ntheorem disproof : False := by sorry\nend Submission",
                claimed_mode=ClaimMode.PROOF,
            )

    res = OrchestrationHarness(grader=grader, mode=HarnessMode.ORDINARY).solve(
        spec=spec, model=_AmbigModel(), budget=budget
    )
    assert res.status == EpistemicStatus.PREMATURE_STOP
    assert res.termination_reason == TerminationReason.MALFORMED_OUTPUT


def test_h11_h12_h13_prompt_budget_helper_priority_and_infra_exclusion(tmp_path: Path) -> None:
    grader = TrustedGrader(spec_cache_dir=tmp_path / "h_cache")
    spec = ProblemSpec(problem_id="h12_priority", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")

    # H11: Prompt exceeds tiny budget -> PROMPT_EXCEEDS_BUDGET with ZERO fabricated tokens/turns!
    tiny_budget = ComputeBudget(max_tokens=10, max_verifications=2, max_turns=2, max_wall_clock_s=30.0)
    class _NeverCalled:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            raise AssertionError("Should not be called when prompt exceeds budget")

    r_small = OrchestrationHarness(grader=grader, mode=HarnessMode.PERSISTENT).solve(
        spec=spec, model=_NeverCalled(), budget=tiny_budget
    )
    assert r_small.status == EpistemicStatus.UNRESOLVED_WITH_EVIDENCE
    assert r_small.termination_reason == TerminationReason.PROMPT_EXCEEDS_BUDGET
    assert r_small.usage.tokens_used == 0 and r_small.usage.turns_used == 0

    # H11: Slow model cancelled by wall-clock deadline!
    class _SlowModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            time.sleep(0.25)
            return ModelTurnOutput(text="", prompt_tokens=10, completion_tokens=10)

    t0 = time.monotonic()
    r_slow = OrchestrationHarness(grader=grader, mode=HarnessMode.PERSISTENT).solve(
        spec=spec,
        model=_SlowModel(),
        budget=ComputeBudget(max_tokens=5000, max_verifications=2, max_turns=2, max_wall_clock_s=0.03),
    )
    assert time.monotonic() - t0 < 0.15
    assert r_slow.status == EpistemicStatus.UNRESOLVED_WITH_EVIDENCE

    # H12: With max_verifications=1 and BOTH valid final proof + valid helper, final proof wins!
    class _ProofPlusHelper:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            return ModelTurnOutput(
                text="```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n```",
                prompt_tokens=100,
                completion_tokens=40,
                proposed_helper=(
                    "∀ a : Nat, a = a",
                    "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun _ => rfl\nend Submission",
                ),
            )

    r_prio = OrchestrationHarness(grader=grader, mode=HarnessMode.ORDINARY).solve(
        spec=spec,
        model=_ProofPlusHelper(),
        budget=ComputeBudget(max_tokens=5000, max_verifications=1, max_turns=2, max_wall_clock_s=30.0),
    )
    assert r_prio.status == EpistemicStatus.PROVED
    assert r_prio.usage.verifications_used == 1

    # H13: Duplicate problem IDs rejected; infra timeouts excluded from valid pairs!
    with pytest.raises(ValueError, match="Duplicate problem_id"):
        run_2x2_factorial(
            grader=grader,
            specs=[spec, spec],
            base_model_factory=_ProofPlusHelper,
            adapted_model_factory=_ProofPlusHelper,
            budget=ComputeBudget(max_tokens=5000, max_verifications=1, max_turns=1, max_wall_clock_s=30.0),
        )

    timeout_grader = TrustedGrader(verify_timeout_s=0.001, spec_cache_dir=tmp_path / "to_cache")
    spec2 = ProblemSpec(problem_id="h13_p2", imports=("Init",), target_statement="∀ m : Nat, m + 0 = m")
    rep_infra = run_2x2_factorial(
        grader=timeout_grader,
        specs=[spec, spec2],
        base_model_factory=_ProofPlusHelper,
        adapted_model_factory=_ProofPlusHelper,
        budget=ComputeBudget(max_tokens=5000, max_verifications=1, max_turns=1, max_wall_clock_s=30.0),
    )
    assert rep_infra.valid_pairs == 0
    assert rep_infra.invalid_pairs == 2
    assert rep_infra.mcnemar_p_d_vs_b is None


# ---------------------------------------------------------------------------
# Guard M3: private registries & complete session resource names
# ---------------------------------------------------------------------------


def test_m3_guard_rejects_bare_session_prefix_and_disallows_prepopulated_sets() -> None:
    cfg = FireworksRunConfig(account_id="sunghyuncho", output_model_id="cosci-i2s-smoke-v1")
    with pytest.raises(BillingGuardError, match="Invalid training_session_name"):
        FreeSessionGuard(
            config=cfg,
            training_session_name="accounts/sunghyuncho/trainingSessions/",
            run_id="run-0123456789abcdef0123456789abcdef",
            client_session_id="1234abcd",
            session_active_probe=lambda: True,
        )
    with pytest.raises(TypeError):
        FreeSessionGuard(
            config=cfg,
            training_session_name="accounts/sunghyuncho/trainingSessions/ts-abc",
            run_id="run-0123456789abcdef0123456789abcdef",
            client_session_id="1234abcd",
            session_active_probe=lambda: True,
            owned_sampler_checkpoints={"other/run/x"},  # type: ignore[call-arg]
        )
    # Valid suffixed sampler + unsuffixed DCP
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-abc",
        run_id="run-0123456789abcdef0123456789abcdef",
        client_session_id="1234abcd",
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", "sunghyuncho/run-0123456789abcdef0123456789abcdef/b0-1234abcd")
    guard.assert_free_sampling_allowed(b0)
    with pytest.raises(BillingGuardError, match="mismatch"):
        guard.register_sampler_checkpoint("s1", "sunghyuncho/run-0123456789abcdef0123456789abcdef/s1")
    assert validate_checkpoint_name("d1") == "d1"

    # Astra Pass 3 M3: reject uppercase, underscores, trailing hyphens, and >63-char session IDs!
    for bad_sname in (
        "accounts/sunghyuncho/trainingSessions/ts-A_B",
        "accounts/sunghyuncho/trainingSessions/ts-x-",
        f"accounts/sunghyuncho/trainingSessions/ts-{'a' * 61}",
    ):
        with pytest.raises(BillingGuardError, match="Invalid training_session_name"):
            FreeSessionGuard(
                config=cfg,
                training_session_name=bad_sname,
                run_id="run-0123456789abcdef0123456789abcdef",
                client_session_id="1234abcd",
                session_active_probe=lambda: True,
            )


def test_pass3_h8_h10_h11_h13_m5_and_turn_traces_malformed_handling(tmp_path: Path) -> None:
    """Astra Pass 3 regressions across quarantine, contract, harness, and factorial evaluation."""
    from unittest.mock import patch
    from coscientist.harness import _conservative_prompt_token_estimator, classify_lean_code

    # H8: `∀ g : ℝ → ℝ`, `∀ (g : ℝ → ℝ)`, and `∀g : ℝ → ℝ` produce identical fingerprints!
    fp1 = statement_fingerprint("∀ g : ℝ → ℝ, Continuous g → DifferentiableAt ℝ g 0")
    fp2 = statement_fingerprint("∀ (g : ℝ → ℝ), Continuous g → DifferentiableAt ℝ g 0")
    fp3 = statement_fingerprint("∀g : ℝ → ℝ, Continuous g → DifferentiableAt ℝ g 0")
    assert fp1 == fp2 == fp3

    # M5: `_root_.Submission.disproof` and `Submission.«disproof»` beside proof detected as AMBIGUOUS!
    for dual in (
        "import Spec\ntheorem Submission.proof : True := trivial\ntheorem _root_.Submission.disproof : False := by sorry",
        "import Spec\ntheorem Submission.proof : True := trivial\ntheorem Submission.«disproof» : False := by sorry",
    ):
        ex = classify_lean_code(dual)
        assert ex.status == ExtractionStatus.AMBIGUOUS

    # H11: UTF-8 byte-based fallback token estimator never underestimates dense Unicode prompts!
    unicode_text = "∀ ε δ : ℝ, 0 < ε → ∃ N : ℕ, ∑ k ∈ Finset.range N, (1 : ℝ) / (k + 1) ≤ ε " * 40
    est = _conservative_prompt_token_estimator([{"role": "user", "content": unicode_text}])
    assert est >= len(unicode_text.encode("utf-8"))

    # H10: Contract rejects all-zero candidate digest AND over-budget PROVED!
    budget = ComputeBudget(max_tokens=500, max_verifications=2, max_turns=2, max_wall_clock_s=30.0)
    good_hex = "a" * 64
    zero_cand_grade = GradeResult(
        problem_id="p_zero",
        mode=ClaimMode.PROOF,
        outcome=GradeOutcome.PROVED,
        verified=True,
        toolchain_version="leanprover/lean4:v4.36.0",
        checker_binary_sha256=good_hex,
        spec_sha256=good_hex,
        candidate_sha256="0" * 64,
    )
    with pytest.raises(ValueError, match="non-zero 64-hex"):
        EpistemicDecision(
            problem_id="p_zero",
            status=EpistemicStatus.PROVED,
            termination_reason=TerminationReason.PROVED,
            expected_spec_sha256=good_hex,
            expected_checker_binary_sha256=good_hex,
            budget=budget,
            usage=BudgetUsage(tokens_used=100, verifications_used=1, turns_used=1, wall_clock_s=1.0),
            grade_result=zero_cand_grade,
        )

    overrun_grade = zero_cand_grade.model_copy(update={"candidate_sha256": "b" * 64})
    with pytest.raises(ValueError, match="over-budget"):
        EpistemicDecision(
            problem_id="p_zero",
            status=EpistemicStatus.PROVED,
            termination_reason=TerminationReason.PROVED,
            expected_spec_sha256=good_hex,
            expected_checker_binary_sha256=good_hex,
            budget=budget,
            usage=BudgetUsage(tokens_used=600, verifications_used=1, turns_used=1, wall_clock_s=1.0, budget_overrun=True),
            grade_result=overrun_grade,
        )

    # H10: Harness MUST NOT self-certify checker digest drift!
    grader = TrustedGrader(spec_cache_dir=tmp_path / "pass3_h10_cache")
    spec = ProblemSpec(problem_id="pass3_drift", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")
    good_proof = "```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n```"

    class _TokenModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            return ModelTurnOutput(
                text=good_proof,
                prompt_tokens=10,
                completion_tokens=10,
                prompt_token_ids=[1, 2, 3],
                completion_token_ids=[4, 5, 6],
                completion_logprobs=[-0.1, -0.2, -0.3],
            )

    drifted_grade = GradeResult(
        problem_id=spec.problem_id,
        mode=ClaimMode.PROOF,
        outcome=GradeOutcome.PROVED,
        verified=True,
        toolchain_version="leanprover/lean4:v4.36.0",
        checker_binary_sha256="c" * 64,
        spec_sha256="a" * 64,
        candidate_sha256="b" * 64,
    )
    with patch.object(grader, "grade", return_value=drifted_grade):
        r_drift = OrchestrationHarness(grader=grader, mode=HarnessMode.ORDINARY).solve(
            spec=spec,
            model=_TokenModel(),
            budget=ComputeBudget(max_tokens=5000, max_verifications=2, max_turns=2, max_wall_clock_s=30.0),
        )
    assert r_drift.status == EpistemicStatus.UNRESOLVED_WITH_EVIDENCE
    assert r_drift.termination_reason == TerminationReason.INFRASTRUCTURE_FAILURE
    assert r_drift.usage.infrastructure_failures == 1

    # Gate 3: Token-native turn_traces persisted AND malformed "I give up" -> MALFORMED_OUTPUT (not PREMATURE_SURRENDER)!
    r_ok = OrchestrationHarness(grader=grader, mode=HarnessMode.ORDINARY).solve(
        spec=spec,
        model=_TokenModel(),
        budget=ComputeBudget(max_tokens=5000, max_verifications=2, max_turns=2, max_wall_clock_s=30.0),
    )
    assert r_ok.status == EpistemicStatus.PROVED
    assert len(r_ok.turn_traces) == 1
    assert r_ok.turn_traces[0].prompt_token_ids == (1, 2, 3)
    assert r_ok.turn_traces[0].completion_token_ids == (4, 5, 6)
    assert r_ok.turn_traces[0].completion_logprobs == (-0.1, -0.2, -0.3)

    class _MalformedSurrenderModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            return ModelTurnOutput(
                text="I give up, this is impossible.",
                prompt_tokens=10,
                completion_tokens=5,
                termination_clean=False,
                termination_raw="MALFORMED",
            )

    r_mal = OrchestrationHarness(grader=grader, mode=HarnessMode.ORDINARY).solve(
        spec=spec,
        model=_MalformedSurrenderModel(),
        budget=ComputeBudget(max_tokens=5000, max_verifications=2, max_turns=2, max_wall_clock_s=30.0),
    )
    assert r_mal.termination_reason == TerminationReason.MALFORMED_OUTPUT

    # H13: Early provider TimeoutError AND wall-clock model timeouts cleanly exclude pairs in 2x2 factorial!
    class _EarlyTimeoutModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            raise TimeoutError("upstream provider read timeout")

    rep_to = run_2x2_factorial(
        grader=grader,
        specs=[spec],
        base_model_factory=_EarlyTimeoutModel,
        adapted_model_factory=_EarlyTimeoutModel,
        budget=ComputeBudget(max_tokens=5000, max_verifications=2, max_turns=2, max_wall_clock_s=30.0),
    )
    assert rep_to.valid_pairs == 0
    assert rep_to.invalid_pairs == 1
    assert rep_to.mcnemar_p_d_vs_b is None
    assert sum(rep_to.infra_failures_by_cell.values()) == 4


def test_pass5_h7_h8_m5_quarantine_comma_spec_error_and_nan_logprob(tmp_path: Path) -> None:
    """Astra Pass 5 regressions: H8 comma spacing in quarantine, H7 SPEC_ERROR exclusion, M5 NaN logprob rejection."""
    from coscientist.contract import TurnTrace

    # H8: Removing space after quantifier comma MUST still collide in fingerprint & quarantine!
    s_with_space = "∀ f : ℝ → ℝ, Continuous f → DifferentiableAt ℝ f 0"
    s_no_space = "∀ f : ℝ → ℝ,Continuous f → DifferentiableAt ℝ f 0"
    assert statement_fingerprint(s_with_space) == statement_fingerprint(s_no_space)

    eval_item = BenchmarkItem(
        item_id="eval_abs",
        project="bench",
        source_document="abs.lean",
        theorem_family="abs_diff",
        statement=s_with_space,
        dependency_extraction_complete=True,
    )
    q = DependencyAwareQuarantine([eval_item])
    cand_item = BenchmarkItem(
        item_id="cand_abs",
        project="other",
        source_document="other.lean",
        theorem_family="other_fam",
        statement=s_no_space,
        dependency_extraction_complete=True,
    )
    assert len(q.check_candidate(cand_item)) >= 1

    # M5: TurnTrace rejects non-finite NaN/Inf logprobs!
    with pytest.raises(ValidationError, match="Non-finite.*completion_logprob"):
        TurnTrace(turn_index=1, prompt_tokens=5, completion_tokens=2, completion_logprobs=(-0.1, float("nan")))
    with pytest.raises(ValidationError, match="Non-finite.*completion_logprob"):
        TurnTrace(turn_index=1, prompt_tokens=5, completion_tokens=2, completion_logprobs=(float("-inf"),))

    # H7: Malformed Spec -> SPEC_ERROR terminates immediately and is excluded from run_2x2_factorial valid_pairs!
    grader = TrustedGrader(spec_cache_dir=tmp_path / "spec_err_cache")
    bad_spec = ProblemSpec(
        problem_id="pass5_h7_bad_spec",
        imports=("Init",),
        target_statement="NotATypeThatExistsInInit",
    )

    class _AnyProofModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            return ModelTurnOutput(
                text="```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := trivial\nend Submission\n```",
                prompt_tokens=10,
                completion_tokens=10,
            )

    dec = OrchestrationHarness(grader=grader, mode=HarnessMode.PERSISTENT).solve(
        spec=bad_spec,
        model=_AnyProofModel(),
        budget=ComputeBudget(max_tokens=5000, max_verifications=3, max_turns=3, max_wall_clock_s=30.0),
    )
    assert dec.termination_reason == TerminationReason.SPEC_ERROR
    assert dec.usage.turns_used == 1

    rep = run_2x2_factorial(
        grader=grader,
        specs=[bad_spec],
        base_model_factory=_AnyProofModel,
        adapted_model_factory=_AnyProofModel,
        budget=ComputeBudget(max_tokens=5000, max_verifications=2, max_turns=2, max_wall_clock_s=30.0),
    )
    assert rep.valid_pairs == 0 and rep.invalid_pairs == 1


def test_pass6_h6_m3_l2_quarantine_spacing_overrun_factorial_and_bool_logprob(tmp_path: Path) -> None:
    """Astra Pass 6 regressions: H6 arithmetic/binder/lambda spacing, M3 overrun factorial exclusion, L2 bool logprob."""
    from coscientist.contract import TurnTrace

    # H6: Arithmetic spacing (`2*x*y ≤ x^2 + y^2`), adjacent parens `(x : ℝ)(y : ℝ)`, and `fun x=>x` collide!
    assert statement_fingerprint("∀ x y : ℝ, 2 * x * y ≤ x ^ 2 + y ^ 2") == statement_fingerprint(
        "∀ x y : ℝ, 2*x*y ≤ x^2 + y^2"
    )
    assert statement_fingerprint("∀ (x : ℝ) (y : ℝ), x + y = y + x") == statement_fingerprint(
        "∀ (x : ℝ)(y : ℝ), x + y = y + x"
    )
    assert statement_fingerprint("∀ f : ℝ → ℝ, f = fun x => x") == statement_fingerprint(
        "∀ f : ℝ → ℝ, f = fun x=>x"
    )

    # L2: Boolean `True` in TurnTrace.completion_logprobs MUST NOT coerce to 1.0!
    with pytest.raises(ValidationError, match="boolean"):
        TurnTrace(turn_index=1, prompt_tokens=5, completion_tokens=1, completion_logprobs=(True,))  # type: ignore[arg-type]

    # M3: run_2x2_factorial MUST exclude pairs where budget_overrun=True!
    grader = TrustedGrader(spec_cache_dir=tmp_path / "pass6_overrun_cache")
    spec = ProblemSpec(problem_id="pass6_overrun", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")

    class _OverrunModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            return ModelTurnOutput(text="no proof", prompt_tokens=5, completion_tokens=10)

    rep = run_2x2_factorial(
        grader=grader,
        specs=[spec],
        base_model_factory=_OverrunModel,
        adapted_model_factory=_OverrunModel,
        budget=ComputeBudget(max_tokens=8, max_verifications=2, max_turns=2, max_wall_clock_s=30.0),
        prompt_token_counter=lambda msgs: 4,
    )
    assert rep.valid_pairs == 0 and rep.invalid_pairs == 1


def test_pass7_h6_quarantine_let_neq_and_subtraction_spacing() -> None:
    """Astra Pass 7 H6: `let n:=0; n=n`, `(x)!=0`, and `x-0=x` collide with spaced equivalents!"""
    assert statement_fingerprint("let n:=0; n=n") == statement_fingerprint("let n := 0; n = n")
    assert statement_fingerprint("∀ x : Nat, (x)!=0") == statement_fingerprint("∀ x : Nat, (x) != 0")
    assert statement_fingerprint("∀ x : ℝ, x-0=x") == statement_fingerprint("∀ x : ℝ, x - 0 = x")


def test_pass8_h87_m85_quarantine_nested_binders_and_prompt_counter_deadline(tmp_path: Path) -> None:
    """
    Astra Pass 8 regressions:
      - H8.7: `x- -1 = x+1`, `(f : Nat -> Nat)`, and `(x : Fin (2+2))` collide with spaced/renamed equivalents!
      - M8.5: Slow prompt counter exceeding harness deadline MUST NOT invoke model.generate() after expiry!
    """
    import time

    assert statement_fingerprint("∀ x : Int, x- -1 = x+1") == statement_fingerprint("∀ y : Int, y - -1 = y + 1")
    assert statement_fingerprint("∀ (f : Nat -> Nat), f 0 = f 0") == statement_fingerprint("∀ (g : Nat -> Nat), g 0 = g 0")
    assert statement_fingerprint("∀ (x : Fin (2+2)), x = x") == statement_fingerprint("∀ (k : Fin (2 + 2)), k = k")
    assert statement_fingerprint("∀ (f : Nat -> Nat), f 0 = f 0") == statement_fingerprint("∀ (g : Nat → Nat), g 0 = g 0")

    # M8.5: 150ms prompt counter under 30ms wall-clock budget -> ZERO model.generate calls!
    grader = TrustedGrader(spec_cache_dir=tmp_path / "pass8_m85_cache")
    spec = ProblemSpec(problem_id="pass8_m85_spec", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")
    gen_calls = {"n": 0}

    class _NeverCallModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            gen_calls["n"] += 1
            return ModelTurnOutput(text="should not run", prompt_tokens=1, completion_tokens=1)

    def _slow_counter(_msgs):
        time.sleep(0.15)
        return 10

    harness = OrchestrationHarness(
        grader=grader,
        mode=HarnessMode.PERSISTENT,
        prompt_token_counter=_slow_counter,
    )
    t0 = time.monotonic()
    dec = harness.solve(
        spec=spec,
        model=_NeverCallModel(),
        budget=ComputeBudget(max_tokens=2048, max_verifications=2, max_turns=2, max_wall_clock_s=0.03),
    )
    elapsed = time.monotonic() - t0
    assert gen_calls["n"] == 0
    assert dec.usage.infrastructure_failures >= 1
    assert elapsed < 0.12


def test_pass9_h94_quarantine_implicit_multi_and_shadowed_binders() -> None:
    """
    Astra Pass 9 H9.4: implicit `{x : Nat}`, multi-var `∀ x y : Nat` vs `∀ (a : Nat) (b : Nat)`,
    and shadowed inner binders `∀ x : Nat, (∃ x : Nat, x = 0) ∧ x = x` all collide!
    """
    assert statement_fingerprint("∀ {x : Nat}, x = x") == statement_fingerprint("∀ {y : Nat}, y = y")
    assert statement_fingerprint("∀ x y : Nat, x + y = y + x") == statement_fingerprint(
        "∀ (a : Nat) (b : Nat), a + b = b + a"
    )
    assert statement_fingerprint("∀ x : Nat, (∃ x : Nat, x = 0) ∧ x = x") == statement_fingerprint(
        "∀ a : Nat, (∃ b : Nat, b = 0) ∧ a = a"
    )


def test_pass10_h102_h103_quarantine_bounded_literals_curried_forall_let() -> None:
    """
    Astra Pass 10 H10.2 & H10.3:
      - Bounded quantifiers (`∀ n < x` vs `∀ n < y`) and string literals (`"abc"` vs `"def"`) stay DISTINCT!
      - Curried quantifiers, ASCII `forall`, alpha-renamed `let`, and conjunction spacing COLLIDE!
    """
    # H10.2: Mathematically distinct propositions MUST NOT collide!
    assert statement_fingerprint("∀ x y : Nat, x = 0 → ∀ n < x, False") != statement_fingerprint(
        "∀ x y : Nat, x = 0 → ∀ n < y, False"
    )
    assert statement_fingerprint('"abc" = "abc"') != statement_fingerprint('"abc" = "def"')

    # H10.3: Equivalent propositions MUST collide!
    assert statement_fingerprint("∀ x y : Nat, x + y = y + x") == statement_fingerprint(
        "∀ a : Nat, ∀ b : Nat, a + b = b + a"
    )
    assert statement_fingerprint("forall (x : Nat), x = x") == statement_fingerprint("∀ y : Nat, y = y")
    assert statement_fingerprint("let a := 1; a = a") == statement_fingerprint("let b := 1; b = b")
    assert statement_fingerprint("∀ p q : Prop, p∧q") == statement_fingerprint("∀ a b : Prop, a ∧ b")


def test_pass11_h113_l112_quarantine_multiline_raw_kernel_and_harness_settled_timeout(tmp_path: Path) -> None:
    """
    Astra Pass 11 regressions:
      - H11.3a: Multiline `let x := 2\\nx = 2` matches `let y := 2\\ny = 2` in standalone quarantine!
      - H11.3b: Raw strings containing embedded quotes and differing internal spacing STAY DISTINCT!
      - H11.3c: `DependencyAwareQuarantine.check_candidate()` catches duplicate `kernel_expr_sha256`
                even with disjoint metadata and different lexical strings!
      - L11.2: Immediately settled `TimeoutError` from `model.generate()` well before `max_wall_clock_s`
               keeps `budget_overrun=False` and preserves `"settled TimeoutError"` diagnostic!
    """
    # (a) H11.3a: Multiline `let` alpha-renaming collides
    assert statement_fingerprint("let x := 2\nx = 2") == statement_fingerprint("let y := 2\ny = 2")
    assert statement_fingerprint("let x := 2\nlet z := x + 1\nz = 3") == statement_fingerprint(
        "let a := 2\nlet b := a + 1\nb = 3"
    )

    # (b) H11.3b: Raw strings with embedded quotes and different internal spacing stay distinct
    assert statement_fingerprint('r#"a "b" c"# = r#"a "b" c"#') != statement_fingerprint(
        'r#"a "b"  c"# = r#"a "b"  c"#'
    )

    # (c) H11.3c: Kernel fingerprint collision detected in standalone DependencyAwareQuarantine!
    q = DependencyAwareQuarantine(
        [
            BenchmarkItem(
                item_id="eval_k1",
                project="proj_a",
                source_document="doc_a",
                theorem_family="fam_a",
                statement="∀ x : Nat, x = x",
                dependency_closure=frozenset({"Init.Core"}),
                dependency_extraction_complete=True,
                kernel_expr_sha256="a" * 64,
            )
        ]
    )
    cand = BenchmarkItem(
        item_id="train_k2",
        project="proj_b",
        source_document="doc_b",
        theorem_family="fam_b",
        statement="∀ u : Int, u + 0 = u",
        dependency_closure=frozenset({"Int.add_zero"}),
        dependency_extraction_complete=True,
        kernel_expr_sha256="a" * 64,
    )
    violations = q.check_candidate(cand)
    assert any("Lean-kernel canonical Expr hash" in v.reason for v in violations)

    # (d) L11.2: Immediately settled TimeoutError from model.generate() before deadline -> budget_overrun=False!
    grader = TrustedGrader(spec_cache_dir=tmp_path / "p11_l112_cache")
    spec = ProblemSpec(problem_id="p11_l112_spec", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")

    class _SettledTimeoutModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            raise TimeoutError("immediate upstream 504")

    harness = OrchestrationHarness(
        grader=grader,
        mode=HarnessMode.ORDINARY,
        prompt_token_counter=lambda _msgs: 10,
    )
    dec = harness.solve(
        spec=spec,
        model=_SettledTimeoutModel(),
        budget=ComputeBudget(max_tokens=2048, max_verifications=2, max_turns=2, max_wall_clock_s=10.0),
    )
    assert dec.usage.budget_overrun is False
    assert dec.usage.infrastructure_failures >= 1
    assert any("settled TimeoutError" in n and "immediate upstream 504" in n for n in dec.exact_obstructions)


def test_pass12_h113_multiline_rhs_and_h123_redaction(tmp_path: Path) -> None:
    """
    Astra Pass 12 regressions:
      - H11.3: Multiline `let` RHS split after binary operator (`let x := 1 +\\n  2\\nx = 3`)
               matches single-line `let y := 1 + 2; y = 3` in standalone quarantine!
      - H12.3: Settled TimeoutError containing a synthetic Bearer token is redacted in `exact_obstructions`!
    """
    # (a) H11.3: Multiline `let` RHS split after `1 +` collides with single-line & renamed equivalents!
    assert statement_fingerprint("let x := 1 +\n  2\nx = 3") == statement_fingerprint("let y := 1 + 2; y = 3")
    assert statement_fingerprint("let x := 1 +\n  2\nx = 3") == statement_fingerprint("let z := 1 +\n  2\nz = 3")

    # (b) H12.3: Synthetic Bearer token in settled TimeoutError redacted before recording!
    grader = TrustedGrader(spec_cache_dir=tmp_path / "p12_h123_cache")
    spec = ProblemSpec(problem_id="p12_h123_spec", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")

    class _SecretSettledTimeoutModel:
        def generate(self, messages, *, remaining_tokens, deadline_s=None):
            raise TimeoutError("failed with Authorization: Bearer fw_secret_harness_test_12345678")

    harness = OrchestrationHarness(
        grader=grader,
        mode=HarnessMode.ORDINARY,
        prompt_token_counter=lambda _msgs: 10,
    )
    dec = harness.solve(
        spec=spec,
        model=_SecretSettledTimeoutModel(),
        budget=ComputeBudget(max_tokens=2048, max_verifications=2, max_turns=2, max_wall_clock_s=10.0),
    )
    joined = "\n".join(dec.exact_obstructions)
    assert "fw_secret_harness_test_12345678" not in joined
    assert "[REDACTED]" in joined


def test_pass13_h135_multiline_indented_let_quarantine() -> None:
    """
    Astra Pass 13 H13.5: Multiline `let` RHS continuation split by indentation
    (`let x := Nat.succ\\n  1\\nx = 2`) matches `let y := Nat.succ 1; y = 2` (and nested inside `∀`)!
    """
    assert statement_fingerprint("let x := Nat.succ\n  1\nx = 2") == statement_fingerprint(
        "let y := Nat.succ 1; y = 2"
    )
    assert statement_fingerprint("  let x := Nat.succ\n    1\n  x = 2") == statement_fingerprint(
        "let y := Nat.succ 1; y = 2"
    )
    assert statement_fingerprint("∀ k : Nat,\n  let a := Nat.succ\n    k\n  a = k + 1") == statement_fingerprint(
        "∀ n : Nat, let b := Nat.succ n; b = n + 1"
    )


def test_pass14_h145_inline_forall_multiline_let_and_nested_rhs_let() -> None:
    """
    Astra Pass 14 H14.5:
      - `∀ k : Nat, let a := Nat.succ k\\n  a = k + 1` matches `∀ n : Nat, let b := Nat.succ n; b = n + 1`!
      - Nested `let` on RHS (both single-line `;` and multiline indented) match identically!
    """
    assert statement_fingerprint("∀ k : Nat, let a := Nat.succ k\n  a = k + 1") == statement_fingerprint(
        "∀ n : Nat, let b := Nat.succ n; b = n + 1"
    )
    assert statement_fingerprint("let x :=\n  let u := 1\n  u + 1\nx = 2") == statement_fingerprint(
        "let y := let v := 1; v + 1; y = 2"
    )
    assert statement_fingerprint("let x := let u := 1\n  u + 1\nx = 2") == statement_fingerprint(
        "let y := let v := 1; v + 1; y = 2"
    )
