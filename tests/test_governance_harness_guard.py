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
