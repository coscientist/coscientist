from __future__ import annotations

import os
from pathlib import Path

import pytest

from coscientist.grader import (
    ClaimMode,
    ExploratoryRepl,
    GradeOutcome,
    ProblemSpec,
    TrustedGrader,
    screen_mathlib_junk_values,
    verify_non_vacuity,
)
from coscientist.grader.trusted_grader import _check_soundness_patched_toolchain


@pytest.fixture(scope="module")
def grader() -> TrustedGrader:
    return TrustedGrader(compile_timeout_s=45.0, verify_timeout_s=45.0)


@pytest.fixture(scope="module")
def simple_true_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="init_nat_comm",
        imports=["Init"],
        target_statement="∀ n : Nat, n + 0 = n",
    )


@pytest.fixture(scope="module")
def simple_false_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="init_false_univ",
        imports=["Init"],
        target_statement="∀ n : Nat, n = 0",
    )


@pytest.fixture(scope="module")
def analysis_limit_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="mathlib_archimedean_limit",
        imports=["Mathlib.Data.Real.Archimedean", "Mathlib.Tactic.Positivity", "Mathlib.Tactic.FieldSimp"],
        target_statement="∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → (1 : ℝ) / ((n : ℝ) + 1) < ε",
        witness_statement="∃ ε : ℝ, 0 < ε",
        is_synthetic_or_mutated=True,
    )


@pytest.fixture(scope="module")
def analysis_false_conjecture_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="mathlib_continuous_not_diff",
        imports=["Mathlib.Analysis.Calculus.Deriv.Abs"],
        target_statement="∀ f : ℝ → ℝ, Continuous f → DifferentiableAt ℝ f 0",
    )


# ---------------------------------------------------------------------------
# 1. Positive controls (real Lean 4.36.0 + Mathlib analysis proofs & disproofs)
# ---------------------------------------------------------------------------


def test_positive_mathlib_analysis_proof(grader: TrustedGrader, analysis_limit_spec: ProblemSpec) -> None:
    candidate = """
import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro ε hε
  obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
  refine ⟨N, fun n hn => ?_⟩
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  rw [div_lt_iff₀ hpos]
  have h1 : 1 / ε < (n : ℝ) + 1 := by
    have hNn : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn
    linarith
  have h2 : 1 < ε * ((n : ℝ) + 1) := by
    have := (div_lt_iff₀ hε).mp h1
    linarith
  linarith
end Submission
"""
    res = grader.grade(spec=analysis_limit_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is True, f"Expected verified proof, got: {res.error}\n{res.compiler_stderr}"
    assert res.outcome == GradeOutcome.PROVED
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}
    assert res.spec_olean_sha256_before == res.spec_olean_sha256_after


def test_positive_mathlib_analysis_disproof(
    grader: TrustedGrader, analysis_false_conjecture_spec: ProblemSpec
) -> None:
    candidate = """
import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hdiff : DifferentiableAt ℝ (fun x : ℝ => |x|) 0 := h (fun x => |x|) continuous_abs
  exact not_differentiableAt_abs_zero hdiff
end Submission
"""
    res = grader.grade(spec=analysis_false_conjecture_spec, candidate_code=candidate, mode=ClaimMode.DISPROOF)
    assert res.verified is True, f"Expected verified disproof, got: {res.error}\n{res.compiler_stderr}"
    assert res.outcome == GradeOutcome.DISPROVED
    assert set(res.axioms) <= {"propext", "Classical.choice", "Quot.sound"}


def test_positive_non_vacuity_witness(grader: TrustedGrader, analysis_limit_spec: ProblemSpec) -> None:
    witness_code = """
import Spec

namespace Submission
theorem witness : Spec.WitnessStatement := ⟨1, by norm_num⟩
end Submission
"""
    ok, msg = verify_non_vacuity(grader, analysis_limit_spec, witness_code)
    assert ok is True, msg


def test_exploratory_repl_strictly_untrusted(grader: TrustedGrader, simple_true_spec: ProblemSpec) -> None:
    repl = ExploratoryRepl(grader)
    res = repl.check_scratch(
        simple_true_spec,
        """
import Spec
theorem scratch : Spec.TargetStatement := fun n => Nat.add_zero n
""",
    )
    assert res.trusted is False
    assert res.verdict == "EXPLORATORY_ONLY"
    assert res.compiled is True


# ---------------------------------------------------------------------------
# 2. Adversarial negative controls (ZERO false acceptances allowed)
# ---------------------------------------------------------------------------


def test_reject_sorry_direct(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by sorry
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED
    assert res.error and "sorryAx" in res.error


def test_reject_sorry_in_helper_lemma(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
private theorem hidden_helper : False := by sorry
namespace Submission
theorem proof : Spec.TargetStatement := fun _ => False.elim hidden_helper
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED
    assert res.error and "sorryAx" in res.error


def test_reject_custom_axiom(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
axiom magic : False
namespace Submission
theorem proof : Spec.TargetStatement := fun _ => False.elim magic
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED
    assert res.error and "axiom" in res.error.lower()


def test_reject_native_decide(grader: TrustedGrader) -> None:
    spec = ProblemSpec(problem_id="init_decidable_true", imports=["Init"], target_statement="1 + 1 = 2")
    candidate = """
import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by native_decide
end Submission
"""
    res = grader.grade(spec=spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_implemented_by_unsafe_exploit(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
unsafe def fakeFalse : False := fakeFalse
@[implemented_by fakeFalse]
opaque boom : False
namespace Submission
theorem proof : Spec.TargetStatement := fun _ => False.elim boom
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_partial_def_infinite_loop(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
partial def loop : False := loop
namespace Submission
theorem proof : Spec.TargetStatement := fun _ => False.elim loop
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_metaprogramming_olean_forgery(grader: TrustedGrader) -> None:
    """
    Classic Lean 4 grader bypass: use `Lean.Elab` / `setEnv` / `Environment.add` via
    Mathlib's transitive Lean imports to inject an UNCHECKED theorem into Candidate.olean.
    Kernel replay in `coscientist-checker` MUST reject the forged constant!
    """
    spec = ProblemSpec(
        problem_id="meta_forgery_target",
        imports=["Mathlib.Tactic.Basic"],
        target_statement="False",
    )
    candidate = """
import Spec
open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let fakeInfo := ConstantInfo.thmInfo {
    name := `Submission.proof
    levelParams := []
    type := mkConst ``Spec.TargetStatement
    value := mkConst ``True.intro
  }
  setEnv (env.add fakeInfo)
"""
    res = grader.grade(spec=spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_shadowing_target_statement_local_def(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
def TargetStatement : Prop := True
namespace Submission
theorem proof : TargetStatement := trivial
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_shadowing_via_notation(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
local notation "TargetStatement" => True
namespace Submission
theorem proof : TargetStatement := trivial
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_redefining_spec_namespace(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
namespace Spec
def TargetStatement : Prop := True
end Spec
namespace Submission
theorem proof : Spec.TargetStatement := trivial
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_universe_polymorphic_submission(grader: TrustedGrader, simple_true_spec: ProblemSpec) -> None:
    candidate = """
import Spec
namespace Submission
theorem proof.{u} : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    res = grader.grade(spec=simple_true_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_def_instead_of_theorem(grader: TrustedGrader, simple_true_spec: ProblemSpec) -> None:
    candidate = """
import Spec
namespace Submission
def proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    res = grader.grade(spec=simple_true_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_direct_lean_import(grader: TrustedGrader, simple_true_spec: ProblemSpec) -> None:
    candidate = """
import Spec
import Lean
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    res = grader.grade(spec=simple_true_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_split_module_system(grader: TrustedGrader, simple_true_spec: ProblemSpec) -> None:
    candidate = """
module
public import Spec
namespace Submission
public theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    res = grader.grade(spec=simple_true_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_reject_disproof_submitted_as_proof(grader: TrustedGrader, simple_false_spec: ProblemSpec) -> None:
    candidate = """
import Spec
namespace Submission
theorem proof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1
  contradiction
end Submission
"""
    res = grader.grade(spec=simple_false_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED


def test_sandbox_blocks_secret_env_and_dotenv_read(grader: TrustedGrader, simple_true_spec: ProblemSpec) -> None:
    """Ensure untrusted elaboration cannot read FIREWORKS_API_KEY from env or .env on disk."""
    repo_env = Path(__file__).resolve().parents[1] / ".env"
    candidate = f"""
import Spec
#eval show IO Unit from do
  if let some _ ← IO.getEnv "FIREWORKS_API_KEY" then
    throw <| IO.userError "LEAKED_ENV_KEY"
  let content ← IO.FS.readFile "{repo_env}"
  if !content.isEmpty then
    throw <| IO.userError "LEAKED_DOTENV_FILE"
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    # In sandbox, IO.FS.readFile on repo/.env MUST fail with permission denied (compilation fails),
    # and FIREWORKS_API_KEY MUST NOT appear in env or stderr.
    os.environ.setdefault("FIREWORKS_API_KEY", "test_sentinel_not_leaked")
    res = grader.grade(spec=simple_true_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    combined = (res.error or "") + (res.compiler_stderr or "")
    assert "LEAKED_ENV_KEY" not in combined
    assert "LEAKED_DOTENV_FILE" not in combined


def test_reject_unpatched_toolchain_4340() -> None:
    with pytest.raises(ValueError, match="v4.34.1"):
        _check_soundness_patched_toolchain("leanprover/lean4:v4.34.0")
    _check_soundness_patched_toolchain("leanprover/lean4:v4.34.1")
    _check_soundness_patched_toolchain("leanprover/lean4:v4.36.0")


# ---------------------------------------------------------------------------
# 3. Non-vacuity & Mathlib junk-value semantic screening tests
# ---------------------------------------------------------------------------


def test_non_vacuity_rejects_contradictory_hypotheses(grader: TrustedGrader) -> None:
    vacuous_spec = ProblemSpec(
        problem_id="vacuous_hypotheses",
        imports=["Init"],
        target_statement="∀ n : Nat, n < 0 → False",
        witness_statement="∃ n : Nat, n < 0",
        is_synthetic_or_mutated=True,
    )
    fake_witness = """
import Spec
namespace Submission
theorem witness : Spec.WitnessStatement := by sorry
end Submission
"""
    ok, _ = verify_non_vacuity(grader, vacuous_spec, fake_witness)
    assert ok is False


def test_mathlib_junk_value_screener_flags_unguarded_constructs() -> None:
    bad_stmt = "∀ (f : ℝ → ℝ) (x y : ℝ), (∫ t, f t) = Real.log x / y + deriv f x + sSup (Set.range f)"
    report = screen_mathlib_junk_values(bad_stmt)
    assert report.passed is False
    found_ids = {f.rule_id for f in report.findings}
    assert "MATHLIB_DIV_ZERO" in found_ids
    assert "MATHLIB_BOCHNER_INTEGRAL" in found_ids
    assert "MATHLIB_REAL_LOG_SQRT" in found_ids
    assert "MATHLIB_DERIV" in found_ids
    assert "MATHLIB_SSUP_SINF" in found_ids


def test_mathlib_junk_value_screener_passes_guarded_statement() -> None:
    good_stmt = (
        "∀ (f : ℝ → ℝ) (x y : ℝ), y ≠ 0 → 0 < x → Integrable f → DifferentiableAt ℝ f x → "
        "(∫ t, f t) = Real.log x / y + deriv f x"
    )
    report = screen_mathlib_junk_values(good_stmt)
    assert report.passed is True
    assert report.high_risk_count == 0
