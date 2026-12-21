from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from coscientist.grader import (
    ClaimMode,
    ExploratoryRepl,
    GradeOutcome,
    ProblemSpec,
    StructuredAnalysisProblem,
    TrustedGrader,
    screen_mathlib_junk_values,
    verify_non_vacuity,
)
from coscientist.grader.trusted_grader import _check_soundness_patched_toolchain


@pytest.fixture(scope="module")
def grader(tmp_path_factory: pytest.TempPathFactory) -> TrustedGrader:
    cache_dir = tmp_path_factory.mktemp("spec_cache")
    return TrustedGrader(compile_timeout_s=45.0, verify_timeout_s=45.0, spec_cache_dir=cache_dir)


@pytest.fixture(scope="module")
def simple_true_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="init_nat_comm",
        imports=("Init",),
        target_statement="∀ n : Nat, n + 0 = n",
    )


@pytest.fixture(scope="module")
def simple_false_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="init_false_univ",
        imports=("Init",),
        target_statement="∀ n : Nat, n = 0",
    )


@pytest.fixture(scope="module")
def analysis_limit_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="mathlib_archimedean_limit",
        imports=("Mathlib.Data.Real.Archimedean", "Mathlib.Tactic.Positivity", "Mathlib.Tactic.FieldSimp"),
        target_statement="∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → (1 : ℝ) / ((n : ℝ) + 1) < ε",
        witness_statement="∃ ε : ℝ, 0 < ε",
        is_synthetic_or_mutated=True,
    )


@pytest.fixture(scope="module")
def analysis_false_conjecture_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="mathlib_continuous_not_diff",
        imports=("Mathlib.Analysis.Calculus.Deriv.Abs",),
        target_statement="∀ f : ℝ → ℝ, Continuous f → DifferentiableAt ℝ f 0",
    )


# ---------------------------------------------------------------------------
# 1. Positive controls & immutability / spec caching
# ---------------------------------------------------------------------------


def test_problem_spec_is_strictly_immutable(simple_true_spec: ProblemSpec) -> None:
    assert isinstance(simple_true_spec.imports, tuple)
    with pytest.raises(ValidationError):
        simple_true_spec.target_statement = "True"  # type: ignore[misc]


def test_positive_mathlib_analysis_proof_and_spec_cache(
    grader: TrustedGrader, analysis_limit_spec: ProblemSpec
) -> None:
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
    res1 = grader.grade(spec=analysis_limit_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res1.verified is True, f"Expected verified proof, got: {res1.error}\n{res1.compiler_stderr}"
    assert res1.outcome == GradeOutcome.PROVED
    assert set(res1.axioms) <= {"propext", "Classical.choice", "Quot.sound"}
    assert res1.spec_olean_sha256_before == res1.spec_olean_sha256_after
    assert res1.checker_binary_sha256
    assert res1.lean_binary_version
    assert res1.sandbox_backend == "macos-seatbelt"
    assert res1.spec_cache_hit is False

    # Second grade against same spec hits immutable Spec cache.
    res2 = grader.grade(spec=analysis_limit_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res2.verified is True
    assert res2.spec_cache_hit is True
    assert res2.spec_duration_s < res1.spec_duration_s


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


def test_reject_unused_sorry_in_candidate_whole_module_hygiene(
    grader: TrustedGrader, simple_true_spec: ProblemSpec
) -> None:
    """Astra finding: unused `sorry` helper in candidate must NOT pollute clean training artifacts."""
    candidate = """
import Spec
theorem unused_trash : False := by sorry
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    res = grader.grade(spec=simple_true_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED
    assert res.error and "sorryAx" in res.error


def test_reject_unused_sorry_in_spec_prelude(grader: TrustedGrader) -> None:
    """Astra finding: unused `sorry` inside Spec prelude must be caught by Spec hygiene audit."""
    bad_spec = ProblemSpec(
        problem_id="spec_with_unused_sorry",
        imports=("Init",),
        prelude_code="theorem spec_trash : False := by sorry",
        target_statement="∀ n : Nat, n + 0 = n",
    )
    candidate = """
import Spec
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    res = grader.grade(spec=bad_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED
    assert res.error and "sorryAx" in res.error


def test_reject_candidate_missing_direct_spec_import(grader: TrustedGrader, simple_true_spec: ProblemSpec) -> None:
    """Astra finding: candidate omitting `import Spec` must be rejected by format contract."""
    candidate = """
namespace Submission
theorem proof : ∀ n : Nat, n + 0 = n := fun n => Nat.add_zero n
end Submission
"""
    res = grader.grade(spec=simple_true_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    assert res.outcome == GradeOutcome.REJECTED
    assert res.error and "Spec" in res.error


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
    spec = ProblemSpec(problem_id="init_decidable_true", imports=("Init",), target_statement="1 + 1 = 2")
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
    spec = ProblemSpec(
        problem_id="meta_forgery_target",
        imports=("Mathlib.Tactic.Basic",),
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
    os.environ.setdefault("FIREWORKS_API_KEY", "test_sentinel_not_leaked")
    res = grader.grade(spec=simple_true_spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res.verified is False
    combined = (res.error or "") + (res.compiler_stderr or "")
    assert "LEAKED_ENV_KEY" not in combined
    assert "LEAKED_DOTENV_FILE" not in combined


def test_all_three_timeout_paths_return_structured_infrastructure_timeout(tmp_path: Path) -> None:
    """Astra finding: spec compile, kernel verify, and ExploratoryRepl spec compile timeouts must NOT raise."""
    fresh_spec = ProblemSpec(
        problem_id="timeout_probe_fresh",
        imports=("Init",),
        target_statement="∀ k : Nat, k + 0 = k",
    )
    # 1. Spec compile timeout (1 ms on uncached spec)
    g_spec_to = TrustedGrader(spec_timeout_s=0.001, spec_cache_dir=tmp_path / "c1")
    r_spec = g_spec_to.grade(
        spec=fresh_spec,
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun k => Nat.add_zero k\nend Submission",
    )
    assert r_spec.outcome == GradeOutcome.TIMEOUT
    assert r_spec.infrastructure_failure is True
    assert r_spec.failure_phase == "spec_compile"

    # 2. ExploratoryRepl spec compile timeout
    repl_to = ExploratoryRepl(TrustedGrader(spec_timeout_s=0.001, spec_cache_dir=tmp_path / "c2"), timeout_s=0.001)
    r_repl = repl_to.check_scratch(fresh_spec, "import Spec")
    assert r_repl.timed_out is True
    assert r_repl.infrastructure_failure is True
    assert r_repl.failure_phase == "spec_compile"

    # 3. Kernel verification timeout (normal spec & candidate compile, 1 ms verify timeout)
    g_ver_to = TrustedGrader(spec_timeout_s=30.0, compile_timeout_s=30.0, verify_timeout_s=0.001, spec_cache_dir=tmp_path / "c3")
    r_ver = g_ver_to.grade(
        spec=fresh_spec,
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun k => Nat.add_zero k\nend Submission",
    )
    assert r_ver.outcome == GradeOutcome.TIMEOUT
    assert r_ver.infrastructure_failure is True
    assert r_ver.failure_phase == "kernel_verify"


def test_reject_unpatched_toolchain_4340() -> None:
    with pytest.raises(ValueError, match="v4.34.1"):
        _check_soundness_patched_toolchain("leanprover/lean4:v4.34.0")
    _check_soundness_patched_toolchain("leanprover/lean4:v4.34.1")
    _check_soundness_patched_toolchain("leanprover/lean4:v4.36.0")


# ---------------------------------------------------------------------------
# 3. Structured Non-Vacuity & Mathlib Junk-Value Screening tests
# ---------------------------------------------------------------------------


def test_structured_non_vacuity_binds_witness_to_hypotheses(grader: TrustedGrader) -> None:
    """Astra finding: witness obligation must be derived from the exact hypotheses, not arbitrary `True`."""
    vacuous_problem = StructuredAnalysisProblem(
        problem_id="vacuous_structured",
        imports=("Init",),
        binders=("(n : Nat)",),
        hypotheses=("n < 0",),
        conclusion="False",
    )
    spec = vacuous_problem.to_problem_spec()
    assert spec.witness_statement == "∃ (n : Nat), (n < 0)"
    fake_witness = """
import Spec
namespace Submission
theorem witness : Spec.WitnessStatement := by sorry
end Submission
"""
    ok, _ = verify_non_vacuity(grader, spec, fake_witness)
    assert ok is False


def test_mathlib_junk_value_screener_catches_astra_counterexamples() -> None:
    # Astra counterexample 1: unrelated `0 < x` guard with literal `/ 0`
    r1 = screen_mathlib_junk_values("∀ (x y : ℝ), 0 < x → y / 0 = 0")
    assert r1.passed is False
    assert r1.status == "blocked_high_risk"
    assert any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r1.findings)

    # Astra counterexample 2: `x ≤ 0 → Real.sqrt x = 0`
    r2 = screen_mathlib_junk_values("∀ x : ℝ, x ≤ 0 → Real.sqrt x = 0")
    assert r2.passed is False
    assert r2.status == "blocked_high_risk"
    assert any(f.rule_id == "MATHLIB_SQRT_NONPOS_TRAP" for f in r2.findings)

    # Unguarded multi-construct statement
    bad_stmt = "∀ (f : ℝ → ℝ) (x y : ℝ), (∫ t, f t) = Real.log x / y + deriv f x + sSup (Set.range f)"
    r3 = screen_mathlib_junk_values(bad_stmt)
    assert r3.passed is False
    found_ids = {f.rule_id for f in r3.findings}
    assert {"MATHLIB_DIV_ZERO", "MATHLIB_BOCHNER_INTEGRAL", "MATHLIB_REAL_LOG_SQRT", "MATHLIB_DERIV", "MATHLIB_SSUP_SINF"} <= found_ids

    # Guarded statement passes high-risk gate but truthfully flags advisory semantic review (regex cannot prove operand binding).
    good_stmt = (
        "∀ (f : ℝ → ℝ) (x y : ℝ), y ≠ 0 → 0 < x → Integrable f → DifferentiableAt ℝ f x → "
        "(∫ t, f t) = Real.log x / y + deriv f x"
    )
    r4 = screen_mathlib_junk_values(good_stmt)
    assert r4.passed is True
    assert r4.high_risk_count == 0
    assert r4.advisory_review_required is True
    assert r4.status == "needs_semantic_review"
