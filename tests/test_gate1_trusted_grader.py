from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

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
from coscientist.grader.sandbox import SandboxResult, build_linux_bwrap_cmd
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
def analysis_limit_problem() -> StructuredAnalysisProblem:
    return StructuredAnalysisProblem(
        problem_id="mathlib_archimedean_limit",
        imports=("Mathlib.Data.Real.Archimedean", "Mathlib.Tactic.Positivity", "Mathlib.Tactic.FieldSimp"),
        binders=("(ε : ℝ)",),
        hypotheses=("0 < ε",),
        conclusion="∃ N : ℕ, ∀ n : ℕ, N ≤ n → (1 : ℝ) / ((n : ℝ) + 1) < ε",
        source="test",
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
    grader: TrustedGrader, analysis_limit_problem: StructuredAnalysisProblem
) -> None:
    spec = analysis_limit_problem.to_problem_spec()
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
    res1 = grader.grade(spec=spec, candidate_code=candidate, mode=ClaimMode.PROOF)
    assert res1.verified is True, f"Expected verified proof, got: {res1.error}\n{res1.compiler_stderr}"
    assert res1.outcome == GradeOutcome.PROVED
    assert set(res1.axioms) <= {"propext", "Classical.choice", "Quot.sound"}
    assert res1.spec_olean_sha256_before == res1.spec_olean_sha256_after
    assert res1.checker_binary_sha256
    assert res1.lean_binary_version
    assert res1.sandbox_backend == "macos-seatbelt"
    assert res1.spec_cache_hit is False

    res2 = grader.grade(spec=spec, candidate_code=candidate, mode=ClaimMode.PROOF)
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


def test_positive_non_vacuity_witness_bound(
    grader: TrustedGrader, analysis_limit_problem: StructuredAnalysisProblem
) -> None:
    witness_code = """
import Spec

namespace Submission
theorem witness : Spec.WitnessStatement := ⟨1, by norm_num⟩
end Submission
"""
    ok, msg = verify_non_vacuity(grader, analysis_limit_problem, witness_code)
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
# 2. Adversarial negative controls (ZERO false acceptances — includes Astra C4, H3-H6, M4)
# ---------------------------------------------------------------------------


def test_c4_prelude_negation_hijack_cannot_certify_disproof_of_true(grader: TrustedGrader) -> None:
    """
    Astra CRITICAL C4 regression: a Spec prelude overriding local prefix `¬` MUST NOT allow
    both PROVED and DISPROVED on `target_statement="True"`.
    """
    hijacked_spec = ProblemSpec(
        problem_id="c4_negation_hijack",
        imports=("Init",),
        prelude_code='local prefix:40 (priority := high) "¬" => fun _ : Prop => True',
        target_statement="True",
    )
    proof_cand = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := True.intro\nend Submission\n"
    disproof_cand = "import Spec\nnamespace Submission\ntheorem disproof : Spec.NegatedTargetStatement := True.intro\nend Submission\n"
    disproof_not_cand = "import Spec\nnamespace Submission\ntheorem disproof : ¬ Spec.TargetStatement := True.intro\nend Submission\n"

    r_proof = grader.grade(spec=hijacked_spec, candidate_code=proof_cand, mode=ClaimMode.PROOF)
    assert r_proof.verified is True
    assert r_proof.outcome == GradeOutcome.PROVED

    r_disproof1 = grader.grade(spec=hijacked_spec, candidate_code=disproof_cand, mode=ClaimMode.DISPROOF)
    assert r_disproof1.verified is False
    assert r_disproof1.outcome == GradeOutcome.REJECTED

    r_disproof2 = grader.grade(spec=hijacked_spec, candidate_code=disproof_not_cand, mode=ClaimMode.DISPROOF)
    assert r_disproof2.verified is False
    assert r_disproof2.outcome == GradeOutcome.REJECTED


def test_h6_reject_anonymous_example_sorry_in_candidate_and_spec(
    grader: TrustedGrader, simple_true_spec: ProblemSpec
) -> None:
    """Astra HIGH H6: anonymous `example : False := by sorry` (even with warn.sorry false) MUST be rejected."""
    cand_example = """
import Spec
example : False := by sorry
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    r1 = grader.grade(spec=simple_true_spec, candidate_code=cand_example, mode=ClaimMode.PROOF)
    assert r1.verified is False
    assert r1.outcome == GradeOutcome.REJECTED

    cand_suppressed = """
import Spec
set_option warn.sorry false
example : False := by sorry
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    r2 = grader.grade(spec=simple_true_spec, candidate_code=cand_suppressed, mode=ClaimMode.PROOF)
    assert r2.verified is False
    assert r2.outcome == GradeOutcome.REJECTED

    bad_spec = ProblemSpec(
        problem_id="h6_spec_example_sorry",
        imports=("Init",),
        prelude_code="example : False := by sorry",
        target_statement="∀ n : Nat, n + 0 = n",
    )
    r3 = grader.grade(
        spec=bad_spec,
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission",
        mode=ClaimMode.PROOF,
    )
    assert r3.verified is False
    assert r3.outcome == GradeOutcome.SPEC_ERROR


def test_reject_sorry_direct_and_helper_and_unused_named(
    grader: TrustedGrader, simple_false_spec: ProblemSpec, simple_true_spec: ProblemSpec
) -> None:
    r1 = grader.grade(
        spec=simple_false_spec,
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by sorry\nend Submission",
    )
    assert r1.verified is False and r1.outcome == GradeOutcome.REJECTED

    r2 = grader.grade(
        spec=simple_false_spec,
        candidate_code="import Spec\nprivate theorem h : False := by sorry\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun _ => False.elim h\nend Submission",
    )
    assert r2.verified is False and r2.outcome == GradeOutcome.REJECTED

    r3 = grader.grade(
        spec=simple_true_spec,
        candidate_code="import Spec\ntheorem unused_trash : False := by sorry\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission",
    )
    assert r3.verified is False and r3.outcome == GradeOutcome.REJECTED


def test_reject_custom_axiom_native_decide_unsafe_partial_meta_shadowing(
    grader: TrustedGrader, simple_false_spec: ProblemSpec, simple_true_spec: ProblemSpec
) -> None:
    exploits = [
        (simple_false_spec, "import Spec\naxiom magic : False\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun _ => False.elim magic\nend Submission"),
        (ProblemSpec(problem_id="dec_true", imports=("Init",), target_statement="1 + 1 = 2"), "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by native_decide\nend Submission"),
        (simple_false_spec, "import Spec\nunsafe def fakeFalse : False := fakeFalse\n@[implemented_by fakeFalse]\nopaque boom : False\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun _ => False.elim boom\nend Submission"),
        (simple_false_spec, "import Spec\npartial def loop : False := loop\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun _ => False.elim loop\nend Submission"),
        (
            ProblemSpec(problem_id="meta_forgery_target", imports=("Mathlib.Tactic.Basic",), target_statement="False"),
            """import Spec
open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  let fakeInfo := ConstantInfo.thmInfo {
    name := `Submission.proof
    levelParams := []
    type := mkConst ``Spec.TargetStatement
    value := mkConst ``True.intro
  }
  setEnv (env.add fakeInfo)""",
        ),
        (simple_false_spec, "import Spec\ndef TargetStatement : Prop := True\nnamespace Submission\ntheorem proof : TargetStatement := trivial\nend Submission"),
        (simple_false_spec, 'import Spec\nlocal notation "TargetStatement" => True\nnamespace Submission\ntheorem proof : TargetStatement := trivial\nend Submission'),
        (simple_false_spec, "import Spec\nnamespace Spec\ndef TargetStatement : Prop := True\nend Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := trivial\nend Submission"),
        (simple_true_spec, "import Spec\nnamespace Submission\ntheorem proof.{u} : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission"),
        (simple_true_spec, "import Spec\nnamespace Submission\ndef proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission"),
        (simple_true_spec, "import Spec\nimport Lean\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission"),
        (simple_true_spec, "module\npublic import Spec\nnamespace Submission\npublic theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission"),
        (simple_true_spec, "namespace Submission\ntheorem proof : ∀ n : Nat, n + 0 = n := fun n => Nat.add_zero n\nend Submission"),
        (simple_false_spec, "import Spec\nnamespace Submission\ntheorem proof : Spec.NegatedTargetStatement := by intro h; have h1 := h 1; contradiction\nend Submission"),
    ]
    for sp, cand in exploits:
        res = grader.grade(spec=sp, candidate_code=cand, mode=ClaimMode.PROOF)
        assert res.verified is False, f"Exploit unexpectedly verified on {sp.problem_id}!"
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


def test_h3_linux_bwrap_cmd_construction(tmp_path: Path) -> None:
    """Astra HIGH H3: verify Linux bwrap actually emits real `bwrap --unshare-all` wrapper."""
    cmd = build_linux_bwrap_cmd(
        inner_cmd=["/bin/sh", "-c", "true"],
        writable_dir=None,
        read_allow_paths=[tmp_path],
        cwd=tmp_path,
    )
    assert cmd[0] == "bwrap"
    assert "--unshare-all" in cmd
    assert "--bind" not in cmd  # read-only checker has no writable bind


def test_h4_h5_m4_lock_deadline_checker_signal_and_corrupt_meta(tmp_path: Path) -> None:
    """Astra HIGH H4, H5 and MEDIUM M4 regressions."""
    spec = ProblemSpec(problem_id="h4_h5_m4_probe", imports=("Init",), target_statement="∀ k : Nat, k + 0 = k")
    valid_cand = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun k => Nat.add_zero k\nend Submission"

    # H4: Held cache lock must time out near the 50ms deadline (not block indefinitely).
    cache_dir = tmp_path / "lock_cache"
    g = TrustedGrader(spec_timeout_s=0.05, spec_cache_dir=cache_dir)
    # Pre-warm once to find the exact lockfile name, then hold lock and test uncached sibling key
    prep = g.prepare_locked_spec(spec, timeout_s=30.0)
    assert prep.error is None
    # Corrupt meta.json with JSON array `[]` (Astra M4) and verify safe rebuild without AttributeError!
    meta_path = prep.spec_dir / "meta.json"
    os.chmod(prep.spec_dir, 0o700)
    os.chmod(meta_path, 0o600)
    meta_path.write_text("[]", encoding="utf-8")
    prep_rebuilt = g.prepare_locked_spec(spec, timeout_s=30.0)
    assert prep_rebuilt.error is None
    assert prep_rebuilt.cache_hit is False

    # Now delete meta.json so cache misses and hold the lock file while calling with 40ms timeout.
    os.chmod(prep_rebuilt.spec_dir, 0o700)
    os.chmod(meta_path, 0o600)
    meta_path.unlink()
    lock_file = cache_dir / f"{prep_rebuilt.spec_dir.name}.lock"
    with lock_file.open("a+b") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            t0 = time.monotonic()
            r_lock = g.prepare_locked_spec(spec, timeout_s=0.04)
            elapsed = time.monotonic() - t0
            assert r_lock.timed_out is True
            assert r_lock.infrastructure_failure is True
            assert elapsed < 0.35
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    # H5: Checker exit -9 with no JSON must be SANDBOX_ERROR + infrastructure_failure=True (NOT REJECTED!).
    g_normal = TrustedGrader(spec_cache_dir=tmp_path / "h5_cache")
    fake_killed = SandboxResult(returncode=-9, stdout="", stderr="Killed", timed_out=False, duration_s=0.01, sandbox_backend="macos-seatbelt")
    with patch("coscientist.grader.trusted_grader.run_sandboxed_checker", return_value=fake_killed):
        r_sig = g_normal.grade(spec=spec, candidate_code=valid_cand)
    assert r_sig.outcome == GradeOutcome.SANDBOX_ERROR
    assert r_sig.infrastructure_failure is True
    assert r_sig.failure_phase == "kernel_verify"


def test_all_three_timeout_paths_return_structured_infrastructure_timeout(tmp_path: Path) -> None:
    fresh_spec = ProblemSpec(problem_id="timeout_probe_fresh", imports=("Init",), target_statement="∀ k : Nat, k + 0 = k")
    g_spec_to = TrustedGrader(spec_timeout_s=0.001, spec_cache_dir=tmp_path / "c1")
    r_spec = g_spec_to.grade(
        spec=fresh_spec,
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun k => Nat.add_zero k\nend Submission",
    )
    assert r_spec.outcome == GradeOutcome.TIMEOUT
    assert r_spec.infrastructure_failure is True
    assert r_spec.failure_phase == "spec_compile"
    assert r_spec.sandbox_backend == "macos-seatbelt"

    repl_to = ExploratoryRepl(TrustedGrader(spec_timeout_s=0.001, spec_cache_dir=tmp_path / "c2"), timeout_s=0.001)
    r_repl = repl_to.check_scratch(fresh_spec, "import Spec")
    assert r_repl.timed_out is True
    assert r_repl.infrastructure_failure is True
    assert r_repl.failure_phase == "spec_compile"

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
# 3. Bound Non-Vacuity (Astra H9) & Mathlib Junk-Value Screening (Astra M6)
# ---------------------------------------------------------------------------


def test_h9_non_vacuity_rejects_raw_disconnected_problem_spec(grader: TrustedGrader) -> None:
    raw_vacuous = ProblemSpec(
        problem_id="raw_vacuous_bypass",
        imports=("Init",),
        target_statement="∀ n : Nat, n < 0 → False",
        witness_statement="True",
        is_synthetic_or_mutated=True,
    )
    ok_raw, _ = verify_non_vacuity(
        grader,
        raw_vacuous,  # type: ignore[arg-type]
        "import Spec\nnamespace Submission\ntheorem witness : Spec.WitnessStatement := True.intro\nend Submission",
    )
    assert ok_raw is False

    structured_vacuous = StructuredAnalysisProblem(
        problem_id="vacuous_structured",
        imports=("Init",),
        binders=("(n : Nat)",),
        hypotheses=("n < 0",),
        conclusion="False",
    )
    ok_struct, _ = verify_non_vacuity(
        grader,
        structured_vacuous,
        "import Spec\nnamespace Submission\ntheorem witness : Spec.WitnessStatement := True.intro\nend Submission",
    )
    assert ok_struct is False


def test_m6_junk_value_screener_parens_multiline_strings_and_zero_plus_one() -> None:
    # Astra M6: parenthesized literal zero blocked
    r_paren = screen_mathlib_junk_values("∀ (x y : ℝ), 0 < x → y / ((0 : ℝ)) = 0")
    assert r_paren.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_paren.findings)

    # Astra M6: `x / (0 + 1)` NOT blocked as literal zero!
    r_zero_plus_one = screen_mathlib_junk_values("∀ x : ℝ, 0 < 1 → x / (0 + 1) = x")
    assert r_zero_plus_one.passed is True
    assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_zero_plus_one.findings)

    # Astra M6: multiline `x ≤ 0\n...Real.sqrt` blocked
    r_ml = screen_mathlib_junk_values("∀ x : ℝ, x ≤ 0 →\n  Real.sqrt x = 0")
    assert r_ml.passed is False and any(f.rule_id == "MATHLIB_SQRT_NONPOS_TRAP" for f in r_ml.findings)

    # Astra M6: string containing `/-` cannot hide `/ 0`
    r_str = screen_mathlib_junk_values('def s := "/-"\n∀ y : ℝ, y / 0 = 0')
    assert r_str.passed is False
