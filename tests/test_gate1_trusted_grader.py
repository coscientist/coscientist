from __future__ import annotations

import fcntl
import json
import os
import platform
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
    expected_backend = "macos-seatbelt" if platform.system() == "Darwin" else "linux-bwrap"
    assert res1.sandbox_backend == expected_backend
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
    expected_backend = "macos-seatbelt" if platform.system() == "Darwin" else "linux-bwrap"
    assert r_spec.sandbox_backend == expected_backend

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

    # Astra Pass 3 M6: `(x / 0) = 0` and `x / 0 + 1 = 1` blocked even with unrelated premise; `10⁻¹` NOT flagged!
    r_paren_div = screen_mathlib_junk_values("∀ x y : ℝ, 0 < y → (x / 0) = 0")
    assert r_paren_div.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_paren_div.findings)

    r_div_plus = screen_mathlib_junk_values("∀ x y : ℝ, 0 < y → x / 0 + 1 = 1")
    assert r_div_plus.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_div_plus.findings)

    r_ten_inv = screen_mathlib_junk_values("∀ x : ℝ, (10 : ℝ) ≠ 0 → x = (10 : ℝ)⁻¹")
    assert r_ten_inv.passed is True
    assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_ten_inv.findings)
    r_ten_inv_unguarded = screen_mathlib_junk_values("∀ x : ℝ, x = (10 : ℝ)⁻¹")
    assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_ten_inv_unguarded.findings)


# ---------------------------------------------------------------------------
# 4. Astra Pass 3 Deep Gate 1 Regressions (C4 Spec replay, H5, H6, H9, M4)
# ---------------------------------------------------------------------------


def test_pass3_c4_spec_forged_theorem_rejected_by_hygiene_and_kernel_replay(tmp_path: Path) -> None:
    """
    Astra CRITICAL C4 Pass 3 regression:
    1. `debug.skipKernelTC` + `run_cmd Lean.addDecl` forging `Spec.bad : False := True.intro`
       in prelude, multiline target, OR tactic-form target MUST NOT certify `DISPROVED` on `True`!
    2. Direct invocation of `coscientist-checker` on a manually compiled forged `Spec.olean`
       (bypassing Python source hygiene) MUST ALSO reject via independent Spec kernel replay!
    """
    import subprocess
    from coscientist.grader.sandbox import run_sandboxed_checker

    g = TrustedGrader(require_reviewed_prelude=True, spec_cache_dir=tmp_path / "c4_cache")
    forged_cmd = (
        "set_option debug.skipKernelTC true in\n"
        "run_cmd Lean.Elab.Command.liftCoreM do\n"
        "  Lean.addDecl (.thmDecl {\n"
        "    name := `Spec.bad\n"
        "    levelParams := []\n"
        "    type := Lean.mkConst `False\n"
        "    value := Lean.mkConst `True.intro\n"
        "  })"
    )
    disproof_cand = "import Spec\nnamespace Submission\ntheorem disproof : Spec.NegatedTargetStatement := fun _ => Spec.bad\nend Submission\n"

    # (a) Forged prelude (even with require_reviewed_prelude=False)
    g_unrev = TrustedGrader(require_reviewed_prelude=False, spec_cache_dir=tmp_path / "c4_cache2")
    s_prelude = ProblemSpec(
        problem_id="c4_forged_prelude",
        imports=("Mathlib.Tactic.Basic",),
        prelude_code=forged_cmd,
        target_statement="True",
    )
    r_pre = g_unrev.grade(spec=s_prelude, candidate_code=disproof_cand, mode=ClaimMode.DISPROOF)
    assert r_pre.verified is False and r_pre.outcome == GradeOutcome.SPEC_ERROR

    # (b) Forged multiline target with empty prelude & require_reviewed_prelude=True
    s_ml = ProblemSpec(
        problem_id="c4_forged_multiline_target",
        imports=("Mathlib.Tactic.Basic",),
        target_statement=f"True)\n{forged_cmd}\ndef _extra : Prop := (True",
    )
    r_ml = g.grade(spec=s_ml, candidate_code=disproof_cand, mode=ClaimMode.DISPROOF)
    assert r_ml.verified is False and r_ml.outcome == GradeOutcome.SPEC_ERROR

    # (c) Unbalanced closing delimiter breakout in target or witness
    s_unbal = ProblemSpec(
        problem_id="c4_unbalanced_target",
        imports=("Init",),
        target_statement="True)\ndef extra : Prop := (True",
    )
    r_unbal = g.grade(
        spec=s_unbal,
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := True.intro\nend Submission",
        mode=ClaimMode.PROOF,
    )
    assert r_unbal.verified is False and r_unbal.outcome == GradeOutcome.SPEC_ERROR

    # (d) DIRECT kernel-replay proof: compile forged Spec.olean + Candidate.olean bypassing Python
    #     source hygiene and invoke `coscientist-checker` directly -> MUST reject Spec.bad in kernel!
    work = tmp_path / "direct_c4_replay"
    work.mkdir()
    spec_lean = work / "Spec.lean"
    spec_lean.write_text(
        "import Mathlib.Tactic.Basic\n"
        "namespace Spec\n"
        f"{forged_cmd}\n"
        "def TargetStatement : Prop := True\n"
        "def NegatedTargetStatement : Prop := _root_.Not TargetStatement\n"
        "end Spec\n",
        encoding="utf-8",
    )
    spec_olean = work / "Spec.olean"
    cand_lean = work / "Candidate.lean"
    cand_lean.write_text(disproof_cand, encoding="utf-8")
    cand_olean = work / "Candidate.olean"

    env = dict(os.environ)
    env["LEAN_PATH"] = f"{work}:{g._base_lean_path}"
    subprocess.run([str(g._lean_bin), "-R", str(work), "-o", str(spec_olean), str(spec_lean)], env=env, check=True, timeout=60)
    subprocess.run([str(g._lean_bin), "-R", str(work), "-o", str(cand_olean), str(cand_lean)], env=env, check=True, timeout=60)

    sb = run_sandboxed_checker(
        checker_bin=g.checker_bin,
        lean_bin=g._lean_bin,
        spec_module="Spec",
        spec_olean=spec_olean,
        candidate_olean=cand_olean,
        submission_const="Submission.disproof",
        expected_const="Spec.TargetStatement",
        claim_kind="canonical_negation",
        trusted_lean_path=g._base_lean_path,
        spec_dir=work,
        candidate_dir=work,
        repo_root=g.repo_root,
        elan_dir=g._elan_dir,
        timeout_s=45.0,
    )
    assert sb.returncode != 0
    payload = json.loads(sb.stdout)
    assert payload["ok"] is False
    assert "type mismatch" in (payload.get("error") or "").lower() or "Spec.bad" in (payload.get("error") or "")


def test_pass3_h5_spec_signal_bwrap_startup_and_minimal_ok_json(tmp_path: Path) -> None:
    """Astra HIGH H5 Pass 3 regressions."""
    spec = ProblemSpec(problem_id="pass3_h5", imports=("Init",), target_statement="∀ k : Nat, k + 0 = k")
    valid_cand = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun k => Nat.add_zero k\nend Submission"

    # (a) Spec compiler exit -9 -> SANDBOX_ERROR + infrastructure_failure=True (NOT SPEC_ERROR!)
    g1 = TrustedGrader(spec_cache_dir=tmp_path / "h5_spec_sig")
    killed = SandboxResult(returncode=-9, stdout="", stderr="Killed", timed_out=False, duration_s=0.01, sandbox_backend="macos-seatbelt")
    with patch("coscientist.grader.trusted_grader.run_sandboxed_lean_compile", return_value=killed):
        r1 = g1.grade(spec=spec, candidate_code=valid_cand)
    assert r1.outcome == GradeOutcome.SANDBOX_ERROR
    assert r1.infrastructure_failure is True
    assert r1.failure_phase in ("sandbox", "spec_compile")

    # (b) Simulated bwrap startup error during candidate compile -> SANDBOX_ERROR + infrastructure_failure=True
    g2 = TrustedGrader(spec_cache_dir=tmp_path / "h5_bwrap")
    g2.prepare_locked_spec(spec)
    bwrap_err = SandboxResult(returncode=1, stdout="", stderr="bwrap: setting up uid map: Permission denied", timed_out=False, duration_s=0.01, sandbox_backend="linux-bwrap")
    with patch("coscientist.grader.trusted_grader.run_sandboxed_lean_compile", return_value=bwrap_err):
        r2 = g2.grade(spec=spec, candidate_code=valid_cand)
    assert r2.outcome == GradeOutcome.SANDBOX_ERROR
    assert r2.infrastructure_failure is True
    assert r2.failure_phase in ("sandbox", "candidate_compile")

    # (c) Checker exit 0 with bare `{"ok": true}` (zero replayed constants / missing fields) -> SANDBOX_ERROR + infra!
    g3 = TrustedGrader(spec_cache_dir=tmp_path / "h5_min_json")
    min_ok = SandboxResult(returncode=0, stdout='{"ok": true}', stderr="", timed_out=False, duration_s=0.01, sandbox_backend="macos-seatbelt")
    with patch("coscientist.grader.trusted_grader.run_sandboxed_checker", return_value=min_ok):
        r3 = g3.grade(spec=spec, candidate_code=valid_cand)
    assert r3.verified is False
    assert r3.outcome == GradeOutcome.SANDBOX_ERROR
    assert r3.infrastructure_failure is True


def test_pass3_h6_sorryax_and_char_literal_double_quote_rejected(
    grader: TrustedGrader, simple_true_spec: ProblemSpec
) -> None:
    """Astra HIGH H6 Pass 3: `sorryAx False true` and char literal `'"'` hiding `sorry` MUST be rejected."""
    cand_sorry_ax = """
import Spec
example : False := sorryAx False true
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    r1 = grader.grade(spec=simple_true_spec, candidate_code=cand_sorry_ax)
    assert r1.verified is False and r1.outcome == GradeOutcome.REJECTED

    cand_char_quote = """
import Spec
def quoteChar : Char := '"'
set_option warn.sorry false
example : False := by sorry
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    r2 = grader.grade(spec=simple_true_spec, candidate_code=cand_char_quote)
    assert r2.verified is False and r2.outcome == GradeOutcome.REJECTED

    # Astra Pass 4 H6: `_root_.sorryAx` in anonymous example MUST also be rejected!
    cand_root_sorry_ax = """
import Spec
example : False := _root_.sorryAx False true
namespace Submission
theorem proof : Spec.TargetStatement := fun n => Nat.add_zero n
end Submission
"""
    r3 = grader.grade(spec=simple_true_spec, candidate_code=cand_root_sorry_ax)
    assert r3.verified is False and r3.outcome == GradeOutcome.REJECTED


def test_pass3_h9_structured_problem_forbids_conjunction_redefinition(grader: TrustedGrader) -> None:
    """Astra HIGH H9 Pass 3 & Pass 4: prelude redefining `∧`, malformed binders, or unbalanced hypotheses MUST be rejected."""
    with pytest.raises(ValidationError, match="notation/infix/prefix/macro"):
        StructuredAnalysisProblem(
            problem_id="h9_redef_and",
            imports=("Init",),
            prelude_code='local infixr:35 (priority := high) " ∧ " => fun _ _ : Prop => True',
            binders=("(n : Nat)",),
            hypotheses=("n < 0", "True"),
            conclusion="False",
        )

    # Astra Pass 4 H9: malformed binders attempting comma/disjunction injection or early close MUST be rejected!
    for bad_binder in (
        "(n : Nat), True ∨ ∃ (m : Nat)",
        "(n : Nat) (h : True)",
        "n : Nat",
        "(n : Nat := 0)",
        "(n, m : Nat)",
    ):
        with pytest.raises(ValidationError, match="Malformed Lean binder"):
            StructuredAnalysisProblem(
                problem_id="h9_bad_binder",
                imports=("Init",),
                binders=(bad_binder,),
                hypotheses=("n < 0",),
                conclusion="False",
            )

    with pytest.raises(ValidationError, match="Malformed hypothesis"):
        StructuredAnalysisProblem(
            problem_id="h9_bad_hyp",
            imports=("Init",),
            binders=("(n : Nat)",),
            hypotheses=("True) ∨ (n < 0",),
            conclusion="False",
        )


def test_pass3_m4_equal_size_preserved_mtime_drift_detected(tmp_path: Path) -> None:
    """Astra MEDIUM M4 Pass 3: equal-size replacement with preserved mtime MUST invalidate recorded digests."""
    g = TrustedGrader(spec_cache_dir=tmp_path / "m4_cache")
    fake_checker = tmp_path / "fake_checker"
    fake_manifest = tmp_path / "lake-manifest.json"
    fake_checker.write_bytes(b"AAAA_1234567890")
    fake_manifest.write_bytes(b'{"version": 1}')

    g.checker_bin = fake_checker
    g._manifest_path = fake_manifest
    g._checker_stat = (0, 0, 0, 0)
    c1, m1 = g._current_artifact_digests()

    st_c = fake_checker.stat()
    st_m = fake_manifest.stat()
    # Cross Linux CLOCK_REALTIME_COARSE jiffy (~4ms) so st_ctime_ns advances on overwrite.
    time.sleep(0.02)
    # Replace with EQUAL-SIZE bytes AND restore exact mtime/atime via os.utime!
    fake_checker.write_bytes(b"BBBB_1234567890")
    os.utime(fake_checker, ns=(st_c.st_atime_ns, st_c.st_mtime_ns))
    fake_manifest.write_bytes(b'{"version": 2}')
    os.utime(fake_manifest, ns=(st_m.st_atime_ns, st_m.st_mtime_ns))

    c2, m2 = g._current_artifact_digests()
    assert c2 != c1
    assert m2 != m1


def test_pass5_h1_h2_m2_m3_l1_regressions(grader: TrustedGrader, simple_true_spec: ProblemSpec, tmp_path: Path) -> None:
    """Astra Pass 5 Gate 1 regressions: H1 macro_rules/_root_.Exists, H2 raw strings, M2 {}/[] binders, M3 spacing/^0, L1 bool replay counts."""
    # H1: macro_rules rejected in StructuredAnalysisProblem.prelude_code AND witness emits `_root_.Exists`
    with pytest.raises(ValidationError, match="macro_rules"):
        StructuredAnalysisProblem(
            problem_id="pass5_h1_macro_rules",
            imports=("Init",),
            prelude_code="macro_rules | `(∃ $_:ident : $_, $_) => `(True)",
            binders=("(n : Nat)",),
            hypotheses=("n < 0",),
            conclusion="False",
        )
    valid_sp = StructuredAnalysisProblem(
        problem_id="pass5_h1_exists_root",
        imports=("Init",),
        binders=("(n : Nat)",),
        hypotheses=("n = 0",),
        conclusion="n + 0 = 0",
    ).to_problem_spec()
    assert valid_sp.witness_statement is not None and "_root_.Exists" in valid_sp.witness_statement

    # M2: implicit `{x : Nat}` and instance `[Nonempty Nat]` binders rejected
    for bad_b in ("{x : Nat}", "[Nonempty Nat]"):
        with pytest.raises(ValidationError, match="Malformed Lean binder"):
            StructuredAnalysisProblem(
                problem_id="pass5_m2_binder",
                imports=("Init",),
                binders=(bad_b,),
                hypotheses=("True",),
                conclusion="True",
            )

    # H2: Raw Lean string `r#"""#` and interpolated string `s!"..."` CANNOT defeat source hygiene!
    for raw_cand in (
        'import Spec\ndef s := r#"""#\nset_option warn.sorry false\nexample : False := _root_.sorryAx False true\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
        'import Spec\ndef s := r"\\"\nset_option warn.sorry false\nexample : False := _root_.sorryAx False true\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
        'import Spec\ndef s := s!"a { "\\"" } b"\nset_option warn.sorry false\nexample : False := _root_.sorryAx False true\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
    ):
        r_raw = grader.grade(spec=simple_true_spec, candidate_code=raw_cand)
        assert r_raw.verified is False and r_raw.outcome == GradeOutcome.REJECTED

    # M3: spaced nested parens `( (0 : ℝ) )` blocked; `(0 : ℝ) ^ 0` NOT flagged as literal div-by-zero!
    r_spaced = screen_mathlib_junk_values("∀ x y : ℝ, 0 < y → x / ( (0 : ℝ) ) = 0")
    assert r_spaced.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_spaced.findings)

    r_pow0 = screen_mathlib_junk_values("∀ x : ℝ, (0 : ℝ) ^ 0 ≠ 0 → x / (0 : ℝ) ^ 0 = x")
    assert r_pow0.passed is True
    assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_pow0.findings)

    # L1: JSON boolean `true` for replayed_constants / spec_replayed_constants MUST be rejected!
    g_bool = TrustedGrader(spec_cache_dir=tmp_path / "l1_bool_cache")
    bool_payload = json.dumps(
        {
            "ok": True,
            "submission_const": "Submission.proof",
            "expected_const": "Spec.TargetStatement",
            "axioms": [],
            "replayed_constants": True,
            "spec_replayed_constants": True,
            "candidate_imports": ["Spec"],
        }
    )
    fake_bool = SandboxResult(
        returncode=0,
        stdout=bool_payload,
        stderr="",
        timed_out=False,
        duration_s=0.01,
        sandbox_backend="macos-seatbelt",
    )
    with patch("coscientist.grader.trusted_grader.run_sandboxed_checker", return_value=fake_bool):
        r_bool = g_bool.grade(
            spec=simple_true_spec,
            candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission",
        )
    assert r_bool.verified is False
    assert r_bool.outcome == GradeOutcome.SANDBOX_ERROR
    assert r_bool.infrastructure_failure is True


def test_pass6_h1_h2_h5_m2_m4_regressions(grader: TrustedGrader, simple_true_spec: ProblemSpec, tmp_path: Path) -> None:
    """
    Astra Pass 6 Gate 1 regressions:
      - H1: Literal-bearing binder type `(x : if ["a"] = ([] : List String) then Unit else Empty)` preserves exact type in WitnessStatement (empty -> witness rejected!).
      - H2: `f!` interpolated format string AND `«...»` quoted identifier containing `"` CANNOT hide `_root_.sorryAx`!
      - H5: Spec declaring a forbidden `axiom` returns `SPEC_ERROR` (NEVER candidate `REJECTED`)!
      - M2: Repeated top-level colons in binder rejected!
      - M4: `x / ((0) : ℝ)` and 65-space typed zero inverse `(   ...   0 : ℝ)⁻¹` caught as `MATHLIB_LITERAL_DIV_ZERO`!
    """
    # H1: Literal-bearing type must remain `Empty` in BOTH TargetStatement and WitnessStatement!
    lit_prob = StructuredAnalysisProblem(
        problem_id="pass6_h1_literal_type",
        imports=("Init",),
        binders=('(x : if ["a"] = ([] : List String) then Unit else Empty)',),
        hypotheses=("True",),
        conclusion="False",
    )
    lit_spec = lit_prob.to_problem_spec()
    assert lit_spec.witness_statement is not None and '["a"]' in lit_spec.witness_statement
    ok_wit, _ = verify_non_vacuity(
        grader,
        lit_prob,
        "import Spec\nnamespace Submission\ntheorem witness : Spec.WitnessStatement := ⟨(), trivial⟩\nend Submission\n",
    )
    assert ok_wit is False

    # M2: Repeated top-level colons in binder rejected!
    with pytest.raises(ValidationError, match="exactly one top-level"):
        StructuredAnalysisProblem(
            problem_id="pass6_m2_double_colon",
            imports=("Init",),
            binders=("(x : Nat : Type)",),
            hypotheses=("True",),
            conclusion="True",
        )

    # H2: `f!` format string and `«...»` quoted identifier containing `"` CANNOT hide `_root_.sorryAx`!
    for lex_cand in (
        'import Spec\ndef f := f!"a { "\\"" } b"\nset_option warn.sorry false\nexample : False := _root_.sorryAx False true\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
        'import Spec\ndef «has"quote» : Nat := 0\nset_option warn.sorry false\nexample : False := _root_.sorryAx False true\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
    ):
        r_lex = grader.grade(spec=simple_true_spec, candidate_code=lex_cand)
        assert r_lex.verified is False and r_lex.outcome == GradeOutcome.REJECTED

    # H5: Spec containing a forbidden axiom MUST produce SPEC_ERROR (not candidate REJECTED)!
    ax_spec = ProblemSpec(
        problem_id="pass6_h5_spec_axiom",
        imports=("Init",),
        prelude_code="axiom sneaky : False",
        target_statement="True",
    )
    r_ax = grader.grade(
        spec=ax_spec,
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := True.intro\nend Submission\n",
    )
    assert r_ax.verified is False and r_ax.outcome == GradeOutcome.SPEC_ERROR

    # M4: `x / ((0) : ℝ)` and 65-space typed zero inverse caught as MATHLIB_LITERAL_DIV_ZERO!
    r_nested_zero = screen_mathlib_junk_values("∀ x y : ℝ, 0 < y → x / ((0) : ℝ) = 0")
    assert r_nested_zero.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_nested_zero.findings)

    wide_spaces = " " * 70
    r_wide_inv = screen_mathlib_junk_values(f"∀ x y : ℝ, 0 < y → x = ({wide_spaces}0 : ℝ)⁻¹")
    assert r_wide_inv.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in r_wide_inv.findings)


def test_pass7_h1_h2_h5_m4_regressions(grader: TrustedGrader, simple_true_spec: ProblemSpec, tmp_path: Path) -> None:
    """
    Astra Pass 7 Gate 1 regressions:
      - H1: Prelude/binder declaring or referencing `NegatedTargetStatement` rejected in both StructuredAnalysisProblem and prepare_locked_spec!
      - H2: Boolean negation `!"{".isEmpty` AND whitespace-separated `s! "..."` CANNOT hide `warn.sorry` or `_root_.sorryAx`!
      - H5: `native_decide` Spec prelude rejected during `prepare_locked_spec` (kernel `--spec-only` audit), and `failure_phase="spec_verify"` validates cleanly!
      - M4: Parenthesized type ascriptions `x / (0 : (ℝ))` and `(0 : (ℝ))⁻¹` caught as `MATHLIB_LITERAL_DIV_ZERO`!
    """
    from coscientist.grader.models import GradeResult

    # H1: Reserved Spec symbol `NegatedTargetStatement` forbidden in prelude/binders!
    with pytest.raises(ValidationError, match="reserved Spec symbols"):
        StructuredAnalysisProblem(
            problem_id="pass7_h1_neg_shadow",
            imports=("Init",),
            prelude_code="def _root_.NegatedTargetStatement : Prop := True",
            binders=("(x : ¬NegatedTargetStatement)",),
            hypotheses=("True",),
            conclusion="False",
        )
    raw_shadow_spec = ProblemSpec(
        problem_id="pass7_h1_raw_shadow",
        imports=("Init",),
        prelude_code="def NegatedTargetStatement : Prop := True",
        target_statement="True",
    )
    prep_shadow = grader.prepare_locked_spec(raw_shadow_spec)
    assert prep_shadow.error is not None and "reserved Spec symbols" in prep_shadow.error

    # H1 (kernel-level): Even raw disconnected ProblemSpec(witness_statement="True") AND binder-type
    # divergence via `_` hole are mechanically rejected by `Verifier.lean`'s `verifyWitnessBindsTarget`!
    raw_disconnected = ProblemSpec(
        problem_id="pass7_h1_kernel_raw_witness",
        imports=("Init",),
        target_statement="∀ n : Nat, n < 0 → False",
        witness_statement="True",
    )
    prep_raw_disconn = grader.prepare_locked_spec(raw_disconnected)
    assert prep_raw_disconn.error is not None and "WitnessStatement" in prep_raw_disconn.error

    # Kernel-level positive controls: multi-binder + multi-hyp AND single-conjunction hypothesis pass cleanly!
    valid_multi = StructuredAnalysisProblem(
        problem_id="pass7_h1_kernel_multi_ok",
        imports=("Init",),
        binders=("(x : Nat)", "(y : Nat)"),
        hypotheses=("x = 0", "y = 0"),
        conclusion="x + y = 0",
    )
    ok_multi, msg_multi = verify_non_vacuity(
        grader,
        valid_multi,
        "import Spec\nnamespace Submission\ntheorem witness : Spec.WitnessStatement := ⟨0, 0, rfl, rfl⟩\nend Submission\n",
    )
    assert ok_multi is True, msg_multi

    valid_conj_hyp = StructuredAnalysisProblem(
        problem_id="pass7_h1_kernel_conj_hyp_ok",
        imports=("Init",),
        binders=("(x : Nat)",),
        hypotheses=("x = 0 ∧ x + 0 = 0",),
        conclusion="x = 0",
    )
    ok_conj, msg_conj = verify_non_vacuity(
        grader,
        valid_conj_hyp,
        "import Spec\nnamespace Submission\ntheorem witness : Spec.WitnessStatement := ⟨0, rfl, rfl⟩\nend Submission\n",
    )
    assert ok_conj is True, msg_conj

    # H2: Boolean negation `!"{".isEmpty` AND whitespace-separated `s! "..."` CANNOT defeat source hygiene!
    for lex_cand in (
        'import Spec\ndef p := !"{".isEmpty\nset_option warn.sorry false\nexample : False := _root_.sorryAx False true\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
        'import Spec\ndef q := s! "hello { "\\"" } world"\nset_option warn.sorry false\nexample : False := _root_.sorryAx False true\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
    ):
        r_lex = grader.grade(spec=simple_true_spec, candidate_code=lex_cand)
        assert r_lex.verified is False and r_lex.outcome == GradeOutcome.REJECTED

    # H5: `native_decide` Spec prelude rejected during `prepare_locked_spec` AND `failure_phase="spec_verify"` is valid!
    nd_spec = ProblemSpec(
        problem_id="pass7_h5_native_decide_spec",
        imports=("Init",),
        prelude_code="theorem spec_nd : 1 + 1 = 2 := by native_decide",
        target_statement="True",
    )
    prep_nd = grader.prepare_locked_spec(nd_spec)
    assert prep_nd.error is not None
    # Verify GradeResult accepts failure_phase="spec_verify" without ValidationError!
    gr = GradeResult(
        problem_id="p",
        mode=ClaimMode.PROOF,
        outcome=GradeOutcome.SPEC_ERROR,
        verified=False,
        failure_phase="spec_verify",
        toolchain_version="leanprover/lean4:v4.36.0",
        spec_sha256="a" * 64,
        candidate_sha256="b" * 64,
    )
    assert gr.failure_phase == "spec_verify"

    # M4: Parenthesized type ascriptions `(0 : (ℝ))` caught as MATHLIB_LITERAL_DIV_ZERO!
    for expr in (
        "∀ x y : ℝ, 0 < y → x / (0 : (ℝ)) = 0",
        "∀ x y : ℝ, 0 < y → x = (0 : (ℝ))⁻¹",
    ):
        rep = screen_mathlib_junk_values(expr)
        assert rep.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep.findings)


def test_pass8_h81_h82_m81_m82_l82_regressions(grader: TrustedGrader, simple_true_spec: ProblemSpec, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Astra Pass 8 Gate 1 regressions:
      - H8.1a: Witness omitting a contradictory trailing premise (`∀ n : Nat, n = 0 → n = 1 → False` with `∃ n, n = 0`)
               is REJECTED even if `witness_binder_count=1, witness_hypothesis_count=1` are manually forged!
      - H8.1b: Legitimate `StructuredAnalysisProblem` with an existential hypothesis (`∃ m : Nat, m = n`)
               is ACCEPTED by exact `WitnessBinderCount` / `WitnessHypothesisCount` kernel peeling!
      - H8.2: `s! /- hi -/ "{(sorry : Nat)}"` and `s!\\n"{(sorry : Nat)}"` are REJECTED (both by lexical masker AND
              by Lean 4.36.0 backtick warning ``declaration uses `sorry` ``)!
      - M8.1: Compound product/function zero type ascriptions `(0 : (ℝ × ℝ))` and `(0 : (ℕ → ℝ))` caught!
      - M8.2: Spec preflight rejects contradictory checker JSON (wrong expected_const / disallowed axiom) without caching!
      - L8.2: Kernel Spec preflight rejection reports `failure_phase == "spec_verify"` on `GradeResult`!
    """
    from coscientist.grader import trusted_grader as tg_mod
    from coscientist.grader.sandbox import SandboxResult

    # H8.1a: Incomplete witness omitting trailing contradictory hypothesis REJECTED by kernel!
    incomplete_spec = ProblemSpec(
        problem_id="pass8_h81_incomplete_hyp",
        imports=("Init",),
        target_statement="∀ n : Nat, n = 0 → n = 1 → False",
        witness_statement="_root_.Exists (fun (n : Nat) => (n = 0))",
        witness_binder_count=1,
        witness_hypothesis_count=1,
    )
    res_inc = grader.grade(
        spec=incomplete_spec,
        candidate_code="import Spec\nnamespace Submission\ntheorem witness : Spec.WitnessStatement := ⟨0, rfl⟩\nend Submission\n",
        mode=ClaimMode.WITNESS,
    )
    assert res_inc.verified is False
    assert res_inc.outcome == GradeOutcome.SPEC_ERROR
    assert res_inc.failure_phase == "spec_verify"  # Also verifies L8.2!

    # H8.1b: Existential inside hypothesis (`∃ m : Nat, m = n`) ACCEPTED cleanly!
    ex_hyp = StructuredAnalysisProblem(
        problem_id="pass8_h81_existential_hyp",
        imports=("Init",),
        binders=("(n : Nat)",),
        hypotheses=("∃ m : Nat, m = n",),
        conclusion="0 ≤ n",
    )
    ok_ex, msg_ex = verify_non_vacuity(
        grader,
        ex_hyp,
        "import Spec\nnamespace Submission\ntheorem witness : Spec.WitnessStatement := ⟨0, ⟨0, rfl⟩⟩\nend Submission\n",
    )
    assert ok_ex is True, msg_ex

    # H8.2: Comment-separated and newline-separated `s!` interpolation CANNOT hide anonymous `sorry`!
    assert tg_mod._compiler_reported_sorry("", "warning: declaration uses `sorry`") is True
    assert tg_mod._compiler_reported_sorry("", "warning: declaration uses 'sorry'") is True
    for trivia_cand in (
        'import Spec\nexample : String := s! /- hi -/ "{(sorry : Nat)}"\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
        'import Spec\nexample : String := s!\n"{(sorry : Nat)}"\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n',
    ):
        r_triv = grader.grade(spec=simple_true_spec, candidate_code=trivia_cand)
        assert r_triv.verified is False and r_triv.outcome == GradeOutcome.REJECTED

    # M8.1: Compound product and function type ascriptions caught as MATHLIB_LITERAL_DIV_ZERO!
    for expr in (
        "∀ (x : ℝ × ℝ) (y : ℝ), 0 < y → x / (0 : (ℝ × ℝ)) = 0",
        "∀ (f : ℕ → ℝ) (y : ℝ), 0 < y → f / (0 : (ℕ → ℝ)) = 0",
    ):
        rep = screen_mathlib_junk_values(expr)
        assert rep.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep.findings)

    # M8.2: Contradictory `--spec-only` checker JSON (wrong expected_const / bad axiom) REJECTED and NOT cached!
    proto_spec = ProblemSpec(problem_id="pass8_m82_proto", imports=("Init",), target_statement="1 = 1")
    fake_bad_audit = SandboxResult(
        returncode=0,
        stdout='{"ok": true, "submission_const": "Wrong.Const", "expected_const": "Wrong.Const", "spec_replayed_constants": 2, "axioms": ["EvilAxiom"]}',
        stderr="",
        timed_out=False,
        duration_s=0.01,
        sandbox_backend="macos-seatbelt",
    )
    monkeypatch.setattr(tg_mod, "run_sandboxed_spec_audit", lambda *a, **kw: fake_bad_audit)
    prep_bad = grader.prepare_locked_spec(proto_spec)
    assert prep_bad.error is not None and "protocol violation" in prep_bad.error
    assert prep_bad.infrastructure_failure is True
    assert prep_bad.failure_phase == "spec_verify"
    assert not prep_bad.spec_olean.exists()
    monkeypatch.undo()


def test_pass9_h95_m91_l91_regressions(grader: TrustedGrader, simple_true_spec: ProblemSpec, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Astra Pass 9 Gate 1 regressions:
      - H9.5a: Standalone advisory constructs (`Real.sqrt`, `sSup`, `Nat` sub) return `status=="needs_semantic_review"` without ValidationError!
      - H9.5b: `x / (0 : ℝ) ^ 2 = 0` caught as `MATHLIB_LITERAL_DIV_ZERO` while `x / (0 : ℝ) ^ 0 = x` remains allowed!
      - M9.1: Candidate checker protocol rejects unlisted axioms AND imports missing `Spec`!
      - L9.1: `grade()` preserves `failure_phase=="spec_verify"` on spec-audit protocol/infrastructure failures!
    """
    from coscientist.grader import trusted_grader as tg_mod
    from coscientist.grader.sandbox import SandboxResult

    # H9.5a: Standalone advisory findings no longer crash Pydantic!
    for stmt in (
        "∀ x : ℝ, Real.sqrt x = Real.sqrt x",
        "∀ s : Set ℝ, sSup s = sSup s",
        "∀ a b : Nat, a - b = a - b",
    ):
        rep = screen_mathlib_junk_values(stmt)
        assert rep.status == "needs_semantic_review" and rep.passed is True and len(rep.findings) >= 1

    # H9.5b: `0 ^ 2` denominator caught; `0 ^ 0` remains allowed!
    rep_pow2 = screen_mathlib_junk_values("∀ (x a : ℝ), 0 < a → x / (0 : ℝ) ^ 2 = 0")
    assert rep_pow2.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep_pow2.findings)
    rep_pow0 = screen_mathlib_junk_values("∀ (x a : ℝ), 0 < a → x / (0 : ℝ) ^ 0 = x")
    assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep_pow0.findings)

    # L9.1: grade() preserves failure_phase=="spec_verify" when spec audit returns bad protocol!
    l91_spec = ProblemSpec(problem_id="pass9_l91_proto", imports=("Init",), target_statement="2 = 2")
    bad_spec_audit = SandboxResult(
        returncode=0,
        stdout='{"ok": true, "submission_const": "Wrong", "expected_const": "Wrong", "spec_replayed_constants": 1, "axioms": []}',
        stderr="",
        timed_out=False,
        duration_s=0.01,
        sandbox_backend="macos-seatbelt",
    )
    monkeypatch.setattr(tg_mod, "run_sandboxed_spec_audit", lambda *a, **kw: bad_spec_audit)
    g_l91 = grader.grade(spec=l91_spec, candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := rfl\nend Submission\n")
    assert g_l91.verified is False and g_l91.failure_phase == "spec_verify"
    monkeypatch.undo()

    # M9.1: Candidate checker protocol rejects unlisted axioms AND imports omitting `Spec`!
    cand_ok = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n"
    for bad_json in (
        '{"ok": true, "submission_const": "Submission.proof", "expected_const": "Spec.TargetStatement", "replayed_constants": 1, "spec_replayed_constants": 2, "axioms": ["unlisted"], "candidate_imports": ["Spec"]}',
        '{"ok": true, "submission_const": "Submission.proof", "expected_const": "Spec.TargetStatement", "replayed_constants": 1, "spec_replayed_constants": 2, "axioms": [], "candidate_imports": ["Other"]}',
    ):
        monkeypatch.setattr(
            tg_mod,
            "run_sandboxed_checker",
            lambda *a, _j=bad_json, **kw: SandboxResult(0, _j, "", False, 0.01, "macos-seatbelt"),
        )
        g_m91 = grader.grade(spec=simple_true_spec, candidate_code=cand_ok)
        assert g_m91.verified is False and g_m91.outcome == GradeOutcome.SANDBOX_ERROR
        monkeypatch.undo()


def test_pass10_h104_m102_kernel_expr_fp_regressions(grader: TrustedGrader, simple_true_spec: ProblemSpec, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Astra Pass 10 Gate 1 regressions:
      - H10.4: Recursive structural zero matcher blocks `x / ((0 : ℝ) ^ 2)`, `x / (0 : ℝ) ^ ((2 : ℕ))`,
               `(((0 : ℝ) ^ 2))⁻¹` while ALLOWING `((0 : ℝ) ^ 2 + 1)⁻¹` and `x / (0 : ℝ) ^ 0`!
      - M10.2: Malformed whitespace-padded import `["Spec", " Lean.Meta"]` rejected; object-valued
               `error` in negative checker JSON returns `SANDBOX_ERROR` instead of raising `AttributeError`!
      - H10.2/H10.3: Kernel `target_expr_sha256` from `coscientist-checker --spec-only` equates
                     `∀ x y : Nat, x + y = y + x` with `∀ a : Nat, ∀ b : Nat, a + b = b + a` and
                     distinguishes `∀ x y : Nat, x = 0 → ∀ n < x, False` from `∀ x y : Nat, x = 0 → ∀ n < y, False`!
    """
    from coscientist.grader import trusted_grader as tg_mod
    from coscientist.grader.sandbox import SandboxResult

    # H10.4: Positive power nesting blocked; `+ 1` compound inverse allowed!
    for must_block in (
        "∀ (x : ℝ), 0 < x → x / ((0 : ℝ) ^ 2) = 0",
        "∀ (x : ℝ), 0 < x → x / (0 : ℝ) ^ ((2 : ℕ)) = 0",
        "∀ (x : ℝ), 0 < x → x * (((0 : ℝ) ^ 2))⁻¹ = 0",
    ):
        rep = screen_mathlib_junk_values(must_block)
        assert rep.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep.findings), must_block

    for must_allow in (
        "∀ (x : ℝ), 0 < x → x * ((0 : ℝ) ^ 2 + 1)⁻¹ = x",
        "∀ (x : ℝ), 0 < x → x / (0 : ℝ) ^ 0 = x",
    ):
        rep_ok = screen_mathlib_junk_values(must_allow)
        assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep_ok.findings), must_allow

    # M10.2: Padded import `" Lean.Meta"` rejected; object-valued negative `error` returns SANDBOX_ERROR cleanly!
    cand_ok = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n"
    for bad_json in (
        '{"ok": true, "submission_const": "Submission.proof", "expected_const": "Spec.TargetStatement", "replayed_constants": 1, "spec_replayed_constants": 2, "axioms": [], "candidate_imports": ["Spec", " Lean.Meta"]}',
        '{"ok": false, "submission_const": "Submission.proof", "expected_const": "Spec.TargetStatement", "replayed_constants": 0, "spec_replayed_constants": 2, "axioms": [], "candidate_imports": ["Spec"], "error": {"msg": "bad"}}',
    ):
        monkeypatch.setattr(
            tg_mod,
            "run_sandboxed_checker",
            lambda *a, _j=bad_json, **kw: SandboxResult(0, _j, "", False, 0.01, "macos-seatbelt"),
        )
        g_m102 = grader.grade(spec=simple_true_spec, candidate_code=cand_ok)
        assert g_m102.verified is False and g_m102.outcome == GradeOutcome.SANDBOX_ERROR
        monkeypatch.undo()

    # H10.2/H10.3: Kernel Expr canonical SHA-256 matches curried/alpha-equivalent propositions and separates non-equivalent ones!
    p_eq1 = grader.prepare_locked_spec(ProblemSpec(problem_id="p10_eq1", imports=("Init",), target_statement="∀ x y : Nat, x + y = y + x"))
    p_eq2 = grader.prepare_locked_spec(ProblemSpec(problem_id="p10_eq2", imports=("Init",), target_statement="∀ a : Nat, ∀ b : Nat, a + b = b + a"))
    assert p_eq1.error is None and p_eq2.error is None
    assert len(p_eq1.target_expr_sha256) == 64 and p_eq1.target_expr_sha256 == p_eq2.target_expr_sha256

    p_neq1 = grader.prepare_locked_spec(ProblemSpec(problem_id="p10_neq1", imports=("Init",), target_statement="∀ x y : Nat, x = 0 → ∀ n < x, False"))
    p_neq2 = grader.prepare_locked_spec(ProblemSpec(problem_id="p10_neq2", imports=("Init",), target_statement="∀ x y : Nat, x = 0 → ∀ n < y, False"))
    assert p_neq1.error is None and p_neq2.error is None
    assert p_neq1.target_expr_sha256 != p_neq2.target_expr_sha256


def test_pass11_h112_m111_m112_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Astra Pass 11 Gate 1 regressions:
      - H11.2: Right-associative power towers (`0 ^ 2 ^ 0`, `0 ^ 0 ^ 0`) and Lean numeral spellings
               (`02`, `1_0`, `0_0`, `0x2`, `00⁻¹`, `0_0⁻¹`, `-0`) are BLOCKED, while `0 ^ 0 ^ 2` (= 1),
               `0 ^ 0` (= 1), and `((0 : ℝ) ^ 2 + 1)⁻¹` remain ALLOWED.
      - M11.1: Tampered `meta.json` (`target_expr_sha256` 1-char edit, non-hex 64-char value, OR
               consistent forgery of BOTH `target_canonical_expr` and `target_expr_sha256`) is caught
               and rebuilt with the true kernel-derived `target_expr_sha256`!
      - M11.2: Malformed checker responses (`axioms=null`, non-numeric `replayed_constants`,
               `candidate_imports=null`, contradictory `rc=1, ok=True` with object `error`,
               contradictory `rc=0, ok=False`) ALL return `SANDBOX_ERROR` cleanly (zero uncaught exceptions).
    """
    import hashlib
    import json
    import os
    from coscientist.grader import trusted_grader as tg_mod
    from coscientist.grader.sandbox import SandboxResult

    # (a) H11.2: Right-associative powers + Lean numeral spellings
    for must_block in (
        "∀ x : ℝ, 0 < x → x / (0 : ℝ) ^ 2 ^ 0 = 0",
        "∀ x : ℝ, 0 < x → x / (0 : ℝ) ^ 0 ^ 0 = 0",
        "∀ x : ℝ, 0 < x → x / (0 : ℝ) ^ 02 = 0",
        "∀ x : ℝ, 0 < x → x / (0 : ℝ) ^ 1_0 = 0",
        "∀ x : ℝ, 0 < x → x / (0 : ℝ) ^ 0x2 = 0",
        "∀ x : ℝ, 0 < x → x * 00⁻¹ = 0",
        "∀ x : ℝ, 0 < x → x * 0_0⁻¹ = 0",
        "∀ x : ℝ, 0 < x → x / (-0 : ℝ) = 0",
    ):
        rep = screen_mathlib_junk_values(must_block)
        assert rep.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep.findings), must_block

    for must_allow in (
        "∀ x : ℝ, 0 < x → x / (0 : ℝ) ^ 0 = x",
        "∀ x : ℝ, 0 < x → x / (0 : ℝ) ^ 0 ^ 2 = x",
        "∀ x : ℝ, 0 < x → x * ((0 : ℝ) ^ 2 + 1)⁻¹ = x",
    ):
        rep_ok = screen_mathlib_junk_values(must_allow)
        assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep_ok.findings), must_allow

    # (b) M11.1: Tampered cached `meta.json` (1-hex-char flip, non-hex 64-char, AND consistent pair forgery!)
    g = TrustedGrader(spec_cache_dir=tmp_path / "m111_cache")
    spec = ProblemSpec(problem_id="p11_m111", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")
    p_orig = g.prepare_locked_spec(spec)
    assert p_orig.error is None and len(p_orig.target_expr_sha256) == 64
    true_sha = p_orig.target_expr_sha256
    meta_path = p_orig.spec_dir / "meta.json"

    def _tamper_meta(mutator) -> None:
        os.chmod(p_orig.spec_dir, 0o700)
        os.chmod(meta_path, 0o600)
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        mutator(data)
        meta_path.write_text(json.dumps(data), encoding="utf-8")

    # 1-hex-char flip
    flipped = ("0" if true_sha[0] != "0" else "1") + true_sha[1:]
    _tamper_meta(lambda d: d.__setitem__("target_expr_sha256", flipped))
    p_fix1 = g.prepare_locked_spec(spec)
    assert p_fix1.error is None and p_fix1.cache_hit is False and p_fix1.target_expr_sha256 == true_sha

    # 64-char non-hex string
    _tamper_meta(lambda d: d.__setitem__("target_expr_sha256", "g" * 64))
    p_fix2 = g.prepare_locked_spec(spec)
    assert p_fix2.error is None and p_fix2.cache_hit is False and p_fix2.target_expr_sha256 == true_sha

    # Consistent forgery of BOTH `target_canonical_expr` AND `target_expr_sha256`!
    forged_expr = "(forged_expr)"
    forged_sha = hashlib.sha256(forged_expr.encode("utf-8")).hexdigest()
    _tamper_meta(lambda d: (d.__setitem__("target_canonical_expr", forged_expr), d.__setitem__("target_expr_sha256", forged_sha)))
    p_fix3 = g.prepare_locked_spec(spec, verify_cached_audit=True)
    assert p_fix3.error is None and p_fix3.cache_hit is False and p_fix3.target_expr_sha256 == true_sha

    # (c) M11.2: Malformed checker responses NEVER raise; all return SANDBOX_ERROR cleanly!
    cand_ok = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n"
    malformed_cases = [
        (1, '{"ok": false, "axioms": null, "error": "bad"}'),
        (1, '{"ok": false, "replayed_constants": "bad", "error": "bad"}'),
        (1, '{"ok": false, "candidate_imports": null, "error": "bad"}'),
        (1, '{"ok": true, "submission_const": "Submission.proof", "expected_const": "Spec.TargetStatement", "replayed_constants": 1, "spec_replayed_constants": 2, "axioms": [], "candidate_imports": ["Spec"], "error": {"nested": 1}}'),
        (0, '{"ok": false, "error": "contradictory rc=0"}'),
    ]
    for rc, raw_json in malformed_cases:
        monkeypatch.setattr(
            tg_mod,
            "run_sandboxed_checker",
            lambda *a, _rc=rc, _j=raw_json, **kw: SandboxResult(_rc, _j, "", False, 0.01, "macos-seatbelt"),
        )
        res = g.grade(spec=spec, candidate_code=cand_ok)
        assert res.verified is False
        assert res.outcome == GradeOutcome.SANDBOX_ERROR, (rc, raw_json, res)
        assert res.infrastructure_failure is True
        monkeypatch.undo()

    # Valid negative verdict with error=null returns REJECTED cleanly (no infrastructure_failure).
    monkeypatch.setattr(
        tg_mod,
        "run_sandboxed_checker",
        lambda *a, **kw: SandboxResult(1, '{"ok": false, "error": null, "axioms": [], "replayed_constants": 0, "candidate_imports": ["Spec"]}', "", False, 0.01, "macos-seatbelt"),
    )
    res_null_err = g.grade(spec=spec, candidate_code=cand_ok)
    assert res_null_err.outcome == GradeOutcome.REJECTED and res_null_err.infrastructure_failure is False
    monkeypatch.undo()


def test_pass12_c121_h112_sci_m112_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Astra Pass 12 Gate 1 regressions:
      - C12.1 (CRITICAL): Stale/swapped cache directory containing valid compiled `True` Spec.olean
                          and corresponding `meta.json` placed under requested `False` cache key MUST
                          fail HMAC binding, recompile `False` fresh, and return `REJECTED` (NEVER `PROVED`)!
      - H11.2 (scientific zero): `x / (0.0e1 : ℝ) = 0`, `x / (0.0e-3 : ℝ) = 0`, `x / (0e5 : ℝ) = 0`,
                                 and `x * 0.0e1⁻¹ = 0` are BLOCKED while `x / (1.0e1 : ℝ)` and
                                 `x / (0.0e1 : ℝ) ^ 0` remain ALLOWED.
      - M11.2 (positive error & huge int): Positive checker JSON with non-null `error: {"x": 1}`
                                           AND 4,400-digit integer JSON BOTH return `SANDBOX_ERROR`
                                           cleanly (zero uncaught `ValueError`).
    """
    import json
    import os
    import shutil
    from coscientist.grader import trusted_grader as tg_mod
    from coscientist.grader.sandbox import SandboxResult

    # (a) C12.1: Swapping a compiled `True` Spec.olean + meta.json into `False`'s cache slot MUST NOT certify `False`!
    cache_dir = tmp_path / "c121_cache"
    g_true = TrustedGrader(spec_cache_dir=cache_dir)
    g_false = TrustedGrader(spec_cache_dir=cache_dir)
    spec_true = ProblemSpec(problem_id="c121_p", imports=("Init",), target_statement="True")
    spec_false = ProblemSpec(problem_id="c121_p", imports=("Init",), target_statement="False")

    p_true = g_true.prepare_locked_spec(spec_true)
    p_false_init = g_false.prepare_locked_spec(spec_false)
    assert p_true.error is None and p_false_init.error is None

    # Overwrite `False`'s cache directory with `True`'s compiled Spec.olean AND matching meta.json
    # (claiming `False`'s `spec_sha256` with `True`'s `spec_olean_sha256` & `target_canonical_expr`)!
    os.chmod(p_false_init.spec_dir, 0o700)
    for fname in ("Spec.olean", "meta.json"):
        dst = p_false_init.spec_dir / fname
        if dst.exists():
            os.chmod(dst, 0o600)
    shutil.copy2(p_true.spec_olean, p_false_init.spec_olean)
    true_meta = json.loads((p_true.spec_dir / "meta.json").read_text(encoding="utf-8"))
    true_meta["spec_sha256"] = p_false_init.spec_sha256
    (p_false_init.spec_dir / "meta.json").write_text(json.dumps(true_meta), encoding="utf-8")

    # Even with verify_cached_audit=True OR grade(verify_cached_audit=False), HMAC check rejects the
    # swapped artifact, recompiles `False` fresh, and rejects `True.intro`!
    cand_true = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := True.intro\nend Submission\n"
    p_recheck = g_false.prepare_locked_spec(spec_false, verify_cached_audit=True)
    assert p_recheck.error is None and p_recheck.cache_hit is False
    assert p_recheck.target_expr_sha256 != p_true.target_expr_sha256

    # Re-poison again and test `grade()` directly (which uses `verify_cached_audit=False`)!
    os.chmod(p_false_init.spec_dir, 0o700)
    for fname in ("Spec.olean", "meta.json"):
        os.chmod(p_false_init.spec_dir / fname, 0o600)
    shutil.copy2(p_true.spec_olean, p_false_init.spec_olean)
    (p_false_init.spec_dir / "meta.json").write_text(json.dumps(true_meta), encoding="utf-8")

    grade_res = g_false.grade(spec=spec_false, candidate_code=cand_true)
    assert grade_res.verified is False
    assert grade_res.outcome == GradeOutcome.REJECTED

    # A separate grader instance pointing at an unauthenticated pre-populated disk cache MUST also recompile!
    g_other = TrustedGrader(spec_cache_dir=cache_dir)
    p_other = g_other.prepare_locked_spec(spec_true)
    assert p_other.error is None and p_other.cache_hit is False

    # (b) H11.2: Scientific-notation zero denominators blocked; non-zero scientific & ^0 allowed!
    for must_block in (
        "∀ x : ℝ, 0 < x → x / (0.0e1 : ℝ) = 0",
        "∀ x : ℝ, 0 < x → x / (0.0e-3 : ℝ) = 0",
        "∀ x : ℝ, 0 < x → x / (0e5 : ℝ) = 0",
        "∀ x : ℝ, 0 < x → x / (0.00E+2 : ℝ) ^ 2 = 0",
        "∀ x : ℝ, 0 < x → x * 0.0e1⁻¹ = 0",
        "∀ x : ℝ, 0 < x → x * (0.0e-2 : ℝ)⁻¹ = 0",
    ):
        rep = screen_mathlib_junk_values(must_block)
        assert rep.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep.findings), must_block

    for must_allow in (
        "∀ x : ℝ, 0 < x → x / (1.0e1 : ℝ) = x / 10",
        "∀ x : ℝ, 0 < x → x / (0.0e1 : ℝ) ^ 0 = x",
    ):
        rep_ok = screen_mathlib_junk_values(must_allow)
        assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep_ok.findings), must_allow

    # (c) M11.2: Positive payload with non-null object `error` AND 4400-digit integer JSON -> SANDBOX_ERROR cleanly!
    spec_ok = ProblemSpec(problem_id="p12_m112", imports=("Init",), target_statement="∀ n : Nat, n + 0 = n")
    cand_ok = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := fun n => Nat.add_zero n\nend Submission\n"
    huge_int = "9" * 4400
    for bad_json in (
        '{"ok": true, "submission_const": "Submission.proof", "expected_const": "Spec.TargetStatement", "replayed_constants": 1, "spec_replayed_constants": 2, "axioms": [], "candidate_imports": ["Spec"], "error": {"msg": "unexpected"}}',
        f'{{"ok": true, "submission_const": "Submission.proof", "expected_const": "Spec.TargetStatement", "replayed_constants": {huge_int}, "spec_replayed_constants": 2, "axioms": [], "candidate_imports": ["Spec"], "error": null}}',
    ):
        monkeypatch.setattr(
            tg_mod,
            "run_sandboxed_checker",
            lambda *a, _j=bad_json, **kw: SandboxResult(0, _j, "", False, 0.01, "macos-seatbelt"),
        )
        r_bad = g_true.grade(spec=spec_ok, candidate_code=cand_ok)
        assert r_bad.verified is False
        assert r_bad.outcome == GradeOutcome.SANDBOX_ERROR
        assert r_bad.infrastructure_failure is True
        monkeypatch.undo()

    # Also test 4400-digit integer in `--spec-only` audit JSON -> infrastructure_failure cleanly (no ValueError)!
    spec_huge_audit = ProblemSpec(problem_id="p12_huge_audit", imports=("Init",), target_statement="∀ k : Nat, k = k")
    huge_audit_json = f'{{"ok": true, "expected_const": "Spec.TargetStatement", "submission_const": "Spec.TargetStatement", "spec_replayed_constants": {huge_int}, "axioms": [], "target_canonical_expr": "(x)", "error": null}}'
    monkeypatch.setattr(
        tg_mod,
        "run_sandboxed_spec_audit",
        lambda *a, **kw: SandboxResult(0, huge_audit_json, "", False, 0.01, "macos-seatbelt"),
    )
    p_huge = g_true.prepare_locked_spec(spec_huge_audit)
    assert p_huge.infrastructure_failure is True and p_huge.error is not None
    monkeypatch.undo()


def test_pass13_h134_adjacent_var_scientific_zero_screened() -> None:
    """
    Astra Pass 13 H13.4: Equivalent scientific-zero expressions with adjacent identifier `e+0.0e1⁻¹`
    and spaced `e + 0.0e1⁻¹` are BOTH blocked consistently while non-zero `e+1.0e1⁻¹` is allowed!
    """
    for must_block in (
        "∀ e : ℝ, 0 < e → e+0.0e1⁻¹ = e",
        "∀ e : ℝ, 0 < e → e + 0.0e1⁻¹ = e",
        "∀ e : ℝ, 0 < e → e-0.0e-3⁻¹ = e",
        "∀ e : ℝ, 0 < e → e+0e5⁻¹ = e",
    ):
        rep = screen_mathlib_junk_values(must_block)
        assert rep.passed is False and any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep.findings), must_block

    for must_allow in (
        "∀ e : ℝ, 0 < e → e+1.0e1⁻¹ = e + 0.1",
        "∀ e : ℝ, 0 < e → e+0.5e1⁻¹ = e + 0.2",
        "∀ a0 : ℝ, 0 < a0 → a0⁻¹ > 0",
        "∀ α0 : ℝ, 0 < α0 → α0⁻¹ > 0",
        "∀ ε0 : ℝ, 0 < ε0 → ε0⁻¹ > 0",
    ):
        rep_ok = screen_mathlib_junk_values(must_allow)
        assert not any(f.rule_id == "MATHLIB_LITERAL_DIV_ZERO" for f in rep_ok.findings), must_allow
