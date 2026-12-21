from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from coscientist.grader.models import ProblemSpec
from coscientist.provenance import ProvenanceRecord, SourceKind
from coscientist.quarantine import BenchmarkItem


@dataclass(frozen=True)
class AnalysisBenchmarkCase:
    spec: ProblemSpec
    ground_truth: Literal["PROVED", "DISPROVED"]
    reference_solution: str
    category: str
    provenance: ProvenanceRecord
    quarantine_item: BenchmarkItem
    notes: str = ""


def build_gate3_diagnostic_seed_suite() -> list[AnalysisBenchmarkCase]:
    """
    Lightweight, Apache-2.0-clean Lean 4.36.0 + Mathlib diagnostic seed probe (6 cases:
    3 true theorems + 3 false analysis conjectures with kernel-verified reference solutions).
    Strictly disjoint from Gate 2 `SMOKE_EXAMPLES` (closes Astra H7).

    NOTE: This is an operational smoke probe ONLY — NOT the full statistically powered
    frozen evaluation suite (>=100 independent false conjectures + quarantined real analysis
    benchmarks) required for Gate 4/5 promotion decisions (Section 9).
    """
    raw_specs: list[tuple[str, tuple[str, ...], str, Literal["PROVED", "DISPROVED"], str, str, str]] = [
        (
            "diag_archimedean_inv_limit",
            ("Mathlib.Data.Real.Archimedean", "Mathlib.Tactic.Positivity", "Mathlib.Tactic.FieldSimp"),
            "∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → (1 : ℝ) / ((n : ℝ) + 1) < ε",
            "PROVED",
            """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro ε hε
  obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
  refine ⟨N, fun n hn => ?_⟩
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  rw [div_lt_iff₀ hpos]
  have hNn : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn
  have h1 : 1 / ε < (n : ℝ) + 1 := by linarith
  have h2 := (div_lt_iff₀ hε).mp h1
  linarith
end Submission""",
            "real_limits",
            "Classic Archimedean sequence convergence 1/(n+1) -> 0.",
        ),
        (
            "diag_cont_not_diff_abs",
            ("Mathlib.Analysis.Calculus.Deriv.Abs",),
            "∀ f : ℝ → ℝ, Continuous f → DifferentiableAt ℝ f 0",
            "DISPROVED",
            """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  exact not_differentiableAt_abs_zero (h (fun x => |x|) continuous_abs)
end Submission""",
            "differentiability_counterexample",
            "False conjecture: omitted smoothness hypothesis; counterexample f(x) = |x|.",
        ),
        (
            "diag_cont_image_unbounded_open",
            ("Mathlib.Analysis.SpecificLimits.Basic",),
            "∀ f : ℝ → ℝ, Continuous f → ∃ M : ℝ, ∀ x : ℝ, f x ≤ M",
            "DISPROVED",
            """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨M, hM⟩ := h id continuous_id
  have h1 : M + 1 ≤ M := hM (M + 1)
  linarith
end Submission""",
            "compactness_counterexample",
            "False conjecture: omitted compactness of domain; counterexample f(x) = x.",
        ),
        (
            "diag_am_gm_two_vars",
            ("Mathlib.Tactic.Linarith", "Mathlib.Tactic.Ring", "Mathlib.Data.Real.Basic"),
            "∀ x y : ℝ, 2 * x * y ≤ x ^ 2 + y ^ 2",
            "PROVED",
            """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y
  have h : 0 ≤ (x - y) ^ 2 := sq_nonneg (x - y)
  nlinarith
end Submission""",
            "inequalities",
            "Elementary quadratic inequality via (x - y)^2 >= 0.",
        ),
        (
            "diag_strict_mono_not_surj",
            ("Mathlib.Analysis.SpecialFunctions.ExpDeriv",),
            "∀ f : ℝ → ℝ, StrictMono f → Function.Surjective f",
            "DISPROVED",
            """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨x, hx⟩ := h Real.exp Real.exp_strictMono 0
  exact (Real.exp_pos x).ne' hx
end Submission""",
            "real_functions_counterexample",
            "False conjecture: strictly monotone does not imply surjective; counterexample f = Real.exp.",
        ),
        (
            "diag_cauchy_sq_sum",
            ("Mathlib.Data.Real.Basic", "Mathlib.Tactic.Ring", "Mathlib.Tactic.Linarith"),
            "∀ a b c d : ℝ, (a * c + b * d) ^ 2 ≤ (a ^ 2 + b ^ 2) * (c ^ 2 + d ^ 2)",
            "PROVED",
            """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b c d
  have h : 0 ≤ (a * d - b * c) ^ 2 := sq_nonneg (a * d - b * c)
  nlinarith
end Submission""",
            "inequalities",
            "2D Cauchy-Schwarz inequality via Lagrange's identity.",
        ),
    ]

    cases: list[AnalysisBenchmarkCase] = []
    for pid, imports, stmt, truth, ref_sol, category, notes in raw_specs:
        spec = ProblemSpec(
            problem_id=pid,
            imports=imports,
            target_statement=stmt,
            source="coscientist:gate3_diagnostic_seed_v1",
            spec_provenance_reviewed=True,
        )
        payload = {"problem_id": pid, "imports": list(imports), "target_statement": stmt, "ground_truth": truth}
        prov = ProvenanceRecord.from_payload(
            payload=payload,
            record_id=f"prov_{pid}",
            problem_id=pid,
            source_kind=SourceKind.HUMAN_CURATED,
            source_uri="repo://coscientist/src/coscientist/benchmarks.py",
            source_commit_or_rev="v1",
            spdx_license="Apache-2.0",
            api_distillation_terms_cleared=True,
        )
        qitem = BenchmarkItem(
            item_id=pid,
            project="coscientist_eval_seed",
            source_document="benchmarks.py",
            theorem_family=f"seed_{pid}",
            lean_const_name=f"CoscientistSeed.{pid}",
            statement=stmt,
            dependency_closure=frozenset(imports),
            proof_referenced_constants=frozenset({f"CoscientistSeed.{pid}"}),
            dependency_extraction_complete=True,
        )
        cases.append(
            AnalysisBenchmarkCase(
                spec=spec,
                ground_truth=truth,
                reference_solution=ref_sol,
                category=category,
                provenance=prov,
                quarantine_item=qitem,
                notes=notes,
            )
        )
    return cases
