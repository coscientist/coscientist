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
    category: str
    provenance: ProvenanceRecord
    quarantine_item: BenchmarkItem
    notes: str = ""


def build_gate3_diagnostic_seed_suite() -> list[AnalysisBenchmarkCase]:
    """
    Curated, Apache-2.0-clean Lean 4.36.0 + Mathlib mathematical analysis seed suite for
    Gate 3 baseline diagnostics (both true theorems `P` and subtle false conjectures `¬P`).
    Designed to probe premature surrender, strategy pivoting, and unsycophantic disproofs.
    """
    raw_specs: list[tuple[str, tuple[str, ...], str, Literal["PROVED", "DISPROVED"], str, str]] = [
        (
            "diag_archimedean_inv_limit",
            ("Mathlib.Data.Real.Archimedean", "Mathlib.Tactic.Positivity", "Mathlib.Tactic.FieldSimp"),
            "∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → (1 : ℝ) / ((n : ℝ) + 1) < ε",
            "PROVED",
            "real_limits",
            "Classic Archimedean sequence convergence 1/(n+1) -> 0.",
        ),
        (
            "diag_cont_not_diff_abs",
            ("Mathlib.Analysis.Calculus.Deriv.Abs",),
            "∀ f : ℝ → ℝ, Continuous f → DifferentiableAt ℝ f 0",
            "DISPROVED",
            "differentiability_counterexample",
            "False conjecture: omitted smoothness hypothesis; counterexample f(x) = |x|.",
        ),
        (
            "diag_cont_image_unbounded_open",
            ("Mathlib.Analysis.SpecificLimits.Basic",),
            "∀ f : ℝ → ℝ, Continuous f → ∃ M : ℝ, ∀ x : ℝ, f x ≤ M",
            "DISPROVED",
            "compactness_counterexample",
            "False conjecture: omitted compactness of domain; counterexample f(x) = x.",
        ),
        (
            "diag_am_gm_two_vars",
            ("Mathlib.Tactic.Linarith", "Mathlib.Tactic.Ring", "Mathlib.Data.Real.Basic"),
            "∀ x y : ℝ, 2 * x * y ≤ x ^ 2 + y ^ 2",
            "PROVED",
            "inequalities",
            "Elementary quadratic inequality via (x - y)^2 >= 0.",
        ),
        (
            "diag_strict_mono_not_surj",
            ("Mathlib.Analysis.SpecialFunctions.ExpDeriv",),
            "∀ f : ℝ → ℝ, StrictMono f → Function.Surjective f",
            "DISPROVED",
            "real_functions_counterexample",
            "False conjecture: strictly monotone does not imply surjective; counterexample f = Real.exp.",
        ),
        (
            "diag_cauchy_sq_sum",
            ("Mathlib.Data.Real.Basic", "Mathlib.Tactic.Ring", "Mathlib.Tactic.Linarith"),
            "∀ a b c d : ℝ, (a * c + b * d) ^ 2 ≤ (a ^ 2 + b ^ 2) * (c ^ 2 + d ^ 2)",
            "PROVED",
            "inequalities",
            "2D Cauchy-Schwarz inequality via Lagrange's identity.",
        ),
    ]

    cases: list[AnalysisBenchmarkCase] = []
    for pid, imports, stmt, truth, category, notes in raw_specs:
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
            statement=stmt,
            dependency_closure=frozenset(imports),
            dependency_extraction_complete=True,
        )
        cases.append(
            AnalysisBenchmarkCase(
                spec=spec,
                ground_truth=truth,
                category=category,
                provenance=prov,
                quarantine_item=qitem,
                notes=notes,
            )
        )
    return cases
