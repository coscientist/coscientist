#!/usr/bin/env python3
"""
Add ~30 diverse, classic Real Analysis FALSE conjectures (DISPROVED counterexamples)
to `data/train_analysis_v2.jsonl` — strictly disjoint from frozen `data/eval_analysis_v1.jsonl`
(verified by `TrustedGrader` + `DependencyAwareQuarantine`), covering every classic counterexample
archetype in undergraduate & graduate Real Analysis!
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.quarantine import BenchmarkItem, DependencyAwareQuarantine


NEW_TRAIN_FALSE_CONJECTURES: list[dict[str, Any]] = [
    {
        "problem_id": "false_train_v2_cont_unif_cont_on_R",
        "family": "train_v2_cont_not_unif_cont_sq",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |f x - f y| < ε",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨δ, hδ, hunif⟩ := h (fun x : ℝ => x ^ 2) (continuous_pow 2) 1 zero_lt_one
  let x : ℝ := 1 / δ + 1
  let y : ℝ := x + δ / 2
  have hxy : |x - y| < δ := by
    have hEq : x - y = -(δ / 2) := by dsimp [y]; ring
    rw [hEq, abs_neg, abs_of_pos (by linarith)]
    linarith
  have hfx := hunif x y hxy
  have hdiff : x ^ 2 - y ^ 2 = -(δ * x + δ ^ 2 / 4) := by dsimp [y]; ring
  rw [hdiff, abs_neg] at hfx
  have hpos : 0 < δ * x + δ ^ 2 / 4 := by
    dsimp [x]
    have hdx : δ * (1 / δ + 1) = 1 + δ := by field_simp
    nlinarith
  rw [abs_of_pos hpos] at hfx
  have hdx : δ * x = 1 + δ := by dsimp [x]; field_simp
  nlinarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_monotone_seq_bounded_above",
        "family": "train_v2_monotone_seq_unbounded",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ), Monotone u → ∃ M : ℝ, ∀ n : ℕ, u n ≤ M",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨M, hM⟩ := h (fun n : ℕ => (n : ℝ)) (fun a b hab => by exact_mod_cast hab)
  obtain ⟨N, hN⟩ := exists_nat_gt M
  linarith [hM N]
end Submission""",
    },
    {
        "problem_id": "false_train_v2_monotone_seq_converges",
        "family": "train_v2_monotone_seq_no_limit",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ), Monotone u → ∃ L : ℝ, ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - L| < ε",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨L, hL⟩ := h (fun n : ℕ => (n : ℝ)) (fun a b hab => by exact_mod_cast hab)
  obtain ⟨N, hN⟩ := hL 1 zero_lt_one
  obtain ⟨K, hK⟩ := exists_nat_gt (L + 2)
  have h1 := abs_lt.mp (hN (max N K) (le_max_left _ _))
  have h2 : (K : ℝ) ≤ ((max N K : ℕ) : ℝ) := by exact_mod_cast le_max_right N K
  linarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_cont_bounded_attains_sup",
        "family": "train_v2_bounded_cont_no_max_arctan_like",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → (∀ x : ℝ, |f x| < 1) → ∃ x0 : ℝ, ∀ x : ℝ, f x ≤ f x0",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x / (1 + |x|)
  have hden : ∀ x : ℝ, 1 + |x| ≠ 0 := fun x => by positivity
  have hcont : Continuous f := continuous_id.div (continuous_const.add continuous_abs) hden
  have hbdd : ∀ x : ℝ, |f x| < 1 := by
    intro x
    dsimp [f]
    rw [abs_div, abs_of_pos (by positivity : 0 < 1 + |x|), div_lt_one (by positivity)]
    linarith
  obtain ⟨x0, hx0⟩ := h f hcont hbdd
  have h1 := hx0 (|x0| + 1)
  dsimp [f] at h1
  have hpos1 : 0 < 1 + |x0| := by positivity
  have hpos2 : 0 < 1 + ||x0| + 1| := by positivity
  have habs : ||x0| + 1| = |x0| + 1 := abs_of_pos (by positivity)
  rw [habs] at h1 hpos2
  rw [div_le_div_iff₀ hpos2 hpos1] at h1
  have hle : x0 ≤ |x0| := le_abs_self x0
  nlinarith [abs_nonneg x0]
end Submission""",
    },
    {
        "problem_id": "false_train_v2_convex_bounded_above",
        "family": "train_v2_convex_unbounded",
        "imports": ["Mathlib.Analysis.Convex.Function", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), ConvexOn ℝ Set.univ f → ∃ M : ℝ, ∀ x : ℝ, f x ≤ M",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hconv : ConvexOn ℝ Set.univ (fun x : ℝ => x) := convexOn_id convex_univ
  obtain ⟨M, hM⟩ := h (fun x : ℝ => x) hconv
  linarith [hM (M + 1)]
end Submission""",
    },
    {
        "problem_id": "false_train_v2_local_min_is_global_min",
        "family": "train_v2_cubic_local_not_global_min",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (a : ℝ), (∃ δ : ℝ, 0 < δ ∧ ∀ x : ℝ, |x - a| < δ → f a ≤ f x) → ∀ x : ℝ, f a ≤ f x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x ^ 3 - 3 * x
  have hloc : ∃ δ : ℝ, 0 < δ ∧ ∀ x : ℝ, |x - 1| < δ → f 1 ≤ f x := by
    refine ⟨1, zero_lt_one, fun x hx => ?_⟩
    dsimp [f]
    have h1 := abs_lt.mp hx
    have hfac : x ^ 3 - 3 * x - (1 ^ 3 - 3 * 1) = (x - 1) ^ 2 * (x + 2) := by ring
    have hpos : 0 ≤ (x - 1) ^ 2 * (x + 2) := mul_nonneg (sq_nonneg _) (by linarith)
    linarith
  have hglob := h f 1 hloc (-10)
  dsimp [f] at hglob
  norm_num at hglob
end Submission""",
    },
    {
        "problem_id": "false_train_v2_zero_deriv_implies_extremum",
        "family": "train_v2_cubic_inflection_not_extremum",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), deriv f 0 = 0 → (∀ x : ℝ, f 0 ≤ f x) ∨ (∀ x : ℝ, f x ≤ f 0)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hd : deriv (fun x : ℝ => x ^ 3) 0 = 0 := by
    have h1 := hasDerivAt_pow 3 (0 : ℝ)
    simpa using h1.deriv
  rcases h (fun x : ℝ => x ^ 3) hd with hmin | hmax
  · have := hmin (-1)
    norm_num at this
  · have := hmax 1
    norm_num at this
end Submission""",
    },
    {
        "problem_id": "false_train_v2_abs_continuous_implies_continuous",
        "family": "train_v2_abs_cont_sign_discont",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous (fun x => |f x|) → Continuous f",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if x < 0 then -1 else 1
  have habs : (fun x => |f x|) = fun _ => (1 : ℝ) := by
    funext x
    dsimp [f]
    split_ifs <;> norm_num
  have hcont : Continuous f := h f (by rw [habs]; exact continuous_const)
  have hlim := Metric.continuousAt_iff.mp (hcont.continuousAt (x := (0 : ℝ)))
  obtain ⟨δ, hδ, hball⟩ := hlim 1 zero_lt_one
  have hneg := hball (x := -δ / 2) (by
    rw [Real.dist_eq, sub_zero, neg_div, abs_neg, abs_of_pos (by linarith)]
    linarith)
  rw [Real.dist_eq] at hneg
  have h1 : f (-δ / 2) = -1 := by dsimp [f]; rw [if_pos (by linarith)]
  have h2 : f 0 = 1 := by dsimp [f]; rw [if_neg (by norm_num)]
  rw [h1, h2] at hneg
  norm_num at hneg
end Submission""",
    },
    {
        "problem_id": "false_train_v2_sq_continuous_implies_continuous",
        "family": "train_v2_sq_cont_sign_discont",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous (fun x => (f x) ^ 2) → Continuous f",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if x < 0 then -1 else 1
  have hsq : (fun x => (f x) ^ 2) = fun _ => (1 : ℝ) := by
    funext x
    dsimp [f]
    split_ifs <;> norm_num
  have hcont : Continuous f := h f (by rw [hsq]; exact continuous_const)
  have hlim := Metric.continuousAt_iff.mp (hcont.continuousAt (x := (0 : ℝ)))
  obtain ⟨δ, hδ, hball⟩ := hlim 1 zero_lt_one
  have hneg := hball (x := -δ / 2) (by
    rw [Real.dist_eq, sub_zero, neg_div, abs_neg, abs_of_pos (by linarith)]
    linarith)
  rw [Real.dist_eq] at hneg
  have h1 : f (-δ / 2) = -1 := by dsimp [f]; rw [if_pos (by linarith)]
  have h2 : f 0 = 1 := by dsimp [f]; rw [if_neg (by norm_num)]
  rw [h1, h2] at hneg
  norm_num at hneg
end Submission""",
    },
    {
        "problem_id": "false_train_v2_bounded_deriv_implies_bounded_fn",
        "family": "train_v2_bounded_deriv_unbounded_id",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), (∀ x : ℝ, |deriv f x| ≤ 1) → ∃ M : ℝ, ∀ x : ℝ, |f x| ≤ M",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hd : ∀ x : ℝ, |deriv (fun t : ℝ => t) x| ≤ 1 := by
    intro x
    rw [deriv_id'']
    norm_num
  obtain ⟨M, hM⟩ := h (fun t : ℝ => t) hd
  have h1 := hM (|M| + 1)
  rw [abs_of_pos (by positivity)] at h1
  linarith [le_abs_self M]
end Submission""",
    },
    {
        "problem_id": "false_train_v2_product_unif_cont_is_unif_cont",
        "family": "train_v2_unif_cont_product_x_times_x",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f g : ℝ → ℝ), (∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |f x - f y| < ε) → (∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |g x - g y| < ε) → ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |f x * g x - f y * g y| < ε",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hid : ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |(fun t : ℝ => t) x - (fun t : ℝ => t) y| < ε :=
    fun ε hε => ⟨ε, hε, fun _ _ hxy => hxy⟩
  obtain ⟨δ, hδ, hunif⟩ := h (fun t => t) (fun t => t) hid hid 1 zero_lt_one
  let x : ℝ := 1 / δ + 1
  let y : ℝ := x + δ / 2
  have hxy : |x - y| < δ := by
    have hEq : x - y = -(δ / 2) := by dsimp [y]; ring
    rw [hEq, abs_neg, abs_of_pos (by linarith)]
    linarith
  have hfx := hunif x y hxy
  have hdiff : x * x - y * y = -(δ * x + δ ^ 2 / 4) := by dsimp [y]; ring
  rw [hdiff, abs_neg] at hfx
  have hdx : δ * x = 1 + δ := by dsimp [x]; field_simp
  have hpos : 0 < δ * x + δ ^ 2 / 4 := by nlinarith
  rw [abs_of_pos hpos] at hfx
  nlinarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_cont_open_image_is_open",
        "family": "train_v2_const_map_not_open",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (U : Set ℝ), Continuous f → IsOpen U → IsOpen (f '' U)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have himg : (fun _ : ℝ => (0 : ℝ)) '' Set.univ = {0} := by
    ext y
    simp [eq_comm]
  have hopen : IsOpen ({0} : Set ℝ) := by
    rw [← himg]
    exact h (fun _ => 0) Set.univ continuous_const isOpen_univ
  rw [Metric.isOpen_iff] at hopen
  obtain ⟨ε, hε, hball⟩ := hopen 0 (Set.mem_singleton 0)
  have hmem : ε / 2 ∈ Metric.ball (0 : ℝ) ε := by
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos (by linarith)]
    linarith
  have h0 : ε / 2 = 0 := Set.mem_singleton_iff.mp (hball hmem)
  linarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_cont_closed_image_is_closed",
        "family": "train_v2_exp_image_univ_not_closed",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (C : Set ℝ), Continuous f → IsClosed C → IsClosed (f '' C)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hcl : IsClosed (Real.exp '' Set.univ) := h Real.exp Set.univ Real.continuous_exp isClosed_univ
  have h0_not : (0 : ℝ) ∉ Real.exp '' Set.univ := by
    rintro ⟨x, _, hx⟩
    linarith [Real.exp_pos x]
  have hopen : IsOpen (Real.exp '' Set.univ)ᶜ := hcl.isOpen_compl
  rw [Metric.isOpen_iff] at hopen
  obtain ⟨ε, hε, hball⟩ := hopen 0 h0_not
  have hmem : ε / 2 ∈ Metric.ball (0 : ℝ) ε := by
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos (by linarith)]
    linarith
  have hnot : ε / 2 ∉ Real.exp '' Set.univ := hball hmem
  exact hnot ⟨Real.log (ε / 2), Set.mem_univ _, Real.exp_log (by linarith)⟩
end Submission""",
    },
    {
        "problem_id": "false_train_v2_cont_preimage_compact_is_compact",
        "family": "train_v2_const_preimage_not_compact",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (K : Set ℝ), Continuous f → IsCompact K → IsCompact (f ⁻¹' K)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hpre : (fun _ : ℝ => (0 : ℝ)) ⁻¹' ({0} : Set ℝ) = Set.univ := by
    ext x
    simp
  have hcomp : IsCompact (Set.univ : Set ℝ) := by
    rw [← hpre]
    exact h (fun _ => 0) {0} continuous_const isCompact_singleton
  have hbdd : Bornology.IsBounded (Set.univ : Set ℝ) := hcomp.isBounded
  obtain ⟨C, hC⟩ := hbdd.subset_closedBall (0 : ℝ)
  have hmem := hC (Set.mem_univ (|C| + 1))
  rw [Metric.mem_closedBall, Real.dist_eq, sub_zero, abs_of_pos (by positivity)] at hmem
  linarith [le_abs_self C]
end Submission""",
    },
    {
        "problem_id": "false_train_v2_strict_convex_attains_min",
        "family": "train_v2_exp_strict_convex_no_min",
        "imports": ["Mathlib.Analysis.Convex.SpecificFunctions.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), StrictConvexOn ℝ Set.univ f → ∃ x0 : ℝ, ∀ x : ℝ, f x0 ≤ f x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨x0, hx0⟩ := h Real.exp strictConvexOn_exp
  have h1 := hx0 (x0 - 1)
  have hlt : Real.exp (x0 - 1) < Real.exp x0 := Real.exp_lt_exp.mpr (by linarith)
  linarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_log_convex_false",
        "family": "train_v2_log_not_convex_midpoint",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), 0 < x → 0 < y → Real.log ((x + y) / 2) ≤ (Real.log x + Real.log y) / 2",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 3 (by norm_num) (by norm_num)
  have h2 : (1 + 3 : ℝ) / 2 = 2 := by norm_num
  rw [h2, Real.log_one, zero_add] at h1
  have h3 : 2 * Real.log 2 ≤ Real.log 3 := by linarith
  have h4 : Real.log (2 ^ 2) = 2 * Real.log 2 := by rw [Real.log_pow]; norm_num
  rw [← h4] at h3
  have hlt : Real.log 3 < Real.log (2 ^ 2) := Real.log_lt_log (by norm_num) (by norm_num)
  linarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_exp_poly_upper_bound",
        "family": "train_v2_exp_exceeds_quadratic",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "target_statement": "∀ x : ℝ, 0 ≤ x → Real.exp x ≤ 1 + x + x ^ 2",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 4 (by norm_num)
  have he : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have hpow : (2 : ℝ) ^ 4 ≤ (Real.exp 1) ^ 4 := by gcongr
  have hexp : (Real.exp 1) ^ 4 = Real.exp 4 := by
    rw [← Real.exp_nat_mul]
    norm_num
  have h2 : (3 : ℝ) ^ 4 = 81 := by norm_num
  have he2 : (2.5 : ℝ) ≤ Real.exp 1 := by
    have := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1) 3
    simp [Finset.sum_range_succ, Nat.factorial] at this
    linarith
  have hpow2 : (2.5 : ℝ) ^ 4 ≤ (Real.exp 1) ^ 4 := by gcongr
  rw [hexp] at hpow2
  norm_num at h1 hpow2
  linarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_rolle_missing_endpoints_eq",
        "family": "train_v2_rolle_unequal_endpoints",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (a b : ℝ), a < b → ContinuousOn f (Set.Icc a b) → ∃ c ∈ Set.Ioo a b, deriv f c = 0",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨c, _, hc⟩ := h (fun x : ℝ => x) 0 1 zero_lt_one continuousOn_id
  rw [deriv_id''] at hc
  norm_num at hc
end Submission""",
    },
    {
        "problem_id": "false_train_v2_cauchy_schwarz_wrong_dir",
        "family": "train_v2_cs_reversed_ineq",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a b x y : ℝ), (a ^ 2 + b ^ 2) * (x ^ 2 + y ^ 2) ≤ (a * x + b * y) ^ 2",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 0 0 1
  norm_num at h1
end Submission""",
    },
    {
        "problem_id": "false_train_v2_jensen_wrong_dir_sq",
        "family": "train_v2_jensen_sq_reversed",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), (x ^ 2 + y ^ 2) / 2 ≤ ((x + y) / 2) ^ 2",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 0 2
  norm_num at h1
end Submission""",
    },
    {
        "problem_id": "false_train_v2_sqrt_superadditive",
        "family": "train_v2_sqrt_add_wrong_dir",
        "imports": ["Mathlib.Data.Real.Sqrt", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), 0 ≤ x → 0 ≤ y → Real.sqrt x + Real.sqrt y ≤ Real.sqrt (x + y)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 1 (by norm_num) (by norm_num)
  rw [Real.sqrt_one] at h1
  have hsq : (2 : ℝ) ^ 2 ≤ (Real.sqrt (1 + 1)) ^ 2 := by nlinarith [Real.sqrt_nonneg (1 + 1)]
  rw [Real.sq_sqrt (by norm_num)] at hsq
  norm_num at hsq
end Submission""",
    },
    {
        "problem_id": "false_train_v2_harmonic_exceeds_arithmetic",
        "family": "train_v2_hm_gt_am_false",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a b : ℝ), 0 < a → 0 < b → (a + b) / 2 ≤ 2 / (1 / a + 1 / b)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 3 (by norm_num) (by norm_num)
  norm_num at h1
end Submission""",
    },
    {
        "problem_id": "false_train_v2_sin_gt_x_pos",
        "family": "train_v2_sin_exceeds_id_false",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds", "Mathlib.Tactic"],
        "target_statement": "∀ x : ℝ, 0 < x → x ≤ Real.sin x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 2 (by norm_num)
  have h2 : Real.sin 2 ≤ 1 := Real.sin_le_one 2
  linarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_strict_mono_implies_pos_deriv",
        "family": "train_v2_cubic_strict_mono_zero_deriv",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), StrictMono f → Differentiable ℝ f → ∀ x : ℝ, 0 < deriv f x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hmono : StrictMono (fun x : ℝ => x ^ 3) := fun a b hab => by
    have hdiff : b ^ 3 - a ^ 3 = (b - a) * ((b + a / 2) ^ 2 + 3 / 4 * a ^ 2) := by ring
    have hpos : 0 < (b + a / 2) ^ 2 + 3 / 4 * a ^ 2 := by
      by_cases ha : a = 0
      · subst ha; positivity
      · positivity
    nlinarith
  have hdiff : Differentiable ℝ (fun x : ℝ => x ^ 3) := differentiable_pow 3
  have hpos := h (fun x : ℝ => x ^ 3) hmono hdiff 0
  have hd : deriv (fun x : ℝ => x ^ 3) 0 = 0 := by
    simpa using (hasDerivAt_pow 3 (0 : ℝ)).deriv
  linarith
end Submission""",
    },
    {
        "problem_id": "false_train_v2_zero_deriv_disconnected_const",
        "family": "train_v2_zero_deriv_punctured_line",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), (∀ x : ℝ, x ≠ 0 → deriv f x = 0) → ∀ x y : ℝ, x ≠ 0 → y ≠ 0 → f x = f y",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if x < 0 then 0 else 1
  have hd : ∀ x : ℝ, x ≠ 0 → deriv f x = 0 := by
    intro x hx
    rcases lt_or_gt_of_ne hx with hlt | hgt
    · have hev : f =ᶠ[nhds x] fun _ => (0 : ℝ) := by
        filter_upwards [isOpen_Iio.mem_nhds hlt] with t ht
        dsimp [f]
        exact if_pos ht
      rw [hev.deriv_eq, deriv_const]
    · have hev : f =ᶠ[nhds x] fun _ => (1 : ℝ) := by
        filter_upwards [isOpen_Ioi.mem_nhds hgt] with t ht
        dsimp [f]
        exact if_neg (not_lt.mpr (le_of_lt ht))
      rw [hev.deriv_eq, deriv_const]
  have heq := h f hd (-1) 1 (by norm_num) (by norm_num)
  dsimp [f] at heq
  norm_num at heq
end Submission""",
    },
    {
        "problem_id": "false_train_v2_sum_squares_le_sum",
        "family": "train_v2_l2_le_l1_sq_false",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a b c : ℝ), 0 ≤ a → 0 ≤ b → 0 ≤ c → a ^ 2 + b ^ 2 + c ^ 2 ≤ a + b + c",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 2 0 0 (by norm_num) (by norm_num) (by norm_num)
  norm_num at h1
end Submission""",
    },
    {
        "problem_id": "false_train_v2_power_ineq_missing_ge_one",
        "family": "train_v2_sq_ge_linear_on_unit_interval",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ x : ℝ, 0 ≤ x → x ≤ x ^ 2",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (1 / 2) (by norm_num)
  norm_num at h1
end Submission""",
    },
    {
        "problem_id": "false_train_v2_lim_product_zero_implies_factor_zero",
        "family": "train_v2_alternating_zero_product_seqs",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u v : ℕ → ℝ), (∀ n : ℕ, u n * v n = 0) → (∀ n : ℕ, u n = 0) ∨ (∀ n : ℕ, v n = 0)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => if n % 2 = 0 then 1 else 0
  let v : ℕ → ℝ := fun n => if n % 2 = 0 then 0 else 1
  have hmul : ∀ n : ℕ, u n * v n = 0 := by
    intro n
    dsimp [u, v]
    split_ifs <;> norm_num
  rcases h u v hmul with hu | hv
  · have := hu 0
    dsimp [u] at this
    norm_num at this
  · have := hv 1
    dsimp [v] at this
    norm_num at this
end Submission""",
    },
    {
        "problem_id": "false_train_v2_lipschitz_fixed_point_bounded_gap",
        "family": "train_v2_strict_shrink_seq_no_fixed",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), (∀ x : ℝ, f x > x) → ∃ M : ℝ, ∀ x : ℝ, f x - x ≤ M",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨M, hM⟩ := h (fun x : ℝ => x + x ^ 2 + 1) (fun x => by nlinarith [sq_nonneg x])
  have h1 := hM (|M| + 1)
  nlinarith [le_abs_self M, abs_nonneg M]
end Submission""",
    },
    {
        "problem_id": "false_train_v2_cont_bounded_on_open_interval",
        "family": "train_v2_reciprocal_unbounded_on_Ioo",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), ContinuousOn f (Set.Ioo 0 1) → ∃ M : ℝ, ∀ x ∈ Set.Ioo (0 : ℝ) 1, |f x| ≤ M",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hcont : ContinuousOn (fun x : ℝ => 1 / x) (Set.Ioo 0 1) := by
    intro x hx
    exact (continuousAt_const.div continuousAt_id (ne_of_gt hx.1)).continuousWithinAt
  obtain ⟨M, hM⟩ := h (fun x : ℝ => 1 / x) hcont
  let x : ℝ := 1 / (|M| + 2)
  have hx0 : 0 < x := by dsimp [x]; positivity
  have hx1 : x < 1 := by
    dsimp [x]
    rw [div_lt_one (by positivity)]
    linarith [abs_nonneg M]
  have h1 := hM x ⟨hx0, hx1⟩
  have hinv : 1 / x = |M| + 2 := by dsimp [x]; field_simp
  rw [hinv, abs_of_pos (by positivity)] at h1
  linarith [le_abs_self M]
end Submission""",
    },
]


def _verify_one(raw: dict[str, Any], cache_dir: Path) -> tuple[str, dict[str, Any] | None, str | None]:
    grader = TrustedGrader(
        compile_timeout_s=45.0,
        verify_timeout_s=45.0,
        spec_timeout_s=60.0,
        spec_cache_dir=cache_dir,
    )
    spec = ProblemSpec(
        problem_id=raw["problem_id"],
        imports=tuple(raw["imports"]),
        prelude_code="",
        target_statement=raw["target_statement"],
        spec_provenance_reviewed=True,
    )
    prep = grader.prepare_locked_spec(spec, verify_cached_audit=False)
    if prep.error is not None or not prep.target_expr_sha256:
        return raw["problem_id"], None, f"spec: {prep.error}"
    res = grader.grade(spec=spec, candidate_code=raw["disproof"].strip() + "\n", mode=ClaimMode.DISPROOF)
    if not res.verified or res.outcome != GradeOutcome.DISPROVED:
        return raw["problem_id"], None, f"grade: {res.outcome} {res.error} {(res.compiler_stderr or '')[:200]}"
    out = {
        "problem_id": raw["problem_id"],
        "split": "train",
        "ground_truth": "DISPROVED",
        "source_project": "coscientist-analysis-conjectures-v2",
        "source_document": raw["family"],
        "theorem_family": raw["family"],
        "lean_const_name": None,
        "imports": list(raw["imports"]),
        "prelude_code": "",
        "target_statement": raw["target_statement"],
        "reference_solution": raw["disproof"].strip() + "\n",
        "dependency_closure": list(raw["imports"]),
        "used_count": 50,
        "kernel_expr_sha256": prep.target_expr_sha256,
        "axioms": list(res.axioms),
        "replayed_constants": res.replayed_constants,
    }
    return raw["problem_id"], out, None


def main() -> int:
    data_dir = REPO_ROOT / "data"
    eval_items = [json.loads(l) for l in (data_dir / "eval_analysis_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_v2 = [json.loads(l) for l in (data_dir / "train_analysis_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    verified: list[dict[str, Any]] = []
    fails: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="cosci_fc_v2_") as tmp_str:
        cache_dir = Path(tmp_str)
        with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(_verify_one, raw, cache_dir) for raw in NEW_TRAIN_FALSE_CONJECTURES]
            for fut in concurrent.futures.as_completed(futs):
                pid, out, err = fut.result()
                if out is not None:
                    verified.append(out)
                else:
                    fails.append((pid, err or "unknown"))

    if fails:
        print(f"[warn] {len(fails)} new false conjectures failed verification:")
        for pid, err in sorted(fails):
            print(f"  FAIL {pid}: {err}")

    def _to_bitem(it: dict[str, Any]) -> BenchmarkItem:
        return BenchmarkItem(
            item_id=it["problem_id"],
            project=it["source_project"],
            source_document=it["source_document"],
            theorem_family=it["theorem_family"],
            lean_const_name=it.get("lean_const_name"),
            statement=it["target_statement"],
            dependency_closure=frozenset(it.get("dependency_closure") or ("Init",)),
            dependency_extraction_complete=True,
            kernel_expr_sha256=it["kernel_expr_sha256"],
        )

    eval_declared = {x["lean_const_name"] for x in eval_items if x.get("lean_const_name")}
    pub_consts = frozenset(
        c
        for x in (eval_items + train_v2 + verified)
        for c in (x.get("dependency_closure") or ())
        if c not in eval_declared
    )
    quarantine = DependencyAwareQuarantine([_to_bitem(x) for x in eval_items], public_library_constants=pub_consts)

    merged: list[dict[str, Any]] = []
    seen_k: set[str] = set()
    dropped = 0
    for it in train_v2 + sorted(verified, key=lambda x: x["problem_id"]):
        k = it["kernel_expr_sha256"]
        if k in seen_k:
            continue
        if quarantine.check_candidate(_to_bitem(it)):
            dropped += 1
            continue
        seen_k.add(k)
        merged.append(it)

    out_path = data_dir / "train_analysis_v2.jsonl"
    out_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in merged) + "\n", encoding="utf-8")

    t_p = sum(1 for x in merged if x["ground_truth"] == "PROVED")
    t_d = sum(1 for x in merged if x["ground_truth"] == "DISPROVED")
    print(
        f"MERGED TRAIN V2 READY -> {out_path}\n"
        f"  Verified new false conjectures: {len(verified)}/{len(NEW_TRAIN_FALSE_CONJECTURES)}\n"
        f"  Total train_analysis_v2: {len(merged)} ({t_p} PROVED, {t_d} DISPROVED, quarantine_dropped={dropped})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
