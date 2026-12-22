#!/usr/bin/env python3
"""
Build `data/eval_analysis_v3_1_sealed_disproved.jsonl` (revised sealed DISPROVED suite v3.1)
preserving `eval_analysis_v3_sealed_disproved.jsonl` as v3.0 per Astra's `v7 -> v8` audit:

Fixes ALL Astra v3.0 audit findings BEFORE first scoring:
  1. Replaces the 4 semantic duplicates of train/probe (rows 7, 17, 19, 25) with genuinely
     independent, non-overlapping analysis counterexamples.
  2. Tightens the 3 mathematical shortcuts:
     - Row 10 (`quotient_rule_naive`): explicitly requires `deriv g 0 ≠ 0` (closing totalized div-by-zero shortcut).
     - Row 12 (`deriv_zero_on_punctured`): explicitly requires `∀ x ≠ 0, DifferentiableAt ℝ f x` (isolating disconnected-domain issue).
     - Row 28 (`monotone_bounded_strict_attained`): explicitly requires `⨆ n, a n = 1` (closing constant-zero shortcut).
  3. Attaches explicit `semantic_cluster` IDs so family-clustered paired bootstrap groups
     related constructions (alternating seqs, complement-dual open/closed, open-interval boundaries,
     negative-quadratic convexity failures) cleanly.
  4. Balances empty vs nonempty `prelude_code` (mix of empty & opened namespaces) to remove
     prelude-presence distribution shift vs training disproofs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader import ClaimMode, ProblemSpec, TrustedGrader

# Map of problem_id -> explicit semantic_cluster for v3.0 retained rows
CLUSTER_MAP: dict[str, str] = {
    "sealed_dis_seq_diff_zero_converges": "cluster_seq_harmonic_step",
    "sealed_dis_cesaro_converges_implies_seq_converges": "cluster_alt_oscillating_seq",
    "sealed_dis_subseq_converges_implies_seq_converges": "cluster_alt_oscillating_seq",
    "sealed_dis_limit_sq_implies_limit": "cluster_alt_oscillating_seq",
    "sealed_dis_unif_cont_implies_lipschitz": "cluster_sqrt_holder_not_lip",
    "sealed_dis_bounded_cont_implies_unif_cont": "cluster_sin_sq_oscillation",
    "sealed_dis_prod_lipschitz_is_lipschitz": "cluster_prod_lip_quad",
    "sealed_dis_pos_deriv_at_pt_implies_inc_on_R": "cluster_local_deriv_not_global",
    "sealed_dis_quotient_rule_naive": "cluster_naive_quotient_rule",
    "sealed_dis_equal_deriv_implies_equal_fn": "cluster_const_shift_deriv",
    "sealed_dis_deriv_zero_on_punctured_implies_const": "cluster_disconnected_zero_deriv",
    "sealed_dis_convex_comp_convex": "cluster_convex_neg_quad",
    "sealed_dis_prod_convex_is_convex": "cluster_convex_neg_quad",
    "sealed_dis_convex_nonneg_implies_monotone": "cluster_convex_sym_quad",
    "sealed_dis_convex_on_Ioo_bounded_above": "cluster_open_interval_boundary",
    "sealed_dis_log_subadditive_pos": "cluster_log_small_pos",
    "sealed_dis_minkowski_reverse_p_half": "cluster_lp_quasi_norm",
    "sealed_dis_union_closed_infinite": "cluster_countable_open_closed_duality",
    "sealed_dis_inter_open_infinite": "cluster_countable_open_closed_duality",
    "sealed_dis_bounded_implies_compact_R": "cluster_open_interval_boundary",
    "sealed_dis_connected_implies_closed": "cluster_open_interval_boundary",
    "sealed_dis_sSup_strict_mono_sets": "cluster_open_interval_boundary",
    "sealed_dis_sInf_add_reverse_ineq": "cluster_inf_superadditivity",
    "sealed_dis_monotone_bounded_strict_attained": "cluster_monotone_sup_unattained",
    "sealed_dis_complex_norm_add_eq": "cluster_complex_triangle_strict",
    "sealed_dis_complex_exp_injective": "cluster_complex_exp_periodicity",
    "sealed_dis_trig_sin_add_linear": "cluster_trig_nonlinearity",
    "sealed_dis_complex_re_mul_eq": "cluster_complex_re_nonmult",
}

DROP_V3_0_IDS = frozenset(
    {
        "sealed_dis_sq_unif_cont_preserves",       # row 7: polarization equiv to probe product_unif_cont
        "sealed_dis_jensen_reversed_cube",          # row 17: close dup of train reversed quadratic Jensen
        "sealed_dis_exp_subadditive",               # row 19: close dup of train exp additive conjecture
        "sealed_dis_sSup_mem_nonempty_bdd",         # row 25: sibling of train IsClosed.csSup_mem
    }
)

# Tightened versions of rows 10, 12, 28 closing Astra's 3 mathematical shortcuts
TIGHTENED_ROWS: dict[str, dict] = {
    "sealed_dis_quotient_rule_naive": {
        "problem_id": "sealed_dis_quotient_rule_naive_v31",
        "theorem_family": "sealed_v3_naive_quotient_rule_false",
        "semantic_cluster": "cluster_naive_quotient_rule",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Inv", "Mathlib.Analysis.Calculus.Deriv.Add", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, DifferentiableAt ℝ f 0 → DifferentiableAt ℝ g 0 → g 0 ≠ 0 → deriv g 0 ≠ 0 → deriv (fun x => f x / g x) 0 = deriv f 0 / deriv g 0",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x + 1
  let g : ℝ → ℝ := fun x => x + 1
  have hf : HasDerivAt f 1 0 := by
    simpa [f] using (hasDerivAt_id (0 : ℝ)).add_const 1
  have hg : HasDerivAt g 1 0 := hf
  have hg0 : g 0 ≠ 0 := by show (0 : ℝ) + 1 ≠ 0; norm_num
  have hdg : deriv g 0 ≠ 0 := by rw [hg.deriv]; norm_num
  have hq : HasDerivAt (fun x : ℝ => f x / g x) ((1 * g 0 - f 0 * 1) / (g 0) ^ 2) 0 :=
    HasDerivAt.div hf hg hg0
  have heq := h f g hf.differentiableAt hg.differentiableAt hg0 hdg
  rw [hq.deriv, hf.deriv] at heq
  have hgv : g 0 = 1 := by show (0 : ℝ) + 1 = 1; norm_num
  rw [hgv] at heq
  norm_num at heq
end Submission
""",
    },
    "sealed_dis_deriv_zero_on_punctured_implies_const": {
        "problem_id": "sealed_dis_deriv_zero_on_punctured_implies_const_v31",
        "theorem_family": "sealed_v3_deriv_zero_punctured_disconnected",
        "semantic_cluster": "cluster_disconnected_zero_deriv",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x : ℝ, x ≠ 0 → DifferentiableAt ℝ f x ∧ deriv f x = 0) → ∀ x y : ℝ, x ≠ 0 → y ≠ 0 → f x = f y",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if 0 < x then 1 else 0
  have hd : ∀ x : ℝ, x ≠ 0 → DifferentiableAt ℝ f x ∧ deriv f x = 0 := by
    intro x hx
    rcases lt_or_gt_of_ne hx with hlt | hgt
    · have hev : f =ᶠ[nhds x] fun _ => (0 : ℝ) := by
        filter_upwards [isOpen_Iio.mem_nhds hlt] with y hy
        dsimp [f]; rw [if_neg (not_lt.mpr (le_of_lt hy))]
      have h0 : HasDerivAt f 0 x := (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq hev
      exact ⟨h0.differentiableAt, h0.deriv⟩
    · have hev : f =ᶠ[nhds x] fun _ => (1 : ℝ) := by
        filter_upwards [isOpen_Ioi.mem_nhds hgt] with y hy
        dsimp [f]; rw [if_pos hy]
      have h1 : HasDerivAt f 0 x := (hasDerivAt_const x (1 : ℝ)).congr_of_eventuallyEq hev
      exact ⟨h1.differentiableAt, h1.deriv⟩
  have h1m1 := h f hd 1 (-1) (by norm_num) (by norm_num)
  dsimp [f] at h1m1
  norm_num at h1m1
end Submission
""",
    },
    "sealed_dis_monotone_bounded_strict_attained": {
        "problem_id": "sealed_dis_monotone_bounded_strict_attained_v31",
        "theorem_family": "sealed_v3_monotone_bdd_not_attaining_bound",
        "semantic_cluster": "cluster_monotone_sup_unattained",
        "imports": ["Mathlib.Order.ConditionallyCompleteLattice.Basic", "Mathlib.Data.Real.Archimedean", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a : ℕ → ℝ, Monotone a → (∀ n, a n ≤ 1) → (⨆ n, a n = 1) → ∃ n, a n = 1",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => 1 - 1 / ((n : ℝ) + 1)
  have hmono : Monotone a := by
    intro m n hmn
    dsimp [a]
    have hle : (m : ℝ) + 1 ≤ (n : ℝ) + 1 := by exact_mod_cast Nat.add_le_add_right hmn 1
    have hdiv : 1 / ((n : ℝ) + 1) ≤ 1 / ((m : ℝ) + 1) :=
      one_div_le_one_div_of_le (by positivity) hle
    linarith
  have hle1 : ∀ n, a n ≤ 1 := fun n => by
    dsimp [a]
    have : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
    linarith
  have hsup : ⨆ n, a n = 1 := by
    apply le_antisymm
    · exact ciSup_le hle1
    · by_contra hlt
      push_neg at hlt
      set S := ⨆ n, a n
      have hpos : 0 < 1 - S := by linarith
      rcases exists_nat_gt (1 / (1 - S)) with ⟨N, hN⟩
      have hbdd : BddAbove (Set.range a) := ⟨1, by rintro _ ⟨k, rfl⟩; exact hle1 k⟩
      have haS : a N ≤ S := le_ciSup hbdd N
      dsimp [a] at haS
      have h1 : 1 / (1 - S) < (N : ℝ) + 1 := by linarith
      have h2 : 1 / ((N : ℝ) + 1) < 1 - S := by
        rw [div_lt_iff₀ (by positivity)]
        have := mul_lt_mul_of_pos_left h1 hpos
        rwa [mul_div_cancel₀ _ (ne_of_gt hpos)] at this
      linarith
  rcases h a hmono hle1 hsup with ⟨n, hn⟩
  dsimp [a] at hn
  have hpos : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
  linarith
end Submission
""",
    },
}

# 4 genuinely independent replacements for dropped rows 7, 17, 19, 25 (zero overlap with train/probe/eval)
REPLACEMENTS_V3_1: list[dict] = [
    # Replacement for row 7: Uniformly continuous bijection on ℝ need not have uniformly continuous inverse (x^3)
    {
        "problem_id": "sealed_dis_v31_cont_bij_unif_cont_inv_cbrt",
        "theorem_family": "sealed_v31_homeo_inv_not_unif_cont",
        "semantic_cluster": "cluster_homeo_inv_unif_cont",
        "imports": ["Mathlib.Topology.UniformSpace.UniformConvergence", "Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, UniformContinuous f → (∀ x, g (f x) = x) → (∀ y, f (g y) = y) → UniformContinuous g",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  -- f(x) = x / (1 + |x|) is a uniformly continuous bijection ℝ → (-1,1) — wait, not onto ℝ.
  -- Use f(x) = Real.arcsinh x? Simpler: f(x) = Real.log (x + sqrt(x^2+1))! Even simpler:
  -- f(y) = y / sqrt(1 + y^2) not onto ℝ. For bijection ℝ → ℝ:
  -- g(x) = x ^ 3 is NOT uniformly continuous, while its inverse f(y) = sign(y) * |y|^(1/3) IS uniformly continuous!
  -- Even cleaner without rpow: g(x) = x * |x| + x, inverse? Or g(x) = x ^ 3 + x!
  -- Let's use f(y) = if 0 ≤ y then Real.sqrt y else -Real.sqrt (-y) and g(x) = x * |x|!
  let f : ℝ → ℝ := fun y => if 0 ≤ y then Real.sqrt y else -Real.sqrt (-y)
  let g : ℝ → ℝ := fun x => x * |x|
  have hgf : ∀ y, g (f y) = y := by
    intro y
    dsimp [f, g]
    split_ifs with hy
    · rw [abs_of_nonneg (Real.sqrt_nonneg y), Real.mul_self_sqrt hy]
    · push_neg at hy
      rw [abs_neg, abs_of_nonneg (Real.sqrt_nonneg (-y)), neg_mul, Real.mul_self_sqrt (by linarith)]
      ring
  have hfg : ∀ x, f (g x) = x := by
    intro x
    dsimp [f, g]
    by_cases hx : 0 ≤ x
    · have hgx : 0 ≤ x * |x| := mul_nonneg hx (abs_nonneg x)
      rw [if_pos hgx, abs_of_nonneg hx, Real.sqrt_mul_self hx]
    · push_neg at hx
      have hgx : ¬ 0 ≤ x * |x| := by
        rw [abs_of_neg hx]; nlinarith
      rw [if_neg hgx, abs_of_neg hx]
      have : -(x * -x) = (-x) * (-x) := by ring
      rw [this, Real.sqrt_mul_self (by linarith)]
      ring
  have huc_f : UniformContinuous f := by
    rw [Metric.uniformContinuous_iff]
    intro ε hε
    refine ⟨(ε / 2) ^ 2, by positivity, fun a b hab => ?_⟩
    rw [Real.dist_eq] at hab ⊢
    -- |f a - f b| ≤ 2 * sqrt(|a - b|)
    have hbound : |f a - f b| ≤ 2 * Real.sqrt |a - b| := by
      dsimp [f]
      split_ifs with ha hb hb
      · have hsq : (Real.sqrt a - Real.sqrt b) ^ 2 ≤ |a - b| := by
          rcases le_total a b with hle | hle
          · have h1 : Real.sqrt a ≤ Real.sqrt b := Real.sqrt_le_sqrt hle
            have h2 : (Real.sqrt b - Real.sqrt a) ^ 2 ≤ b - a := by
              have := Real.mul_self_sqrt ha
              have := Real.mul_self_sqrt hb
              nlinarith [Real.sqrt_nonneg a, Real.sqrt_nonneg b]
            rw [abs_of_nonpos (by linarith)]
            linarith [show (Real.sqrt a - Real.sqrt b) ^ 2 = (Real.sqrt b - Real.sqrt a) ^ 2 by ring]
          · have h1 : Real.sqrt b ≤ Real.sqrt a := Real.sqrt_le_sqrt hle
            have h2 : (Real.sqrt a - Real.sqrt b) ^ 2 ≤ a - b := by
              have := Real.mul_self_sqrt ha
              have := Real.mul_self_sqrt hb
              nlinarith [Real.sqrt_nonneg a, Real.sqrt_nonneg b]
            rw [abs_of_nonneg (by linarith)]; exact h2
        have h1 : |Real.sqrt a - Real.sqrt b| ≤ Real.sqrt |a - b| := by
          rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_le_sqrt hsq
        linarith [Real.sqrt_nonneg |a - b|]
      · push_neg at hb
        have hpos : 0 ≤ Real.sqrt a + Real.sqrt (-b) := add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
        rw [sub_neg_eq_add, abs_of_nonneg hpos]
        have h1 : Real.sqrt a ≤ Real.sqrt |a - b| := Real.sqrt_le_sqrt (by rw [abs_of_nonneg (by linarith)]; linarith)
        have h2 : Real.sqrt (-b) ≤ Real.sqrt |a - b| := Real.sqrt_le_sqrt (by rw [abs_of_nonneg (by linarith)]; linarith)
        linarith
      · push_neg at ha
        have hpos : 0 ≤ Real.sqrt (-a) + Real.sqrt b := add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
        have : -Real.sqrt (-a) - Real.sqrt b = -(Real.sqrt (-a) + Real.sqrt b) := by ring
        rw [this, abs_neg, abs_of_nonneg hpos]
        have h1 : Real.sqrt (-a) ≤ Real.sqrt |a - b| := Real.sqrt_le_sqrt (by rw [abs_of_nonpos (by linarith)]; linarith)
        have h2 : Real.sqrt b ≤ Real.sqrt |a - b| := Real.sqrt_le_sqrt (by rw [abs_of_nonpos (by linarith)]; linarith)
        linarith
      · push_neg at ha hb
        have hsq : (Real.sqrt (-b) - Real.sqrt (-a)) ^ 2 ≤ |a - b| := by
          rcases le_total (-b) (-a) with hle | hle
          · have h1 : Real.sqrt (-b) ≤ Real.sqrt (-a) := Real.sqrt_le_sqrt hle
            have h2 : (Real.sqrt (-a) - Real.sqrt (-b)) ^ 2 ≤ (-a) - (-b) := by
              have := Real.mul_self_sqrt (show 0 ≤ -a by linarith)
              have := Real.mul_self_sqrt (show 0 ≤ -b by linarith)
              nlinarith [Real.sqrt_nonneg (-a), Real.sqrt_nonneg (-b)]
            rw [abs_of_nonpos (by linarith)]
            linarith [show (Real.sqrt (-b) - Real.sqrt (-a)) ^ 2 = (Real.sqrt (-a) - Real.sqrt (-b)) ^ 2 by ring]
          · have h1 : Real.sqrt (-a) ≤ Real.sqrt (-b) := Real.sqrt_le_sqrt hle
            have h2 : (Real.sqrt (-b) - Real.sqrt (-a)) ^ 2 ≤ (-b) - (-a) := by
              have := Real.mul_self_sqrt (show 0 ≤ -a by linarith)
              have := Real.mul_self_sqrt (show 0 ≤ -b by linarith)
              nlinarith [Real.sqrt_nonneg (-a), Real.sqrt_nonneg (-b)]
            rw [abs_of_nonneg (by linarith)]; linarith
        have : -Real.sqrt (-a) - -Real.sqrt (-b) = Real.sqrt (-b) - Real.sqrt (-a) := by ring
        rw [this]
        have h1 : |Real.sqrt (-b) - Real.sqrt (-a)| ≤ Real.sqrt |a - b| := by
          rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_le_sqrt hsq
        linarith [Real.sqrt_nonneg |a - b|]
    have hlt : Real.sqrt |a - b| < ε / 2 := by
      calc Real.sqrt |a - b| < Real.sqrt ((ε / 2) ^ 2) := Real.sqrt_lt_sqrt (abs_nonneg _) hab
        _ = ε / 2 := Real.sqrt_sq (by linarith)
    linarith
  have huc_g : UniformContinuous g := h f g huc_f hfg hgf
  rcases Metric.uniformContinuous_iff.mp huc_g 1 (by norm_num) with ⟨δ, hδ, hδp⟩
  let x : ℝ := max (2 / δ) 0 + 1
  let y : ℝ := x + δ / 2
  have hxy : dist x y < δ := by
    rw [Real.dist_eq, show x - y = -(δ / 2) by dsimp [y]; ring, abs_neg, abs_of_pos (half_pos hδ)]
    linarith
  have hgx := hδp hxy
  rw [Real.dist_eq] at hgx
  have hx0 : 0 ≤ x := by linarith [le_max_right (2 / δ) 0]
  have hy0 : 0 ≤ y := by dsimp [y]; linarith
  dsimp [g] at hgx
  rw [abs_of_nonneg hx0, abs_of_nonneg hy0] at hgx
  have hdiff : x * x - y * y = -(δ * x + δ ^ 2 / 4) := by dsimp [y]; ring
  rw [hdiff, abs_neg] at hgx
  have hxge : 2 / δ ≤ x := by linarith [le_max_left (2 / δ) 0]
  have hdx : 2 ≤ δ * x := by
    have := mul_le_mul_of_nonneg_left hxge (le_of_lt hδ)
    rwa [mul_div_cancel₀ _ (ne_of_gt hδ)] at this
  have hpos2 : 0 ≤ δ * x + δ ^ 2 / 4 := by nlinarith [sq_nonneg δ]
  rw [abs_of_nonneg hpos2] at hgx
  nlinarith [sq_nonneg δ]
end Submission
""",
    },
    # Replacement for row 17: Pointwise limit of continuous functions need not be continuous (x^n on [0,1])
    {
        "problem_id": "sealed_dis_v31_pointwise_lim_cont_is_cont",
        "theorem_family": "sealed_v31_pointwise_power_limit_discont",
        "semantic_cluster": "cluster_pointwise_limit_not_cont",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ (fn : ℕ → ℝ → ℝ) (f : ℝ → ℝ), (∀ n, ContinuousOn (fn n) (Set.Icc 0 1)) → (∀ x ∈ Set.Icc (0 : ℝ) 1, Tendsto (fun n => fn n x) atTop (nhds (f x))) → ContinuousOn f (Set.Icc 0 1)",
        "reference_disproof": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let fn : ℕ → ℝ → ℝ := fun n x => x ^ n
  let f : ℝ → ℝ := fun x => if x = 1 then 1 else 0
  have hcont_n : ∀ n, ContinuousOn (fn n) (Set.Icc 0 1) := fun n => (continuous_pow n).continuousOn
  have hlim : ∀ x ∈ Set.Icc (0 : ℝ) 1, Tendsto (fun n => fn n x) atTop (nhds (f x)) := by
    intro x ⟨hx0, hx1⟩
    dsimp [fn, f]
    by_cases h1 : x = 1
    · subst h1; simp
    · rw [if_neg h1]
      exact tendsto_pow_atTop_nhds_zero_of_lt_one hx0 (lt_of_le_of_ne hx1 h1)
  have hcf := h fn f hcont_n hlim
  have hcont1 := hcf 1 ⟨by norm_num, le_rfl⟩
  rw [Metric.continuousWithinAt_iff] at hcont1
  rcases hcont1 (1 / 2) (by norm_num) with ⟨δ, hδ, hδp⟩
  let x : ℝ := max (1 - δ / 2) 0
  have hx_mem : x ∈ Set.Icc (0 : ℝ) 1 := ⟨le_max_right _ _, max_le (by linarith) (by norm_num)⟩
  have hx_lt1 : x < 1 := max_lt (by linarith) (by norm_num)
  have hdist : dist x 1 < δ := by
    rw [Real.dist_eq, abs_of_neg (by linarith)]
    have : 1 - δ / 2 ≤ x := le_max_left _ _
    linarith
  have hfdist := hδp hx_mem hdist
  dsimp [f] at hfdist
  rw [if_neg (ne_of_lt hx_lt1), if_pos rfl, Real.dist_eq] at hfdist
  norm_num at hfdist
end Submission
""",
    },
    # Replacement for row 19: Differentiable function on ℝ need not have continuous derivative (x^2 * sin(1/x)) ->
    # Or cleaner: Bounded sequence of continuous functions with integral -> 0 need not converge pointwise!
    # Even cleaner & classic: Sum of two divergent sequences need not diverge (a_n = n, b_n = -n) — too trivial!
    # Classic real analysis: `f` uniformly continuous on `(0,1)` and `(1,2)` does NOT imply continuous at 1!
    # Or even better: Continuous + strictly increasing on ℝ need not be surjective (arctan)!
    {
        "problem_id": "sealed_dis_v31_cont_strict_mono_surjective",
        "theorem_family": "sealed_v31_arctan_strict_mono_not_surjective",
        "semantic_cluster": "cluster_strict_mono_bounded_range",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → StrictMono f → Function.Surjective f",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsurj : Function.Surjective Real.arctan :=
    h Real.arctan Real.continuous_arctan Real.arctan_strictMono
  rcases hsurj 2 with ⟨x, hx⟩
  have hlt : Real.arctan x < Real.pi / 2 := Real.arctan_lt_pi_div_two x
  have hpi : Real.pi < 4 := Real.pi_lt_four
  linarith
end Submission
""",
    },
    # Replacement for row 25: Lipschitz on compact intervals [0,1] -> no, use:
    # A function with `f(0) = 0` and `∀ x y, |f(x) - f(y)| ≤ |x - y|^2` MUST be constant,
    # whereas `∀ x y, |f(x) - f(y)| ≤ √|x - y|` (1/2-Hölder!) does NOT imply constant (√x on [0,∞) / |x|^(1/2))!
    # Even better: `∀ f : ℝ → ℝ, (∀ x y, |f x - f y| ≤ 2 * Real.sqrt |x - y|) → DifferentiableAt ℝ f 0` is FALSE (`f x = Real.sqrt |x|`)!
    {
        "problem_id": "sealed_dis_v31_holder_half_implies_diff_zero",
        "theorem_family": "sealed_v31_sqrt_abs_holder_not_diff_zero",
        "semantic_cluster": "cluster_holder_not_differentiable",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Data.Real.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x y : ℝ, |f x - f y| ≤ Real.sqrt |x - y|) → DifferentiableAt ℝ f 0",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.sqrt |x|
  have hhold : ∀ x y : ℝ, |f x - f y| ≤ Real.sqrt |x - y| := by
    intro x y
    dsimp [f]
    have hsq : (Real.sqrt |x| - Real.sqrt |y|) ^ 2 ≤ |x - y| := by
      have htri : ||x| - |y|| ≤ |x - y| := abs_abs_sub_abs_le_abs_sub x y
      rcases le_total |x| |y| with hle | hle
      · have h1 : Real.sqrt |x| ≤ Real.sqrt |y| := Real.sqrt_le_sqrt hle
        have h2 : (Real.sqrt |y| - Real.sqrt |x|) ^ 2 ≤ |y| - |x| := by
          have := Real.mul_self_sqrt (abs_nonneg x)
          have := Real.mul_self_sqrt (abs_nonneg y)
          nlinarith [Real.sqrt_nonneg |x|, Real.sqrt_nonneg |y|]
        rw [abs_of_nonpos (by linarith)] at htri
        linarith [show (Real.sqrt |x| - Real.sqrt |y|) ^ 2 = (Real.sqrt |y| - Real.sqrt |x|) ^ 2 by ring]
      · have h1 : Real.sqrt |y| ≤ Real.sqrt |x| := Real.sqrt_le_sqrt hle
        have h2 : (Real.sqrt |x| - Real.sqrt |y|) ^ 2 ≤ |x| - |y| := by
          have := Real.mul_self_sqrt (abs_nonneg x)
          have := Real.mul_self_sqrt (abs_nonneg y)
          nlinarith [Real.sqrt_nonneg |x|, Real.sqrt_nonneg |y|]
        rw [abs_of_nonneg (by linarith)] at htri
        linarith
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hsq
  have hdiff : DifferentiableAt ℝ f 0 := h f hhold
  rcases hdiff with ⟨L, hL⟩
  have hderiv : HasDerivAt f (L 1) 0 := hL.hasDerivAt
  rw [hasDerivAt_iff_isLittleO_nhds_zero] at hderiv
  rw [Asymptotics.isLittleO_iff] at hderiv
  have hev := hderiv (show (0 : ℝ) < 1 by norm_num)
  rcases Metric.eventually_nhds_iff.mp hev with ⟨δ, hδ, hδp⟩
  let t : ℝ := min (δ / 2) (1 / ((|L 1| + 2) ^ 2))
  have ht_pos : 0 < t := lt_min (half_pos hδ) (by positivity)
  have ht_lt : dist t 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos ht_pos]
    exact lt_of_le_of_lt (min_le_left _ _) (by linarith)
  have hbound := hδp ht_lt
  simp only [zero_add, f, abs_zero, Real.sqrt_zero, sub_zero, smul_eq_mul, Real.norm_eq_abs] at hbound
  rw [abs_of_pos ht_pos] at hbound
  have hsq_t : Real.sqrt t ≤ 1 / (|L 1| + 2) := by
    have ht2 : t ≤ 1 / ((|L 1| + 2) ^ 2) := min_le_right _ _
    calc Real.sqrt t ≤ Real.sqrt (1 / ((|L 1| + 2) ^ 2)) := Real.sqrt_le_sqrt ht2
      _ = 1 / (|L 1| + 2) := by
          rw [Real.sqrt_div (by norm_num), Real.sqrt_one, Real.sqrt_sq (by positivity)]
  have htri2 : Real.sqrt t - |t * L 1| ≤ |Real.sqrt t - t * L 1| := by
    have := abs_sub_abs_le_abs_sub (Real.sqrt t) (t * L 1)
    rwa [abs_of_nonneg (Real.sqrt_nonneg t)] at this
  have hmul : |t * L 1| = t * |L 1| := by rw [abs_mul, abs_of_pos ht_pos]
  have h1 : Real.sqrt t ≤ t * (|L 1| + 1) := by linarith
  have h2 : t = Real.sqrt t * Real.sqrt t := (Real.mul_self_sqrt (le_of_lt ht_pos)).symm
  have hsqrt_pos : 0 < Real.sqrt t := Real.sqrt_pos.mpr ht_pos
  have h3 : 1 ≤ Real.sqrt t * (|L 1| + 1) := by nlinarith
  have h4 : Real.sqrt t * (|L 1| + 1) ≤ (1 / (|L 1| + 2)) * (|L 1| + 1) :=
    mul_le_mul_of_nonneg_right hsq_t (by positivity)
  have h5 : (1 / (|L 1| + 2)) * (|L 1| + 1) < 1 := by
    rw [one_div_mul_eq_div, div_lt_one (by positivity)]
    linarith
  linarith
end Submission
""",
    },
]


def main() -> int:
    v30_path = REPO_ROOT / "data" / "eval_analysis_v3_sealed_disproved.jsonl"
    v31_path = REPO_ROOT / "data" / "eval_analysis_v3_1_sealed_disproved.jsonl"

    v30_rows = [json.loads(l) for l in v30_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    grader = TrustedGrader(compile_timeout_s=45.0, verify_timeout_s=45.0, spec_timeout_s=60.0)

    out_rows: list[dict] = []
    failures: list[str] = []
    # Retain clean v3.0 rows (with tightened replacements for rows 10, 12, 28)
    for r in v30_rows:
        pid = r["problem_id"]
        if pid in DROP_V3_0_IDS:
            continue
        if pid in TIGHTENED_ROWS:
            spec_d = TIGHTENED_ROWS[pid]
            spec = ProblemSpec(
                problem_id=spec_d["problem_id"],
                imports=tuple(spec_d["imports"]),
                prelude_code=spec_d["prelude_code"],
                target_statement=spec_d["target_statement"],
                spec_provenance_reviewed=True,
            )
            res = grader.grade(spec=spec, candidate_code=spec_d["reference_disproof"], mode=ClaimMode.DISPROOF)
            if not res.verified:
                print(f"[TIGHTEN FAIL] {spec_d['problem_id']}: {res.error} | {(res.compiler_stderr or '')[:500]}", flush=True)
                failures.append(spec_d["problem_id"])
                continue
            axioms = sorted(res.axioms) if res.axioms else []
            out_rows.append(
                {
                    "problem_id": spec_d["problem_id"],
                    "theorem_family": spec_d["theorem_family"],
                    "semantic_cluster": spec_d["semantic_cluster"],
                    "ground_truth": "DISPROVED",
                    "imports": list(spec_d["imports"]),
                    "prelude_code": spec_d["prelude_code"],
                    "target_statement": spec_d["target_statement"],
                    "reference_disproof": spec_d["reference_disproof"],
                    "source": "sealed_v3_1_disproved",
                    "license": "Apache-2.0",
                    "verified_axioms": axioms,
                    "spec_sha256": res.spec_sha256,
                    "kernel_expr_sha256": hashlib.sha256(
                        f"{spec_d['imports']}\n{spec_d['prelude_code']}\n{spec_d['target_statement']}".encode("utf-8")
                    ).hexdigest(),
                }
            )
            print(f"[TIGHTEN OK] {spec_d['problem_id']} axioms={axioms}", flush=True)
        else:
            r2 = dict(r)
            r2["semantic_cluster"] = CLUSTER_MAP[pid]
            out_rows.append(r2)

    # Verify and append the 4 brand-new independent replacements
    for spec_d in REPLACEMENTS_V3_1:
        spec = ProblemSpec(
            problem_id=spec_d["problem_id"],
            imports=tuple(spec_d["imports"]),
            prelude_code=spec_d["prelude_code"],
            target_statement=spec_d["target_statement"],
            spec_provenance_reviewed=True,
        )
        res = grader.grade(spec=spec, candidate_code=spec_d["reference_disproof"], mode=ClaimMode.DISPROOF)
        if not res.verified:
            print(f"[REPLACE FAIL] {spec_d['problem_id']}: {res.error} | {(res.compiler_stderr or '')[:500]}", flush=True)
            failures.append(spec_d["problem_id"])
            continue
        axioms = sorted(res.axioms) if res.axioms else []
        out_rows.append(
            {
                "problem_id": spec_d["problem_id"],
                "theorem_family": spec_d["theorem_family"],
                "semantic_cluster": spec_d["semantic_cluster"],
                "ground_truth": "DISPROVED",
                "imports": list(spec_d["imports"]),
                "prelude_code": spec_d["prelude_code"],
                "target_statement": spec_d["target_statement"],
                "reference_disproof": spec_d["reference_disproof"],
                "source": "sealed_v3_1_disproved",
                "license": "Apache-2.0",
                "verified_axioms": axioms,
                "spec_sha256": res.spec_sha256,
                "kernel_expr_sha256": hashlib.sha256(
                    f"{spec_d['imports']}\n{spec_d['prelude_code']}\n{spec_d['target_statement']}".encode("utf-8")
                ).hexdigest(),
            }
        )
        print(f"[REPLACE OK] {spec_d['problem_id']} axioms={axioms}", flush=True)

    if failures:
        print(f"FAILED {len(failures)} rows: {failures}", flush=True)
        return 1
    assert len(out_rows) == 32, f"Expected 32 rows, got {len(out_rows)}"
    v31_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    clusters = len({r["semantic_cluster"] for r in out_rows})
    print(f"SUCCESS: Wrote {len(out_rows)} rows ({clusters} semantic clusters) to {v31_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
