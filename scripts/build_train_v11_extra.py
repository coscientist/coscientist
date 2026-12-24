#!/usr/bin/env python3
"""
Build and double-kernel verify 36 brand-new high-signal training problems for `rlvr-v11`
(`data/train_v11_extra.jsonl`) directly implementing Opus 5.6's `v10 -> v11` P3 data plan:

  20 PROVED theorems:
    - 6 StrictConvexOn / StrictConcaveOn goals on polynomials & rationals (NO `Convex.SpecificFunctions` import!)
    - 4 ContDiff goals built from components
    - 4 LipschitzWith / LipschitzOnWith <-> dist conversions
    - 3 Set-integral / interval-integral splitting theorems
    - 3 CauchySeq / filter limit theorems

  16 DISPROVED conjectures (strictly excluding √-diff, sin(x²), cbrt inverse, exp/log convexity):
    - 4 explicit one-sided inverse / bijection-failure function pairs on ℕ
    - 4 sin(1/x)-type / open-interval (0,1) / (0,∞) oscillation & unboundedness counterexamples
    - 4 difference-tends-to-zero product/square/composition counterexamples
    - 4 explicit ε-N / ε-δ non-Cauchy & non-uniform-continuity counterexamples

Strictly cross-quarantined against ALL frozen/fresh/sealed eval suites, `probe_v9_60.jsonl`,
`train_v9_clean.jsonl`, and `train_v10_extra.jsonl`, and double-kernel verified in Lean 4.36.0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader import ClaimMode, ProblemSpec, TrustedGrader
from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
)

SPECS: list[dict] = [
    # =========================================================================
    # A. 6 StrictConvexOn / StrictConcaveOn goals WITHOUT Convex.SpecificFunctions
    # =========================================================================
    {
        "problem_id": "prove_v11_strictConvexOn_sq_univ",
        "theorem_family": "train_v11_strict_convex_sq",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Convex.Slope", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "StrictConvexOn ℝ Set.univ (fun x : ℝ => x ^ 2)",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem proof : Spec.TargetStatement := by
  refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  have hne : x - y ≠ 0 := sub_ne_zero.mpr hxy
  have hsq : 0 < (x - y) ^ 2 := sq_pos_of_ne_zero hne
  have hid : a * x ^ 2 + b * y ^ 2 - (a * x + b * y) ^ 2 = a * b * (x - y) ^ 2 := by
    have hb1 : b = 1 - a := by linarith
    rw [hb1]; ring
  have hpos : 0 < a * b * (x - y) ^ 2 := by positivity
  linarith
end Submission
""",
    },
    {
        "problem_id": "prove_v11_strictConcaveOn_neg_sq_univ",
        "theorem_family": "train_v11_strict_concave_neg_sq",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Convex.Slope", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "StrictConcaveOn ℝ Set.univ (fun x : ℝ => -(x ^ 2))",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem proof : Spec.TargetStatement := by
  refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  have hne : x - y ≠ 0 := sub_ne_zero.mpr hxy
  have hsq : 0 < (x - y) ^ 2 := sq_pos_of_ne_zero hne
  have hid : -(a * x + b * y) ^ 2 - (a * -(x ^ 2) + b * -(y ^ 2)) = a * b * (x - y) ^ 2 := by
    have hb1 : b = 1 - a := by linarith
    rw [hb1]; ring
  have hpos : 0 < a * b * (x - y) ^ 2 := by positivity
  linarith
end Submission
""",
    },
    {
        "problem_id": "prove_v11_strictConvexOn_cube_Ioi",
        "theorem_family": "train_v11_strict_convex_cube_ioi",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Convex.Slope", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "StrictConvexOn ℝ (Set.Ioi (0 : ℝ)) (fun x : ℝ => x ^ 3)",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem proof : Spec.TargetStatement := by
  refine strictConvexOn_of_slope_strict_mono_adjacent (convex_Ioi (0 : ℝ)) ?_
  intro x y z hx hz hxy hyz
  have hx0 : 0 < x := hx
  have hy0 : 0 < y := lt_trans hx0 hxy
  have hz0 : 0 < z := hz
  have h1 : y - x ≠ 0 := by linarith
  have h2 : z - y ≠ 0 := by linarith
  have hl : (y ^ 3 - x ^ 3) / (y - x) = y ^ 2 + y * x + x ^ 2 := by field_simp; ring
  have hr : (z ^ 3 - y ^ 3) / (z - y) = z ^ 2 + z * y + y ^ 2 := by field_simp; ring
  rw [hl, hr]
  nlinarith
end Submission
""",
    },
    {
        "problem_id": "prove_v11_strictConvexOn_inv_Ioi",
        "theorem_family": "train_v11_strict_convex_inv_ioi",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Convex.Slope", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "StrictConvexOn ℝ (Set.Ioi (0 : ℝ)) (fun x : ℝ => x⁻¹)",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem proof : Spec.TargetStatement := by
  refine strictConvexOn_of_slope_strict_mono_adjacent (convex_Ioi (0 : ℝ)) ?_
  intro x y z hx hz hxy hyz
  have hx0 : 0 < x := hx
  have hy0 : 0 < y := lt_trans hx0 hxy
  have hz0 : 0 < z := hz
  have h1 : y - x ≠ 0 := by linarith
  have h2 : z - y ≠ 0 := by linarith
  have hxne : x ≠ 0 := ne_of_gt hx0
  have hyne : y ≠ 0 := ne_of_gt hy0
  have hzne : z ≠ 0 := ne_of_gt hz0
  have hl : (y⁻¹ - x⁻¹) / (y - x) = -(1 / (x * y)) := by field_simp; ring
  have hr : (z⁻¹ - y⁻¹) / (z - y) = -(1 / (y * z)) := by field_simp; ring
  rw [hl, hr]
  have hlt : 1 / (y * z) < 1 / (x * y) := by
    apply one_div_lt_one_div_of_lt (by positivity)
    nlinarith
  linarith
end Submission
""",
    },
    {
        "problem_id": "prove_v11_strictConvexOn_quartic_plus_sq",
        "theorem_family": "train_v11_strict_convex_quartic_sq",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Convex.Slope", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "StrictConvexOn ℝ Set.univ (fun x : ℝ => x ^ 4 + x ^ 2)",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem proof : Spec.TargetStatement := by
  refine strictConvexOn_of_slope_strict_mono_adjacent convex_univ ?_
  intro x y z _ _ hxy hyz
  have h1 : y - x ≠ 0 := by linarith
  have h2 : z - y ≠ 0 := by linarith
  have hl : ((y ^ 4 + y ^ 2) - (x ^ 4 + x ^ 2)) / (y - x) = (y ^ 3 + y ^ 2 * x + y * x ^ 2 + x ^ 3) + (y + x) := by
    field_simp; ring
  have hr : ((z ^ 4 + z ^ 2) - (y ^ 4 + y ^ 2)) / (z - y) = (z ^ 3 + z ^ 2 * y + z * y ^ 2 + y ^ 3) + (z + y) := by
    field_simp; ring
  rw [hl, hr]
  have hdiff : (z ^ 3 + z ^ 2 * y + z * y ^ 2 + y ^ 3) - (y ^ 3 + y ^ 2 * x + y * x ^ 2 + x ^ 3) =
      (z - x) * (z ^ 2 + z * x + x ^ 2 + y * (z + x) + y ^ 2) := by ring
  have hquad : 0 ≤ z ^ 2 + z * x + x ^ 2 + y * (z + x) + y ^ 2 := by
    have : 2 * (z ^ 2 + z * x + x ^ 2 + y * (z + x) + y ^ 2) =
        (z + x) ^ 2 + (z + y) ^ 2 + (x + y) ^ 2 := by ring
    nlinarith [sq_nonneg (z + x), sq_nonneg (z + y), sq_nonneg (x + y)]
  have hzx : 0 < z - x := by linarith
  nlinarith
end Submission
""",
    },
    {
        "problem_id": "prove_v11_strictConcaveOn_rational_Ici",
        "theorem_family": "train_v11_strict_concave_rat_ici",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Convex.Slope", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "StrictConcaveOn ℝ (Set.Ici (0 : ℝ)) (fun x : ℝ => x / (1 + x))",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem proof : Spec.TargetStatement := by
  refine strictConcaveOn_of_slope_strict_anti_adjacent (convex_Ici (0 : ℝ)) ?_
  intro x y z hx hz hxy hyz
  have hx0 : 0 ≤ x := hx
  have hy0 : 0 < y := lt_of_le_of_lt hx0 hxy
  have hz0 : 0 < z := lt_trans hy0 hyz
  have h1 : y - x ≠ 0 := by linarith
  have h2 : z - y ≠ 0 := by linarith
  have hdx : 1 + x ≠ 0 := by positivity
  have hdy : 1 + y ≠ 0 := by positivity
  have hdz : 1 + z ≠ 0 := by positivity
  have hl : (y / (1 + y) - x / (1 + x)) / (y - x) = 1 / ((1 + x) * (1 + y)) := by
    field_simp; ring
  have hr : (z / (1 + z) - y / (1 + y)) / (z - y) = 1 / ((1 + y) * (1 + z)) := by
    field_simp; ring
  rw [hl, hr]
  apply one_div_lt_one_div_of_lt (by positivity)
  nlinarith
end Submission
""",
    },
    # =========================================================================
    # B. 4 ContDiff goals built from components
    # =========================================================================
    {
        "problem_id": "prove_v11_contDiff_cubic_poly",
        "theorem_family": "train_v11_contdiff_cubic",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Calculus.ContDiff.Operations", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "ContDiff ℝ ⊤ (fun x : ℝ => x ^ 3 - 2 * x ^ 2 + 5 * x - 1)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  unfold Spec.TargetStatement
  fun_prop
end Submission
""",
    },
    {
        "problem_id": "prove_v11_contDiff_rational_one_plus_sq",
        "theorem_family": "train_v11_contdiff_rat_sq",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Calculus.ContDiff.Operations", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "ContDiff ℝ ⊤ (fun x : ℝ => (x + 1) / (1 + x ^ 2))",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  refine (contDiff_id.add contDiff_const).div (contDiff_const.add (contDiff_id.pow 2)) ?_
  intro x
  positivity
end Submission
""",
    },
    {
        "problem_id": "prove_v11_contDiff_comp_mul_self",
        "theorem_family": "train_v11_contdiff_comp_mul",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Calculus.ContDiff.Operations", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, ContDiff ℝ 2 f → ContDiff ℝ 2 g → ContDiff ℝ 2 (fun x => f (g x) * g x)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f g hf hg
  exact (hf.comp hg).mul hg
end Submission
""",
    },
    {
        "problem_id": "prove_v11_contDiff_inv_shifted_sq",
        "theorem_family": "train_v11_contdiff_inv_shift",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Calculus.ContDiff.Operations", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "ContDiff ℝ ⊤ (fun x : ℝ => (1 + (x - 1) ^ 2)⁻¹)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  refine (contDiff_const.add ((contDiff_id.sub contDiff_const).pow 2)).inv ?_
  intro x
  change 1 + (x - 1) ^ 2 ≠ 0
  positivity
end Submission
""",
    },
    # =========================================================================
    # C. 4 LipschitzWith / LipschitzOnWith <-> dist conversions
    # =========================================================================
    {
        "problem_id": "prove_v11_lipschitzWith_affine_real",
        "theorem_family": "train_v11_lip_affine",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Antilipschitz", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a b : ℝ, LipschitzWith (Real.toNNReal |a|) (fun x : ℝ => a * x + b)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b x y
  rw [edist_dist, edist_dist]
  have h1 : dist (a * x + b) (a * y + b) ≤ |a| * dist x y := by
    rw [Real.dist_eq, Real.dist_eq]
    have : (a * x + b) - (a * y + b) = a * (x - y) := by ring
    rw [this, abs_mul]
  calc ENNReal.ofReal (dist (a * x + b) (a * y + b))
      ≤ ENNReal.ofReal (|a| * dist x y) := ENNReal.ofReal_le_ofReal h1
    _ = ENNReal.ofReal |a| * ENNReal.ofReal (dist x y) := ENNReal.ofReal_mul (abs_nonneg a)
    _ = ↑(Real.toNNReal |a|) * ENNReal.ofReal (dist x y) := rfl
end Submission
""",
    },
    {
        "problem_id": "prove_v11_lipschitzWith_abs_one",
        "theorem_family": "train_v11_lip_abs_one",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Antilipschitz", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "LipschitzWith 1 (fun x : ℝ => |x|)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y
  rw [ENNReal.coe_one, one_mul, edist_dist, edist_dist]
  apply ENNReal.ofReal_le_ofReal
  rw [Real.dist_eq, Real.dist_eq]
  exact abs_abs_sub_abs_le_abs_sub x y
end Submission
""",
    },
    {
        "problem_id": "prove_v11_lipschitzWith_max_const",
        "theorem_family": "train_v11_lip_max_const",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Antilipschitz", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ c : ℝ, LipschitzWith 1 (fun x : ℝ => max x c)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro c x y
  rw [ENNReal.coe_one, one_mul, edist_dist, edist_dist]
  apply ENNReal.ofReal_le_ofReal
  rw [Real.dist_eq, Real.dist_eq]
  exact abs_max_sub_max_le_abs x y c
end Submission
""",
    },
    {
        "problem_id": "prove_v11_lipschitzOnWith_sq_Icc",
        "theorem_family": "train_v11_lip_on_sq_icc",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Antilipschitz", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "LipschitzOnWith 2 (fun x : ℝ => x ^ 2) (Set.Icc (0 : ℝ) 1)",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x hx y hy
  rw [edist_dist, edist_dist]
  have h1 : dist (x ^ 2) (y ^ 2) ≤ 2 * dist x y := by
    rw [Real.dist_eq, Real.dist_eq]
    have hid : x ^ 2 - y ^ 2 = (x + y) * (x - y) := by ring
    rw [hid, abs_mul]
    have hxy : |x + y| ≤ 2 := by
      rw [abs_of_nonneg (by linarith [hx.1, hy.1])]
      linarith [hx.2, hy.2]
    exact mul_le_mul_of_nonneg_right hxy (abs_nonneg (x - y))
  calc ENNReal.ofReal (dist (x ^ 2) (y ^ 2))
      ≤ ENNReal.ofReal (2 * dist x y) := ENNReal.ofReal_le_ofReal h1
    _ = ENNReal.ofReal 2 * ENNReal.ofReal (dist x y) := ENNReal.ofReal_mul (by norm_num)
    _ = (2 : NNReal) * ENNReal.ofReal (dist x y) := by norm_num
end Submission
""",
    },
    # =========================================================================
    # D. 3 Set-integral / interval-integral splitting theorems
    # =========================================================================
    {
        "problem_id": "prove_v11_setIntegral_union_disjoint_pair",
        "theorem_family": "train_v11_setintegral_union",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus", "Mathlib.Tactic"],
        "prelude_code": "open MeasureTheory Set",
        "target_statement": "∀ (f : ℝ → ℝ) (s t : Set ℝ), Disjoint s t → MeasurableSet t → IntegrableOn f s volume → IntegrableOn f t volume → (∫ x in s ∪ t, f x) = (∫ x in s, f x) + (∫ x in t, f x)",
        "reference_solution": """import Spec
open MeasureTheory Set

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f s t hdisj ht hfs hft
  exact setIntegral_union hdisj ht hfs hft
end Submission
""",
    },
    {
        "problem_id": "prove_v11_intervalIntegral_add_adjacent",
        "theorem_family": "train_v11_intervalintegral_add",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus", "Mathlib.Tactic"],
        "prelude_code": "open MeasureTheory",
        "target_statement": "∀ (f : ℝ → ℝ) (a b c : ℝ), IntervalIntegrable f volume a b → IntervalIntegrable f volume b c → (∫ x in a..b, f x) + (∫ x in b..c, f x) = ∫ x in a..c, f x",
        "reference_solution": """import Spec
open MeasureTheory

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f a b c hab hbc
  exact intervalIntegral.integral_add_adjacent_intervals hab hbc
end Submission
""",
    },
    {
        "problem_id": "prove_v11_intervalIntegral_const_linear",
        "theorem_family": "train_v11_intervalintegral_const",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus", "Mathlib.Tactic"],
        "prelude_code": "open MeasureTheory",
        "target_statement": "∀ (a b c : ℝ), (∫ _ in a..b, c) = (b - a) * c",
        "reference_solution": """import Spec
open MeasureTheory

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b c
  simp [intervalIntegral.integral_const, smul_eq_mul]
end Submission
""",
    },
    # =========================================================================
    # E. 3 CauchySeq / filter limit theorems
    # =========================================================================
    {
        "problem_id": "prove_v11_cauchySeq_add_real",
        "theorem_family": "train_v11_cauchy_add",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ u v : ℕ → ℝ, CauchySeq u → CauchySeq v → CauchySeq (fun n => u n + v n)",
        "reference_solution": """import Spec
open Filter

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u v hu hv
  rw [Metric.cauchySeq_iff] at hu hv ⊢
  intro ε hε
  obtain ⟨N1, hN1⟩ := hu (ε / 2) (half_pos hε)
  obtain ⟨N2, hN2⟩ := hv (ε / 2) (half_pos hε)
  refine ⟨max N1 N2, fun m hm n hn => ?_⟩
  have h1 := hN1 m (le_trans (le_max_left _ _) hm) n (le_trans (le_max_left _ _) hn)
  have h2 := hN2 m (le_trans (le_max_right _ _) hm) n (le_trans (le_max_right _ _) hn)
  rw [Real.dist_eq] at h1 h2 ⊢
  have hid : (u m + v m) - (u n + v n) = (u m - u n) + (v m - v n) := by ring
  rw [hid]
  have htri := abs_add_le (u m - u n) (v m - v n)
  linarith
end Submission
""",
    },
    {
        "problem_id": "prove_v11_tendsto_const_div_linear",
        "theorem_family": "train_v11_tendsto_div_lin",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ c : ℝ, 0 < c → Tendsto (fun n : ℕ => c / ((n : ℝ) + 2)) atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro c hc
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨N, hN⟩ := exists_nat_gt (c / ε)
  refine ⟨N, fun n hn => ?_⟩
  have hden : 0 < (n : ℝ) + 2 := by positivity
  rw [Real.dist_eq, sub_zero, abs_of_pos (div_pos hc hden), div_lt_iff₀ hden]
  have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have hmul : c / ε * ε < ((n : ℝ) + 2) * ε := mul_lt_mul_of_pos_right (by linarith) hε
  have hsimp : c / ε * ε = c := by field_simp
  linarith
end Submission
""",
    },
    {
        "problem_id": "prove_v11_cauchySeq_const_mul",
        "theorem_family": "train_v11_cauchy_const_mul",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ (c : ℝ) (u : ℕ → ℝ), CauchySeq u → CauchySeq (fun n => c * u n)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro c u hu
  rw [Metric.cauchySeq_iff] at hu ⊢
  intro ε hε
  have hcpos : 0 < |c| + 1 := by positivity
  obtain ⟨N, hN⟩ := hu (ε / (|c| + 1)) (div_pos hε hcpos)
  refine ⟨N, fun m hm n hn => ?_⟩
  have h1 := hN m hm n hn
  rw [Real.dist_eq] at h1 ⊢
  have hid : c * u m - c * u n = c * (u m - u n) := by ring
  rw [hid, abs_mul]
  have hle : |c| * |u m - u n| ≤ (|c| + 1) * |u m - u n| :=
    mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg _)
  have hlt : (|c| + 1) * |u m - u n| < (|c| + 1) * (ε / (|c| + 1)) :=
    mul_lt_mul_of_pos_left h1 hcpos
  have hsimp : (|c| + 1) * (ε / (|c| + 1)) = ε := by
    have : |c| + 1 ≠ 0 := ne_of_gt hcpos
    field_simp
  linarith
end Submission
""",
    },
    # =========================================================================
    # F. 4 Explicit one-sided inverse / bijection-failure pairs on ℕ (DISPROVED)
    # =========================================================================
    {
        "problem_id": "false_v11_left_inv_nat_is_right_inv",
        "theorem_family": "train_v11_left_inv_nat",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℕ → ℕ, (∀ n, g (f n) = n) → ∀ n, f (g n) = n",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h (fun n => n + 1) (fun n => n - 1) (fun n => by omega) 0
  omega
end Submission
""",
    },
    {
        "problem_id": "false_v11_inj_nat_is_surj",
        "theorem_family": "train_v11_inj_nat_surj",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℕ → ℕ, Function.Injective f → Function.Surjective f",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsurj := h (fun n => n + 1) (fun a b hab => by dsimp at hab; omega)
  rcases hsurj 0 with ⟨k, hk⟩
  dsimp at hk
  omega
end Submission
""",
    },
    {
        "problem_id": "false_v11_surj_nat_is_inj",
        "theorem_family": "train_v11_surj_nat_inj",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℕ → ℕ, Function.Surjective f → Function.Injective f",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hinj := h (fun n => n - 1) (fun y => ⟨y + 1, rfl⟩)
  have heq : (0 : ℕ) = 1 := hinj (by decide)
  omega
end Submission
""",
    },
    {
        "problem_id": "false_v11_comp_surj_implies_inner_surj",
        "theorem_family": "train_v11_comp_surj_inner",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℕ → ℕ, Function.Surjective (f ∘ g) → Function.Surjective g",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsurj := h (fun n => n - 1) (fun n => n + 1) (fun y => ⟨y, by simp⟩)
  rcases hsurj 0 with ⟨k, hk⟩
  dsimp at hk
  omega
end Submission
""",
    },
    # =========================================================================
    # G. 4 sin(1/x) / open-interval (0,1) & (0,∞) oscillation/unboundedness (DISPROVED)
    # =========================================================================
    {
        "problem_id": "false_v11_bounded_cont_Ioi_has_limit_at_zero",
        "theorem_family": "train_v11_sin_inv_limit_zero",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology Set",
        "target_statement": "∀ f : ℝ → ℝ, ContinuousOn f (Set.Ioi 0) → (∀ x > 0, |f x| ≤ 1) → ∃ L : ℝ, Tendsto f (𝓝[>] 0) (𝓝 L)",
        "reference_solution": """import Spec
open Filter Topology Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.sin (1 / x)
  have hf : ContinuousOn f (Set.Ioi 0) :=
    Real.continuous_sin.comp_continuousOn (continuousOn_const.div continuousOn_id (fun x hx => ne_of_gt hx))
  have hbd : ∀ x > 0, |f x| ≤ 1 := fun x _ => Real.abs_sin_le_one (1 / x)
  rcases h f hf hbd with ⟨L, hL⟩
  rw [Metric.tendsto_nhdsWithin_nhds] at hL
  rcases hL (1 / 2) (by norm_num) with ⟨δ, hδ, hclose⟩
  have hpi : (2 : ℝ) ≤ Real.pi := Real.two_le_pi
  obtain ⟨k, hk⟩ := exists_nat_gt (1 / δ + 1)
  have hk_pos : (0 : ℝ) < (k : ℝ) := lt_of_le_of_lt (by positivity) hk
  let u1 : ℝ := Real.pi / 2 + (k : ℝ) * (2 * Real.pi)
  let u2 : ℝ := 3 * Real.pi / 2 + (k : ℝ) * (2 * Real.pi)
  have hu1_gt : 1 / δ < u1 := by dsimp [u1]; nlinarith
  have hu2_gt : 1 / δ < u2 := by dsimp [u2]; nlinarith
  have hu1_pos : 0 < u1 := lt_trans (by positivity) hu1_gt
  have hu2_pos : 0 < u2 := lt_trans (by positivity) hu2_gt
  let x1 : ℝ := 1 / u1
  let x2 : ℝ := 1 / u2
  have hx1_pos : 0 < x1 := by dsimp [x1]; positivity
  have hx2_pos : 0 < x2 := by dsimp [x2]; positivity
  have hx1_lt : x1 < δ := by
    dsimp [x1]; rw [div_lt_iff₀ hu1_pos]
    have hmul := mul_lt_mul_of_pos_right hu1_gt hδ
    have hsimp : 1 / δ * δ = 1 := by field_simp
    linarith
  have hx2_lt : x2 < δ := by
    dsimp [x2]; rw [div_lt_iff₀ hu2_pos]
    have hmul := mul_lt_mul_of_pos_right hu2_gt hδ
    have hsimp : 1 / δ * δ = 1 := by field_simp
    linarith
  have hd1 : dist x1 0 < δ := by rw [Real.dist_eq, sub_zero, abs_of_pos hx1_pos]; exact hx1_lt
  have hd2 : dist x2 0 < δ := by rw [Real.dist_eq, sub_zero, abs_of_pos hx2_pos]; exact hx2_lt
  have d1 : dist (f x1) L < 1 / 2 := hclose hx1_pos hd1
  have d2 : dist (f x2) L < 1 / 2 := hclose hx2_pos hd2
  have hf1 : f x1 = 1 := by
    simp only [f, x1, u1, one_div_one_div]
    rw [Real.sin_add_nat_mul_two_pi, Real.sin_pi_div_two]
  have hf2 : f x2 = -1 := by
    simp only [f, x2, u2, one_div_one_div]
    rw [Real.sin_add_nat_mul_two_pi]
    have : 3 * Real.pi / 2 = Real.pi / 2 + Real.pi := by ring
    rw [this, Real.sin_add_pi, Real.sin_pi_div_two]
  rw [hf1, Real.dist_eq] at d1
  rw [hf2, Real.dist_eq] at d2
  have htri := abs_sub_le (1 : ℝ) L (-1)
  rw [abs_sub_comm L (-1)] at htri
  have htwo : |(1 : ℝ) - -1| = 2 := by norm_num
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v11_strictly_pos_cont_on_Ioo_has_pos_inf",
        "theorem_family": "train_v11_pos_cont_ioo_inf",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.Order.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, ContinuousOn f (Set.Ioo (0 : ℝ) 1) → (∀ x ∈ Set.Ioo (0 : ℝ) 1, 0 < f x) → ∃ c : ℝ, 0 < c ∧ ∀ x ∈ Set.Ioo (0 : ℝ) 1, c ≤ f x",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  rcases h id continuousOn_id (fun x hx => hx.1) with ⟨c, hc, hle⟩
  let x : ℝ := min (c / 2) (1 / 2)
  have hx_mem : x ∈ Set.Ioo (0 : ℝ) 1 :=
    ⟨lt_min (by linarith) (by norm_num), lt_of_le_of_lt (min_le_right _ _) (by norm_num)⟩
  have h1 := hle x hx_mem
  dsimp at h1
  have h2 : x ≤ c / 2 := min_le_left _ _
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v11_cont_on_Ioo_attains_max",
        "theorem_family": "train_v11_cont_ioo_max",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.Order.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, ContinuousOn f (Set.Ioo (0 : ℝ) 1) → (∀ x ∈ Set.Ioo (0 : ℝ) 1, 0 ≤ f x ∧ f x ≤ 1) → ∃ c ∈ Set.Ioo (0 : ℝ) 1, ∀ x ∈ Set.Ioo (0 : ℝ) 1, f x ≤ f c",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  rcases h id continuousOn_id (fun x hx => ⟨le_of_lt hx.1, le_of_lt hx.2⟩) with ⟨c, hc, hmax⟩
  have hmid : (c + 1) / 2 ∈ Set.Ioo (0 : ℝ) 1 := ⟨by linarith [hc.1], by linarith [hc.2]⟩
  have hle := hmax ((c + 1) / 2) hmid
  dsimp at hle
  linarith [hc.2]
end Submission
""",
    },
    {
        "problem_id": "false_v11_antitone_Ioi_bounded_above",
        "theorem_family": "train_v11_antitone_ioi_bdd",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, AntitoneOn f (Set.Ioi (0 : ℝ)) → (∀ x > 0, 0 ≤ f x) → ∃ M : ℝ, ∀ x > 0, f x ≤ M",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have ha : AntitoneOn (fun x : ℝ => 1 / x) (Set.Ioi 0) := by
    intro a ha b hb hab
    exact one_div_le_one_div_of_le ha hab
  rcases h (fun x => 1 / x) ha (fun x hx => by positivity) with ⟨M, hM⟩
  let K : ℝ := max M 0 + 1
  have hK : 0 < K := by dsimp [K]; linarith [le_max_right M 0]
  have h1 := hM (1 / K) (by positivity)
  rw [one_div_one_div] at h1
  dsimp [K] at h1
  linarith [le_max_left M 0]
end Submission
""",
    },
    # =========================================================================
    # H. 4 Difference-tends-to-zero product/square/composition failures (DISPROVED)
    # =========================================================================
    {
        "problem_id": "false_v11_diff_zero_implies_sq_diff_zero",
        "theorem_family": "train_v11_diff_zero_sq",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a b : ℕ → ℝ, Tendsto (fun n => a n - b n) atTop (𝓝 0) → Tendsto (fun n => (a n) ^ 2 - (b n) ^ 2) atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => (n : ℝ) + 1 / ((n : ℝ) + 1)
  let b : ℕ → ℝ := fun n => (n : ℝ)
  have hdiff : Tendsto (fun n => a n - b n) atTop (𝓝 0) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn => ?_⟩
    have hden : 0 < (n : ℝ) + 1 := by positivity
    have hsub : a n - b n = 1 / ((n : ℝ) + 1) := by dsimp [a, b]; ring
    rw [hsub, Real.dist_eq, sub_zero, abs_of_pos (by positivity), div_lt_iff₀ hden]
    have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have hmul : 1 / ε * ε < ((n : ℝ) + 1) * ε := mul_lt_mul_of_pos_right (by linarith) hε
    have hsimp : 1 / ε * ε = 1 := by field_simp
    linarith
  have hsq := h a b hdiff
  rw [Metric.tendsto_atTop] at hsq
  rcases hsq 1 zero_lt_one with ⟨N, hN⟩
  let m : ℕ := max N 1
  have hm := hN m (le_max_left N 1)
  have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast le_max_right N 1
  have hden : 0 < (m : ℝ) + 1 := by linarith
  have hge : 1 ≤ (a m) ^ 2 - (b m) ^ 2 := by
    dsimp [a, b]
    have hne : (m : ℝ) + 1 ≠ 0 := ne_of_gt hden
    have hid : ((m : ℝ) + 1 / ((m : ℝ) + 1)) ^ 2 - (m : ℝ) ^ 2 =
        (2 * (m : ℝ) * ((m : ℝ) + 1) + 1) / ((m : ℝ) + 1) ^ 2 := by field_simp; ring
    rw [hid, le_div_iff₀ (by positivity)]
    nlinarith
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (by linarith)] at hm
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v11_diff_zero_implies_cont_image_diff_zero",
        "theorem_family": "train_v11_diff_zero_cont_img",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ (f : ℝ → ℝ) (a b : ℕ → ℝ), Continuous f → Tendsto (fun n => a n - b n) atTop (𝓝 0) → Tendsto (fun n => f (a n) - f (b n)) atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => (n : ℝ) + 1 / ((n : ℝ) + 1)
  let b : ℕ → ℝ := fun n => (n : ℝ)
  have hdiff : Tendsto (fun n => a n - b n) atTop (𝓝 0) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn => ?_⟩
    have hden : 0 < (n : ℝ) + 1 := by positivity
    have hsub : a n - b n = 1 / ((n : ℝ) + 1) := by dsimp [a, b]; ring
    rw [hsub, Real.dist_eq, sub_zero, abs_of_pos (by positivity), div_lt_iff₀ hden]
    have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have hmul : 1 / ε * ε < ((n : ℝ) + 1) * ε := mul_lt_mul_of_pos_right (by linarith) hε
    have hsimp : 1 / ε * ε = 1 := by field_simp
    linarith
  have hsq := h (fun x => x ^ 2) a b (continuous_pow 2) hdiff
  rw [Metric.tendsto_atTop] at hsq
  rcases hsq 1 zero_lt_one with ⟨N, hN⟩
  let m : ℕ := max N 1
  have hm := hN m (le_max_left N 1)
  have hm1 : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast le_max_right N 1
  have hden : 0 < (m : ℝ) + 1 := by linarith
  have hge : 1 ≤ (a m) ^ 2 - (b m) ^ 2 := by
    dsimp [a, b]
    have hne : (m : ℝ) + 1 ≠ 0 := ne_of_gt hden
    have hid : ((m : ℝ) + 1 / ((m : ℝ) + 1)) ^ 2 - (m : ℝ) ^ 2 =
        (2 * (m : ℝ) * ((m : ℝ) + 1) + 1) / ((m : ℝ) + 1) ^ 2 := by field_simp; ring
    rw [hid, le_div_iff₀ (by positivity)]
    nlinarith
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (by linarith)] at hm
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v11_null_seq_mul_any_seq_tends_zero",
        "theorem_family": "train_v11_null_mul_any",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a b : ℕ → ℝ, Tendsto a atTop (𝓝 0) → Tendsto (fun n => a n * b n) atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  let b : ℕ → ℝ := fun n => (n : ℝ) + 1
  have ha : Tendsto a atTop (𝓝 0) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn => ?_⟩
    have hden : 0 < (n : ℝ) + 1 := by positivity
    dsimp [a]
    rw [Real.dist_eq, sub_zero, abs_of_pos (by positivity), div_lt_iff₀ hden]
    have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have hmul : 1 / ε * ε < ((n : ℝ) + 1) * ε := mul_lt_mul_of_pos_right (by linarith) hε
    have hsimp : 1 / ε * ε = 1 := by field_simp
    linarith
  have hprod := h a b ha
  have hconst : (fun n => a n * b n) = fun _ => (1 : ℝ) := by
    ext n; dsimp [a, b]
    have : (n : ℝ) + 1 ≠ 0 := by positivity
    field_simp
  rw [hconst] at hprod
  have heq : (0 : ℝ) = 1 := tendsto_nhds_unique hprod tendsto_const_nhds
  norm_num at heq
end Submission
""",
    },
    {
        "problem_id": "false_v11_sq_seq_converges_implies_converges",
        "theorem_family": "train_v11_sq_seq_conv",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∃ L : ℝ, Tendsto (fun n => (a n) ^ 2) atTop (𝓝 L)) → ∃ M : ℝ, Tendsto a atTop (𝓝 M)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => (-1 : ℝ) ^ n
  have hsq : ∃ L : ℝ, Tendsto (fun n => (a n) ^ 2) atTop (𝓝 L) := by
    refine ⟨1, ?_⟩
    have : (fun n => (a n) ^ 2) = fun _ => (1 : ℝ) := by
      ext n; dsimp [a]; rw [← pow_mul, mul_comm, pow_mul]; norm_num
    rw [this]; exact tendsto_const_nhds
  rcases h a hsq with ⟨M, hM⟩
  rw [Metric.tendsto_atTop] at hM
  rcases hM (1 / 2) (by norm_num) with ⟨N, hN⟩
  have d1 := hN (2 * N) (by omega)
  have d2 := hN (2 * N + 1) (by omega)
  have ha1 : a (2 * N) = 1 := by dsimp [a]; rw [pow_mul]; norm_num
  have ha2 : a (2 * N + 1) = -1 := by dsimp [a]; rw [pow_succ, pow_mul]; norm_num
  rw [ha1, Real.dist_eq] at d1
  rw [ha2, Real.dist_eq] at d2
  have htri := abs_sub_le (1 : ℝ) M (-1)
  rw [abs_sub_comm M (-1)] at htri
  have htwo : |(1 : ℝ) - -1| = 2 := by norm_num
  linarith
end Submission
""",
    },
    # =========================================================================
    # I. 4 Explicit ε-N / ε-δ non-Cauchy & non-uniform-continuity failures (DISPROVED)
    # =========================================================================
    {
        "problem_id": "false_v11_bounded_seq_even_subseq_converges",
        "theorem_family": "train_v11_even_subseq_conv",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, |a n| ≤ 1) → ∃ L : ℝ, Tendsto (fun n => a (2 * n)) atTop (𝓝 L)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => (-1 : ℝ) ^ (n / 2)
  have hbd : ∀ n, |a n| ≤ 1 := fun n => by dsimp [a]; rw [abs_pow, abs_neg, abs_one, one_pow]
  rcases h a hbd with ⟨L, hL⟩
  rw [Metric.tendsto_atTop] at hL
  rcases hL (1 / 2) (by norm_num) with ⟨N, hN⟩
  have d1 := hN (2 * N) (by omega)
  have d2 := hN (2 * N + 1) (by omega)
  have h1 : a (2 * (2 * N)) = 1 := by
    dsimp [a]
    have : 2 * (2 * N) / 2 = 2 * N := by omega
    rw [this, pow_mul]; norm_num
  have h2 : a (2 * (2 * N + 1)) = -1 := by
    dsimp [a]
    have : 2 * (2 * N + 1) / 2 = 2 * N + 1 := by omega
    rw [this, pow_succ, pow_mul]; norm_num
  rw [h1, Real.dist_eq] at d1
  rw [h2, Real.dist_eq] at d2
  have htri := abs_sub_le (1 : ℝ) L (-1)
  rw [abs_sub_comm L (-1)] at htri
  have htwo : |(1 : ℝ) - -1| = 2 := by norm_num
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v11_cauchy_even_subseq_implies_cauchy",
        "theorem_family": "train_v11_cauchy_even_subseq",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a : ℕ → ℝ, CauchySeq (fun n => a (2 * n)) → CauchySeq a",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => if n % 2 = 0 then 0 else 1
  have heven : CauchySeq (fun n => a (2 * n)) := by
    have : (fun n => a (2 * n)) = fun _ => (0 : ℝ) := by
      ext n; dsimp [a]; simp
    rw [this]; exact cauchySeq_const 0
  have hc := h a heven
  rw [Metric.cauchySeq_iff] at hc
  rcases hc (1 / 2) (by norm_num) with ⟨N, hN⟩
  have d := hN (2 * N) (by omega) (2 * N + 1) (by omega)
  have h0 : a (2 * N) = 0 := by dsimp [a]; rw [if_pos (by omega)]
  have h1 : a (2 * N + 1) = 1 := by dsimp [a]; rw [if_neg (by omega)]
  rw [h0, h1, Real.dist_eq] at d
  norm_num at d
end Submission
""",
    },
    {
        "problem_id": "false_v11_quadratic_lip_bound_implies_lipschitz",
        "theorem_family": "train_v11_quad_lip_global",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.Order.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x : ℝ, 0 ≤ f x) → (∀ x y : ℝ, |f x - f y| ≤ |x ^ 2 - y ^ 2|) → ∃ L : ℝ, ∀ x y : ℝ, |f x - f y| ≤ L * |x - y|",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  rcases h (fun x => x ^ 2) (continuous_pow 2) (fun x => sq_nonneg x) (fun _ _ => le_rfl) with ⟨L, hL⟩
  let x : ℝ := max L 0 + 1
  have h1 := hL (x + 1) x
  have hdiff : (x + 1) ^ 2 - x ^ 2 = 2 * x + 1 := by ring
  have hsub : (x + 1) - x = 1 := by ring
  rw [hdiff, hsub, abs_one, mul_one] at h1
  have hx0 : 0 ≤ x := by dsimp [x]; linarith [le_max_right L 0]
  rw [abs_of_nonneg (by linarith)] at h1
  have hxL : L + 1 ≤ x := by dsimp [x]; linarith [le_max_left L 0]
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v11_prod_unif_cont_real_is_unif_cont",
        "theorem_family": "train_v11_prod_unif_cont",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, (∀ ε > 0, ∃ δ > 0, ∀ x y : ℝ, |x - y| < δ → |f x - f y| < ε) → (∀ ε > 0, ∃ δ > 0, ∀ x y : ℝ, |x - y| < δ → |g x - g y| < ε) → ∀ ε > 0, ∃ δ > 0, ∀ x y : ℝ, |x - y| < δ → |f x * g x - f y * g y| < ε",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hid : ∀ ε > 0, ∃ δ > 0, ∀ x y : ℝ, |x - y| < δ → |id x - id y| < ε :=
    fun ε hε => ⟨ε, hε, fun _ _ hxy => hxy⟩
  rcases h id id hid hid 1 zero_lt_one with ⟨δ, hδ, hclose⟩
  let x : ℝ := 1 / δ + 1
  let y : ℝ := x + δ / 2
  have hxy : |x - y| < δ := by
    have : x - y = -(δ / 2) := by dsimp [y]; ring
    rw [this, abs_neg, abs_of_pos (by linarith)]
    linarith
  have h1 := hclose x y hxy
  dsimp [id] at h1
  have hdiff : x * x - y * y = -(δ * x + δ ^ 2 / 4) := by dsimp [y]; ring
  rw [hdiff, abs_neg] at h1
  have hx_pos : 0 < x := by dsimp [x]; positivity
  rw [abs_of_pos (by positivity)] at h1
  have hmul : δ * x = 1 + δ := by
    dsimp [x]
    have : δ ≠ 0 := ne_of_gt hδ
    field_simp
  nlinarith [sq_nonneg δ]
end Submission
""",
    },
]


def main() -> int:
    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [
        data_dir / "probe_v9_60.jsonl",
    ]
    sealed_v4 = data_dir / "eval_analysis_v4_sealed_100.jsonl"
    if sealed_v4.is_file():
        eval_paths.append(sealed_v4)

    assert_jsonl_dataset_quarantine(SPECS, eval_paths, allow_eval_module_imports=False)
    for prior in (data_dir / "train_v9_clean.jsonl", data_dir / "train_v10_extra.jsonl"):
        if prior.is_file():
            assert_jsonl_dataset_quarantine(SPECS, [prior], allow_eval_module_imports=True)
    print(f"[quarantine] PASS: all {len(SPECS)} v11 extra specs strictly disjoint!", flush=True)

    # Single-worker verification to keep RAM super light alongside sealed-v4 builder!
    grader = TrustedGrader(compile_timeout_s=45.0, verify_timeout_s=45.0, spec_timeout_s=60.0)
    failures: list[tuple[str, str]] = []
    for item in SPECS:
        spec = ProblemSpec(
            problem_id=item["problem_id"],
            imports=tuple(item["imports"]),
            prelude_code=item.get("prelude_code", ""),
            target_statement=item["target_statement"],
            spec_provenance_reviewed=True,
        )
        mode = ClaimMode.DISPROOF if item["ground_truth"] == "DISPROVED" else ClaimMode.PROOF
        res = grader.grade(spec=spec, candidate_code=item["reference_solution"], mode=mode)
        ok = bool(res.verified and str(res.outcome).upper() == item["ground_truth"].upper())
        if ok:
            print(f"  [OK]   {item['problem_id']}", flush=True)
        else:
            err = f"{res.outcome}: {res.error}\n{(res.compiler_stderr or '')[:400]}"
            print(f"  [FAIL] {item['problem_id']}: {err}", flush=True)
            failures.append((item["problem_id"], err))

    if failures:
        print(f"FAILED {len(failures)}/{len(SPECS)} specs!", file=sys.stderr)
        return 1

    out_rows = [
        {
            "problem_id": s["problem_id"],
            "theorem_family": s["theorem_family"],
            "ground_truth": s["ground_truth"],
            "imports": s["imports"],
            "prelude_code": s.get("prelude_code", ""),
            "target_statement": s["target_statement"],
            "source": "train_v11_extra_verified",
        }
        for s in SPECS
    ]
    out_path = data_dir / "train_v11_extra.jsonl"
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    pro = sum(1 for r in out_rows if r["ground_truth"] == "PROVED")
    dis = sum(1 for r in out_rows if r["ground_truth"] == "DISPROVED")
    print(f"SUCCESS: Verified and wrote {len(out_rows)} specs (PROVED={pro}, DISPROVED={dis}) to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
