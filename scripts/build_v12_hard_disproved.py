#!/usr/bin/env python3
"""
Build & double-kernel-verify 24 brand-new HARD DISPROVED analysis conjectures for Branch B
(`distill-v12`: High-Budget Deep Search + Thinking-Preserving Distillation).

Every conjecture:
  1. Has ZERO semantic/syntactic overlap with ALL 6 `DEFAULT_FROZEN_EVAL_FILENAMES` + `probe_v9_60.jsonl`.
  2. Requires genuine mathematical analysis counterexample construction (oscillatory/asymptotic/
     uniform-continuity/metric/topological/convexity/calculus/integral/complex estimates).
  3. Is double-kernel-verified locally via `TrustedGrader` (both `Spec` build AND `DISPROVED`
     reference counterexample proof pass Lean 4.36.0!).
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader.models import ClaimMode, GradeOutcome, ProblemSpec
from coscientist.grader.trusted_grader import TrustedGrader
from coscientist.quarantine import DEFAULT_FROZEN_EVAL_FILENAMES, assert_jsonl_dataset_quarantine

CONJECTURES: list[dict] = [
    {
        "problem_id": "false_v12_unif_cont_bounded_implies_tendsto_atTop",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology Real",
        "target_statement": "∀ f : ℝ → ℝ, UniformContinuous f → (∃ M : ℝ, ∀ x, |f x| ≤ M) → ∃ L : ℝ, Tendsto f atTop (𝓝 L)",
        "ref_disproof": """import Spec
open Filter Topology Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  have huc : UniformContinuous Real.sin := by
    rw [Metric.uniformContinuous_iff]
    intro ε hε
    refine ⟨ε, hε, fun x y hxy => ?_⟩
    rw [Real.dist_eq] at hxy ⊢
    exact lt_of_le_of_lt (Real.abs_sin_sub_sin_le x y) hxy
  refine ⟨Real.sin, huc, ⟨1, fun x => Real.abs_sin_le_one x⟩, ?_⟩
  intro L hL
  have h1 : Tendsto (fun n : ℕ => Real.sin (2 * Real.pi * n)) atTop (𝓝 L) :=
    hL.comp (tendsto_natCast_atTop_atTop.const_mul_atTop (by positivity : (0 : ℝ) < 2 * Real.pi))
  have h1' : (fun n : ℕ => Real.sin (2 * Real.pi * n)) = fun _ => (0 : ℝ) := by
    ext n
    have : 2 * Real.pi * (n : ℝ) = 0 + (n : ℝ) * (2 * Real.pi) := by ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_zero]
  rw [h1'] at h1
  have hL0 : L = 0 := tendsto_nhds_unique h1 tendsto_const_nhds
  have h2 : Tendsto (fun n : ℕ => Real.sin (Real.pi / 2 + 2 * Real.pi * n)) atTop (𝓝 L) := by
    refine hL.comp ?_
    exact tendsto_atTop_add_const_left atTop (Real.pi / 2)
      (tendsto_natCast_atTop_atTop.const_mul_atTop (by positivity : (0 : ℝ) < 2 * Real.pi))
  have h2' : (fun n : ℕ => Real.sin (Real.pi / 2 + 2 * Real.pi * n)) = fun _ => (1 : ℝ) := by
    ext n
    have : Real.pi / 2 + 2 * Real.pi * (n : ℝ) = Real.pi / 2 + (n : ℝ) * (2 * Real.pi) := by ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_pi_div_two]
  rw [h2', hL0] at h2
  have h10 : (0 : ℝ) = 1 := tendsto_nhds_unique h2 tendsto_const_nhds
  norm_num at h10
end Submission
""",
    },
    {
        "problem_id": "false_v12_diff_Ioi_bounded_implies_bounded_deriv",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, DifferentiableOn ℝ f (Set.Ioo (0 : ℝ) 1) → (∀ x ∈ Set.Ioo (0 : ℝ) 1, |f x| ≤ 1) → ∃ M : ℝ, ∀ x ∈ Set.Ioo (0 : ℝ) 1, |deriv f x| ≤ M",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  have hdiff : DifferentiableOn ℝ Real.sqrt (Set.Ioo (0 : ℝ) 1) := fun x hx =>
    (Real.hasDerivAt_sqrt hx.1.ne').differentiableAt.differentiableWithinAt
  have hbdd : ∀ x ∈ Set.Ioo (0 : ℝ) 1, |Real.sqrt x| ≤ 1 := by
    intro x hx
    rw [abs_of_nonneg (Real.sqrt_nonneg x), ← Real.sqrt_one]
    exact Real.sqrt_le_sqrt hx.2.le
  refine ⟨Real.sqrt, hdiff, hbdd, ?_⟩
  intro M
  let s : ℝ := (2 * (|M| + 2))⁻¹
  have hs_pos : 0 < s := by positivity
  have hs_lt1 : s < 1 := by
    have : (1 : ℝ) < 2 * (|M| + 2) := by linarith [abs_nonneg M]
    exact inv_lt_one_of_one_lt₀ this
  let x : ℝ := s ^ 2
  have hx_mem : x ∈ Set.Ioo (0 : ℝ) 1 := ⟨by positivity, by nlinarith⟩
  refine ⟨x, hx_mem, ?_⟩
  rw [(Real.hasDerivAt_sqrt hx_mem.1.ne').deriv, Real.sqrt_sq hs_pos.le]
  have hval : 1 / (2 * s) = |M| + 2 := by simp only [s]; field_simp
  rw [hval, abs_of_pos (by positivity)]
  linarith [le_abs_self M]
end Submission
""",
    },
    {
        "problem_id": "false_v12_unif_cont_comp_cont_is_unif_cont",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f g : ℝ → ℝ, UniformContinuous f → Continuous g → UniformContinuous (f ∘ g)",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  have huc : UniformContinuous Real.sin := by
    rw [Metric.uniformContinuous_iff]
    intro ε hε
    refine ⟨ε, hε, fun x y hxy => ?_⟩
    rw [Real.dist_eq] at hxy ⊢
    exact lt_of_le_of_lt (Real.abs_sin_sub_sin_le x y) hxy
  refine ⟨Real.sin, fun x => x ^ 2, huc, by fun_prop, ?_⟩
  rw [Metric.uniformContinuous_iff]
  push_neg
  refine ⟨1 / 2, by norm_num, ?_⟩
  intro δ hδ
  obtain ⟨N, hN⟩ := exists_nat_gt ((Real.pi / (2 * δ)) ^ 2 + 1)
  have hN_pos : (0 : ℝ) < N := by
    have : (0 : ℝ) < (Real.pi / (2 * δ)) ^ 2 + 1 := by positivity
    linarith
  let x : ℝ := Real.sqrt (2 * Real.pi * N)
  let y : ℝ := Real.sqrt (2 * Real.pi * N + Real.pi / 2)
  have hx0 : 0 ≤ 2 * Real.pi * N := by positivity
  have hy0 : 0 ≤ 2 * Real.pi * N + Real.pi / 2 := by positivity
  have hx_pos : 0 < x := Real.sqrt_pos.mpr (by positivity)
  have hy_pos : 0 < y := Real.sqrt_pos.mpr (by positivity)
  have hlt : x < y := Real.sqrt_lt_sqrt hx0 (by linarith [Real.pi_pos])
  refine ⟨x, y, ?_, ?_⟩
  · rw [Real.dist_eq, abs_of_neg (sub_neg.mpr hlt), neg_sub]
    have hmul : (y - x) * (y + x) = Real.pi / 2 := by
      have : (y - x) * (y + x) = y ^ 2 - x ^ 2 := by ring
      rw [this, Real.sq_sqrt hy0, Real.sq_sqrt hx0]; ring
    have hyx : y - x = (Real.pi / 2) / (y + x) := by
      rw [eq_div_iff (by positivity)]; exact hmul
    rw [hyx, div_lt_iff₀ (by positivity)]
    have hbig : Real.pi / (2 * δ) < x := by
      have hsq : (Real.pi / (2 * δ)) ^ 2 < 2 * Real.pi * N := by
        have h2pi : (1 : ℝ) ≤ 2 * Real.pi := by linarith [Real.two_le_pi]
        nlinarith [sq_nonneg (Real.pi / (2 * δ))]
      rw [← Real.sqrt_sq (by positivity : 0 ≤ Real.pi / (2 * δ))]
      exact Real.sqrt_lt_sqrt (by positivity) hsq
    have h1 : Real.pi / 2 < δ * x := by
      have := mul_lt_mul_of_pos_left hbig hδ
      have hcancel : δ * (Real.pi / (2 * δ)) = Real.pi / 2 := by field_simp [hδ.ne']
      linarith
    nlinarith
  · simp only [Function.comp_apply, Real.dist_eq]
    have hx2 : x ^ 2 = 2 * Real.pi * N := Real.sq_sqrt hx0
    have hy2 : y ^ 2 = 2 * Real.pi * N + Real.pi / 2 := Real.sq_sqrt hy0
    have hsx : Real.sin (x ^ 2) = 0 := by
      have : x ^ 2 = 0 + (N : ℝ) * (2 * Real.pi) := by rw [hx2]; ring
      rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_zero]
    have hsy : Real.sin (y ^ 2) = 1 := by
      have : y ^ 2 = Real.pi / 2 + (N : ℝ) * (2 * Real.pi) := by rw [hy2]; ring
      rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_pi_div_two]
    rw [hsx, hsy]; norm_num
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_sum_periodic_is_periodic",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.NumberTheory.Real.Irrational", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f g : ℝ → ℝ, Continuous f → Continuous g → (∃ T₁ > 0, Function.Periodic f T₁) → (∃ T₂ > 0, Function.Periodic g T₂) → ∃ T > 0, Function.Periodic (fun x => f x + g x) T",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => Real.cos (2 * Real.pi * x)
  let g : ℝ → ℝ := fun x => Real.cos (2 * Real.pi * Real.sqrt 2 * x)
  have hf_per : Function.Periodic f 1 := by
    intro x; simp only [f]
    have : 2 * Real.pi * (x + 1) = 2 * Real.pi * x + 2 * Real.pi := by ring
    rw [this, Real.cos_add_two_pi]
  have hg_per : Function.Periodic g (1 / Real.sqrt 2) := by
    intro x; simp only [g]
    have hsq : Real.sqrt 2 ≠ 0 := by positivity
    have : 2 * Real.pi * Real.sqrt 2 * (x + 1 / Real.sqrt 2) = 2 * Real.pi * Real.sqrt 2 * x + 2 * Real.pi := by
      field_simp [hsq]
    rw [this, Real.cos_add_two_pi]
  refine ⟨f, g, by fun_prop, by fun_prop, ⟨1, by norm_num, hf_per⟩, ⟨1 / Real.sqrt 2, by positivity, hg_per⟩, ?_⟩
  intro T hT hper
  have h0 := hper 0
  simp only [f, g, zero_add, mul_zero, Real.cos_zero] at h0
  have hc1 : Real.cos (2 * Real.pi * T) ≤ 1 := Real.cos_le_one _
  have hc2 : Real.cos (2 * Real.pi * Real.sqrt 2 * T) ≤ 1 := Real.cos_le_one _
  have heq1 : Real.cos (2 * Real.pi * T) = 1 := by linarith
  have heq2 : Real.cos (2 * Real.pi * Real.sqrt 2 * T) = 1 := by linarith
  rw [Real.cos_eq_one_iff] at heq1 heq2
  obtain ⟨k, hk⟩ := heq1
  obtain ⟨m, hm⟩ := heq2
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  have hTk : T = k := by
    have h2pi : (2 * Real.pi : ℝ) ≠ 0 := mul_ne_zero two_ne_zero hpi
    exact mul_left_cancel₀ h2pi (by linarith [hk])
  have hTm : Real.sqrt 2 * T = m := by
    have h2pi : (2 * Real.pi : ℝ) ≠ 0 := mul_ne_zero two_ne_zero hpi
    exact mul_left_cancel₀ h2pi (by
      calc 2 * Real.pi * (Real.sqrt 2 * T) = 2 * Real.pi * Real.sqrt 2 * T := by ring
        _ = (m : ℝ) * (2 * Real.pi) := hm.symm
        _ = 2 * Real.pi * (m : ℝ) := mul_comm _ _)
  have hk0 : k ≠ 0 := by
    intro hk0; subst hk0; simp at hTk; linarith
  have hrat : Real.sqrt 2 = ((m : ℚ) / (k : ℚ) : ℝ) := by
    rw [hTk] at hTm
    have hkr : (k : ℝ) ≠ 0 := Int.cast_ne_zero.mpr hk0
    push_cast
    rw [eq_div_iff hkr]
    exact hTm
  have hirr : Irrational (Real.sqrt 2) := irrational_sqrt_two
  exact hirr ⟨(m : ℚ) / (k : ℚ), by simpa using hrat.symm⟩
end Submission
""",
    },
    {
        "problem_id": "false_v12_lipschitz_pos_inv_is_lipschitz",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, LipschitzWith 1 f → (∀ x, 0 < f x) → ∃ K : NNReal, LipschitzWith K (fun x => (f x)⁻¹)",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => Real.exp (-|x|)
  have hlip : LipschitzWith 1 f := by
    rw [lipschitzWith_iff_dist_le_mul]
    intro x y
    simp only [f, NNReal.coe_one, one_mul, Real.dist_eq]
    have h1 : |Real.exp (-|x|) - Real.exp (-|y|)| ≤ |(-|x|) - (-|y|)| := by
      rcases le_total (-|x|) (-|y|) with hle | hle
      · rw [abs_of_nonpos (sub_nonpos.mpr (Real.exp_le_exp.mpr hle)), neg_sub,
            abs_of_nonpos (sub_nonpos.mpr hle), neg_sub]
        have h0 : -|y| ≤ 0 := neg_nonpos.mpr (abs_nonneg y)
        have hm := Real.exp_le_exp.mpr h0
        -- MVT or exp_sub_le on ≤ 0: e^b - e^a = e^b (1 - e^{a-b}) ≤ 1 * (b - a)
        have hstep : 1 - Real.exp (-|x| - -|y|) ≤ -|y| - -|x| := by
          have := Real.add_one_le_exp (-|x| - -|y|)
          linarith
        calc Real.exp (-|y|) - Real.exp (-|x|)
            = Real.exp (-|y|) * (1 - Real.exp (-|x| - -|y|)) := by
              rw [mul_sub, mul_one, ← Real.exp_add]; ring_nf
          _ ≤ 1 * (-|y| - -|x|) := by
              have hnn : 0 ≤ 1 - Real.exp (-|x| - -|y|) := by
                have : Real.exp (-|x| - -|y|) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
                linarith
              calc Real.exp (-|y|) * (1 - Real.exp (-|x| - -|y|))
                  ≤ 1 * (1 - Real.exp (-|x| - -|y|)) :=
                    mul_le_mul_of_nonneg_right (Real.exp_le_one_iff.mpr h0) hnn
                _ ≤ 1 * (-|y| - -|x|) := mul_le_mul_of_nonneg_left hstep (by norm_num)
          _ = -|y| - -|x| := one_mul _
      · rw [abs_of_nonneg (sub_nonneg.mpr (Real.exp_le_exp.mpr hle)),
            abs_of_nonneg (sub_nonneg.mpr hle)]
        have h0 : -|x| ≤ 0 := neg_nonpos.mpr (abs_nonneg x)
        have hstep : 1 - Real.exp (-|y| - -|x|) ≤ -|x| - -|y| := by
          have := Real.add_one_le_exp (-|y| - -|x|)
          linarith
        have hnn : 0 ≤ 1 - Real.exp (-|y| - -|x|) := by
          have : Real.exp (-|y| - -|x|) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
          linarith
        calc Real.exp (-|x|) - Real.exp (-|y|)
            = Real.exp (-|x|) * (1 - Real.exp (-|y| - -|x|)) := by
              rw [mul_sub, mul_one, ← Real.exp_add]; ring_nf
          _ ≤ 1 * (1 - Real.exp (-|y| - -|x|)) :=
              mul_le_mul_of_nonneg_right (Real.exp_le_one_iff.mpr h0) hnn
          _ ≤ 1 * (-|x| - -|y|) := mul_le_mul_of_nonneg_left hstep (by norm_num)
          _ = -|x| - -|y| := one_mul _
    calc |Real.exp (-|x|) - Real.exp (-|y|)| ≤ |(-|x|) - (-|y|)| := h1
      _ = abs (|y| - |x|) := by ring_nf
      _ ≤ |y - x| := abs_abs_sub_abs_le_abs_sub y x
      _ = |x - y| := abs_sub_comm y x
  refine ⟨f, hlip, fun x => Real.exp_pos _, ?_⟩
  intro K hK
  rw [lipschitzWith_iff_dist_le_mul] at hK
  obtain ⟨N, hN⟩ := exists_nat_gt ((K : ℝ) + 2)
  have h := hK (N + 1 : ℝ) (N : ℝ)
  simp only [f, Real.dist_eq, Real.exp_neg, inv_inv] at h
  have hN0 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  rw [abs_of_nonneg (by linarith : (0 : ℝ) ≤ N + 1), abs_of_nonneg hN0] at h
  have hsub : |(N + 1 : ℝ) - N| = 1 := by norm_num
  rw [hsub, mul_one] at h
  have hpos : 0 < Real.exp (N + 1 : ℝ) - Real.exp N := by
    have : Real.exp (N : ℝ) < Real.exp (N + 1 : ℝ) := Real.exp_lt_exp.mpr (by linarith)
    linarith
  rw [abs_of_pos hpos] at h
  have hexp1 : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have hexpN : (N : ℝ) + 1 ≤ Real.exp (N : ℝ) := Real.add_one_le_exp (N : ℝ)
  have hdiff : Real.exp (N : ℝ) ≤ Real.exp (N + 1 : ℝ) - Real.exp (N : ℝ) := by
    rw [Real.exp_add]
    nlinarith [Real.exp_pos (N : ℝ)]
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v12_pos_seq_ratio_tendsto_one_converges",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 < a n) → Tendsto (fun n => a (n + 1) / a n) atTop (𝓝 1) → ∃ L : ℝ, Tendsto a atTop (𝓝 L)",
        "ref_disproof": """import Spec
open Filter Topology
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let a : ℕ → ℝ := fun n => (n : ℝ) + 1
  have hpos : ∀ n, 0 < a n := fun n => by positivity
  have hrat : Tendsto (fun n => a (n + 1) / a n) atTop (𝓝 1) := by
    have heq : (fun n : ℕ => a (n + 1) / a n) = fun n : ℕ => 1 + ((n : ℝ) + 1)⁻¹ := by
      ext n; simp only [a]; push_cast; field_simp
    rw [heq]
    have h0 : Tendsto (fun n : ℕ => ((n : ℝ) + 1)⁻¹) atTop (𝓝 0) :=
      tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop)
    simpa using tendsto_const_nhds.add h0
  refine ⟨a, hpos, hrat, ?_⟩
  intro L hL
  have htop : Tendsto a atTop atTop :=
    tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop
  obtain ⟨N1, hN1⟩ := Filter.eventually_atTop.mp ((tendsto_atTop.mp htop) (L + 2))
  obtain ⟨N2, hN2⟩ := (Metric.tendsto_atTop.mp hL) 1 zero_lt_one
  let N := max N1 N2
  have hge := hN1 N (le_max_left _ _)
  have hlt := hN2 N (le_max_right _ _)
  rw [Real.dist_eq] at hlt
  linarith [(abs_lt.mp hlt).2]
end Submission
""",
    },
    {
        "problem_id": "false_v12_deriv_tendsto_zero_double_arg_diff_zero",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Deriv", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology Real",
        "target_statement": "∀ f : ℝ → ℝ, Differentiable ℝ f → Tendsto (deriv f) atTop (𝓝 0) → Tendsto (fun x => f (2 * x) - f x) atTop (𝓝 0)",
        "ref_disproof": """import Spec
open Filter Topology Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => Real.log (x ^ 2 + 1)
  have hpos : ∀ x : ℝ, 0 < x ^ 2 + 1 := fun x => by positivity
  have hdiff : Differentiable ℝ f := fun x =>
    ((hasDerivAt_pow 2 x).add (hasDerivAt_const x (1 : ℝ))).log (hpos x).ne' |>.differentiableAt
  have hder : deriv f = fun x => 2 * x / (x ^ 2 + 1) := by
    ext x
    have h := ((hasDerivAt_pow 2 x).add (hasDerivAt_const x (1 : ℝ))).log (hpos x).ne'
    simpa using h.deriv
  have hlim_der : Tendsto (deriv f) atTop (𝓝 0) := by
    rw [hder]
    have h1 : ∀ᶠ x : ℝ in atTop, |2 * x / (x ^ 2 + 1)| ≤ 2 / x := by
      filter_upwards [eventually_gt_atTop (0 : ℝ)] with x hx
      rw [abs_of_pos (by positivity)]
      rw [div_le_div_iff₀ (by positivity) hx]
      nlinarith
    refine squeeze_zero_norm' (a := fun x : ℝ => 2 / x) ?_ ?_
    · filter_upwards [h1] with x hx; rw [Real.norm_eq_abs]; exact hx
    · have h2 : Tendsto (fun x : ℝ => (2 : ℝ) * x⁻¹) atTop (𝓝 (2 * 0)) :=
        tendsto_inv_atTop_zero.const_mul (2 : ℝ)
      simpa [div_eq_mul_inv, mul_zero] using h2
  refine ⟨f, hdiff, hlim_der, ?_⟩
  intro h0
  have hge : ∀ᶠ x : ℝ in atTop, Real.log 2 ≤ f (2 * x) - f x := by
    filter_upwards [eventually_ge_atTop (1 : ℝ)] with x hx
    simp only [f]
    rw [← Real.log_div (hpos (2 * x)).ne' (hpos x).ne']
    apply Real.log_le_log (by norm_num)
    rw [le_div_iff₀ (hpos x)]
    nlinarith
  have hlim_ge : Real.log 2 ≤ 0 := ge_of_tendsto h0 hge
  have hlog2 : (0 : ℝ) < Real.log 2 := Real.log_pos (by norm_num)
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v12_pos_seq_diff_zero_bounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology Real",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 < a n) → Tendsto (fun n => a (n + 1) - a n) atTop (𝓝 0) → ∃ M : ℝ, ∀ n, a n ≤ M",
        "ref_disproof": """import Spec
open Filter Topology Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let a : ℕ → ℝ := fun n => Real.sqrt ((n : ℝ) + 1)
  have hpos : ∀ n, 0 < a n := fun n => Real.sqrt_pos.mpr (by positivity)
  have hdiff : Tendsto (fun n => a (n + 1) - a n) atTop (𝓝 0) := by
    have heq : (fun n : ℕ => a (n + 1) - a n) = fun n : ℕ => 1 / (a (n + 1) + a n) := by
      ext n
      rw [eq_div_iff (by linarith [hpos (n + 1), hpos n])]
      have : (a (n + 1) - a n) * (a (n + 1) + a n) = a (n + 1) ^ 2 - a n ^ 2 := by ring
      rw [this]
      simp only [a, Real.sq_sqrt (by positivity : (0 : ℝ) ≤ (n : ℝ) + 1),
                 Real.sq_sqrt (by positivity : (0 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) + 1)]
      push_cast; ring
    rw [heq]
    refine squeeze_zero (fun n => by positivity) (fun n => ?_) (tendsto_inv_atTop_zero.comp (tendsto_sqrt_atTop.comp (tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop)))
    dsimp only [Function.comp_apply]
    rw [one_div]
    exact inv_anti₀ (hpos n) (by linarith [hpos (n + 1)])
  refine ⟨a, hpos, hdiff, ?_⟩
  intro M
  obtain ⟨N, hN⟩ := exists_nat_gt (max M 0)
  have hM : M < N := lt_of_le_of_lt (le_max_left _ _) hN
  refine ⟨N ^ 2, ?_⟩
  simp only [a]
  have hle : (N : ℝ) ≤ Real.sqrt ((N ^ 2 : ℕ) + 1) := by
    rw [← Real.sqrt_sq (Nat.cast_nonneg N)]
    apply Real.sqrt_le_sqrt
    push_cast; linarith
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v12_convex_strict_mono_unbounded_deriv",
        "imports": ["Mathlib.Analysis.Convex.Deriv", "Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, ConvexOn ℝ Set.univ f → StrictMono f → ∀ M : ℝ, ∃ x : ℝ, M < deriv f x",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => 2 * x + Real.sqrt (x ^ 2 + 1)
  have hpos : ∀ x : ℝ, 0 < x ^ 2 + 1 := fun x => by positivity
  have hder : ∀ x : ℝ, HasDerivAt f (2 + x / Real.sqrt (x ^ 2 + 1)) x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => 2 * t) 2 x := by
      simpa using (hasDerivAt_id x).const_mul (2 : ℝ)
    have h2 : HasDerivAt (fun t : ℝ => t ^ 2 + 1) (2 * x) x := by
      simpa using (hasDerivAt_pow 2 x).add_const (1 : ℝ)
    have h3 : HasDerivAt (fun t : ℝ => Real.sqrt (t ^ 2 + 1)) (1 / (2 * Real.sqrt (x ^ 2 + 1)) * (2 * x)) x :=
      (Real.hasDerivAt_sqrt (hpos x).ne').comp x h2
    have h3' : 1 / (2 * Real.sqrt (x ^ 2 + 1)) * (2 * x) = x / Real.sqrt (x ^ 2 + 1) := by
      field_simp [(Real.sqrt_pos.mpr (hpos x)).ne']
    rw [h3'] at h3
    exact h1.add h3
  have hconv : ConvexOn ℝ Set.univ f := by
    refine ⟨convex_univ, ?_⟩
    intro x _ y _ a b ha hb hab
    simp only [smul_eq_mul, f]
    have hmink : Real.sqrt ((a * x + b * y) ^ 2 + 1) ≤ a * Real.sqrt (x ^ 2 + 1) + b * Real.sqrt (y ^ 2 + 1) := by
      have hsq_lhs : (Real.sqrt ((a * x + b * y) ^ 2 + 1)) ^ 2 = (a * x + b * y) ^ 2 + 1 :=
        Real.sq_sqrt (by positivity)
      have hsq_rhs : (a * Real.sqrt (x ^ 2 + 1) + b * Real.sqrt (y ^ 2 + 1)) ^ 2 =
          a ^ 2 * (x ^ 2 + 1) + b ^ 2 * (y ^ 2 + 1) + 2 * a * b * (Real.sqrt (x ^ 2 + 1) * Real.sqrt (y ^ 2 + 1)) := by
        rw [add_sq, mul_pow, mul_pow, Real.sq_sqrt (hpos x).le, Real.sq_sqrt (hpos y).le]; ring
      have hcs : x * y + 1 ≤ Real.sqrt (x ^ 2 + 1) * Real.sqrt (y ^ 2 + 1) := by
        have hsq_cs : (x * y + 1) ^ 2 ≤ (Real.sqrt (x ^ 2 + 1) * Real.sqrt (y ^ 2 + 1)) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt (hpos x).le, Real.sq_sqrt (hpos y).le]
          nlinarith [sq_nonneg (x - y)]
        have hnn : 0 ≤ Real.sqrt (x ^ 2 + 1) * Real.sqrt (y ^ 2 + 1) := by positivity
        nlinarith [sq_le_sq.mp hsq_cs, abs_of_nonneg hnn, le_abs_self (x * y + 1)]
      have hsq_le : (Real.sqrt ((a * x + b * y) ^ 2 + 1)) ^ 2 ≤ (a * Real.sqrt (x ^ 2 + 1) + b * Real.sqrt (y ^ 2 + 1)) ^ 2 := by
        rw [hsq_lhs, hsq_rhs]
        have h1 : (a * x + b * y) ^ 2 + 1 = a ^ 2 * (x ^ 2 + 1) + b ^ 2 * (y ^ 2 + 1) + 2 * a * b * (x * y + 1) := by
          have h1eq : (1 : ℝ) = (a + b) ^ 2 := by rw [hab]; norm_num
          calc (a * x + b * y) ^ 2 + 1 = (a * x + b * y) ^ 2 + (a + b) ^ 2 := by rw [← h1eq]
            _ = a ^ 2 * (x ^ 2 + 1) + b ^ 2 * (y ^ 2 + 1) + 2 * a * b * (x * y + 1) := by ring
        rw [h1]
        nlinarith [mul_nonneg ha hb]
      have hrhs_nn : 0 ≤ a * Real.sqrt (x ^ 2 + 1) + b * Real.sqrt (y ^ 2 + 1) := by positivity
      nlinarith [hrhs_nn, Real.sqrt_nonneg ((a * x + b * y) ^ 2 + 1)]
    have hlin : 2 * (a * x + b * y) = a * (2 * x) + b * (2 * y) := by ring
    nlinarith [hmink, hlin]
  have hsm : StrictMono f := by
    refine strictMono_of_deriv_pos ?_
    intro x
    rw [(hder x).deriv]
    have hsq : |x| < Real.sqrt (x ^ 2 + 1) := by
      rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_lt_sqrt (sq_nonneg x) (by linarith)
    have hge : -1 < x / Real.sqrt (x ^ 2 + 1) := by
      rw [lt_div_iff₀ (Real.sqrt_pos.mpr (hpos x))]
      linarith [(abs_lt.mp hsq).1]
    linarith
  refine ⟨f, hconv, hsm, 3, ?_⟩
  intro x
  rw [(hder x).deriv]
  have hle : x / Real.sqrt (x ^ 2 + 1) ≤ 1 := by
    rw [div_le_one (Real.sqrt_pos.mpr (hpos x))]
    calc x ≤ |x| := le_abs_self x
      _ = Real.sqrt (x ^ 2) := (Real.sqrt_sq_eq_abs x).symm
      _ ≤ Real.sqrt (x ^ 2 + 1) := Real.sqrt_le_sqrt (by linarith)
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v12_concave_pos_Ici_implies_constant",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Analysis.Convex.Deriv", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, ConcaveOn ℝ (Set.Ici (0 : ℝ)) f → (∀ x ≥ 0, 0 < f x) → ∃ c : ℝ, ∀ x ≥ 0, f x = c",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => Real.sqrt (x + 1)
  have hconc : ConcaveOn ℝ (Set.Ici (0 : ℝ)) f := by
    refine ⟨convex_Ici 0, ?_⟩
    intro x hx y hy a b ha hb hab
    simp only [Set.mem_Ici, smul_eq_mul, f] at hx hy ⊢
    have hx1 : 0 ≤ x + 1 := by linarith
    have hy1 : 0 ≤ y + 1 := by linarith
    have hcomb : 0 ≤ a * x + b * y + 1 := by nlinarith
    have hsq : (a * Real.sqrt (x + 1) + b * Real.sqrt (y + 1)) ^ 2 ≤ (Real.sqrt (a * x + b * y + 1)) ^ 2 := by
      rw [add_sq, mul_pow, mul_pow, Real.sq_sqrt hx1, Real.sq_sqrt hy1, Real.sq_sqrt hcomb]
      have ham : 2 * (Real.sqrt (x + 1) * Real.sqrt (y + 1)) ≤ (x + 1) + (y + 1) := by
        have hsq0 : 0 ≤ (Real.sqrt (x + 1) - Real.sqrt (y + 1)) ^ 2 := sq_nonneg _
        rw [sub_sq, Real.sq_sqrt hx1, Real.sq_sqrt hy1] at hsq0
        linarith
      have h1 : a * x + b * y + 1 = (a + b) * (a * (x + 1) + b * (y + 1)) := by
        calc a * x + b * y + 1 = 1 * (a * x + b * y + 1) := (one_mul _).symm
          _ = (a + b) * (a * x + b * y + (a + b)) := by rw [hab]
          _ = (a + b) * (a * (x + 1) + b * (y + 1)) := by ring
      rw [h1]
      have hdiff : (a + b) * (a * (x + 1) + b * (y + 1)) - (a ^ 2 * (x + 1) + b ^ 2 * (y + 1)) = a * b * ((x + 1) + (y + 1)) := by ring
      nlinarith [mul_nonneg ha hb]
    nlinarith [Real.sqrt_nonneg (a * x + b * y + 1), Real.sqrt_nonneg (x + 1), Real.sqrt_nonneg (y + 1)]
  have hpos : ∀ x ≥ 0, 0 < f x := fun x hx => Real.sqrt_pos.mpr (by linarith)
  refine ⟨f, hconc, hpos, ?_⟩
  intro c
  by_cases hc : c = 1
  · refine ⟨3, by norm_num, ?_⟩
    simp only [f, hc]
    have h4 : Real.sqrt (3 + 1) = 2 := by
      rw [show (3 + 1 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [h4]; norm_num
  · refine ⟨0, le_rfl, ?_⟩
    simp only [f]; norm_num; exact Ne.symm hc
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_uniform_lipschitz_on_all_Icc",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → ∃ K : ℝ, 0 ≤ K ∧ ∀ a b : ℝ, a ≤ b → ∀ x ∈ Set.Icc a b, ∀ y ∈ Set.Icc a b, |f x - f y| ≤ K * |x - y|",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  refine ⟨fun x => x ^ 2, by fun_prop, ?_⟩
  intro K hK0
  let a : ℝ := K + 1
  let b : ℝ := K + 2
  refine ⟨a, b, by linarith, b, by simp [a, b], a, by simp [a, b], ?_⟩
  have h1 : |(K + 2) ^ 2 - (K + 1) ^ 2| = 2 * K + 3 := by
    have : (K + 2) ^ 2 - (K + 1) ^ 2 = 2 * K + 3 := by ring
    rw [this, abs_of_pos (by linarith)]
  have h2 : |(K + 2) - (K + 1)| = 1 := by norm_num
  simp only [a, b, h1, h2, mul_one]
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v12_locally_lipschitz_implies_unif_cont",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x : ℝ, ∃ δ > 0, ∃ K : ℝ, 0 ≤ K ∧ ∀ a ∈ Metric.ball x δ, ∀ b ∈ Metric.ball x δ, |f a - f b| ≤ K * |a - b|) → UniformContinuous f",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  refine ⟨fun x => x ^ 2, ?_, ?_⟩
  · intro x
    refine ⟨1, zero_lt_one, 2 * (|x| + 1), by positivity, ?_⟩
    intro a ha b hb
    simp only [Metric.mem_ball, Real.dist_eq] at ha hb
    have ha' : |a| ≤ |x| + 1 := by
      calc |a| = |(a - x) + x| := by ring_nf
        _ ≤ |a - x| + |x| := abs_add_le _ _
        _ ≤ 1 + |x| := by linarith
        _ = |x| + 1 := by ring
    have hb' : |b| ≤ |x| + 1 := by
      calc |b| = |(b - x) + x| := by ring_nf
        _ ≤ |b - x| + |x| := abs_add_le _ _
        _ ≤ 1 + |x| := by linarith
        _ = |x| + 1 := by ring
    have hfac : |a ^ 2 - b ^ 2| = |a + b| * |a - b| := by
      rw [← abs_mul]; congr 1; ring
    rw [hfac]
    have hab : |a + b| ≤ 2 * (|x| + 1) := by
      calc |a + b| ≤ |a| + |b| := abs_add_le a b
        _ ≤ 2 * (|x| + 1) := by linarith
    exact mul_le_mul_of_nonneg_right hab (abs_nonneg _)
  · rw [Metric.uniformContinuous_iff]
    push_neg
    refine ⟨1, zero_lt_one, ?_⟩
    intro δ hδ
    let x : ℝ := 2 / δ
    let y : ℝ := 2 / δ + δ / 2
    refine ⟨x, y, ?_, ?_⟩
    · simp only [Real.dist_eq, x, y]
      have : 2 / δ - (2 / δ + δ / 2) = -(δ / 2) := by ring
      rw [this, abs_neg, abs_of_pos (by positivity)]
      linarith
    · simp only [Real.dist_eq, x, y]
      have hcalc : (2 / δ) ^ 2 - (2 / δ + δ / 2) ^ 2 = -(2 + δ ^ 2 / 4) := by field_simp; ring
      rw [hcalc, abs_neg, abs_of_pos (by positivity)]
      nlinarith
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_proper_implies_surjective",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ K : Set ℝ, IsCompact K → IsCompact (f ⁻¹' K)) → Function.Surjective f",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  refine ⟨fun x => x ^ 2, by fun_prop, ?_, ?_⟩
  · intro K hK
    have hclosed : IsClosed ((fun x : ℝ => x ^ 2) ⁻¹' K) := hK.isClosed.preimage (by fun_prop)
    obtain ⟨R, hR⟩ := hK.isBounded.subset_closedBall (0 : ℝ)
    have hsub : (fun x : ℝ => x ^ 2) ⁻¹' K ⊆ Set.Icc (-(|R| + 1)) (|R| + 1) := by
      intro x hx
      have hmem := hR hx
      simp only [Metric.mem_closedBall, Real.dist_eq, sub_zero] at hmem
      have hsq : x ^ 2 ≤ |R| := by
        have h1 : x ^ 2 ≤ R := by rwa [abs_of_nonneg (sq_nonneg x)] at hmem
        exact le_trans h1 (le_abs_self R)
      have hlt : x ^ 2 ≤ (|R| + 1) ^ 2 := by nlinarith [abs_nonneg R]
      have habs : |x| ≤ |R| + 1 := by
        nlinarith [sq_le_sq.mp hlt, abs_of_nonneg (by positivity : 0 ≤ |R| + 1)]
      exact abs_le.mp habs
    exact isCompact_Icc.of_isClosed_subset hclosed hsub
  · intro hsurj
    obtain ⟨x, hx⟩ := hsurj (-1)
    nlinarith [sq_nonneg x]
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_closed_map_implies_proper",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ F : Set ℝ, IsClosed F → IsClosed (f '' F)) → ∀ K : Set ℝ, IsCompact K → IsCompact (f ⁻¹' K)",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  refine ⟨fun _ => (0 : ℝ), continuous_const, ?_, {(0 : ℝ)}, isCompact_singleton, ?_⟩
  · intro F _
    by_cases hF : F.Nonempty
    · have : (fun _ : ℝ => (0 : ℝ)) '' F = {0} := by
        ext y; simp only [Set.mem_image, Set.mem_singleton_iff]
        constructor
        · rintro ⟨_, _, rfl⟩; rfl
        · rintro rfl; obtain ⟨x, hx⟩ := hF; exact ⟨x, hx, rfl⟩
      rw [this]; exact isClosed_singleton
    · rw [Set.not_nonempty_iff_eq_empty.mp hF, Set.image_empty]; exact isClosed_empty
  · have hpre : (fun _ : ℝ => (0 : ℝ)) ⁻¹' {0} = Set.univ := by ext x; simp
    rw [hpre]
    intro hcomp
    obtain ⟨R, hR⟩ := hcomp.isBounded.subset_closedBall (0 : ℝ)
    have hmem := hR (Set.mem_univ (|R| + 1))
    simp only [Metric.mem_closedBall, Real.dist_eq, sub_zero, abs_of_pos (by positivity : 0 < |R| + 1)] at hmem
    linarith [le_abs_self R]
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_open_map_R2_to_R_injective",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ × ℝ → ℝ, Continuous f → IsOpenMap f → Function.Injective f",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  refine ⟨Prod.fst, continuous_fst, isOpenMap_fst, ?_⟩
  intro hinj
  have h : ((0 : ℝ), (0 : ℝ)) = ((0 : ℝ), (1 : ℝ)) := hinj rfl
  have h01 : (0 : ℝ) = 1 := congrArg Prod.snd h
  norm_num at h01
end Submission
""",
    },
    {
        "problem_id": "false_v12_deriv_bound_inv_x_on_Ioo_implies_bounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Deriv", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, DifferentiableOn ℝ f (Set.Ioo (0 : ℝ) 1) → (∀ x ∈ Set.Ioo (0 : ℝ) 1, |deriv f x| ≤ 1 / x) → ∃ M : ℝ, ∀ x ∈ Set.Ioo (0 : ℝ) 1, |f x| ≤ M",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  refine ⟨Real.log, ?_, ?_, ?_⟩
  · intro x hx
    exact (Real.differentiableAt_log hx.1.ne').differentiableWithinAt
  · intro x hx
    rw [Real.deriv_log, abs_of_pos (inv_pos.mpr hx.1), one_div]
  · intro M
    let x : ℝ := Real.exp (-(|M| + 1))
    have hx_pos : 0 < x := Real.exp_pos _
    have hx_lt1 : x < 1 := Real.exp_lt_one_iff.mpr (by linarith [abs_nonneg M])
    refine ⟨x, ⟨hx_pos, hx_lt1⟩, ?_⟩
    simp only [x, Real.log_exp, abs_neg, abs_of_pos (by positivity : 0 < |M| + 1)]
    linarith [le_abs_self M]
end Submission
""",
    },
    {
        "problem_id": "false_v12_sq_diff_tendsto_zero_implies_cauchy",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology Real",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 ≤ a n) → Tendsto (fun n => (a (n + 1)) ^ 2 - (a n) ^ 2) atTop (𝓝 0) → CauchySeq a",
        "ref_disproof": """import Spec
open Filter Topology Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let a : ℕ → ℝ := fun n => ((n : ℝ) + 1) ^ ((1 : ℝ) / 4)
  have hnn : ∀ n, 0 ≤ a n := fun n => by positivity
  have hsq : ∀ n, (a n) ^ 2 = Real.sqrt ((n : ℝ) + 1) := by
    intro n
    simp only [a]
    rw [Real.sqrt_eq_rpow]
    calc (((n : ℝ) + 1) ^ ((1 : ℝ) / 4)) ^ 2
        = (((n : ℝ) + 1) ^ ((1 : ℝ) / 4)) ^ (2 : ℝ) := by norm_cast
      _ = ((n : ℝ) + 1) ^ (((1 : ℝ) / 4) * 2) := (Real.rpow_mul (by positivity) _ _).symm
      _ = ((n : ℝ) + 1) ^ ((1 : ℝ) / 2) := by norm_num
  have hlim : Tendsto (fun n => (a (n + 1)) ^ 2 - (a n) ^ 2) atTop (𝓝 0) := by
    have heq : (fun n : ℕ => (a (n + 1)) ^ 2 - (a n) ^ 2) =
        fun n : ℕ => 1 / (Real.sqrt (((n + 1 : ℕ) : ℝ) + 1) + Real.sqrt ((n : ℝ) + 1)) := by
      ext n
      rw [hsq (n + 1), hsq n]
      have hpos : 0 < Real.sqrt (((n + 1 : ℕ) : ℝ) + 1) + Real.sqrt ((n : ℝ) + 1) := by positivity
      rw [eq_div_iff hpos.ne']
      have : (Real.sqrt (((n + 1 : ℕ) : ℝ) + 1) - Real.sqrt ((n : ℝ) + 1)) *
             (Real.sqrt (((n + 1 : ℕ) : ℝ) + 1) + Real.sqrt ((n : ℝ) + 1)) =
             Real.sqrt (((n + 1 : ℕ) : ℝ) + 1) ^ 2 - Real.sqrt ((n : ℝ) + 1) ^ 2 := by ring
      rw [this, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
      push_cast; ring
    rw [heq]
    refine squeeze_zero (fun n => by positivity) (fun n => ?_)
      (tendsto_inv_atTop_zero.comp (tendsto_sqrt_atTop.comp (tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop)))
    dsimp only [Function.comp_apply]
    rw [one_div]
    exact inv_anti₀ (Real.sqrt_pos.mpr (by positivity)) (by linarith [Real.sqrt_nonneg (((n + 1 : ℕ) : ℝ) + 1)])
  refine ⟨a, hnn, hlim, ?_⟩
  intro hc
  obtain ⟨L, hL⟩ := cauchySeq_tendsto_of_complete hc
  have htop : Tendsto a atTop atTop :=
    (tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 1 / 4)).comp
      (tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop)
  obtain ⟨N1, hN1⟩ := Filter.eventually_atTop.mp (tendsto_atTop.mp htop (L + 2))
  obtain ⟨N2, hN2⟩ := Metric.tendsto_atTop.mp hL 1 zero_lt_one
  let N := max N1 N2
  have hge := hN1 N (le_max_left _ _)
  have hlt := hN2 N (le_max_right _ _)
  rw [Real.dist_eq] at hlt
  linarith [(abs_lt.mp hlt).2]
end Submission
""",
    },
    {
        "problem_id": "false_v12_connected_union_intersecting_closures",
        "imports": ["Mathlib.Topology.Connected.Basic", "Mathlib.Topology.Order.IntermediateValue", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s t : Set ℝ, IsConnected s → IsConnected t → (closure s ∩ closure t).Nonempty → IsConnected (s ∪ t)",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let s : Set ℝ := Set.Ioo (-1 : ℝ) 0
  let t : Set ℝ := Set.Ioo (0 : ℝ) 1
  have hs : IsConnected s := isConnected_Ioo (by norm_num)
  have ht : IsConnected t := isConnected_Ioo (by norm_num)
  have hcl : (closure s ∩ closure t).Nonempty := by
    refine ⟨0, ?_, ?_⟩
    · rw [closure_Ioo (by norm_num : (-1 : ℝ) ≠ 0)]; simp
    · rw [closure_Ioo (by norm_num : (0 : ℝ) ≠ 1)]; simp
  refine ⟨s, t, hs, ht, hcl, ?_⟩
  intro hconn
  have hpc := hconn.2
  have hsep := hpc (Set.Iio (0 : ℝ)) (Set.Ioi (0 : ℝ)) isOpen_Iio isOpen_Ioi
    (by
      intro x hx
      rcases hx with hx | hx
      · exact Or.inl hx.2
      · exact Or.inr hx.1)
    ⟨-1 / 2, Or.inl ⟨by norm_num, by norm_num⟩, by norm_num⟩
    ⟨1 / 2, Or.inr ⟨by norm_num, by norm_num⟩, by norm_num⟩
  obtain ⟨x, _, hlt, hgt⟩ := hsep
  simp only [Set.mem_Iio, Set.mem_Ioi] at hlt hgt
  linarith
end Submission
""",
    },
    {
        "problem_id": "false_v12_inter_two_dense_sets_is_dense",
        "imports": ["Mathlib.NumberTheory.Real.Irrational", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ D E : Set ℝ, Dense D → Dense E → Dense (D ∩ E)",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let D : Set ℝ := Set.range ((↑) : ℚ → ℝ)
  let E : Set ℝ := {x : ℝ | Irrational x}
  have hD : Dense D := Rat.denseRange_cast
  have hE : Dense E := by
    rw [Metric.dense_iff]
    intro x r hr
    obtain ⟨y, hy_irr, hxy⟩ := exists_irrational_btwn (show x - r / 2 < x + r / 2 by linarith)
    refine ⟨y, ?_, hy_irr⟩
    rw [Metric.mem_ball, Real.dist_eq, abs_lt]
    constructor <;> linarith [hxy.1, hxy.2]
  refine ⟨D, E, hD, hE, ?_⟩
  intro hDE
  have hempty : D ∩ E = ∅ := by
    ext x
    simp only [D, E, Set.mem_inter_iff, Set.mem_range, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_and]
    rintro ⟨q, rfl⟩ hirr
    exact hirr ⟨q, rfl⟩
  rw [hempty] at hDE
  have hmem := hDE (0 : ℝ)
  simp at hmem
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_self_map_Icc_fixing_endpoints_inj",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, ContinuousOn f (Set.Icc (0 : ℝ) 1) → f 0 = 0 → f 1 = 1 → (∀ x ∈ Set.Icc (0 : ℝ) 1, f x ∈ Set.Icc (0 : ℝ) 1) → Set.InjOn f (Set.Icc (0 : ℝ) 1)",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => x * (2 * x - 1) ^ 2
  have hcont : ContinuousOn f (Set.Icc (0 : ℝ) 1) := (by fun_prop : Continuous f).continuousOn
  have hmap : ∀ x ∈ Set.Icc (0 : ℝ) 1, f x ∈ Set.Icc (0 : ℝ) 1 := by
    intro x ⟨hx0, hx1⟩
    constructor
    · simp only [f]; positivity
    · simp only [f]
      have hsq : (2 * x - 1) ^ 2 ≤ 1 := by nlinarith
      nlinarith
  refine ⟨f, hcont, by norm_num [f], by norm_num [f], hmap, ?_⟩
  intro hinj
  have heq : (0 : ℝ) = 1 / 2 := hinj (by norm_num) (by norm_num) (by norm_num [f])
  norm_num at heq
end Submission
""",
    },
    {
        "problem_id": "false_v12_unif_cont_pos_tendsto_zero_integrable_Ici",
        "imports": ["Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus", "Mathlib.Analysis.SpecialFunctions.Log.Deriv", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology Real",
        "target_statement": "∀ f : ℝ → ℝ, UniformContinuous f → (∀ x, 0 ≤ f x) → Tendsto f atTop (𝓝 0) → ∃ M : ℝ, ∀ n : ℕ, (∫ x in (0 : ℝ)..(n : ℝ), f x) ≤ M",
        "ref_disproof": """import Spec
open Filter Topology Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => (|x| + 1)⁻¹
  have hlip : LipschitzWith 1 f := by
    rw [lipschitzWith_iff_dist_le_mul]
    intro x y
    simp only [f, NNReal.coe_one, one_mul, Real.dist_eq]
    have hx : 0 < |x| + 1 := by positivity
    have hy : 0 < |y| + 1 := by positivity
    have hdiff : (|x| + 1)⁻¹ - (|y| + 1)⁻¹ = (|y| - |x|) / ((|x| + 1) * (|y| + 1)) := by
      field_simp [hx.ne', hy.ne']; ring
    rw [hdiff, abs_div, abs_of_pos (by positivity : 0 < (|x| + 1) * (|y| + 1))]
    calc abs (|y| - |x|) / ((|x| + 1) * (|y| + 1))
        ≤ abs (|y| - |x|) / 1 := by
          gcongr
          nlinarith [abs_nonneg x, abs_nonneg y]
      _ = abs (|y| - |x|) := div_one _
      _ ≤ |y - x| := abs_abs_sub_abs_le_abs_sub y x
      _ = |x - y| := abs_sub_comm y x
  have hnn : ∀ x, 0 ≤ f x := fun x => by positivity
  have hlim : Tendsto f atTop (𝓝 0) := by
    refine tendsto_inv_atTop_zero.comp ?_
    refine tendsto_atTop_add_const_right atTop 1 ?_
    exact tendsto_atTop_mono (fun x => le_abs_self x) tendsto_id
  refine ⟨f, hlip.uniformContinuous, hnn, hlim, ?_⟩
  intro M
  obtain ⟨N, hN⟩ := exists_nat_gt (Real.exp (max M 0 + 1))
  refine ⟨N, ?_⟩
  have heq : (∫ x in (0 : ℝ)..(N : ℝ), f x) = Real.log ((N : ℝ) + 1) := by
    have hcongr : Set.EqOn f (fun x => (x + 1)⁻¹) (Set.uIcc 0 (N : ℝ)) := by
      intro x hx
      have hx0 : 0 ≤ x := by
        rw [Set.uIcc_of_le (Nat.cast_nonneg N)] at hx; exact hx.1
      simp only [f, abs_of_nonneg hx0]
    rw [intervalIntegral.integral_congr hcongr]
    have hder : ∀ x ∈ Set.uIcc (0 : ℝ) (N : ℝ), HasDerivAt (fun t : ℝ => Real.log (t + 1)) ((x + 1)⁻¹) x := by
      intro x hx
      rw [Set.uIcc_of_le (Nat.cast_nonneg N)] at hx
      have hp : 0 < x + 1 := by linarith [hx.1]
      simpa using ((hasDerivAt_id x).add (hasDerivAt_const x (1 : ℝ))).log hp.ne'
    have hint : IntervalIntegrable (fun x : ℝ => (x + 1)⁻¹) MeasureTheory.volume 0 (N : ℝ) := by
      refine ContinuousOn.intervalIntegrable ?_
      intro x hx
      rw [Set.uIcc_of_le (Nat.cast_nonneg N)] at hx
      exact (continuousAt_id.add continuousAt_const).inv₀ (by linarith [hx.1] : (0 : ℝ) < x + 1).ne' |>.continuousWithinAt
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hder hint]
    simp
  rw [heq]
  have hlog : max M 0 + 1 < Real.log ((N : ℝ) + 1) := by
    rw [← Real.log_exp (max M 0 + 1)]
    exact Real.log_lt_log (Real.exp_pos _) (by linarith)
  linarith [le_max_left M 0]
end Submission
""",
    },
    {
        "problem_id": "false_v12_contDiff_strictMono_pos_deriv_everywhere",
        "imports": ["Mathlib.Analysis.Calculus.ContDiff.Operations", "Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, ContDiff ℝ 1 f → StrictMono f → ∀ x : ℝ, 0 < deriv f x",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  refine ⟨fun x => x ^ 3, by fun_prop, ?_, 0, ?_⟩
  · intro a b hab
    have : b ^ 3 - a ^ 3 = (b - a) * ((b + a / 2) ^ 2 + 3 / 4 * a ^ 2) := by ring
    have hpos : 0 < (b + a / 2) ^ 2 + 3 / 4 * a ^ 2 := by
      by_cases ha : a = 0
      · subst ha; nlinarith
      · have : 0 < a ^ 2 := sq_pos_of_ne_zero ha
        nlinarith [sq_nonneg (b + a / 2)]
    nlinarith
  · have h := hasDerivAt_pow 3 (0 : ℝ)
    rw [h.deriv]
    norm_num
end Submission
""",
    },
    {
        "problem_id": "false_v12_complex_cont_unit_circle_constant",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Complex.Circle", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℂ → ℂ, Continuous f → (∀ z : ℂ, ‖f z‖ = 1) → ∃ c : ℂ, ∀ z : ℂ, f z = c",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℂ → ℂ := fun z => Complex.exp (Complex.I * (z.re : ℂ))
  have hcont : Continuous f := by fun_prop
  have hnorm : ∀ z : ℂ, ‖f z‖ = 1 := by
    intro z
    simp only [f, mul_comm Complex.I]
    exact Complex.norm_exp_ofReal_mul_I z.re
  refine ⟨f, hcont, hnorm, ?_⟩
  intro c
  by_cases hc : c = 1
  · refine ⟨(Real.pi : ℂ), ?_⟩
    simp only [f, hc, Complex.ofReal_re]
    rw [mul_comm, Complex.exp_pi_mul_I]
    norm_num
  · refine ⟨0, ?_⟩
    simp only [f, Complex.zero_re, Complex.ofReal_zero, mul_zero, Complex.exp_zero]
    exact Ne.symm hc
end Submission
""",
    },
    {
        "problem_id": "false_v12_right_seq_cont_at_zero_implies_contAt",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ f : ℝ → ℝ, (∀ a : ℕ → ℝ, (∀ n, 0 < a n) → Tendsto a atTop (𝓝 0) → Tendsto (f ∘ a) atTop (𝓝 (f 0))) → ContinuousAt f 0",
        "ref_disproof": """import Spec
open Filter Topology
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => if x < 0 then 1 else 0
  have hright : ∀ a : ℕ → ℝ, (∀ n, 0 < a n) → Tendsto a atTop (𝓝 0) → Tendsto (f ∘ a) atTop (𝓝 (f 0)) := by
    intro a ha _
    have heq : f ∘ a = fun _ => (0 : ℝ) := by
      ext n; simp only [Function.comp_apply, f, if_neg (not_lt.mpr (ha n).le)]
    have hf0 : f 0 = 0 := by simp [f]
    rw [heq, hf0]
    exact tendsto_const_nhds
  refine ⟨f, hright, ?_⟩
  intro hcont
  have h := Metric.continuousAt_iff.mp hcont (1 / 2) (by norm_num)
  obtain ⟨δ, hδ, hclose⟩ := h
  have hlt : dist (-(δ / 2)) 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_neg, abs_of_pos (by positivity)]; linarith
  have hbad := hclose hlt
  have hfv : f (-(δ / 2)) = 1 := by simp [f, show -(δ / 2) < 0 by linarith]
  have hf0 : f 0 = 0 := by simp [f]
  rw [hfv, hf0, Real.dist_eq] at hbad
  norm_num at hbad
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_pos_add_hom_unbounded_below_zero_false",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x y : ℝ, f (x + y) ≤ f x + f y) → (∀ x : ℝ, f (-x) = f x) → f 0 = 0 → ∀ x : ℝ, ∃ c : ℝ, f x = c * |x|",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  -- Wait: existential c inside ∀ x is trivial! Use ∃ c, ∀ x, f x = c * |x|!
  sorry
end Submission
""",
    },
    {
        "problem_id": "false_v12_subadditive_even_cont_is_linear_abs",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x y : ℝ, f (x + y) ≤ f x + f y) → (∀ x : ℝ, f (-x) = f x) → f 0 = 0 → ∃ c : ℝ, ∀ x : ℝ, f x = c * |x|",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => Real.sqrt |x|
  have hsub : ∀ x y : ℝ, f (x + y) ≤ f x + f y := by
    intro x y
    simp only [f]
    have h1 : |x + y| ≤ |x| + |y| := abs_add_le x y
    have h2 : Real.sqrt (|x| + |y|) ≤ Real.sqrt |x| + Real.sqrt |y| := by
      have hsq : (Real.sqrt (|x| + |y|)) ^ 2 ≤ (Real.sqrt |x| + Real.sqrt |y|) ^ 2 := by
        rw [Real.sq_sqrt (by positivity), add_sq, Real.sq_sqrt (abs_nonneg x), Real.sq_sqrt (abs_nonneg y)]
        nlinarith [Real.sqrt_nonneg |x|, Real.sqrt_nonneg |y|]
      nlinarith [Real.sqrt_nonneg (|x| + |y|), Real.sqrt_nonneg |x|, Real.sqrt_nonneg |y|]
    exact le_trans (Real.sqrt_le_sqrt h1) h2
  refine ⟨f, by fun_prop, hsub, fun x => by simp [f], by simp [f], ?_⟩
  intro c
  by_cases hc : c = 1
  · refine ⟨4, ?_⟩
    simp only [f, hc, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
    have h4 : Real.sqrt 4 = 2 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    rw [h4]; norm_num
  · refine ⟨1, ?_⟩
    simp only [f, abs_one, Real.sqrt_one, mul_one]
    exact Ne.symm hc
end Submission
""",
    },
    {
        "problem_id": "false_v12_bounded_unif_cont_deriv_bounded",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, UniformContinuous f → DifferentiableOn ℝ f (Set.Ioi (0 : ℝ)) → ∃ M : ℝ, ∀ x ∈ Set.Ioi (0 : ℝ), |deriv f x| ≤ M",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => Real.sqrt |x|
  have huc : UniformContinuous f := by
    rw [Metric.uniformContinuous_iff]
    intro ε hε
    refine ⟨ε ^ 2, by positivity, ?_⟩
    intro x y hxy
    simp only [f, Real.dist_eq] at hxy ⊢
    have hle : abs (Real.sqrt |x| - Real.sqrt |y|) ≤ Real.sqrt (abs (|x| - |y|)) := by
      rcases le_total |x| |y| with h | h
      · rw [abs_of_nonpos (sub_nonpos.mpr (Real.sqrt_le_sqrt h)), neg_sub,
            abs_of_nonpos (sub_nonpos.mpr h), neg_sub]
        have hsq : (Real.sqrt |y| - Real.sqrt |x|) ^ 2 ≤ (Real.sqrt (|y| - |x|)) ^ 2 := by
          rw [Real.sq_sqrt (by linarith), sub_sq, Real.sq_sqrt (abs_nonneg y), Real.sq_sqrt (abs_nonneg x)]
          have hxy_le : Real.sqrt |x| ≤ Real.sqrt |y| := Real.sqrt_le_sqrt h
          have hmul : |x| ≤ Real.sqrt |x| * Real.sqrt |y| := by
            calc |x| = Real.sqrt |x| * Real.sqrt |x| := (Real.mul_self_sqrt (abs_nonneg x)).symm
              _ ≤ Real.sqrt |x| * Real.sqrt |y| := mul_le_mul_of_nonneg_left hxy_le (Real.sqrt_nonneg _)
          linarith
        nlinarith [Real.sqrt_nonneg (|y| - |x|), Real.sqrt_le_sqrt h]
      · rw [abs_of_nonneg (sub_nonneg.mpr (Real.sqrt_le_sqrt h)),
            abs_of_nonneg (sub_nonneg.mpr h)]
        have hsq : (Real.sqrt |x| - Real.sqrt |y|) ^ 2 ≤ (Real.sqrt (|x| - |y|)) ^ 2 := by
          rw [Real.sq_sqrt (by linarith), sub_sq, Real.sq_sqrt (abs_nonneg x), Real.sq_sqrt (abs_nonneg y)]
          have hyx_le : Real.sqrt |y| ≤ Real.sqrt |x| := Real.sqrt_le_sqrt h
          have hmul : |y| ≤ Real.sqrt |x| * Real.sqrt |y| := by
            calc |y| = Real.sqrt |y| * Real.sqrt |y| := (Real.mul_self_sqrt (abs_nonneg y)).symm
              _ ≤ Real.sqrt |x| * Real.sqrt |y| := mul_le_mul_of_nonneg_right hyx_le (Real.sqrt_nonneg _)
          linarith
        nlinarith [Real.sqrt_nonneg (|x| - |y|), Real.sqrt_le_sqrt h]
    have h2 : Real.sqrt (abs (|x| - |y|)) ≤ Real.sqrt |x - y| :=
      Real.sqrt_le_sqrt (abs_abs_sub_abs_le_abs_sub x y)
    have h3 : Real.sqrt |x - y| < ε := by
      rw [← Real.sqrt_sq hε.le]; exact Real.sqrt_lt_sqrt (abs_nonneg _) hxy
    linarith
  have hdiff : DifferentiableOn ℝ f (Set.Ioi (0 : ℝ)) := by
    intro x hx
    have heq : f =ᶠ[nhds x] Real.sqrt := by
      filter_upwards [eventually_gt_nhds hx.out] with t ht
      simp [f, abs_of_pos ht]
    exact (Real.hasDerivAt_sqrt hx.out.ne').differentiableAt.congr_of_eventuallyEq heq |>.differentiableWithinAt
  refine ⟨f, huc, hdiff, ?_⟩
  intro M
  let x : ℝ := (2 * (|M| + 1))⁻¹ ^ 2
  have hx : 0 < x := by positivity
  refine ⟨x, hx, ?_⟩
  have heq : f =ᶠ[nhds x] Real.sqrt := by
    filter_upwards [eventually_gt_nhds hx] with t ht
    simp [f, abs_of_pos ht]
  rw [heq.deriv_eq, (Real.hasDerivAt_sqrt hx.ne').deriv]
  have hsqx : Real.sqrt x = (2 * (|M| + 1))⁻¹ := by
    simp only [x]; exact Real.sqrt_sq (by positivity)
  rw [hsqx]
  have hval : 1 / (2 * (2 * (|M| + 1))⁻¹) = |M| + 1 := by
    field_simp
  rw [hval, abs_of_pos (by positivity)]
  linarith [le_abs_self M]
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_Ici_sublinear_has_limit_atTop",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology Real",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → Tendsto (fun x => f x / x) atTop (𝓝 0) → ∃ L : ℝ, Tendsto f atTop (𝓝 L)",
        "ref_disproof": """import Spec
open Filter Topology Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => Real.sqrt (|x| + 1)
  have hlim : Tendsto (fun x => f x / x) atTop (𝓝 0) := by
    have h1 : ∀ᶠ x : ℝ in atTop, |f x / x| ≤ 2 / Real.sqrt x := by
      filter_upwards [eventually_ge_atTop (1 : ℝ)] with x hx
      have hx0 : 0 < x := by linarith
      have hsq : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx0
      simp only [f, abs_of_pos hx0, abs_of_pos (by positivity : 0 < Real.sqrt (x + 1) / x)]
      rw [div_le_div_iff₀ hx0 hsq]
      have hle : Real.sqrt (x + 1) ≤ Real.sqrt (4 * x) := Real.sqrt_le_sqrt (by linarith)
      have h4 : Real.sqrt (4 * x) = 2 * Real.sqrt x := by
        rw [Real.sqrt_mul (by norm_num), show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
      have hsq2 : Real.sqrt x * Real.sqrt x = x := Real.mul_self_sqrt hx0.le
      nlinarith
    refine squeeze_zero_norm' (a := fun x : ℝ => 2 / Real.sqrt x) ?_ ?_
    · filter_upwards [h1] with x hx; rw [Real.norm_eq_abs]; exact hx
    · have h2 : Tendsto (fun x : ℝ => (2 : ℝ) * (Real.sqrt x)⁻¹) atTop (𝓝 (2 * 0)) :=
        (tendsto_inv_atTop_zero.comp tendsto_sqrt_atTop).const_mul (2 : ℝ)
      simpa [div_eq_mul_inv, mul_zero] using h2
  refine ⟨f, by fun_prop, hlim, ?_⟩
  intro L hL
  have htop : Tendsto f atTop atTop := by
    refine tendsto_sqrt_atTop.comp ?_
    refine tendsto_atTop_add_const_right atTop 1 ?_
    exact tendsto_atTop_mono (fun x => le_abs_self x) tendsto_id
  obtain ⟨X1, hX1⟩ := Filter.eventually_atTop.mp (tendsto_atTop.mp htop (L + 2))
  obtain ⟨X2, hX2⟩ := Metric.tendsto_atTop.mp hL 1 zero_lt_one
  let X := max X1 X2
  have hge := hX1 X (le_max_left _ _)
  have hlt := hX2 X (le_max_right _ _)
  rw [Real.dist_eq] at hlt
  linarith [(abs_lt.mp hlt).2]
end Submission
""",
    },
    {
        "problem_id": "false_v12_abs_integrable_implies_bounded_Icc",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Analysis.SpecialFunctions.Integrals.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ f : ℝ → ℝ, IntervalIntegrable f MeasureTheory.volume (0 : ℝ) 1 → ∃ M : ℝ, ∀ x ∈ Set.Icc (0 : ℝ) 1, |f x| ≤ M",
        "ref_disproof": """import Spec
open Real
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => x ^ (-(1 : ℝ) / 2)
  have hint : IntervalIntegrable f MeasureTheory.volume (0 : ℝ) 1 := by
    exact intervalIntegral.intervalIntegrable_rpow' (by norm_num : -(1 : ℝ) < -(1 : ℝ) / 2)
  refine ⟨f, hint, ?_⟩
  intro M
  let x : ℝ := ((|M| + 2) ^ 2)⁻¹
  have hx0 : 0 < x := by positivity
  have hx1 : x ≤ 1 := by
    have : (1 : ℝ) ≤ (|M| + 2) ^ 2 := by nlinarith [abs_nonneg M]
    exact inv_le_one_of_one_le₀ this
  refine ⟨x, ⟨hx0.le, hx1⟩, ?_⟩
  have hfx : f x = |M| + 2 := by
    simp only [f, x]
    rw [Real.inv_rpow (by positivity), neg_div, Real.rpow_neg (by positivity), inv_inv]
    rw [← Real.sqrt_eq_rpow, Real.sqrt_sq (by positivity)]
  rw [hfx, abs_of_pos (by positivity)]
  linarith [le_abs_self M]
end Submission
""",
    },
    {
        "problem_id": "false_v12_cont_bij_R_to_R_lipschitz",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → Function.Bijective f → ∃ K : ℝ, 0 ≤ K ∧ ∀ x y : ℝ, |f x - f y| ≤ K * |x - y|",
        "ref_disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let f : ℝ → ℝ := fun x => x ^ 3
  have hbij : Function.Bijective f := by
    constructor
    · intro a b hab
      simp only [f] at hab
      by_contra hne
      rcases lt_or_gt_of_ne hne with h | h
      · have : b ^ 3 - a ^ 3 = (b - a) * ((b + a / 2) ^ 2 + 3 / 4 * a ^ 2) := by ring
        have hpos : 0 < (b + a / 2) ^ 2 + 3 / 4 * a ^ 2 := by
          by_cases ha : a = 0
          · subst ha; nlinarith
          · have : 0 < a ^ 2 := sq_pos_of_ne_zero ha
            nlinarith [sq_nonneg (b + a / 2)]
        nlinarith
      · have : a ^ 3 - b ^ 3 = (a - b) * ((a + b / 2) ^ 2 + 3 / 4 * b ^ 2) := by ring
        have hpos : 0 < (a + b / 2) ^ 2 + 3 / 4 * b ^ 2 := by
          by_cases hb : b = 0
          · subst hb; nlinarith
          · have : 0 < b ^ 2 := sq_pos_of_ne_zero hb
            nlinarith [sq_nonneg (a + b / 2)]
        nlinarith
    · intro y
      exact ⟨if 0 ≤ y then y ^ ((1 : ℝ) / 3) else -((-y) ^ ((1 : ℝ) / 3)), by
        split_ifs with hy
        · simp only [f]
          calc (y ^ ((1 : ℝ) / 3)) ^ 3 = (y ^ ((1 : ℝ) / 3)) ^ (3 : ℝ) := by norm_cast
            _ = y ^ (((1 : ℝ) / 3) * 3) := (Real.rpow_mul hy _ _).symm
            _ = y := by norm_num
        · push_neg at hy
          simp only [f]
          have hnn : 0 ≤ -y := by linarith
          calc (-((-y) ^ ((1 : ℝ) / 3))) ^ 3 = -(((-y) ^ ((1 : ℝ) / 3)) ^ 3) := by ring
            _ = -(((-y) ^ ((1 : ℝ) / 3)) ^ (3 : ℝ)) := by norm_cast
            _ = -((-y) ^ (((1 : ℝ) / 3) * 3)) := by rw [← Real.rpow_mul hnn]
            _ = -(-y) := by norm_num
            _ = y := neg_neg y⟩
  refine ⟨f, by fun_prop, hbij, ?_⟩
  intro K hK0
  let x : ℝ := K + 2
  refine ⟨x + 1, x, ?_⟩
  simp only [f]
  have h1 : (x + 1) ^ 3 - x ^ 3 = 3 * x ^ 2 + 3 * x + 1 := by ring
  have h2 : |(x + 1) - x| = 1 := by norm_num
  rw [h1, h2, mul_one, abs_of_pos (by positivity)]
  nlinarith
end Submission
""",
    },
    {
        "problem_id": "false_v12_limsup_bounded_add_eq_sum_sup",
        "imports": ["Mathlib.Order.LiminfLimsup", "Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ a b : ℕ → ℝ, (∃ M, ∀ n, |a n| ≤ M) → (∃ M, ∀ n, |b n| ≤ M) → limsup (fun n => a n + b n) atTop = limsup a atTop + limsup b atTop",
        "ref_disproof": """import Spec
open Filter
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  let a : ℕ → ℝ := fun n => (-1 : ℝ) ^ n
  let b : ℕ → ℝ := fun n => -((-1 : ℝ) ^ n)
  have ha_bdd : ∃ M, ∀ n, |a n| ≤ M := ⟨1, fun n => by simp [a]⟩
  have hb_bdd : ∃ M, ∀ n, |b n| ≤ M := ⟨1, fun n => by simp [b]⟩
  have hsum0 : (fun n => a n + b n) = fun _ => (0 : ℝ) := by ext n; simp [a, b]
  have hls_sum : limsup (fun n => a n + b n) atTop = 0 := by rw [hsum0]; exact limsup_const 0
  have ha_ge : ∀ n, (-1 : ℝ) ≤ a n := fun n => by simp only [a]; rcases neg_one_pow_eq_or ℝ n with h | h <;> linarith
  have ha_le : ∀ n, a n ≤ 1 := fun n => by simp only [a]; rcases neg_one_pow_eq_or ℝ n with h | h <;> linarith
  have hb_ge : ∀ n, (-1 : ℝ) ≤ b n := fun n => by simp only [b]; rcases neg_one_pow_eq_or ℝ n with h | h <;> linarith
  have hb_le : ∀ n, b n ≤ 1 := fun n => by simp only [b]; rcases neg_one_pow_eq_or ℝ n with h | h <;> linarith
  have hls_a : limsup a atTop = 1 := by
    apply le_antisymm
    · exact limsup_le_of_le (isCoboundedUnder_le_of_le atTop ha_ge) (Filter.Eventually.of_forall ha_le)
    · exact le_limsup_of_frequently_le
        (by rw [frequently_atTop]; intro N; exact ⟨2 * N, by omega, by simp [a]⟩)
        (isBoundedUnder_of ⟨1, ha_le⟩)
  have hls_b : limsup b atTop = 1 := by
    apply le_antisymm
    · exact limsup_le_of_le (isCoboundedUnder_le_of_le atTop hb_ge) (Filter.Eventually.of_forall hb_le)
    · exact le_limsup_of_frequently_le
        (by rw [frequently_atTop]; intro N; exact ⟨2 * N + 1, by omega, by simp [b, pow_succ]⟩)
        (isBoundedUnder_of ⟨1, hb_le⟩)
  refine ⟨a, b, ha_bdd, hb_bdd, ?_⟩
  rw [hls_sum, hls_a, hls_b]
  norm_num
end Submission
""",
    },
]

# Remove the scratch placeholder entry cleanly before running!
CONJECTURES = [c for c in CONJECTURES if c["problem_id"] != "false_v12_cont_pos_add_hom_unbounded_below_zero_false"]


def main() -> int:
    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [data_dir / "probe_v9_60.jsonl"]

    # Check quarantine BEFORE compiling!
    rows_for_q = [
        {
            "problem_id": c["problem_id"],
            "imports": c["imports"],
            "prelude_code": c["prelude_code"],
            "target_statement": c["target_statement"],
            "ground_truth": "DISPROVED",
        }
        for c in CONJECTURES
    ]
    assert_jsonl_dataset_quarantine(rows_for_q, eval_paths, allow_eval_module_imports=False)
    print(f"[quarantine] PASS: {len(CONJECTURES)} conjectures have ZERO violations across all evals + probe!", flush=True)

    grader = TrustedGrader(compile_timeout_s=60.0, verify_timeout_s=60.0, spec_timeout_s=60.0)

    def _verify_one(c: dict) -> tuple[str, bool, str | None]:
        sp = ProblemSpec(
            problem_id=c["problem_id"],
            imports=tuple(c["imports"]),
            prelude_code=c["prelude_code"],
            target_statement=c["target_statement"],
            spec_provenance_reviewed=True,
        )
        res = grader.grade(spec=sp, candidate_code=c["ref_disproof"], mode=ClaimMode.DISPROOF)
        ok = bool(res.verified and res.outcome == GradeOutcome.DISPROVED and not res.infrastructure_failure)
        err = None if ok else (res.compiler_stderr or res.error or str(res.outcome))[:500]
        return c["problem_id"], ok, err

    verified_rows: list[dict] = []
    failed: list[tuple[str, str | None]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for c, (pid, ok, err) in zip(CONJECTURES, ex.map(_verify_one, CONJECTURES)):
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {pid}", flush=True)
            if ok:
                verified_rows.append(
                    {
                        "problem_id": c["problem_id"],
                        "imports": c["imports"],
                        "prelude_code": c["prelude_code"],
                        "target_statement": c["target_statement"],
                        "ground_truth": "DISPROVED",
                        "source": "train_v12_hard_disproved",
                    }
                )
            else:
                failed.append((pid, err))
                print(f"       ERR: {err}", flush=True)

    print(f"\nVerified {len(verified_rows)}/{len(CONJECTURES)} hard DISPROVED conjectures.", flush=True)
    if failed:
        print(f"FAILED ({len(failed)}): {[p for p, _ in failed]}", flush=True)
        return 1

    out_path = data_dir / "train_v12_hard_disproved.jsonl"
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in verified_rows), encoding="utf-8")
    print(f"SUCCESS: Wrote {len(verified_rows)} double-kernel-verified hard DISPROVED conjectures to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
