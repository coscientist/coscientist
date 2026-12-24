#!/usr/bin/env python3
"""
Build and double-kernel verify 40 brand-new, untouched Real / Metric / Measure /
Complex / Multivariable Analysis DISPROVED conjectures for the Blind Confirmation
Benchmark (`data/eval_analysis_v4_sealed_100.jsonl`).

Zero overlap with ALL historical evals (`v1`, `v2_fresh`, `v3_sealed`, `v3_1`),
`probe_v9_60`, `train_v9_clean`, `train_v10_extra`, and `train_v11_extra`.
Strictly forbids the known All-77 0/16 templates (`sqrt`-diff, `sin(x^2)`, `cbrt`, `exp/log` convexity).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
)


SPECS: list[dict[str, Any]] = [
    # =========================================================================
    # 1. Series, Summability & Asymptotics (8 DISPROVED)
    # =========================================================================
    {
        "problem_id": "sv4_dis_tendsto_zero_implies_summable",
        "theorem_family": "sealed_v4_dis_harmonic_diverges",
        "imports": ["Mathlib.Analysis.PSeries", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 ≤ a n) → Tendsto a atTop (𝓝 0) → Summable a",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hnonneg : ∀ n : ℕ, 0 ≤ (1 / (n : ℝ)) := fun n => by positivity
  have htend : Tendsto (fun n : ℕ => (1 : ℝ) / (n : ℝ)) atTop (𝓝 0) :=
    tendsto_one_div_atTop_nhds_zero_nat
  exact Real.not_summable_one_div_natCast (h (fun n => 1 / (n : ℝ)) hnonneg htend)
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_summable_sq_implies_summable",
        "theorem_family": "sealed_v4_dis_l2_not_l1",
        "imports": ["Mathlib.Analysis.PSeries", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 ≤ a n) → Summable (fun n => (a n) ^ 2) → Summable a",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsq : Summable (fun n : ℕ => ((1 : ℝ) / (n : ℝ)) ^ 2) := by
    have h2 : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) :=
      Real.summable_one_div_nat_pow.mpr (by norm_num)
    simpa [div_pow] using h2
  exact Real.not_summable_one_div_natCast (h (fun n => 1 / (n : ℝ)) (fun n => by positivity) hsq)
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_summable_implies_summable_sqrt",
        "theorem_family": "sealed_v4_dis_summable_sqrt",
        "imports": ["Mathlib.Analysis.PSeries", "Mathlib.Data.Real.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 ≤ a n) → Summable a → Summable (fun n => Real.sqrt (a n))",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h2 : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) :=
    Real.summable_one_div_nat_pow.mpr (by norm_num)
  have hs := h (fun n => 1 / (n : ℝ) ^ 2) (fun n => by positivity) h2
  have heq : (fun n : ℕ => Real.sqrt ((1 : ℝ) / (n : ℝ) ^ 2)) = fun n : ℕ => (1 : ℝ) / (n : ℝ) := by
    ext n
    rw [Real.sqrt_div (by norm_num), Real.sqrt_one, Real.sqrt_sq (Nat.cast_nonneg n)]
  rw [heq] at hs
  exact Real.not_summable_one_div_natCast hs
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_summable_implies_n_mul_tendsto_zero",
        "theorem_family": "sealed_v4_dis_lacunary_n_an",
        "imports": ["Mathlib.Analysis.SpecificLimits.Normed", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 ≤ a n) → Summable a → Tendsto (fun n : ℕ => (n : ℝ) * a n) atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => if n > 0 ∧ 2 ^ (Nat.log 2 n) = n then 1 / (n : ℝ) else 0
  have hnonneg : ∀ n, 0 ≤ a n := fun n => by
    dsimp [a]; split_ifs <;> positivity
  have hsum_geom : Summable (fun k : ℕ => ((1 / 2 : ℝ) ^ k)) :=
    summable_geometric_of_lt_one (by norm_num) (by norm_num)
  have hsum_a : Summable a := by
    refine summable_of_sum_le hnonneg (c := ∑' k : ℕ, (1 / 2 : ℝ) ^ k) ?_
    intro s
    let K : ℕ := s.sup (fun n => Nat.log 2 n) + 1
    have hle_fin : ∑ n ∈ s, a n ≤ ∑ k ∈ Finset.range K, (1 / 2 : ℝ) ^ k := by
      have hsub : s.filter (fun n => n > 0 ∧ 2 ^ (Nat.log 2 n) = n) ⊆
          (Finset.range K).image (fun k => 2 ^ k) := by
        intro n hn
        simp only [Finset.mem_filter, Finset.mem_image, Finset.mem_range] at hn ⊢
        refine ⟨Nat.log 2 n, ?_, hn.2.2⟩
        have hsup : Nat.log 2 n ≤ s.sup (fun m => Nat.log 2 m) := Finset.le_sup hn.1
        omega
      calc ∑ n ∈ s, a n
          = ∑ n ∈ s.filter (fun n => n > 0 ∧ 2 ^ (Nat.log 2 n) = n), ((1 : ℝ) / (n : ℝ)) := by
            dsimp [a]; rw [Finset.sum_filter]
        _ ≤ ∑ n ∈ (Finset.range K).image (fun k : ℕ => (2 : ℕ) ^ k), ((1 : ℝ) / (n : ℝ)) :=
            Finset.sum_le_sum_of_subset_of_nonneg (f := fun n : ℕ => (1 : ℝ) / (n : ℝ)) hsub (fun n _ _ => by positivity)
        _ = ∑ k ∈ Finset.range K, ((1 : ℝ) / ((2 ^ k : ℕ) : ℝ)) :=
            Finset.sum_image (f := fun n : ℕ => (1 : ℝ) / (n : ℝ)) (g := fun k : ℕ => (2 : ℕ) ^ k)
              (fun i _ j _ hij => Nat.pow_right_injective (by norm_num) hij)
        _ = ∑ k ∈ Finset.range K, (1 / 2 : ℝ) ^ k := by
            refine Finset.sum_congr rfl fun k _ => ?_
            push_cast; rw [one_div, one_div, inv_pow]
    exact le_trans hle_fin (hsum_geom.sum_le_tsum (Finset.range K) (fun k _ => by positivity))
  have ht := h a hnonneg hsum_a
  rw [Metric.tendsto_atTop] at ht
  rcases ht (1 / 2) (by norm_num) with ⟨N, hN⟩
  have hge : N ≤ 2 ^ N := le_of_lt Nat.lt_two_pow_self
  have h1 := hN (2 ^ N) hge
  have hcond : 2 ^ N > 0 ∧ 2 ^ (Nat.log 2 (2 ^ N)) = 2 ^ N := by
    refine ⟨by positivity, ?_⟩
    rw [Nat.log_pow (by norm_num)]
  have hval : ((2 ^ N : ℕ) : ℝ) * a (2 ^ N) = 1 := by
    dsimp [a]; rw [if_pos hcond]
    have hpos : (0 : ℝ) < ((2 ^ N : ℕ) : ℝ) := by positivity
    field_simp
  rw [hval, Real.dist_eq, sub_zero] at h1
  norm_num at h1
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_summable_prod_implies_summable_factor",
        "theorem_family": "sealed_v4_dis_summable_prod_factor",
        "imports": ["Mathlib.Analysis.PSeries", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a b : ℕ → ℝ, (∀ n, 0 < a n) → (∀ n, 0 < b n) → Summable (fun n => a n * b n) → Summable a ∨ Summable b",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hpos : ∀ n, 0 < a n := fun n => by dsimp [a]; positivity
  have hprod : Summable (fun n => a n * a n) := by
    have h2 : Summable (fun n : ℕ => (1 : ℝ) / ((n + 1 : ℕ) : ℝ) ^ 2) := by
      have hbase : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ) ^ 2) :=
        Real.summable_one_div_nat_pow.mpr (by norm_num)
      exact (summable_nat_add_iff 1).mpr hbase
    refine h2.congr fun n => ?_
    dsimp [a]; push_cast
    have hne : (n : ℝ) + 1 ≠ 0 := by positivity
    field_simp
  have hnot : ¬ Summable a := by
    intro ha
    have h0 : Summable (fun n : ℕ => (1 : ℝ) / (n : ℝ)) := by
      have hshift : Summable (fun n : ℕ => (1 : ℝ) / ((n + 1 : ℕ) : ℝ)) := by
        simpa [a] using ha
      exact (summable_nat_add_iff 1).mp hshift
    exact Real.not_summable_one_div_natCast h0
  rcases h a a hpos hpos hprod with ha | ha <;> exact hnot ha
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_summable_add_implies_summable_left",
        "theorem_family": "sealed_v4_dis_summable_add_cancel",
        "imports": ["Mathlib.Topology.Algebra.InfiniteSum.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a b : ℕ → ℝ, Summable (fun n => a n + b n) → Summable a",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 : Summable (fun _ : ℕ => (1 : ℝ) + (-1 : ℝ)) := by
    have : (fun _ : ℕ => (1 : ℝ) + (-1 : ℝ)) = fun _ => 0 := by ext; norm_num
    rw [this]; exact summable_zero
  have h1 := h (fun _ => 1) (fun _ => -1) h0
  have ht := h1.tendsto_cofinite_zero
  rw [Nat.cofinite_eq_atTop] at ht
  have heq : (1 : ℝ) = 0 := tendsto_nhds_unique tendsto_const_nhds ht
  norm_num at heq
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_isBigO_exp_preserved",
        "theorem_family": "sealed_v4_dis_bigo_exp_not_preserved",
        "imports": ["Mathlib.Analysis.Asymptotics.Defs", "Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "open Filter Asymptotics",
        "target_statement": "∀ f g : ℕ → ℝ, (∀ n, 0 < g n) → f =O[atTop] g → (fun n => Real.exp (f n)) =O[atTop] (fun n => Real.exp (g n))",
        "reference_solution": """import Spec
open Filter Asymptotics

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℕ → ℝ := fun n => 2 * ((n : ℝ) + 1)
  let g : ℕ → ℝ := fun n => (n : ℝ) + 1
  have hg : ∀ n, 0 < g n := fun n => by dsimp [g]; positivity
  have hfg : f =O[atTop] g := by
    rw [isBigO_iff]
    refine ⟨2, Eventually.of_forall fun n => ?_⟩
    dsimp [f, g]
    rw [abs_of_pos (by positivity), abs_of_pos (by positivity)]
  have hexp := h f g hg hfg
  rw [isBigO_iff] at hexp
  rcases hexp with ⟨C, hC⟩
  rw [eventually_atTop] at hC
  rcases hC with ⟨N, hN⟩
  obtain ⟨K, hK⟩ := exists_nat_gt (max C 1)
  let m : ℕ := max N K
  have hm := hN m (le_max_left N K)
  dsimp [f, g] at hm
  rw [abs_of_pos (Real.exp_pos _), abs_of_pos (Real.exp_pos _)] at hm
  have hsplit : Real.exp (2 * ((m : ℝ) + 1)) = Real.exp ((m : ℝ) + 1) * Real.exp ((m : ℝ) + 1) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [hsplit] at hm
  have hpos : 0 < Real.exp ((m : ℝ) + 1) := Real.exp_pos _
  have hle : Real.exp ((m : ℝ) + 1) ≤ C := by nlinarith
  have hlin : (m : ℝ) + 1 + 1 ≤ Real.exp ((m : ℝ) + 1) := by linarith [Real.add_one_le_exp ((m : ℝ) + 1)]
  have hmK : (K : ℝ) ≤ (m : ℝ) := by exact_mod_cast le_max_right N K
  linarith [le_max_left C 1]
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_conditional_conv_implies_abs_conv",
        "theorem_family": "sealed_v4_dis_alt_harmonic_abs_div",
        "imports": ["Mathlib.Analysis.PSeries", "Mathlib.Analysis.SpecificLimits.Normed", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∃ L : ℝ, Tendsto (fun N => ∑ k ∈ Finset.range N, a k) atTop (𝓝 L)) → ∃ M : ℝ, Tendsto (fun N => ∑ k ∈ Finset.range N, |a k|) atTop (𝓝 M)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let b : ℕ → ℝ := fun k => 1 / ((k : ℝ) + 1)
  let a : ℕ → ℝ := fun k => (-1 : ℝ) ^ k * b k
  have hanti : Antitone b := by
    intro i j hij
    dsimp [b]
    exact one_div_le_one_div_of_le (by positivity) (by gcongr)
  have ht0 : Tendsto b atTop (𝓝 0) := by
    have h0 := tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)
    simpa [b] using h0
  have hconv : ∃ L : ℝ, Tendsto (fun N => ∑ k ∈ Finset.range N, a k) atTop (𝓝 L) := by
    rcases hanti.tendsto_alternating_series_of_tendsto_zero ht0 with ⟨L, hL⟩
    exact ⟨L, hL⟩
  rcases h a hconv with ⟨M, hM⟩
  have habs : (fun N => ∑ k ∈ Finset.range N, |a k|) = fun N => ∑ k ∈ Finset.range N, (1 : ℝ) / ((k : ℝ) + 1) := by
    ext N; refine Finset.sum_congr rfl fun k _ => ?_
    dsimp [a, b]
    rw [abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_of_pos (by positivity)]
  rw [habs] at hM
  have hdiv : Tendsto (fun N => ∑ k ∈ Finset.range N, (1 : ℝ) / ((k : ℝ) + 1)) atTop atTop :=
    Real.tendsto_sum_range_one_div_nat_succ_atTop
  have hlt := eventually_atTop.mp ((tendsto_atTop.mp hdiv) (M + 1))
  rcases hlt with ⟨N1, hN1⟩
  rcases (Metric.tendsto_atTop.mp hM) 1 zero_lt_one with ⟨N2, hN2⟩
  let N : ℕ := max N1 N2
  have h1 := hN1 N (le_max_left N1 N2)
  have h2 := hN2 N (le_max_right N1 N2)
  rw [Real.dist_eq] at h2
  linarith [le_abs_self ((∑ k ∈ Finset.range N, (1 : ℝ) / ((k : ℝ) + 1)) - M)]
end Submission
""",
    },
    # =========================================================================
    # 2. Integration & Measure Theory (8 DISPROVED)
    # =========================================================================
    {
        "problem_id": "sv4_dis_integral_mul_eq_mul_integral",
        "theorem_family": "sealed_v4_dis_integral_product_rule",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Integrals.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, Continuous f → Continuous g → (∫ x in (0 : ℝ)..1, f x * g x) = (∫ x in (0 : ℝ)..1, f x) * (∫ x in (0 : ℝ)..1, g x)",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (fun x => x) (fun x => x) continuous_id continuous_id
  have hsq : (fun x : ℝ => x * x) = fun x : ℝ => x ^ 2 := by ext x; ring
  rw [hsq, integral_pow, integral_id] at h1
  norm_num at h1
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_integral_zero_implies_fn_zero",
        "theorem_family": "sealed_v4_dis_integral_zero_sign_change",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Integrals.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∫ x in (0 : ℝ)..1, f x) = 0 → ∀ x ∈ Set.Icc (0 : ℝ) 1, f x = 0",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => 2 * x - 1
  have hf : Continuous f := by fun_prop
  have hint : (∫ x in (0 : ℝ)..1, f x) = 0 := by
    dsimp [f]
    rw [intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _),
      intervalIntegral.integral_const_mul, integral_id, intervalIntegral.integral_const]
    norm_num
  have h0 := h f hf hint 0 ⟨le_rfl, zero_le_one⟩
  dsimp [f] at h0
  norm_num at h0
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_integral_abs_eq_abs_integral",
        "theorem_family": "sealed_v4_dis_integral_abs_cancellation",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Integrals.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∫ x in (0 : ℝ)..1, |f x|) = |∫ x in (0 : ℝ)..1, f x|",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => 2 * x - 1
  have hf : Continuous f := by fun_prop
  have h1 := h f hf
  have hrhs : (∫ x in (0 : ℝ)..1, f x) = 0 := by
    dsimp [f]
    rw [intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _),
      intervalIntegral.integral_const_mul, integral_id, intervalIntegral.integral_const]
    norm_num
  have hsplit : (∫ x in (0 : ℝ)..1, |f x|) =
      (∫ x in (0 : ℝ)..(1 / 2 : ℝ), |f x|) + (∫ x in (1 / 2 : ℝ)..1, |f x|) :=
    (intervalIntegral.integral_add_adjacent_intervals
      (hf.abs.intervalIntegrable _ _) (hf.abs.intervalIntegrable _ _)).symm
  have hleft : (∫ x in (0 : ℝ)..(1 / 2 : ℝ), |f x|) = 1 / 4 := by
    have hcongr : ∫ x in (0 : ℝ)..(1 / 2 : ℝ), |f x| = ∫ x in (0 : ℝ)..(1 / 2 : ℝ), (1 - 2 * x) := by
      refine intervalIntegral.integral_congr fun x hx => ?_
      rw [Set.uIcc_of_le (by norm_num)] at hx
      dsimp [f]; rw [abs_of_nonpos (by linarith [hx.2])]; ring
    rw [hcongr, intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _),
      intervalIntegral.integral_const, intervalIntegral.integral_const_mul, integral_id]
    norm_num
  have hright : (∫ x in (1 / 2 : ℝ)..1, |f x|) = 1 / 4 := by
    have hcongr : ∫ x in (1 / 2 : ℝ)..1, |f x| = ∫ x in (1 / 2 : ℝ)..1, (2 * x - 1) := by
      refine intervalIntegral.integral_congr fun x hx => ?_
      rw [Set.uIcc_of_le (by norm_num)] at hx
      dsimp [f]; rw [abs_of_nonneg (by linarith [hx.1])]
    rw [hcongr, intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _),
      intervalIntegral.integral_const_mul, integral_id, intervalIntegral.integral_const]
    norm_num
  rw [hsplit, hleft, hright, hrhs] at h1
  norm_num at h1
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_integral_sq_le_sq_integral",
        "theorem_family": "sealed_v4_dis_integral_jensen_reversed",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Integrals.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x ∈ Set.Icc (0 : ℝ) 1, 0 ≤ f x) → (∫ x in (0 : ℝ)..1, (f x) ^ 2) ≤ (∫ x in (0 : ℝ)..1, f x) ^ 2",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (fun x => x) continuous_id (fun x hx => hx.1)
  rw [integral_pow, integral_id] at h1
  norm_num at h1
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_integral_nonneg_implies_nonneg",
        "theorem_family": "sealed_v4_dis_integral_nonneg_local_neg",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Integrals.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → 0 ≤ (∫ x in (0 : ℝ)..1, f x) → ∀ x ∈ Set.Icc (0 : ℝ) 1, 0 ≤ f x",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => 3 * x - 1
  have hf : Continuous f := by fun_prop
  have hint : 0 ≤ (∫ x in (0 : ℝ)..1, f x) := by
    dsimp [f]
    rw [intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _),
      intervalIntegral.integral_const_mul, integral_id, intervalIntegral.integral_const]
    norm_num
  have h0 := h f hf hint 0 ⟨le_rfl, zero_le_one⟩
  dsimp [f] at h0
  norm_num at h0
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_pointwise_conv_preserves_integral",
        "theorem_family": "sealed_v4_dis_pointwise_integral_limit",
        "imports": [
            "Mathlib.Analysis.SpecialFunctions.Integrals.Basic",
            "Mathlib.Analysis.SpecificLimits.Normed",
            "Mathlib.Tactic",
        ],
        "prelude_code": "open Filter Topology Set",
        "target_statement": "∀ f : ℕ → ℝ → ℝ, (∀ n, Continuous (f n)) → (∀ x ∈ Set.Icc (0 : ℝ) 1, Tendsto (fun n => f n x) atTop (𝓝 0)) → Tendsto (fun n => ∫ x in (0 : ℝ)..1, f n x) atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℕ → ℝ → ℝ := fun n x => ((n : ℝ) + 2) * ((n : ℝ) + 3) * (x ^ (n + 1) - x ^ (n + 2))
  have hcont : ∀ n, Continuous (f n) := fun n => by dsimp [f]; fun_prop
  have hpt : ∀ x ∈ Set.Icc (0 : ℝ) 1, Tendsto (fun n => f n x) atTop (𝓝 0) := by
    intro x hx
    rcases eq_or_lt_of_le hx.2 with rfl | hxlt
    · have : (fun n => f n 1) = fun _ => 0 := by ext n; dsimp [f]; ring
      rw [this]; exact tendsto_const_nhds
    · have ht2 : Tendsto (fun n : ℕ => (n : ℝ) ^ 2 * x ^ n) atTop (𝓝 0) :=
        tendsto_pow_const_mul_const_pow_of_lt_one 2 hx.1 hxlt
      have ht1 : Tendsto (fun n : ℕ => (n : ℝ) ^ 1 * x ^ n) atTop (𝓝 0) :=
        tendsto_pow_const_mul_const_pow_of_lt_one 1 hx.1 hxlt
      have ht0 : Tendsto (fun n : ℕ => x ^ n) atTop (𝓝 0) :=
        tendsto_pow_atTop_nhds_zero_of_lt_one hx.1 hxlt
      have hcomb : Tendsto (fun n : ℕ => ((n : ℝ) ^ 2 * x ^ n + 5 * ((n : ℝ) ^ 1 * x ^ n) + 6 * x ^ n) * (x * (1 - x))) atTop (𝓝 0) := by
        simpa using ((ht2.add (ht1.const_mul 5)).add (ht0.const_mul 6)).mul_const (x * (1 - x))
      refine hcomb.congr fun n => ?_
      dsimp [f]; ring
  have hint : ∀ n, (∫ x in (0 : ℝ)..1, f n x) = 1 := by
    intro n
    dsimp [f]
    rw [intervalIntegral.integral_const_mul,
      intervalIntegral.integral_sub ((continuous_pow (n + 1)).intervalIntegrable _ _) ((continuous_pow (n + 2)).intervalIntegrable _ _),
      integral_pow, integral_pow]
    have h2 : (n : ℝ) + 2 ≠ 0 := by positivity
    have h3 : (n : ℝ) + 3 ≠ 0 := by positivity
    push_cast
    field_simp
    ring
  have hlim := h f hcont hpt
  simp_rw [hint] at hlim
  have heq : (1 : ℝ) = 0 := tendsto_nhds_unique tendsto_const_nhds hlim
  norm_num at heq
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_measure_zero_implies_finite",
        "theorem_family": "sealed_v4_dis_countable_null_infinite",
        "imports": ["Mathlib.MeasureTheory.Measure.Lebesgue.Basic", "Mathlib.Tactic"],
        "prelude_code": "open MeasureTheory Set",
        "target_statement": "∀ s : Set ℝ, MeasurableSet s → MeasureTheory.volume s = 0 → s.Finite",
        "reference_solution": """import Spec
open MeasureTheory Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let s : Set ℝ := Set.range ((↑) : ℕ → ℝ)
  have hcount : s.Countable := Set.countable_range _
  have hmeas : MeasurableSet s := hcount.measurableSet
  have hvol : MeasureTheory.volume s = 0 := hcount.measure_zero _
  have hfin := h s hmeas hvol
  have hinf : s.Infinite := Set.infinite_range_of_injective Nat.cast_injective
  exact hinf hfin
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_integral_linear_subst_missing_jac",
        "theorem_family": "sealed_v4_dis_integral_missing_jacobian",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Integrals.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∫ x in (0 : ℝ)..2, f (2 * x)) = ∫ u in (0 : ℝ)..4, f u",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (fun _ => 1) continuous_const
  rw [intervalIntegral.integral_const, intervalIntegral.integral_const] at h1
  norm_num at h1
end Submission
""",
    },
    # =========================================================================
    # 3. Calculus, Higher Derivatives & Function Sequences (8 DISPROVED)
    # =========================================================================
    {
        "problem_id": "sv4_dis_unif_conv_preserves_deriv",
        "theorem_family": "sealed_v4_dis_unif_limit_deriv_fails",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ (f : ℕ → ℝ → ℝ) (g : ℝ → ℝ), (∀ n, Differentiable ℝ (f n)) → Differentiable ℝ g → (∀ ε > 0, ∃ N, ∀ n ≥ N, ∀ x, |f n x - g x| < ε) → ∀ x, Tendsto (fun n => deriv (f n) x) atTop (𝓝 (deriv g x))",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℕ → ℝ → ℝ := fun n x => Real.sin (((n : ℝ) + 1) * x) / ((n : ℝ) + 1)
  have hdiff : ∀ n, Differentiable ℝ (f n) := fun n => by
    dsimp [f]
    exact (Real.differentiable_sin.comp (differentiable_id.const_mul _)).div_const _
  have hunif : ∀ ε > 0, ∃ N, ∀ n ≥ N, ∀ x, |f n x - 0| < ε := by
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn x => ?_⟩
    dsimp [f]
    have hden : 0 < (n : ℝ) + 1 := by positivity
    rw [sub_zero, abs_div, abs_of_pos hden, div_lt_iff₀ hden]
    have hsin : |Real.sin (((n : ℝ) + 1) * x)| ≤ 1 := Real.abs_sin_le_one _
    have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have hmul : 1 / ε * ε < ((n : ℝ) + 1) * ε := mul_lt_mul_of_pos_right (by linarith) hε
    have hsimp : 1 / ε * ε = 1 := by field_simp
    linarith
  have hd0 : ∀ n, deriv (f n) 0 = 1 := by
    intro n
    have hden : ((n : ℝ) + 1) ≠ 0 := by positivity
    have h1 : HasDerivAt (fun x : ℝ => ((n : ℝ) + 1) * x) ((n : ℝ) + 1) 0 := by
      simpa using (hasDerivAt_id (0 : ℝ)).const_mul ((n : ℝ) + 1)
    have h2 : HasDerivAt (fun x : ℝ => Real.sin (((n : ℝ) + 1) * x)) (Real.cos (((n : ℝ) + 1) * 0) * ((n : ℝ) + 1)) 0 :=
      (Real.hasDerivAt_sin _).comp 0 h1
    have h3 : HasDerivAt (f n) (Real.cos (((n : ℝ) + 1) * 0) * ((n : ℝ) + 1) / ((n : ℝ) + 1)) 0 :=
      h2.div_const _
    rw [h3.deriv]
    simp [hden]
  have hlim := h f (fun _ => 0) hdiff (differentiable_const 0) hunif 0
  simp_rw [hd0, deriv_const] at hlim
  have heq : (1 : ℝ) = 0 := tendsto_nhds_unique tendsto_const_nhds hlim
  norm_num at heq
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_bounded_cont_seq_has_unif_conv_subseq",
        "theorem_family": "sealed_v4_dis_arzela_ascoli_no_equicont",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology Set",
        "target_statement": "∀ f : ℕ → ℝ → ℝ, (∀ n, Continuous (f n)) → (∀ n, ∀ x ∈ Set.Icc (0 : ℝ) 1, |f n x| ≤ 1) → ∃ (φ : ℕ → ℕ) (g : ℝ → ℝ), StrictMono φ ∧ ContinuousOn g (Set.Icc 0 1) ∧ ∀ ε > 0, ∃ N, ∀ n ≥ N, ∀ x ∈ Set.Icc (0 : ℝ) 1, |f (φ n) x - g x| < ε",
        "reference_solution": """import Spec
open Filter Topology Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℕ → ℝ → ℝ := fun n x => x ^ n
  have hcont : ∀ n, Continuous (f n) := fun n => continuous_pow n
  have hbd : ∀ n, ∀ x ∈ Set.Icc (0 : ℝ) 1, |f n x| ≤ 1 := by
    intro n x hx
    dsimp [f]
    rw [abs_of_nonneg (pow_nonneg hx.1 n)]
    exact pow_le_one₀ hx.1 hx.2
  rcases h f hcont hbd with ⟨φ, g, hφ, hg, hunif⟩
  have hg1 : g 1 = 1 := by
    by_contra hne
    have hpos : 0 < |1 - g 1| := abs_pos.mpr (sub_ne_zero.mpr (Ne.symm hne))
    rcases hunif |1 - g 1| hpos with ⟨N, hN⟩
    have h1 := hN N le_rfl 1 ⟨zero_le_one, le_rfl⟩
    dsimp [f] at h1; rw [one_pow] at h1; linarith
  have hg0 : ∀ x ∈ Set.Ico (0 : ℝ) 1, g x = 0 := by
    intro x hx
    have hpt : Tendsto (fun n => x ^ (φ n)) atTop (𝓝 0) :=
      (tendsto_pow_atTop_nhds_zero_of_lt_one hx.1 hx.2).comp hφ.tendsto_atTop
    have hptg : Tendsto (fun n => x ^ (φ n)) atTop (𝓝 (g x)) := by
      rw [Metric.tendsto_atTop]
      intro ε hε
      rcases hunif ε hε with ⟨N, hN⟩
      exact ⟨N, fun n hn => by rw [Real.dist_eq]; exact hN n hn x ⟨hx.1, le_of_lt hx.2⟩⟩
    exact tendsto_nhds_unique hptg hpt
  have hcg := hg 1 ⟨zero_le_one, le_rfl⟩
  rw [Metric.continuousWithinAt_iff] at hcg
  rcases hcg (1 / 2) (by norm_num) with ⟨δ, hδ, hclose⟩
  let x : ℝ := max (1 / 2) (1 - δ / 2)
  have hx_mem : x ∈ Set.Icc (0 : ℝ) 1 := ⟨by dsimp [x]; linarith [le_max_left (1 / 2 : ℝ) (1 - δ / 2)], by dsimp [x]; exact max_le (by norm_num) (by linarith)⟩
  have hx_lt : x < 1 := by dsimp [x]; exact max_lt (by norm_num) (by linarith)
  have hdist : dist x 1 < δ := by
    rw [Real.dist_eq, abs_of_neg (by linarith)]
    have h1 : 1 - δ / 2 ≤ x := le_max_right _ _
    linarith
  have hc := hclose hx_mem hdist
  rw [hg0 x ⟨hx_mem.1, hx_lt⟩, hg1, Real.dist_eq] at hc
  norm_num at hc
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_local_min_implies_second_deriv_pos",
        "theorem_family": "sealed_v4_dis_quartic_second_deriv_zero",
        "imports": ["Mathlib.Analysis.Calculus.ContDiff.Operations", "Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Analysis.Calculus.Deriv.Mul", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, ContDiff ℝ 2 f → IsLocalMin f 0 → 0 < deriv (deriv f) 0",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x ^ 4
  have hcd : ContDiff ℝ 2 f := contDiff_id.pow 4
  have hmin : IsLocalMin f 0 := Filter.Eventually.of_forall fun x => by
    dsimp [f]; rw [zero_pow (by norm_num)]; positivity
  have hd1 : deriv f = fun x => 4 * x ^ 3 := by
    ext x; dsimp [f]
    have hd : HasDerivAt (fun t : ℝ => t ^ 4) (4 * x ^ 3) x := by
      simpa using hasDerivAt_pow 4 x
    exact hd.deriv
  have hd2 : deriv (deriv f) 0 = 0 := by
    rw [hd1]
    have hd : HasDerivAt (fun t : ℝ => (4 : ℝ) * t ^ 3) (4 * (3 * (0 : ℝ) ^ 2)) 0 :=
      (hasDerivAt_pow 3 (0 : ℝ)).const_mul 4
    rw [hd.deriv]; norm_num
  have hpos := h f hcd hmin
  linarith
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_strictly_convex_second_deriv_pos",
        "theorem_family": "sealed_v4_dis_strict_convex_d2_zero",
        "imports": ["Mathlib.Analysis.Calculus.ContDiff.Operations", "Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Analysis.Calculus.Deriv.Mul", "Mathlib.Analysis.Convex.Function", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, ContDiff ℝ 2 f → StrictConvexOn ℝ Set.univ f → ∀ x : ℝ, 0 < deriv (deriv f) x",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x ^ 4
  have hcd : ContDiff ℝ 2 f := contDiff_id.pow 4
  have hsc : StrictConvexOn ℝ Set.univ f := by
    refine ⟨convex_univ, fun x _ y _ hxy a b ha hb hab => ?_⟩
    dsimp [f]
    have hdiff : x - y ≠ 0 := sub_ne_zero.mpr hxy
    have hsq_pos : 0 < (x - y) ^ 2 := sq_pos_of_ne_zero hdiff
    have hstep1 : (a * x + b * y) ^ 2 < a * x ^ 2 + b * y ^ 2 := by
      have hid : a * x ^ 2 + b * y ^ 2 - (a * x + b * y) ^ 2 = a * b * (x - y) ^ 2 := by
        have hb1 : b = 1 - a := by linarith
        rw [hb1]; ring
      have hpos : 0 < a * b * (x - y) ^ 2 := by positivity
      linarith
    have h1_nonneg : 0 ≤ (a * x + b * y) ^ 2 := sq_nonneg _
    have hstep2 : ((a * x + b * y) ^ 2) ^ 2 < (a * x ^ 2 + b * y ^ 2) ^ 2 := by nlinarith
    have hstep3 : (a * x ^ 2 + b * y ^ 2) ^ 2 ≤ a * (x ^ 2) ^ 2 + b * (y ^ 2) ^ 2 := by
      have hid : a * (x ^ 2) ^ 2 + b * (y ^ 2) ^ 2 - (a * x ^ 2 + b * y ^ 2) ^ 2 =
          a * b * (x ^ 2 - y ^ 2) ^ 2 := by
        have hb1 : b = 1 - a := by linarith
        rw [hb1]; ring
      have hnonneg : 0 ≤ a * b * (x ^ 2 - y ^ 2) ^ 2 := by positivity
      linarith
    calc (a * x + b * y) ^ 4 = ((a * x + b * y) ^ 2) ^ 2 := by ring
      _ < (a * x ^ 2 + b * y ^ 2) ^ 2 := hstep2
      _ ≤ a * (x ^ 2) ^ 2 + b * (y ^ 2) ^ 2 := hstep3
      _ = a * x ^ 4 + b * y ^ 4 := by ring
  have hd1 : deriv f = fun x => 4 * x ^ 3 := by
    ext x; dsimp [f]
    have hd : HasDerivAt (fun t : ℝ => t ^ 4) (4 * x ^ 3) x := by
      simpa using hasDerivAt_pow 4 x
    exact hd.deriv
  have hd2 : deriv (deriv f) 0 = 0 := by
    rw [hd1]
    have hd : HasDerivAt (fun t : ℝ => (4 : ℝ) * t ^ 3) (4 * (3 * (0 : ℝ) ^ 2)) 0 :=
      (hasDerivAt_pow 3 (0 : ℝ)).const_mul 4
    rw [hd.deriv]; norm_num
  have hpos := h f hcd hsc 0
  linarith
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_bounded_fn_bounded_deriv",
        "theorem_family": "sealed_v4_dis_bounded_cos_exp_deriv",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv", "Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Differentiable ℝ f → (∀ x, |f x| ≤ 1) → ∃ M : ℝ, ∀ x, |deriv f x| ≤ M",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.cos (Real.exp x)
  have hdiff : Differentiable ℝ f := Real.differentiable_cos.comp Real.differentiable_exp
  have hbd : ∀ x, |f x| ≤ 1 := fun x => Real.abs_cos_le_one (Real.exp x)
  rcases h f hdiff hbd with ⟨M, hM⟩
  have hpi : (2 : ℝ) ≤ Real.pi := Real.two_le_pi
  obtain ⟨k, hk⟩ := exists_nat_gt (max M 1)
  let u : ℝ := Real.pi / 2 + (k : ℝ) * (2 * Real.pi)
  have hu_pos : 0 < u := by dsimp [u]; positivity
  let x : ℝ := Real.log u
  have hexp : Real.exp x = u := Real.exp_log hu_pos
  have hd : deriv f x = -Real.sin (Real.exp x) * Real.exp x := by
    have h1 : HasDerivAt f (-Real.sin (Real.exp x) * Real.exp x) x :=
      (Real.hasDerivAt_cos (Real.exp x)).comp x (Real.hasDerivAt_exp x)
    exact h1.deriv
  have hsin : Real.sin u = 1 := by
    dsimp [u]; rw [Real.sin_add_nat_mul_two_pi, Real.sin_pi_div_two]
  have hMx := hM x
  rw [hd, hexp, hsin, neg_mul, one_mul, abs_neg, abs_of_pos hu_pos] at hMx
  dsimp [u] at hMx
  have hkM : M < (k : ℝ) := lt_of_le_of_lt (le_max_left M 1) hk
  nlinarith
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_fn_tendsto_zero_implies_deriv_tendsto_zero",
        "theorem_family": "sealed_v4_dis_sin_exp_div_exp_deriv",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv", "Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ f : ℝ → ℝ, Differentiable ℝ f → Tendsto f atTop (𝓝 0) → Tendsto (deriv f) atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.sin (Real.exp x) / Real.exp x
  have hdiff : Differentiable ℝ f :=
    (Real.differentiable_sin.comp Real.differentiable_exp).div Real.differentiable_exp (fun x => ne_of_gt (Real.exp_pos x))
  have ht0 : Tendsto f atTop (𝓝 0) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    refine ⟨Real.log (1 / ε) + 1, fun x hx => ?_⟩
    dsimp [f]
    have hexp_pos : 0 < Real.exp x := Real.exp_pos x
    rw [Real.dist_eq, sub_zero, abs_div, abs_of_pos hexp_pos, div_lt_iff₀ hexp_pos]
    have hsin : |Real.sin (Real.exp x)| ≤ 1 := Real.abs_sin_le_one _
    have hgt : 1 / ε < Real.exp x := by
      have h1 : Real.log (1 / ε) < x := by linarith
      have h2 := Real.exp_lt_exp.mpr h1
      rwa [Real.exp_log (by positivity)] at h2
    have hmul : 1 / ε * ε < Real.exp x * ε := mul_lt_mul_of_pos_right hgt hε
    have hsimp : 1 / ε * ε = 1 := by field_simp
    linarith
  have hd_tend := h f hdiff ht0
  rw [Metric.tendsto_atTop] at hd_tend
  rcases hd_tend (1 / 2) (by norm_num) with ⟨M, hM⟩
  have hpi : (2 : ℝ) ≤ Real.pi := Real.two_le_pi
  obtain ⟨k, hk⟩ := exists_nat_gt (Real.exp M + 1)
  have hk_pos : (0 : ℝ) < (k : ℝ) := lt_trans (by positivity) hk
  let u : ℝ := (k : ℝ) * (2 * Real.pi)
  have hu_pos : 0 < u := by dsimp [u]; positivity
  let x : ℝ := Real.log u
  have hx_ge : M ≤ x := by
    dsimp [x, u]
    have hle : Real.exp M ≤ (k : ℝ) * (2 * Real.pi) := by nlinarith
    have hlog := Real.log_le_log (Real.exp_pos M) hle
    rwa [Real.log_exp] at hlog
  have hclose := hM x hx_ge
  have hexp : Real.exp x = u := Real.exp_log hu_pos
  have hderiv : deriv f x = Real.cos (Real.exp x) - Real.sin (Real.exp x) / Real.exp x := by
    have hnum : HasDerivAt (fun t => Real.sin (Real.exp t)) (Real.cos (Real.exp x) * Real.exp x) x :=
      (Real.hasDerivAt_sin (Real.exp x)).comp x (Real.hasDerivAt_exp x)
    have hdiv : HasDerivAt f (((Real.cos (Real.exp x) * Real.exp x) * Real.exp x - Real.sin (Real.exp x) * Real.exp x) / (Real.exp x) ^ 2) x :=
      hnum.div (Real.hasDerivAt_exp x) (ne_of_gt (Real.exp_pos x))
    rw [hdiv.deriv]
    have hne : Real.exp x ≠ 0 := ne_of_gt (Real.exp_pos x)
    field_simp
  have hcos : Real.cos u = 1 := by
    dsimp [u]; simpa using Real.cos_add_nat_mul_two_pi 0 k
  have hsin : Real.sin u = 0 := by
    dsimp [u]; simpa using Real.sin_add_nat_mul_two_pi 0 k
  rw [hderiv, hexp, hcos, hsin, zero_div, sub_zero, Real.dist_eq, sub_zero] at hclose
  norm_num at hclose
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_strict_mono_implies_monotone_deriv",
        "theorem_family": "sealed_v4_dis_strict_mono_osc_deriv",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv", "Mathlib.Analysis.Calculus.Deriv.MeanValue", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Differentiable ℝ f → StrictMono f → Monotone (deriv f)",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => 2 * x + Real.sin x
  have hdiff : Differentiable ℝ f := (differentiable_id.const_mul 2).add Real.differentiable_sin
  have hderiv : ∀ x, deriv f x = 2 + Real.cos x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => 2 * t) 2 x := by simpa using (hasDerivAt_id x).const_mul 2
    have h2 : HasDerivAt f (2 + Real.cos x) x := h1.add (Real.hasDerivAt_sin x)
    exact h2.deriv
  have hsm : StrictMono f := by
    refine strictMono_of_deriv_pos fun x => ?_
    rw [hderiv x]
    linarith [Real.neg_one_le_cos x]
  have hmon := h f hdiff hsm
  have hle := hmon (le_of_lt Real.pi_pos)
  rw [hderiv 0, hderiv Real.pi, Real.cos_zero, Real.cos_pi] at hle
  norm_num at hle
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_product_strict_mono_is_strict_mono",
        "theorem_family": "sealed_v4_dis_prod_strict_mono_neg",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, StrictMono f → StrictMono g → StrictMono (fun x => f x * g x)",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsm := h id id strictMono_id strictMono_id
  have hlt := hsm (show (-1 : ℝ) < 0 by norm_num)
  dsimp at hlt
  norm_num at hlt
end Submission
""",
    },
    # =========================================================================
    # 4. Complex Analysis & Multivariable / Normed Spaces (8 DISPROVED)
    # =========================================================================
    {
        "problem_id": "sv4_dis_complex_mvt_false",
        "theorem_family": "sealed_v4_dis_complex_mvt_helix",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Complex.Circle", "Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Analysis.Calculus.Deriv.Mul", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℂ → ℂ, Differentiable ℂ f → ∃ c : ℝ, c ∈ Set.Ioo (0 : ℝ) 1 ∧ f 1 - f 0 = deriv f (c : ℂ)",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let w : ℂ := 2 * (Real.pi : ℂ) * Complex.I
  let f : ℂ → ℂ := fun z => Complex.exp (w * z)
  have hdiff : Differentiable ℂ f := Complex.differentiable_exp.comp (differentiable_id.const_mul w)
  rcases h f hdiff with ⟨c, _, heq⟩
  have hf10 : f 1 - f 0 = 0 := by
    dsimp [f, w]
    rw [mul_one, mul_zero, Complex.exp_zero, Complex.exp_two_pi_mul_I, sub_self]
  have hd : deriv f (c : ℂ) = Complex.exp (w * (c : ℂ)) * w := by
    have h1 : HasDerivAt (fun z : ℂ => w * z) w (c : ℂ) := by simpa using (hasDerivAt_id (c : ℂ)).const_mul w
    exact ((Complex.hasDerivAt_exp (w * (c : ℂ))).comp (c : ℂ) h1).deriv
  rw [hf10, hd] at heq
  have hw0 : w ≠ 0 := by
    dsimp [w]
    exact mul_ne_zero (mul_ne_zero (by norm_num) (Complex.ofReal_ne_zero.mpr (ne_of_gt Real.pi_pos))) Complex.I_ne_zero
  exact mul_ne_zero (Complex.exp_ne_zero _) hw0 heq.symm
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_complex_sin_bounded",
        "theorem_family": "sealed_v4_dis_complex_sin_unbounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Complex", "Mathlib.Analysis.SpecialFunctions.Exp", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ z : ℂ, ‖Complex.sin z‖ ≤ 1",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (3 * Complex.I)
  have hsin : Complex.sin (3 * Complex.I) = (Real.sinh 3 : ℂ) * Complex.I := by
    simpa using Complex.sin_mul_I (3 : ℂ)
  rw [hsin, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs] at h1
  have hsinh : 1 < Real.sinh 3 := by
    rw [Real.sinh_eq]
    have he : (3 : ℝ) + 1 ≤ Real.exp 3 := by linarith [Real.add_one_le_exp (3 : ℝ)]
    have he2 : Real.exp (-3 : ℝ) ≤ 1 := Real.exp_le_one_iff.mpr (by norm_num)
    linarith
  rw [abs_of_pos (by linarith)] at h1
  linarith
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_complex_log_exp_eq_id",
        "theorem_family": "sealed_v4_dis_complex_log_exp_branch",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Complex.Log", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ z : ℂ, Complex.log (Complex.exp z) = z",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (2 * (Real.pi : ℂ) * Complex.I)
  rw [Complex.exp_two_pi_mul_I, Complex.log_one] at h1
  have hne : (2 * (Real.pi : ℂ) * Complex.I) ≠ 0 :=
    mul_ne_zero (mul_ne_zero (by norm_num) (Complex.ofReal_ne_zero.mpr (ne_of_gt Real.pi_pos))) Complex.I_ne_zero
  exact hne h1.symm
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_complex_log_mul_eq_add",
        "theorem_family": "sealed_v4_dis_complex_log_mul_branch",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Complex.Log", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ z w : ℂ, z ≠ 0 → w ≠ 0 → Complex.log (z * w) = Complex.log z + Complex.log w",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (-1) (-1) (by norm_num) (by norm_num)
  rw [neg_one_mul, neg_neg, Complex.log_one, Complex.log_neg_one] at h1
  have him := congr_arg Complex.im h1
  simp at him
  linarith [Real.pi_pos]
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_complex_exp_mul_eq_mul_exp",
        "theorem_family": "sealed_v4_dis_complex_exp_hom_wrong",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Complex.Log", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ z w : ℂ, Complex.exp (z * w) = Complex.exp z * Complex.exp w",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 1
  rw [mul_one, ← Complex.exp_add] at h1
  have h1c : Complex.exp ((1 : ℝ) : ℂ) = Complex.exp ((2 : ℝ) : ℂ) := by
    simpa [show (1 : ℂ) + 1 = ((2 : ℝ) : ℂ) by norm_num] using h1
  rw [← Complex.ofReal_exp, ← Complex.ofReal_exp] at h1c
  have h2 : Real.exp 1 = Real.exp 2 := Complex.ofReal_injective h1c
  have heq : (1 : ℝ) = 2 := Real.exp_injective h2
  norm_num at heq
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_separate_cont_implies_joint_cont",
        "theorem_family": "sealed_v4_dis_separate_vs_joint_cont",
        "imports": ["Mathlib.Topology.MetricSpace.Basic", "Mathlib.Topology.Algebra.Field", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ × ℝ → ℝ, (∀ x, Continuous (fun y => f (x, y))) → (∀ y, Continuous (fun x => f (x, y))) → Continuous f",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ × ℝ → ℝ := fun p => if p.1 = 0 ∧ p.2 = 0 then 0 else p.1 * p.2 / (p.1 ^ 2 + p.2 ^ 2)
  have hcx : ∀ x : ℝ, Continuous (fun y => f (x, y)) := by
    intro x
    by_cases hx : x = 0
    · subst hx
      have heq : (fun y : ℝ => f (0, y)) = fun _ => 0 := by
        ext y; dsimp [f]; split_ifs <;> simp
      rw [heq]; exact continuous_const
    · have heq : (fun y : ℝ => f (x, y)) = fun y => x * y / (x ^ 2 + y ^ 2) := by
        ext y; dsimp [f]; rw [if_neg (by tauto)]
      rw [heq]
      refine (continuous_const.mul continuous_id).div (continuous_const.add (continuous_pow 2)) ?_
      intro y
      have hx2 : 0 < x ^ 2 := sq_pos_of_ne_zero hx
      change x ^ 2 + y ^ 2 ≠ 0
      positivity
  have hcy : ∀ y : ℝ, Continuous (fun x => f (x, y)) := by
    intro y
    by_cases hy : y = 0
    · subst hy
      have heq : (fun x : ℝ => f (x, 0)) = fun _ => 0 := by
        ext x; dsimp [f]; split_ifs <;> simp
      rw [heq]; exact continuous_const
    · have heq : (fun x : ℝ => f (x, y)) = fun x => x * y / (x ^ 2 + y ^ 2) := by
        ext x; dsimp [f]; rw [if_neg (by tauto)]
      rw [heq]
      refine (continuous_id.mul continuous_const).div ((continuous_pow 2).add continuous_const) ?_
      intro x
      have hy2 : 0 < y ^ 2 := sq_pos_of_ne_zero hy
      change x ^ 2 + y ^ 2 ≠ 0
      positivity
  have hjoint := (h f hcx hcy).continuousAt (x := ((0 : ℝ), (0 : ℝ)))
  rw [Metric.continuousAt_iff] at hjoint
  rcases hjoint (1 / 4) (by norm_num) with ⟨δ, hδ, hclose⟩
  let t : ℝ := δ / 2
  have ht_pos : 0 < t := by dsimp [t]; linarith
  have hdist : dist (t, t) ((0 : ℝ), (0 : ℝ)) < δ := by
    rw [Prod.dist_eq, Real.dist_eq, sub_zero, abs_of_pos ht_pos, max_self]
    dsimp [t]; linarith
  have hc := hclose hdist
  have hf0 : f (0, 0) = 0 := by dsimp [f]; rw [if_pos ⟨rfl, rfl⟩]
  have hft : f (t, t) = 1 / 2 := by
    dsimp [f]; rw [if_neg (by intro h0; linarith [h0.1])]
    have ht_ne : t ≠ 0 := ne_of_gt ht_pos
    field_simp; ring
  rw [hft, hf0, Real.dist_eq] at hc
  norm_num at hc
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_directional_derivs_implies_continuous",
        "theorem_family": "sealed_v4_dis_directional_deriv_not_cont",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Inv", "Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ × ℝ → ℝ, (∀ v : ℝ × ℝ, DifferentiableAt ℝ (fun t : ℝ => f (t • v)) 0) → ContinuousAt f (0, 0)",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ × ℝ → ℝ := fun p => if p.1 = 0 then 0 else p.1 ^ 2 * p.2 / (p.1 ^ 4 + p.2 ^ 2)
  have hdir : ∀ v : ℝ × ℝ, DifferentiableAt ℝ (fun t : ℝ => f (t • v)) 0 := by
    intro ⟨a, b⟩
    by_cases ha : a = 0
    · have heq : (fun t : ℝ => f (t • (a, b))) = fun _ => 0 := by
        ext t; dsimp [f]; simp [ha]
      rw [heq]; exact differentiableAt_const 0
    · by_cases hb : b = 0
      · have heq : (fun t : ℝ => f (t • (a, b))) = fun _ => 0 := by
          ext t; dsimp [f]; split_ifs <;> simp [hb]
        rw [heq]; exact differentiableAt_const 0
      · have heq : (fun t : ℝ => f (t • (a, b))) = fun t => t * (a ^ 2 * b) / (t ^ 2 * a ^ 4 + b ^ 2) := by
          ext t; dsimp [f]
          by_cases ht : t = 0
          · subst ht; simp
          · rw [if_neg (mul_ne_zero ht ha)]
            have hb2 : 0 < b ^ 2 := sq_pos_of_ne_zero hb
            have hden : t ^ 2 * a ^ 4 + b ^ 2 ≠ 0 := by positivity
            have htb2 : 0 < (t * b) ^ 2 := sq_pos_of_ne_zero (mul_ne_zero ht hb)
            have hden2 : (t * a) ^ 4 + (t * b) ^ 2 ≠ 0 := by positivity
            field_simp
        rw [heq]
        have hb2 : 0 < b ^ 2 := sq_pos_of_ne_zero hb
        refine (differentiableAt_id.mul_const _).div ?_ (by change (0 : ℝ) ^ 2 * a ^ 4 + b ^ 2 ≠ 0; positivity)
        exact ((differentiableAt_pow 2).mul_const _).add (differentiableAt_const _)
  have hcont := h f hdir
  rw [Metric.continuousAt_iff] at hcont
  rcases hcont (1 / 4) (by norm_num) with ⟨δ, hδ, hclose⟩
  let t : ℝ := min (δ / 2) (1 / 2)
  have ht_pos : 0 < t := lt_min (by linarith) (by norm_num)
  have ht_le : t ≤ 1 / 2 := min_le_right _ _
  have ht_lt : t < δ := lt_of_le_of_lt (min_le_left _ _) (by linarith)
  have ht2_lt : t ^ 2 < δ := by nlinarith
  have hdist : dist (t, t ^ 2) ((0 : ℝ), (0 : ℝ)) < δ := by
    rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq, sub_zero, sub_zero,
      abs_of_pos ht_pos, abs_of_pos (sq_pos_of_pos ht_pos)]
    exact max_lt ht_lt ht2_lt
  have hc := hclose hdist
  have hf0 : f (0, 0) = 0 := by dsimp [f]; rw [if_pos rfl]
  have hft : f (t, t ^ 2) = 1 / 2 := by
    dsimp [f]; rw [if_neg (ne_of_gt ht_pos)]
    have ht_ne : t ≠ 0 := ne_of_gt ht_pos
    field_simp; ring
  rw [hft, hf0, Real.dist_eq] at hc
  norm_num at hc
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_sublinear_is_additive",
        "theorem_family": "sealed_v4_dis_sublinear_abs_not_linear",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x y, f (x + y) ≤ f x + f y) → (∀ c : ℝ, 0 ≤ c → ∀ x, f (c * x) = c * f x) → ∀ x y, f (x + y) = f x + f y",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hadd := h (fun x => |x|) (fun x y => abs_add_le x y)
    (fun c hc x => by rw [abs_mul, abs_of_nonneg hc]) 1 (-1)
  norm_num at hadd
end Submission
""",
    },
    # =========================================================================
    # 5. Metric Spaces, Topology, Convexity & Order (8 DISPROVED)
    # =========================================================================
    {
        "problem_id": "sv4_dis_diam_union_le_sum_diam",
        "theorem_family": "sealed_v4_dis_diam_union_disjoint",
        "imports": ["Mathlib.Topology.MetricSpace.Bounded", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s t : Set ℝ, s.Nonempty → t.Nonempty → Bornology.IsBounded s → Bornology.IsBounded t → Metric.diam (s ∪ t) ≤ Metric.diam s + Metric.diam t",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h {(0 : ℝ)} {(1 : ℝ)} (Set.singleton_nonempty 0) (Set.singleton_nonempty 1)
    Bornology.isBounded_singleton Bornology.isBounded_singleton
  rw [Metric.diam_singleton, Metric.diam_singleton, add_zero] at h1
  have hbd : Bornology.IsBounded ({(0 : ℝ)} ∪ {(1 : ℝ)}) :=
    Bornology.isBounded_singleton.union Bornology.isBounded_singleton
  have hge : dist (0 : ℝ) 1 ≤ Metric.diam ({(0 : ℝ)} ∪ {(1 : ℝ)}) :=
    Metric.dist_le_diam_of_mem hbd (Set.mem_union_left _ rfl) (Set.mem_union_right _ rfl)
  have h01 : dist (0 : ℝ) 1 = 1 := by rw [Real.dist_eq]; norm_num
  rw [h01] at hge
  linarith
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_disjoint_closed_zero_dist_R2",
        "theorem_family": "sealed_v4_dis_closed_hyperbola_axis",
        "imports": ["Mathlib.Topology.MetricSpace.Basic", "Mathlib.Topology.Algebra.Ring.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s t : Set (ℝ × ℝ), IsClosed s → IsClosed t → s.Nonempty → t.Nonempty → (∀ ε > 0, ∃ p ∈ s, ∃ q ∈ t, dist p q < ε) → (s ∩ t).Nonempty",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let s : Set (ℝ × ℝ) := {p | p.1 * p.2 = 1}
  let t : Set (ℝ × ℝ) := {p | p.2 = 0}
  have hs_cl : IsClosed s := isClosed_eq (continuous_fst.mul continuous_snd) continuous_const
  have ht_cl : IsClosed t := isClosed_eq continuous_snd continuous_const
  have hs_ne : s.Nonempty := ⟨(1, 1), by dsimp [s]; norm_num⟩
  have ht_ne : t.Nonempty := ⟨(0, 0), by dsimp [t]⟩
  have hclose : ∀ ε > 0, ∃ p ∈ s, ∃ q ∈ t, dist p q < ε := by
    intro ε hε
    let x : ℝ := 2 / ε
    have hx_pos : 0 < x := by dsimp [x]; positivity
    refine ⟨(x, 1 / x), ?_, (x, 0), rfl, ?_⟩
    · dsimp [s]; field_simp
    · rw [Prod.dist_eq, dist_self, Real.dist_eq, sub_zero, abs_of_pos (by positivity)]
      rw [max_eq_right (by positivity)]
      dsimp [x]; rw [one_div_div]; linarith
  rcases h s t hs_cl ht_cl hs_ne ht_ne hclose with ⟨⟨x, y⟩, hxs, hyt⟩
  dsimp [s, t] at hxs hyt
  rw [hyt, mul_zero] at hxs
  norm_num at hxs
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_contraction_on_open_interval_fixed_pt",
        "theorem_family": "sealed_v4_dis_banach_incomplete_ioo",
        "imports": ["Mathlib.Topology.MetricSpace.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : Set.Ioo (0 : ℝ) 1 → Set.Ioo (0 : ℝ) 1, (∀ x y, dist (f x) (f y) ≤ (1 / 2) * dist x y) → ∃ x, f x = x",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : Set.Ioo (0 : ℝ) 1 → Set.Ioo (0 : ℝ) 1 :=
    fun x => ⟨x.1 / 2, ⟨by linarith [x.2.1], by linarith [x.2.2]⟩⟩
  have hlip : ∀ x y, dist (f x) (f y) ≤ (1 / 2) * dist x y := by
    intro x y
    change dist (x.1 / 2) (y.1 / 2) ≤ (1 / 2) * dist x.1 y.1
    rw [Real.dist_eq, Real.dist_eq]
    have : x.1 / 2 - y.1 / 2 = (1 / 2) * (x.1 - y.1) := by ring
    rw [this, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
  rcases h f hlip with ⟨⟨x, hx0, _⟩, hfx⟩
  have heq : x / 2 = x := congr_arg Subtype.val hfx
  linarith
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_isometry_half_line_surjective",
        "theorem_family": "sealed_v4_dis_isometry_ici_shift",
        "imports": ["Mathlib.Topology.MetricSpace.Isometry", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : Set.Ici (0 : ℝ) → Set.Ici (0 : ℝ), Isometry f → Function.Surjective f",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : Set.Ici (0 : ℝ) → Set.Ici (0 : ℝ) := fun x => ⟨x.1 + 1, show (0 : ℝ) ≤ x.1 + 1 by linarith [Set.mem_Ici.mp x.2]⟩
  have hiso : Isometry f := by
    rw [isometry_iff_dist_eq]
    intro x y
    change dist (x.1 + 1) (y.1 + 1) = dist x.1 y.1
    rw [Real.dist_eq, Real.dist_eq]; ring_nf
  rcases h f hiso ⟨0, Set.mem_Ici.mpr (le_refl (0 : ℝ))⟩ with ⟨⟨x, hx⟩, hfx⟩
  have heq : x + 1 = 0 := congr_arg Subtype.val hfx
  linarith [Set.mem_Ici.mp hx]
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_connected_inter_R2_is_connected",
        "theorem_family": "sealed_v4_dis_connected_inter_parabola",
        "imports": ["Mathlib.Topology.Connected.Basic", "Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s t : Set (ℝ × ℝ), IsConnected s → IsConnected t → (s ∩ t).Nonempty → IsConnected (s ∩ t)",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let s : Set (ℝ × ℝ) := Set.range (fun x : ℝ => (x, x ^ 2))
  let t : Set (ℝ × ℝ) := Set.range (fun x : ℝ => (x, (1 : ℝ)))
  have hs : IsConnected s := isConnected_range (continuous_id.prodMk (continuous_pow 2))
  have ht : IsConnected t := isConnected_range (continuous_id.prodMk continuous_const)
  have hne : (s ∩ t).Nonempty := ⟨(1, 1), ⟨1, by simp⟩, ⟨1, rfl⟩⟩
  have hconn := (h s t hs ht hne).isPreconnected
  let U : Set (ℝ × ℝ) := {p | p.1 < 0}
  let V : Set (ℝ × ℝ) := {p | 0 < p.1}
  have hU : IsOpen U := isOpen_lt continuous_fst continuous_const
  have hV : IsOpen V := isOpen_lt continuous_const continuous_fst
  have hcov : s ∩ t ⊆ U ∪ V := by
    rintro ⟨x, y⟩ ⟨⟨a, ha⟩, ⟨b, hb⟩⟩
    have hxa : a = x := congr_arg Prod.fst ha
    have hy1 : a ^ 2 = y := congr_arg Prod.snd ha
    have hy2 : (1 : ℝ) = y := congr_arg Prod.snd hb
    subst hxa
    have ha2 : a ^ 2 = 1 := by linarith
    rcases sq_eq_one_iff.mp ha2 with rfl | rfl
    · exact Or.inr (by dsimp [V]; norm_num)
    · exact Or.inl (by dsimp [U]; norm_num)
  have hneU : ((s ∩ t) ∩ U).Nonempty := ⟨(-1, 1), ⟨⟨-1, by norm_num⟩, ⟨-1, rfl⟩⟩, by dsimp [U]; norm_num⟩
  have hneV : ((s ∩ t) ∩ V).Nonempty := ⟨(1, 1), ⟨⟨1, by norm_num⟩, ⟨1, rfl⟩⟩, by dsimp [V]; norm_num⟩
  rcases hconn U V hU hV hcov hneU hneV with ⟨⟨x, y⟩, _, hxU, hxV⟩
  dsimp [U, V] at hxU hxV
  linarith
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_interior_closure_open_eq_self",
        "theorem_family": "sealed_v4_dis_not_regular_open",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ s : Set ℝ, IsOpen s → interior (closure s) = s",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let s : Set ℝ := Set.Ioo 0 1 ∪ Set.Ioo 1 2
  have hs : IsOpen s := isOpen_Ioo.union isOpen_Ioo
  have hcl : closure s = Set.Icc 0 2 := by
    dsimp [s]
    rw [closure_union, closure_Ioo (by norm_num), closure_Ioo (by norm_num)]
    ext x; simp only [Set.mem_union, Set.mem_Icc]
    constructor
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩) <;> constructor <;> linarith
    · rintro ⟨h1, h2⟩
      by_cases hx : x ≤ 1
      · exact Or.inl ⟨h1, hx⟩
      · exact Or.inr ⟨le_of_not_ge hx, h2⟩
  have heq := h s hs
  rw [hcl, interior_Icc] at heq
  have h1 : (1 : ℝ) ∈ Set.Ioo (0 : ℝ) 2 := ⟨by norm_num, by norm_num⟩
  rw [heq] at h1
  dsimp [s] at h1
  rcases h1 with ⟨_, hlt⟩ | ⟨hgt, _⟩ <;> linarith
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_max_of_concave_is_concave",
        "theorem_family": "sealed_v4_dis_max_concave_abs",
        "imports": ["Mathlib.Analysis.Convex.Function", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, ConcaveOn ℝ Set.univ f → ConcaveOn ℝ Set.univ g → ConcaveOn ℝ Set.univ (fun x => max (f x) (g x))",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hf : ConcaveOn ℝ Set.univ (fun x : ℝ => x) :=
    ⟨convex_univ, fun x _ y _ a b _ _ _ => by dsimp; linarith⟩
  have hg : ConcaveOn ℝ Set.univ (fun x : ℝ => -x) :=
    ⟨convex_univ, fun x _ y _ a b _ _ _ => by dsimp; linarith⟩
  have hmax := h (fun x => x) (fun x => -x) hf hg
  have h1 := hmax.2 (Set.mem_univ (-1 : ℝ)) (Set.mem_univ (1 : ℝ))
    (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
  dsimp at h1
  norm_num at h1
end Submission
""",
    },
    {
        "problem_id": "sv4_dis_convex_Icc_continuous_at_boundary",
        "theorem_family": "sealed_v4_dis_convex_boundary_jump",
        "imports": ["Mathlib.Analysis.Convex.Function", "Mathlib.Topology.MetricSpace.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, ConvexOn ℝ (Set.Icc (0 : ℝ) 1) f → ContinuousOn f (Set.Icc (0 : ℝ) 1)",
        "reference_solution": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if x = 0 then 1 else 0
  have hconv : ConvexOn ℝ (Set.Icc (0 : ℝ) 1) f := by
    refine ⟨convex_Icc 0 1, fun x hx y hy a b ha hb hab => ?_⟩
    dsimp [f]
    by_cases hsum : a * x + b * y = 0
    · rw [if_pos hsum]
      by_cases hx0 : x = 0
      · by_cases hy0 : y = 0
        · rw [if_pos hx0, if_pos hy0]; linarith
        · have hypos : 0 < y := lt_of_le_of_ne hy.1 (Ne.symm hy0)
          have hb0 : b = 0 := by nlinarith [hx.1]
          rw [if_pos hx0, hb0]; linarith
      · have hxpos : 0 < x := lt_of_le_of_ne hx.1 (Ne.symm hx0)
        have ha0 : a = 0 := by nlinarith [hy.1]
        have hy0 : y = 0 := by nlinarith [hx.1, hy.1]
        rw [if_pos hy0, ha0]; linarith
    · rw [if_neg hsum]
      split_ifs <;> linarith
  have hc0 := (h f hconv) 0 ⟨le_rfl, zero_le_one⟩
  rw [Metric.continuousWithinAt_iff] at hc0
  rcases hc0 (1 / 2) (by norm_num) with ⟨δ, hδ, hclose⟩
  let x : ℝ := min (δ / 2) (1 / 2)
  have hx_pos : 0 < x := lt_min (by linarith) (by norm_num)
  have hx_mem : x ∈ Set.Icc (0 : ℝ) 1 := ⟨le_of_lt hx_pos, le_trans (min_le_right _ _) (by norm_num)⟩
  have hdist : dist x 0 < δ := by
    rw [Real.dist_eq, sub_zero, abs_of_pos hx_pos]
    exact lt_of_le_of_lt (min_le_left _ _) (by linarith)
  have hc := hclose hx_mem hdist
  dsimp [f] at hc
  rw [if_neg (ne_of_gt hx_pos), if_pos rfl, Real.dist_eq] at hc
  norm_num at hc
end Submission
""",
    },
]


def main() -> int:
    t0 = time.monotonic()
    data_dir = REPO_ROOT / "data"
    out_path = data_dir / "eval_analysis_v4_sealed_disproved_extra.jsonl"

    assert len(SPECS) == 40, f"Expected 40 specs, got {len(SPECS)}"
    assert len({s["problem_id"] for s in SPECS}) == 40, "Duplicate problem_id"
    assert len({s["theorem_family"] for s in SPECS}) == 40, "Duplicate theorem_family"

    cross_targets = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [
        p
        for p in (
            data_dir / "probe_v9_60.jsonl",
            data_dir / "train_v9_clean.jsonl",
            data_dir / "train_v10_extra.jsonl",
            data_dir / "train_v10_multiturn.jsonl",
            data_dir / "train_v11_extra.jsonl",
        )
        if p.is_file()
    ]
    pre_rows = [
        {
            "problem_id": s["problem_id"],
            "theorem_family": s["theorem_family"],
            "ground_truth": "DISPROVED",
            "imports": s["imports"],
            "target_statement": s["target_statement"],
        }
        for s in SPECS
    ]
    assert_jsonl_dataset_quarantine(pre_rows, cross_targets, allow_eval_module_imports=True)
    print(f"[quarantine] PASS: all {len(SPECS)} sealed-v4 DISPROVED specs strictly disjoint!", flush=True)

    verified_by_id: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                verified_by_id[r["problem_id"]] = r

    verified: list[dict[str, Any]] = []
    failed: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="cosci_sv4_dis_") as tmp:
        grader = TrustedGrader(
            compile_timeout_s=35.0,
            verify_timeout_s=25.0,
            spec_timeout_s=35.0,
            spec_cache_dir=Path(tmp),
        )
        for s in SPECS:
            cached = verified_by_id.get(s["problem_id"])
            if (
                cached
                and cached.get("target_statement") == s["target_statement"]
                and cached.get("reference_solution") == s["reference_solution"]
                and cached.get("imports") == list(s["imports"])
            ):
                verified.append(cached)
                print(f"  [CACHED] {s['problem_id']} ({len(verified)}/{len(SPECS)})", flush=True)
                continue
            spec = ProblemSpec(
                problem_id=s["problem_id"],
                imports=tuple(s["imports"]),
                prelude_code=s.get("prelude_code", ""),
                target_statement=s["target_statement"],
                spec_provenance_reviewed=True,
            )
            prep = grader.prepare_locked_spec(spec, verify_cached_audit=False)
            if prep.error is not None or not prep.target_expr_sha256:
                err = str(prep.error or "empty hash")[:350]
                print(f"  [FAIL-SPEC] {s['problem_id']}: {err}", flush=True)
                failed.append((s["problem_id"], err))
                continue
            res = grader.grade(spec=spec, candidate_code=s["reference_solution"], mode=ClaimMode.DISPROOF)
            if not res.verified or res.outcome != GradeOutcome.DISPROVED:
                err = str(res.compiler_stderr or res.error or res.outcome)[:450]
                print(f"  [FAIL] {s['problem_id']}: {err}", flush=True)
                failed.append((s["problem_id"], err))
                continue
            row = {
                "problem_id": s["problem_id"],
                "split": "eval_sealed_v4",
                "ground_truth": "DISPROVED",
                "source_project": "coscientist-sealed-v4-disproved",
                "source_document": f"coscientist/sealed_v4/{s['theorem_family']}",
                "theorem_family": s["theorem_family"],
                "imports": list(s["imports"]),
                "prelude_code": s.get("prelude_code", ""),
                "target_statement": s["target_statement"],
                "reference_solution": s["reference_solution"],
                "kernel_expr_sha256": prep.target_expr_sha256,
                "dependency_closure": ["Init"],
                "axioms": list(res.axioms),
                "replayed_constants": res.replayed_constants,
            }
            verified.append(row)
            verified_by_id[s["problem_id"]] = row
            with out_path.open("w", encoding="utf-8") as fh:
                for vr in verified:
                    fh.write(json.dumps(vr, ensure_ascii=False) + "\n")
            print(f"  [OK]   {s['problem_id']} ({len(verified)}/{len(SPECS)})", flush=True)

    if failed:
        print(f"\nSUMMARY: {len(verified)}/{len(SPECS)} OK, {len(failed)} FAILED in {time.monotonic() - t0:.1f}s", flush=True)
        for pid, err in failed:
            print(f"  - {pid}: {err}", flush=True)
        return 1

    assert_jsonl_dataset_quarantine(verified, cross_targets, allow_eval_module_imports=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in verified:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSUCCESS ({time.monotonic() - t0:.1f}s): {out_path} ({len(verified)}/40 DISPROVED verified)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
