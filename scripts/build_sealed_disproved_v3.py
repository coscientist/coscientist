#!/usr/bin/env python3
"""
Build and double-kernel verify `data/eval_analysis_v3_sealed_disproved.jsonl`:
32 brand-new, family-disjoint sealed DISPROVED mathematical analysis conjectures balancing
the 53 PROVED Mathlib theorems in `data/eval_analysis_v3_sealed.jsonl`.

Every item is:
1. Verified in Lean 4.36.0 via `TrustedGrader` (`GradeOutcome.DISPROVED`, standard axioms only, zero sorry).
2. Checked fail-closed against `train_analysis_v5_clean.jsonl`, `probe_v7_32.jsonl`,
   `eval_analysis_v1.jsonl`, `eval_analysis_v2_fresh.jsonl`, and `eval_analysis_v3_sealed.jsonl`
   for zero ID, hash, normalized-statement, or theorem-family overlap.
3. Equipped with realistic non-empty Mathlib analysis preludes so there is zero empty-prelude shortcut.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.quarantine import statement_fingerprint


RAW_CASES: list[dict[str, Any]] = [
    # --- A. Limits, Sequences & Series (4) ---
    {
        "problem_id": "sealed_dis_seq_diff_zero_converges",
        "theorem_family": "sealed_v3_seq_step_to_zero_not_convergent",
        "imports": ["Mathlib.Data.Real.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter",
        "target_statement": "∀ (u : ℕ → ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u (n + 1) - u n| < ε) → ∃ L : ℝ, ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u n - L| < ε",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hstep : ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |Real.sqrt (n + 1 : ℕ) - Real.sqrt (n : ℕ)| < ε := by
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε ^ 2)
    refine ⟨N + 1, fun n hn => ?_⟩
    have hn1 : (0 : ℝ) < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
    have hle : Real.sqrt (n : ℕ) ≤ Real.sqrt (n + 1 : ℕ) := Real.sqrt_le_sqrt (by exact_mod_cast Nat.le_succ n)
    rw [abs_of_nonneg (sub_nonneg.mpr hle)]
    have hsum_pos : 0 < Real.sqrt (n + 1 : ℕ) + Real.sqrt (n : ℕ) := by
      have : 0 < Real.sqrt (n : ℕ) := Real.sqrt_pos.mpr hn1
      linarith [Real.sqrt_nonneg ((n + 1 : ℕ) : ℝ)]
    have hmul : (Real.sqrt (n + 1 : ℕ) - Real.sqrt (n : ℕ)) * (Real.sqrt (n + 1 : ℕ) + Real.sqrt (n : ℕ)) = 1 := by
      have h1 : Real.sqrt (n + 1 : ℕ) ^ 2 = ((n + 1 : ℕ) : ℝ) := Real.sq_sqrt (by positivity)
      have h2 : Real.sqrt (n : ℕ) ^ 2 = (n : ℝ) := Real.sq_sqrt (by positivity)
      push_cast at h1 ⊢
      nlinarith
    have hgt : 1 / ε < Real.sqrt (n + 1 : ℕ) + Real.sqrt (n : ℕ) := by
      have hn_gt : 1 / ε ^ 2 < (n : ℝ) := lt_of_lt_of_le hN (by exact_mod_cast (show N ≤ n by omega))
      have hsq : (1 / ε) ^ 2 < Real.sqrt (n : ℕ) ^ 2 := by
        rw [Real.sq_sqrt (by positivity), one_div, inv_pow, ← one_div]
        exact hn_gt
      have h1e : 1 / ε < Real.sqrt (n : ℕ) := by nlinarith [div_pos one_pos hε, Real.sqrt_nonneg (n : ℝ)]
      linarith [Real.sqrt_nonneg ((n + 1 : ℕ) : ℝ)]
    have hdiv : 1 / (Real.sqrt (n + 1 : ℕ) + Real.sqrt (n : ℕ)) < ε := by
      rw [div_lt_iff₀ hsum_pos]
      have := (div_lt_iff₀ hε).mp hgt
      linarith
    have heq : Real.sqrt (n + 1 : ℕ) - Real.sqrt (n : ℕ) = 1 / (Real.sqrt (n + 1 : ℕ) + Real.sqrt (n : ℕ)) := by
      rw [eq_div_iff (ne_of_gt hsum_pos)]
      exact hmul
    rw [heq]
    exact hdiv
  obtain ⟨L, hL⟩ := h (fun n => Real.sqrt (n : ℕ)) hstep
  obtain ⟨N, hN⟩ := hL 1 one_pos
  obtain ⟨K, hK⟩ := exists_nat_gt (max L 0 + 2)
  set m := max N (K * K)
  have hm := hN m (le_max_left _ _)
  have hmk : (K : ℝ) ^ 2 ≤ (m : ℝ) := by
    have : K * K ≤ m := le_max_right _ _
    have hcast : ((K * K : ℕ) : ℝ) ≤ (m : ℝ) := by exact_mod_cast this
    push_cast at hcast
    nlinarith
  have hsqrt : (K : ℝ) ≤ Real.sqrt (m : ℕ) := by
    rw [← Real.sqrt_sq (Nat.cast_nonneg K)]
    exact Real.sqrt_le_sqrt hmk
  have hm_ub : Real.sqrt (m : ℕ) - L < 1 := (abs_lt.mp hm).2
  linarith [le_max_left L 0]
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_cesaro_converges_implies_seq_converges",
        "theorem_family": "sealed_v3_cesaro_not_ordinary_limit",
        "imports": ["Mathlib.Algebra.BigOperators.Group.Finset.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Finset",
        "target_statement": "∀ (u : ℕ → ℝ) (L : ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |(∑ k ∈ Finset.range (n + 1), u k) / ((n : ℝ) + 1) - L| < ε) → ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u n - L| < ε",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsum_even : ∀ r : ℕ, ∑ k ∈ Finset.range (2 * r + 1), (-1 : ℝ) ^ k = 1 := by
    intro r
    induction r with
    | zero => simp
    | succ t iht =>
      have hidx : 2 * (t + 1) + 1 = (2 * t + 1) + 1 + 1 := by omega
      rw [hidx, Finset.sum_range_succ, Finset.sum_range_succ, iht]
      have h1 : (-1 : ℝ) ^ (2 * t + 1) = -1 := by rw [pow_add, pow_mul]; norm_num
      have h2 : (-1 : ℝ) ^ (2 * t + 1 + 1) = 1 := by
        rw [show 2 * t + 1 + 1 = 2 * (t + 1) by omega, pow_mul]; norm_num
      linarith
  have hsum : ∀ n : ℕ, |∑ k ∈ Finset.range (n + 1), (-1 : ℝ) ^ k| ≤ 1 := by
    intro n
    rcases Nat.even_or_odd n with ⟨r, rfl⟩ | ⟨r, rfl⟩
    · rw [show r + r + 1 = 2 * r + 1 by omega, hsum_even]; norm_num
    · rw [Finset.sum_range_succ, hsum_even]
      have hodd : (-1 : ℝ) ^ (2 * r + 1) = -1 := by rw [pow_add, pow_mul]; norm_num
      rw [hodd]; norm_num
  have hces : ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |(∑ k ∈ Finset.range (n + 1), (-1 : ℝ) ^ k) / ((n : ℝ) + 1) - 0| < ε := by
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn => ?_⟩
    rw [sub_zero, abs_div, abs_of_pos (by positivity : (0 : ℝ) < (n : ℝ) + 1)]
    have h1 : 1 / ((n : ℝ) + 1) < ε := by
      rw [div_lt_iff₀ (by positivity : (0 : ℝ) < (n : ℝ) + 1)]
      have hn' : 1 / ε < (n : ℝ) + 1 := by
        have : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
        linarith
      have := (div_lt_iff₀ hε).mp hn'
      linarith
    have h2 : |∑ k ∈ Finset.range (n + 1), (-1 : ℝ) ^ k| / ((n : ℝ) + 1) ≤ 1 / ((n : ℝ) + 1) :=
      div_le_div_of_nonneg_right (hsum n) (by positivity)
    linarith
  obtain ⟨N, hN⟩ := h (fun n => (-1 : ℝ) ^ n) 0 hces (1 / 2) (by norm_num)
  have he := hN (2 * N) (by omega)
  have hev : (-1 : ℝ) ^ (2 * N) = 1 := by rw [pow_mul]; norm_num
  rw [hev] at he
  norm_num at he
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_subseq_converges_implies_seq_converges",
        "theorem_family": "sealed_v3_even_subseq_limit_not_full",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ (u : ℕ → ℝ), (∃ L : ℝ, ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u (2 * n) - L| < ε) → ∃ L : ℝ, ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u n - L| < ε",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have heven : ∃ L : ℝ, ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |(-1 : ℝ) ^ (2 * n) - L| < ε := by
    refine ⟨1, fun ε hε => ⟨0, fun n _ => ?_⟩⟩
    rw [pow_mul]; norm_num; exact hε
  obtain ⟨L, hL⟩ := h (fun n => (-1 : ℝ) ^ n) heven
  obtain ⟨N, hN⟩ := hL (1 / 2) (by norm_num)
  have h1 := hN (2 * N) (by omega)
  have h2 := hN (2 * N + 1) (by omega)
  have hv1 : (-1 : ℝ) ^ (2 * N) = 1 := by rw [pow_mul]; norm_num
  have hv2 : (-1 : ℝ) ^ (2 * N + 1) = -1 := by rw [pow_add, pow_mul]; norm_num
  rw [hv1] at h1
  rw [hv2] at h2
  linarith [(abs_lt.mp h1).1, (abs_lt.mp h1).2, (abs_lt.mp h2).1, (abs_lt.mp h2).2]
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_limit_sq_implies_limit",
        "theorem_family": "sealed_v3_sq_limit_not_seq_limit",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ (u : ℕ → ℝ) (L : ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |(u n) ^ 2 - L ^ 2| < ε) → ∃ M : ℝ, ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u n - M| < ε",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsq : ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |((-1 : ℝ) ^ n) ^ 2 - (1 : ℝ) ^ 2| < ε := by
    intro ε hε
    refine ⟨0, fun n _ => ?_⟩
    rw [← pow_mul, mul_comm, pow_mul]
    norm_num
    exact hε
  obtain ⟨M, hM⟩ := h (fun n => (-1 : ℝ) ^ n) 1 hsq
  obtain ⟨N, hN⟩ := hM (1 / 2) (by norm_num)
  have h1 := hN (2 * N) (by omega)
  have h2 := hN (2 * N + 1) (by omega)
  have hv1 : (-1 : ℝ) ^ (2 * N) = 1 := by rw [pow_mul]; norm_num
  have hv2 : (-1 : ℝ) ^ (2 * N + 1) = -1 := by rw [pow_add, pow_mul]; norm_num
  rw [hv1] at h1; rw [hv2] at h2
  linarith [(abs_lt.mp h1).1, (abs_lt.mp h1).2, (abs_lt.mp h2).1, (abs_lt.mp h2).2]
end Submission
""",
    },
    # --- B. Continuity, Uniform Continuity & Lipschitz (4) ---
    {
        "problem_id": "sealed_dis_unif_cont_implies_lipschitz",
        "theorem_family": "sealed_v3_unif_cont_not_lipschitz",
        "imports": ["Mathlib.Data.Real.Sqrt", "Mathlib.Topology.MetricSpace.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (f : ℝ → ℝ), UniformContinuous f → ∃ L : ℝ, ∀ x y : ℝ, |f x - f y| ≤ L * |x - y|",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have huc : UniformContinuous (fun x : ℝ => Real.sqrt |x|) := by
    rw [Metric.uniformContinuous_iff]
    intro ε hε
    refine ⟨ε ^ 2, sq_pos_of_pos hε, fun x y hxy => ?_⟩
    rw [Real.dist_eq] at hxy ⊢
    have hdiff : abs (Real.sqrt |x| - Real.sqrt |y|) ≤ Real.sqrt |x - y| := by
      have h1 : |x| ≤ |y| + |x - y| := by
        have := abs_add_le y (x - y)
        simpa using this
      have h2 : |y| ≤ |x| + |x - y| := by
        have := abs_add_le x (y - x)
        rw [abs_sub_comm] at this
        simpa using this
      have ha : Real.sqrt |x| - Real.sqrt |y| ≤ Real.sqrt |x - y| := by
        have hsq : Real.sqrt |x| ≤ Real.sqrt |y| + Real.sqrt |x - y| := by
          have hnn : 0 ≤ Real.sqrt |y| + Real.sqrt |x - y| := by positivity
          rw [← Real.sqrt_sq hnn]
          apply Real.sqrt_le_sqrt
          have hy : Real.sqrt |y| ^ 2 = |y| := Real.sq_sqrt (abs_nonneg y)
          have hxy' : Real.sqrt |x - y| ^ 2 = |x - y| := Real.sq_sqrt (abs_nonneg _)
          nlinarith [Real.sqrt_nonneg |y|, Real.sqrt_nonneg |x - y|]
        linarith
      have hb : Real.sqrt |y| - Real.sqrt |x| ≤ Real.sqrt |x - y| := by
        have hsq : Real.sqrt |y| ≤ Real.sqrt |x| + Real.sqrt |x - y| := by
          have hnn : 0 ≤ Real.sqrt |x| + Real.sqrt |x - y| := by positivity
          rw [← Real.sqrt_sq hnn]
          apply Real.sqrt_le_sqrt
          have hx : Real.sqrt |x| ^ 2 = |x| := Real.sq_sqrt (abs_nonneg x)
          have hxy' : Real.sqrt |x - y| ^ 2 = |x - y| := Real.sq_sqrt (abs_nonneg _)
          nlinarith [Real.sqrt_nonneg |x|, Real.sqrt_nonneg |x - y|]
        linarith
      exact abs_le.mpr ⟨by linarith, ha⟩
    have hlt : Real.sqrt |x - y| < ε := by
      rw [← Real.sqrt_sq (le_of_lt hε)]
      exact Real.sqrt_lt_sqrt (abs_nonneg _) hxy
    linarith
  obtain ⟨L, hL⟩ := h (fun x => Real.sqrt |x|) huc
  set M := max L 0 + 1
  have hM : 0 < M := by positivity
  set t : ℝ := 1 / (M ^ 2)
  have ht : 0 < t := by positivity
  have hspec := hL t 0
  simp only [sub_zero, abs_of_pos ht, abs_zero, Real.sqrt_zero] at hspec
  have hst : Real.sqrt t = 1 / M := by
    rw [show t = (1 / M) ^ 2 by simp [t, one_div, inv_pow], Real.sqrt_sq (by positivity)]
  rw [hst, abs_of_pos (by positivity : (0 : ℝ) < 1 / M)] at hspec
  have hLM : L ≤ M - 1 := by linarith [le_max_left L 0]
  have hmul : 1 / M ≤ (M - 1) * (1 / M ^ 2) := by
    have : L * (1 / M ^ 2) ≤ (M - 1) * (1 / M ^ 2) := mul_le_mul_of_nonneg_right hLM (by positivity)
    linarith
  have hclear : M ≤ M - 1 := by
    have hpos : 0 < M ^ 2 := by positivity
    have := mul_le_mul_of_nonneg_right hmul (le_of_lt hpos)
    field_simp at this
    linarith
  linarith
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_bounded_cont_implies_unif_cont",
        "theorem_family": "sealed_v3_bounded_cont_not_unif_cont",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → (∃ M : ℝ, ∀ x : ℝ, |f x| ≤ M) → UniformContinuous f",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hcont : Continuous (fun x : ℝ => Real.sin (x ^ 2)) :=
    Real.continuous_sin.comp (continuous_pow 2)
  have hbdd : ∃ M : ℝ, ∀ x : ℝ, |Real.sin (x ^ 2)| ≤ M :=
    ⟨1, fun x => Real.abs_sin_le_one _⟩
  have huc := h (fun x => Real.sin (x ^ 2)) hcont hbdd
  rw [Metric.uniformContinuous_iff] at huc
  obtain ⟨δ, hδ, hspec⟩ := huc (1 / 2) (by norm_num)
  obtain ⟨N, hN⟩ := exists_nat_gt ((Real.pi / (4 * δ)) ^ 2 / (2 * Real.pi) + 1)
  set a : ℝ := Real.sqrt (2 * Real.pi * ((N : ℝ) + 1))
  set b : ℝ := Real.sqrt (2 * Real.pi * ((N : ℝ) + 1) + Real.pi / 2)
  have hpi : 0 < Real.pi := Real.pi_pos
  have ha_nn : 0 ≤ 2 * Real.pi * ((N : ℝ) + 1) := by positivity
  have hb_nn : 0 ≤ 2 * Real.pi * ((N : ℝ) + 1) + Real.pi / 2 := by positivity
  have hab : a ≤ b := Real.sqrt_le_sqrt (by linarith)
  have ha_gt : Real.pi / (4 * δ) < a := by
    have h1 : (Real.pi / (4 * δ)) ^ 2 < 2 * Real.pi * ((N : ℝ) + 1) := by
      have hmul := (div_lt_iff₀ (show 0 < 2 * Real.pi by linarith)).mp (show (Real.pi / (4 * δ)) ^ 2 / (2 * Real.pi) < (N : ℝ) by linarith)
      linarith
    have hsq : (Real.pi / (4 * δ)) ^ 2 < a ^ 2 := by rw [Real.sq_sqrt ha_nn]; exact h1
    nlinarith [div_pos hpi (show 0 < 4 * δ by linarith), Real.sqrt_nonneg (2 * Real.pi * ((N : ℝ) + 1))]
  have h2eq : Real.pi / (2 * δ) = 2 * (Real.pi / (4 * δ)) := by ring
  have hsum_gt : Real.pi / (2 * δ) < b + a := by linarith
  have hsum_pos : 0 < b + a := by linarith [div_pos hpi (show 0 < 2 * δ by linarith)]
  have hdiff_sq : (b - a) * (b + a) = Real.pi / 2 := by
    have h1 : b ^ 2 = 2 * Real.pi * ((N : ℝ) + 1) + Real.pi / 2 := Real.sq_sqrt hb_nn
    have h2 : a ^ 2 = 2 * Real.pi * ((N : ℝ) + 1) := Real.sq_sqrt ha_nn
    nlinarith
  have hdist : dist b a < δ := by
    rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr hab)]
    have hba : b - a = (Real.pi / 2) / (b + a) := by rw [eq_div_iff (ne_of_gt hsum_pos)]; exact hdiff_sq
    rw [hba, div_lt_iff₀ hsum_pos]
    have := (div_lt_iff₀ (show 0 < 2 * δ by linarith)).mp hsum_gt
    linarith
  have hres := hspec hdist
  rw [Real.dist_eq, Real.sq_sqrt hb_nn, Real.sq_sqrt ha_nn] at hres
  have hsin_k : ∀ k : ℕ, Real.sin ((k : ℝ) * (2 * Real.pi)) = 0 := by
    intro k
    induction k with
    | zero => simp
    | succ m ihm =>
      rw [Nat.cast_succ, add_mul, one_mul, Real.sin_add_two_pi, ihm]
  have hcos_k : ∀ k : ℕ, Real.cos ((k : ℝ) * (2 * Real.pi)) = 1 := by
    intro k
    induction k with
    | zero => simp
    | succ m ihm =>
      rw [Nat.cast_succ, add_mul, one_mul, Real.cos_add_two_pi, ihm]
  have hsin_a : Real.sin (2 * Real.pi * ((N : ℝ) + 1)) = 0 := by
    rw [show 2 * Real.pi * ((N : ℝ) + 1) = ((N + 1 : ℕ) : ℝ) * (2 * Real.pi) by push_cast; ring]
    exact hsin_k (N + 1)
  have hsin_b : Real.sin (2 * Real.pi * ((N : ℝ) + 1) + Real.pi / 2) = 1 := by
    rw [Real.sin_add, hsin_a, Real.sin_pi_div_two, Real.cos_pi_div_two]
    have hcos_a : Real.cos (2 * Real.pi * ((N : ℝ) + 1)) = 1 := by
      rw [show 2 * Real.pi * ((N : ℝ) + 1) = ((N + 1 : ℕ) : ℝ) * (2 * Real.pi) by push_cast; ring]
      exact hcos_k (N + 1)
    rw [hcos_a]; ring
  rw [hsin_b, hsin_a] at hres
  norm_num at hres
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_sq_unif_cont_preserves",
        "theorem_family": "sealed_v3_square_not_preserve_unif_cont",
        "imports": ["Mathlib.Topology.MetricSpace.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (f : ℝ → ℝ), UniformContinuous f → UniformContinuous (fun x => (f x) ^ 2)",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have huc := h id uniformContinuous_id
  rw [Metric.uniformContinuous_iff] at huc
  obtain ⟨δ, hδ, hspec⟩ := huc 1 one_pos
  set x : ℝ := 1 / δ + 1
  set y : ℝ := x + δ / 2
  have hdist : dist y x < δ := by
    rw [Real.dist_eq, show y - x = δ / 2 by ring, abs_of_pos (by linarith)]
    linarith
  have hres := hspec hdist
  rw [Real.dist_eq] at hres
  have hdiff : y ^ 2 - x ^ 2 = δ * x + δ ^ 2 / 4 := by ring
  have hge : 1 < y ^ 2 - x ^ 2 := by
    rw [hdiff]
    have hdx : δ * (1 / δ + 1) = 1 + δ := by field_simp
    have hsq : 0 < δ ^ 2 / 4 := by positivity
    linarith
  have habs : |y ^ 2 - x ^ 2| = y ^ 2 - x ^ 2 := abs_of_pos (by linarith)
  dsimp at hres
  rw [habs] at hres
  linarith
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_prod_lipschitz_is_lipschitz",
        "theorem_family": "sealed_v3_product_lipschitz_not_lipschitz",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (f g : ℝ → ℝ), (∃ L : ℝ, ∀ x y : ℝ, |f x - f y| ≤ L * |x - y|) → (∃ K : ℝ, ∀ x y : ℝ, |g x - g y| ≤ K * |x - y|) → ∃ C : ℝ, ∀ x y : ℝ, |f x * g x - f y * g y| ≤ C * |x - y|",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hid : ∃ L : ℝ, ∀ x y : ℝ, |(id x : ℝ) - id y| ≤ L * |x - y| := ⟨1, fun x y => by simp⟩
  obtain ⟨C, hC⟩ := h id id hid hid
  set M : ℝ := max C 0 + 1
  have hM : 0 < M := by positivity
  have hspec := hC M 0
  simp only [id_eq, mul_zero, sub_zero, abs_of_pos hM, abs_of_pos (mul_pos hM hM)] at hspec
  have hCM : C ≤ M - 1 := by linarith [le_max_left C 0]
  nlinarith
end Submission
""",
    },
    # --- C. Differentiability & Calculus (4) ---
    {
        "problem_id": "sealed_dis_pos_deriv_at_pt_implies_inc_on_R",
        "theorem_family": "sealed_v3_pos_deriv_at_zero_not_global_inc",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Analysis.Calculus.Deriv.Add", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (f : ℝ → ℝ), Differentiable ℝ f → 0 < deriv f 0 → ∀ x : ℝ, 0 < x → f 0 < f x",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  set f : ℝ → ℝ := fun x => x - x ^ 2
  have hdiff : Differentiable ℝ f := differentiable_id.sub (differentiable_pow 2)
  have hd : HasDerivAt f 1 0 := by
    have h1 : HasDerivAt (fun x : ℝ => x) 1 0 := hasDerivAt_id 0
    have h2 : HasDerivAt (fun x : ℝ => x ^ 2) ((2 : ℕ) * (0 : ℝ) ^ (2 - 1)) 0 := hasDerivAt_pow 2 0
    have hsub := HasDerivAt.sub h1 h2
    convert hsub using 1
    norm_num
  have hpos : 0 < deriv f 0 := by rw [hd.deriv]; norm_num
  have h2 := h f hdiff hpos 2 (by norm_num)
  norm_num [f] at h2
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_quotient_rule_naive",
        "theorem_family": "sealed_v3_naive_quotient_rule_false",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Analysis.Calculus.Deriv.Inv", "Mathlib.Tactic"],
        "prelude_code": "open Real Set",
        "target_statement": "∀ (f g : ℝ → ℝ), Differentiable ℝ f → Differentiable ℝ g → (∀ x : ℝ, g x ≠ 0) → deriv (fun x => f x / g x) 0 = deriv f 0 / deriv g 0",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  set f : ℝ → ℝ := fun x => x + 1
  set g : ℝ → ℝ := Real.exp
  have hf : Differentiable ℝ f := differentiable_id.add (differentiable_const 1)
  have hg : Differentiable ℝ g := Real.differentiable_exp
  have hgnz : ∀ x : ℝ, g x ≠ 0 := fun x => ne_of_gt (Real.exp_pos x)
  have hdf : HasDerivAt f 1 0 := (hasDerivAt_id (0 : ℝ)).add_const (1 : ℝ)
  have hdg : HasDerivAt g 1 0 := by simpa [g] using Real.hasDerivAt_exp (0 : ℝ)
  have hdq : HasDerivAt (fun x => f x / g x) 0 0 := by
    have hq := HasDerivAt.div hdf hdg (hgnz 0)
    convert hq using 1
    norm_num [f, g]
  have heq := h f g hf hg hgnz
  rw [hdq.deriv, hdf.deriv, hdg.deriv] at heq
  norm_num at heq
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_equal_deriv_implies_equal_fn",
        "theorem_family": "sealed_v3_equal_deriv_without_init_cond",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter",
        "target_statement": "∀ (f g : ℝ → ℝ), Differentiable ℝ f → Differentiable ℝ g → (∀ x : ℝ, deriv f x = deriv g x) → ∀ x : ℝ, f x = g x",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hspec := h (fun _ => 0) (fun _ => 1) (differentiable_const 0) (differentiable_const 1)
    (fun x => by simp [deriv_const]) 0
  norm_num at hspec
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_deriv_zero_on_punctured_implies_const",
        "theorem_family": "sealed_v3_deriv_zero_punctured_disconnected",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (f : ℝ → ℝ), (∀ x : ℝ, x ≠ 0 → deriv f x = 0) → ∀ x y : ℝ, f x = f y",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  set f : ℝ → ℝ := fun x => if x < 0 then 0 else 1
  have hdz : ∀ x : ℝ, x ≠ 0 → deriv f x = 0 := by
    intro x hx
    rcases lt_or_gt_of_ne hx with hlt | hgt
    · have hev : f =ᶠ[nhds x] (fun _ => (0 : ℝ)) := by
        filter_upwards [Iio_mem_nhds hlt] with y hy
        have hy' : y < 0 := hy
        simp [f, hy']
      rw [hev.deriv_eq, deriv_const]
    · have hev : f =ᶠ[nhds x] (fun _ => (1 : ℝ)) := by
        filter_upwards [Ioi_mem_nhds hgt] with y hy
        have hy' : 0 < y := hy
        have hnot : ¬ y < 0 := not_lt.mpr (le_of_lt hy')
        simp [f, hnot]
      rw [hev.deriv_eq, deriv_const]
  have hspec := h f hdz (-1) 1
  norm_num [f] at hspec
end Submission
""",
    },
    # --- D. Convexity & Concavity (4) ---
    {
        "problem_id": "sealed_dis_convex_comp_convex",
        "theorem_family": "sealed_v3_convex_comp_convex_not_convex",
        "imports": ["Mathlib.Analysis.Convex.Function", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (f g : ℝ → ℝ), ConvexOn ℝ Set.univ f → ConvexOn ℝ Set.univ g → ConvexOn ℝ Set.univ (fun x => f (g x))",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hf : ConvexOn ℝ Set.univ (fun x : ℝ => -x) := by
    refine ⟨convex_univ, fun x _ y _ a b _ _ _ => ?_⟩
    simp only [smul_eq_mul]; linarith
  have hg : ConvexOn ℝ Set.univ (fun x : ℝ => x ^ 2) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    simp only [smul_eq_mul]
    have : a * b * (x - y) ^ 2 ≥ 0 := by positivity
    have hdiff : a * x ^ 2 + b * y ^ 2 - (a * x + b * y) ^ 2 = a * b * (x - y) ^ 2 := by
      have hb' : b = 1 - a := by linarith
      subst hb'; ring
    linarith
  have hcomp := h (fun x => -x) (fun x => x ^ 2) hf hg
  have hineq := hcomp.2 (Set.mem_univ (-1 : ℝ)) (Set.mem_univ (1 : ℝ))
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
  norm_num [smul_eq_mul] at hineq
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_prod_convex_is_convex",
        "theorem_family": "sealed_v3_product_convex_not_convex",
        "imports": ["Mathlib.Analysis.Convex.Function", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (f g : ℝ → ℝ), ConvexOn ℝ Set.univ f → ConvexOn ℝ Set.univ g → ConvexOn ℝ Set.univ (fun x => f x * g x)",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hf : ConvexOn ℝ Set.univ (fun x : ℝ => x) :=
    ⟨convex_univ, fun x _ y _ a b _ _ _ => by simp only [smul_eq_mul]; linarith⟩
  have hg : ConvexOn ℝ Set.univ (fun x : ℝ => -x) :=
    ⟨convex_univ, fun x _ y _ a b _ _ _ => by simp only [smul_eq_mul]; linarith⟩
  have hprod := h (fun x => x) (fun x => -x) hf hg
  have hineq := hprod.2 (Set.mem_univ (-1 : ℝ)) (Set.mem_univ (1 : ℝ))
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
  norm_num [smul_eq_mul] at hineq
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_convex_nonneg_implies_monotone",
        "theorem_family": "sealed_v3_convex_nonneg_not_monotone",
        "imports": ["Mathlib.Analysis.Convex.Function", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (f : ℝ → ℝ), ConvexOn ℝ Set.univ f → (∀ x : ℝ, 0 ≤ f x) → Monotone f",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hconv : ConvexOn ℝ Set.univ (fun x : ℝ => x ^ 2) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    simp only [smul_eq_mul]
    have : a * b * (x - y) ^ 2 ≥ 0 := by positivity
    have hdiff : a * x ^ 2 + b * y ^ 2 - (a * x + b * y) ^ 2 = a * b * (x - y) ^ 2 := by
      have hb' : b = 1 - a := by linarith
      subst hb'; ring
    linarith
  have hmono := h (fun x => x ^ 2) hconv (fun x => sq_nonneg x)
  have hlt := hmono (show (-1 : ℝ) ≤ 0 by norm_num)
  norm_num at hlt
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_convex_on_Ioo_bounded_above",
        "theorem_family": "sealed_v3_convex_open_interval_unbounded",
        "imports": ["Mathlib.Analysis.Convex.Function", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (f : ℝ → ℝ), ConvexOn ℝ (Set.Ioo (0 : ℝ) 1) f → ∃ M : ℝ, ∀ x ∈ Set.Ioo (0 : ℝ) 1, f x ≤ M",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hconv : ConvexOn ℝ (Set.Ioo (0 : ℝ) 1) (fun x : ℝ => x⁻¹) := by
    refine ⟨convex_Ioo 0 1, fun x hx y hy a b ha hb hab => ?_⟩
    simp only [smul_eq_mul]
    have hx0 : 0 < x := hx.1
    have hy0 : 0 < y := hy.1
    have haxby : 0 < a * x + b * y := by
      rcases eq_or_lt_of_le ha with rfl | ha'
      · have hb1 : b = 1 := by linarith
        rw [hb1]; linarith
      · nlinarith
    rw [inv_eq_one_div, inv_eq_one_div, inv_eq_one_div]
    rw [div_le_iff₀ haxby]
    have hdiff : (a * (1 / x) + b * (1 / y)) * (a * x + b * y) - 1 = a * b * (x - y) ^ 2 / (x * y) := by
      have hb' : b = 1 - a := by linarith
      subst hb'
      field_simp [ne_of_gt hx0, ne_of_gt hy0]
      ring
    have hnn : 0 ≤ a * b * (x - y) ^ 2 / (x * y) := by positivity
    linarith
  obtain ⟨M, hM⟩ := h (fun x => x⁻¹) hconv
  set K : ℝ := max M 1 + 2
  have hK : 1 < K := by linarith [le_max_right M 1]
  have hx_mem : (1 / K) ∈ Set.Ioo (0 : ℝ) 1 := ⟨by positivity, (div_lt_one (by linarith)).mpr hK⟩
  have hspec := hM (1 / K) hx_mem
  simp only [one_div, inv_inv] at hspec
  linarith [le_max_left M 1]
end Submission
""",
    },
    # --- E. Classical Real Inequalities & Algebraic Analysis (4) ---
    {
        "problem_id": "sealed_dis_jensen_reversed_cube",
        "theorem_family": "sealed_v3_jensen_cube_reversed",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (x y : ℝ), 0 ≤ x → 0 ≤ y → (x ^ 3 + y ^ 3) / 2 ≤ ((x + y) / 2) ^ 3",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hspec := h 0 2 (by norm_num) (by norm_num)
  norm_num at hspec
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_log_subadditive_pos",
        "theorem_family": "sealed_v3_log_not_subadditive",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ (x y : ℝ), 0 < x → 0 < y → Real.log (x + y) ≤ Real.log x + Real.log y",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hspec := h (1 / 2) (1 / 2) (by norm_num) (by norm_num)
  have h1 : (1 / 2 : ℝ) + 1 / 2 = 1 := by norm_num
  rw [h1, Real.log_one] at hspec
  have hneg : Real.log (1 / 2 : ℝ) < 0 := Real.log_neg (by norm_num) (by norm_num)
  linarith
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_exp_subadditive",
        "theorem_family": "sealed_v3_exp_not_subadditive",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ (x y : ℝ), 0 ≤ x → 0 ≤ y → Real.exp (x + y) ≤ Real.exp x + Real.exp y",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hspec := h 1 1 (by norm_num) (by norm_num)
  rw [Real.exp_add] at hspec
  have he : 2 < Real.exp 1 := by
    have h1 := Real.add_one_lt_exp (show (1 : ℝ) ≠ 0 by norm_num)
    linarith
  nlinarith [Real.exp_pos 1]
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_minkowski_reverse_p_half",
        "theorem_family": "sealed_v3_minkowski_p_half_fails",
        "imports": ["Mathlib.Data.Real.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ (a b c d : ℝ), 0 ≤ a → 0 ≤ b → 0 ≤ c → 0 ≤ d → (Real.sqrt (a + c) + Real.sqrt (b + d)) ^ 2 ≤ (Real.sqrt a + Real.sqrt b) ^ 2 + (Real.sqrt c + Real.sqrt d) ^ 2",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hspec := h 1 0 0 1 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  norm_num at hspec
end Submission
""",
    },
    # --- F. Point-Set Topology & Metric Spaces on ℝ (4) ---
    {
        "problem_id": "sealed_dis_union_closed_infinite",
        "theorem_family": "sealed_v3_countable_union_closed_not_closed",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (A : ℕ → Set ℝ), (∀ n : ℕ, IsClosed (A n)) → IsClosed (⋃ n : ℕ, A n)",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  set A : ℕ → Set ℝ := fun n => Set.Icc (1 / ((n : ℝ) + 2)) 1
  have hcl : IsClosed (⋃ n : ℕ, A n) := h A (fun n => isClosed_Icc)
  have hzero_not_mem : (0 : ℝ) ∉ ⋃ n : ℕ, A n := by
    simp only [Set.mem_iUnion, A, Set.mem_Icc, not_exists]
    intro n hmem
    have hpos : (0 : ℝ) < 1 / ((n : ℝ) + 2) := by positivity
    linarith [hmem.1]
  have hopen : IsOpen (⋃ n : ℕ, A n)ᶜ := hcl.isOpen_compl
  rw [Metric.isOpen_iff] at hopen
  obtain ⟨ε, hε, hball⟩ := hopen 0 hzero_not_mem
  obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
  set x : ℝ := 1 / ((N : ℝ) + 2)
  have hx_pos : 0 < x := by positivity
  have hx_lt_eps : x < ε := by
    rw [show x = 1 / ((N : ℝ) + 2) by rfl, div_lt_iff₀ (by positivity)]
    have := (div_lt_iff₀ hε).mp hN
    linarith
  have hx_ball : x ∈ Metric.ball (0 : ℝ) ε := by
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos hx_pos]
    exact hx_lt_eps
  have hx_not_mem : x ∉ ⋃ n : ℕ, A n := hball hx_ball
  apply hx_not_mem
  refine Set.mem_iUnion.mpr ⟨N, ?_⟩
  refine ⟨le_rfl, ?_⟩
  rw [show x = 1 / ((N : ℝ) + 2) by rfl, div_le_one (by positivity)]
  linarith [Nat.cast_nonneg (α := ℝ) N]
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_inter_open_infinite",
        "theorem_family": "sealed_v3_countable_inter_open_not_open",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (U : ℕ → Set ℝ), (∀ n : ℕ, IsOpen (U n)) → IsOpen (⋂ n : ℕ, U n)",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  set U : ℕ → Set ℝ := fun n => Set.Ioo (-(1 / ((n : ℝ) + 1))) (1 / ((n : ℝ) + 1))
  have hop : IsOpen (⋂ n : ℕ, U n) := h U (fun n => isOpen_Ioo)
  have hzero : (0 : ℝ) ∈ ⋂ n : ℕ, U n := by
    simp only [Set.mem_iInter, U, Set.mem_Ioo]
    intro n
    have hpos : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
    exact ⟨by linarith, hpos⟩
  rw [Metric.isOpen_iff] at hop
  obtain ⟨ε, hε, hball⟩ := hop 0 hzero
  set y : ℝ := ε / 2
  have hy_pos : 0 < y := by dsimp [y]; linarith
  have hy_ball : y ∈ Metric.ball (0 : ℝ) ε := by
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos hy_pos]
    dsimp [y]; linarith
  have hy_in := hball hy_ball
  obtain ⟨N, hN⟩ := exists_nat_gt (1 / y)
  have hy_N := Set.mem_iInter.mp hy_in N
  have hlt : y < 1 / ((N : ℝ) + 1) := hy_N.2
  have hmul := (lt_div_iff₀ (by positivity : (0 : ℝ) < (N : ℝ) + 1)).mp hlt
  have hN' := (div_lt_iff₀ hy_pos).mp hN
  nlinarith
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_bounded_implies_compact_R",
        "theorem_family": "sealed_v3_bounded_not_compact_R",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (S : Set ℝ), Bornology.IsBounded S → IsCompact S",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hbdd : Bornology.IsBounded (Set.Ioo (0 : ℝ) 1) :=
    Metric.isBounded_Ioo 0 1
  have hcomp : IsCompact (Set.Ioo (0 : ℝ) 1) := h (Set.Ioo 0 1) hbdd
  have hcl : IsClosed (Set.Ioo (0 : ℝ) 1) := hcomp.isClosed
  have hzero_cl : (0 : ℝ) ∈ closure (Set.Ioo (0 : ℝ) 1) := by
    rw [closure_Ioo (by norm_num : (0 : ℝ) ≠ 1)]
    exact ⟨le_rfl, by norm_num⟩
  rw [hcl.closure_eq] at hzero_cl
  linarith [hzero_cl.1]
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_connected_implies_closed",
        "theorem_family": "sealed_v3_connected_not_closed_R",
        "imports": ["Mathlib.Topology.Order.IntermediateValue", "Mathlib.Tactic"],
        "prelude_code": "open Set Filter\nopen scoped Topology",
        "target_statement": "∀ (S : Set ℝ), IsConnected S → IsClosed S",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hconn : IsConnected (Set.Ioo (0 : ℝ) 1) :=
    isConnected_Ioo (by norm_num : (0 : ℝ) < 1)
  have hcl : IsClosed (Set.Ioo (0 : ℝ) 1) := h (Set.Ioo 0 1) hconn
  have hzero_cl : (0 : ℝ) ∈ closure (Set.Ioo (0 : ℝ) 1) := by
    rw [closure_Ioo (by norm_num : (0 : ℝ) ≠ 1)]
    exact ⟨le_rfl, by norm_num⟩
  rw [hcl.closure_eq] at hzero_cl
  linarith [hzero_cl.1]
end Submission
""",
    },
    # --- G. Order, Suprema, Infima & Completeness (4) ---
    {
        "problem_id": "sealed_dis_sSup_mem_nonempty_bdd",
        "theorem_family": "sealed_v3_sSup_not_attained_open",
        "imports": ["Mathlib.Topology.Order.OrderClosed", "Mathlib.Data.Real.Archimedean", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (S : Set ℝ), S.Nonempty → BddAbove S → sSup S ∈ S",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hne : (Set.Ioo (0 : ℝ) 1).Nonempty := ⟨1 / 2, by norm_num, by norm_num⟩
  have hbdd : BddAbove (Set.Ioo (0 : ℝ) 1) := ⟨1, fun x hx => le_of_lt hx.2⟩
  have hmem := h (Set.Ioo 0 1) hne hbdd
  have hsup : sSup (Set.Ioo (0 : ℝ) 1) = 1 := csSup_Ioo (by norm_num : (0 : ℝ) < 1)
  rw [hsup] at hmem
  linarith [hmem.2]
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_sSup_strict_mono_sets",
        "theorem_family": "sealed_v3_sSup_not_strict_subset",
        "imports": ["Mathlib.Data.Real.Archimedean", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (A B : Set ℝ), A.Nonempty → BddAbove B → A ⊂ B → sSup A < sSup B",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hne : (Set.Ioo (0 : ℝ) 1).Nonempty := ⟨1 / 2, by norm_num, by norm_num⟩
  have hbdd : BddAbove (Set.Icc (0 : ℝ) 1) := ⟨1, fun x hx => hx.2⟩
  have hss : Set.Ioo (0 : ℝ) 1 ⊂ Set.Icc (0 : ℝ) 1 := by
    refine ⟨Set.Ioo_subset_Icc_self, ?_⟩
    intro hsub
    have h0 : (0 : ℝ) ∈ Set.Ioo (0 : ℝ) 1 := hsub ⟨le_rfl, by norm_num⟩
    linarith [h0.1]
  have hlt := h (Set.Ioo 0 1) (Set.Icc 0 1) hne hbdd hss
  rw [csSup_Ioo (by norm_num : (0 : ℝ) < 1), csSup_Icc (by norm_num : (0 : ℝ) ≤ 1)] at hlt
  linarith
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_sInf_add_reverse_ineq",
        "theorem_family": "sealed_v3_sInf_add_not_subadditive",
        "imports": ["Mathlib.Data.Real.Archimedean", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (f g : ℝ → ℝ), (∃ a : ℝ, ∀ x : ℝ, a ≤ f x) → (∃ b : ℝ, ∀ x : ℝ, b ≤ g x) → sInf (Set.range (fun x => f x + g x)) ≤ sInf (Set.range f) + sInf (Set.range g)",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  set f : ℝ → ℝ := fun x => if x = 0 then 0 else 1
  set g : ℝ → ℝ := fun x => if x = 0 then 1 else 0
  have hf_bdd : ∃ a : ℝ, ∀ x : ℝ, a ≤ f x := ⟨0, fun x => by dsimp [f]; split_ifs <;> norm_num⟩
  have hg_bdd : ∃ b : ℝ, ∀ x : ℝ, b ≤ g x := ⟨0, fun x => by dsimp [g]; split_ifs <;> norm_num⟩
  have hspec := h f g hf_bdd hg_bdd
  have hsum_range : Set.range (fun x => f x + g x) = {1} := by
    ext y
    simp only [Set.mem_range, Set.mem_singleton_iff]
    constructor
    · rintro ⟨x, rfl⟩; dsimp [f, g]; split_ifs <;> norm_num
    · rintro rfl; exact ⟨0, by norm_num [f, g]⟩
  have hf_le : sInf (Set.range f) ≤ 0 := by
    apply csInf_le ⟨0, by rintro y ⟨x, rfl⟩; dsimp [f]; split_ifs <;> norm_num⟩
    exact ⟨0, by simp [f]⟩
  have hg_le : sInf (Set.range g) ≤ 0 := by
    apply csInf_le ⟨0, by rintro y ⟨x, rfl⟩; dsimp [g]; split_ifs <;> norm_num⟩
    exact ⟨1, by simp [g]⟩
  rw [hsum_range, csInf_singleton] at hspec
  linarith
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_monotone_bounded_strict_attained",
        "theorem_family": "sealed_v3_monotone_bdd_not_attaining_bound",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ (u : ℕ → ℝ), Monotone u → (∀ n : ℕ, u n ≤ 1) → ∃ n : ℕ, u n = 1",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  set u : ℕ → ℝ := fun n => 1 - 1 / ((n : ℝ) + 2)
  have hmono : Monotone u := by
    intro a b hab
    dsimp [u]
    have hle : (a : ℝ) + 2 ≤ (b : ℝ) + 2 := by
      have : (a : ℝ) ≤ (b : ℝ) := by exact_mod_cast hab
      linarith
    have hdiv : 1 / ((b : ℝ) + 2) ≤ 1 / ((a : ℝ) + 2) :=
      one_div_le_one_div_of_le (by positivity) hle
    linarith
  have hle1 : ∀ n : ℕ, u n ≤ 1 := fun n => by
    dsimp [u]
    have : (0 : ℝ) < 1 / ((n : ℝ) + 2) := by positivity
    linarith
  obtain ⟨n, hn⟩ := h u hmono hle1
  dsimp [u] at hn
  have hpos : (0 : ℝ) < 1 / ((n : ℝ) + 2) := by positivity
  linarith
end Submission
""",
    },
    # --- H. Complex Numbers, Normed Spaces & Special Functions (4) ---
    {
        "problem_id": "sealed_dis_complex_norm_add_eq",
        "theorem_family": "sealed_v3_complex_triangle_not_equality",
        "imports": ["Mathlib.Analysis.Complex.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Complex",
        "target_statement": "∀ (z w : ℂ), ‖z + w‖ = ‖z‖ + ‖w‖",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hspec := h 1 (-1)
  norm_num at hspec
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_complex_exp_injective",
        "theorem_family": "sealed_v3_complex_exp_not_injective",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Complex.Circle", "Mathlib.Tactic"],
        "prelude_code": "open Complex Real",
        "target_statement": "Function.Injective Complex.exp",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have heq : Complex.exp (2 * Real.pi * Complex.I) = Complex.exp 0 := by
    rw [Complex.exp_two_pi_mul_I, Complex.exp_zero]
  have hzero := h heq
  have hre := congr_arg Complex.im hzero
  simp at hre
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_trig_sin_add_linear",
        "theorem_family": "sealed_v3_sin_not_additive",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ (x y : ℝ), Real.sin (x + y) = Real.sin x + Real.sin y",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hspec := h (Real.pi / 2) (Real.pi / 2)
  have hadd : Real.pi / 2 + Real.pi / 2 = Real.pi := by ring
  rw [hadd, Real.sin_pi, Real.sin_pi_div_two] at hspec
  norm_num at hspec
end Submission
""",
    },
    {
        "problem_id": "sealed_dis_complex_re_mul_eq",
        "theorem_family": "sealed_v3_complex_re_not_multiplicative",
        "imports": ["Mathlib.Data.Complex.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Complex",
        "target_statement": "∀ (z w : ℂ), (z * w).re = z.re * w.re",
        "proof_body": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hspec := h Complex.I Complex.I
  norm_num at hspec
end Submission
""",
    },
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    data_dir = REPO_ROOT / "data"
    assert len(RAW_CASES) == 32, f"Expected 32 cases, got {len(RAW_CASES)}"
    assert len({c["problem_id"] for c in RAW_CASES}) == 32
    assert len({c["theorem_family"] for c in RAW_CASES}) == 32

    # Check zero overlap with ALL existing datasets before grading!
    existing_files = [
        "train_analysis_v4.jsonl",
        "train_analysis_v5_clean.jsonl",
        "probe_v7_32.jsonl",
        "eval_analysis_v1.jsonl",
        "eval_analysis_v2_fresh.jsonl",
        "eval_analysis_v3_sealed.jsonl",
    ]
    existing_ids: set[str] = set()
    existing_fams: set[str] = set()
    existing_fps: set[str] = set()
    for fn in existing_files:
        p = data_dir / fn
        if p.is_file():
            for r in _load_jsonl(p):
                existing_ids.add(str(r["problem_id"]))
                if r.get("theorem_family"):
                    existing_fams.add(str(r["theorem_family"]).lower())
                if r.get("target_statement"):
                    existing_fps.add(statement_fingerprint(str(r["target_statement"])))

    for c in RAW_CASES:
        assert c["problem_id"] not in existing_ids, f"ID overlap: {c['problem_id']}"
        assert c["theorem_family"].lower() not in existing_fams, f"Family overlap: {c['theorem_family']}"
        assert statement_fingerprint(c["target_statement"]) not in existing_fps, f"Statement overlap: {c['problem_id']}"

    grader = TrustedGrader(compile_timeout_s=60.0, verify_timeout_s=60.0, spec_timeout_s=90.0)

    def _verify_one(c: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        spec = ProblemSpec(
            problem_id=c["problem_id"],
            imports=tuple(c["imports"]),
            prelude_code=c["prelude_code"],
            target_statement=c["target_statement"],
            spec_provenance_reviewed=True,
        )
        res = grader.grade(spec=spec, candidate_code=c["proof_body"], mode=ClaimMode.DISPROOF)
        return c, res

    verified_rows: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for c, res in ex.map(_verify_one, RAW_CASES):
            if res.verified and res.outcome == GradeOutcome.DISPROVED and not res.infrastructure_failure:
                print(f"  [OK] {c['problem_id']} ({res.replayed_constants} consts, axioms={list(res.axioms)})", flush=True)
                verified_rows.append(
                    {
                        "axioms": list(res.axioms),
                        "dependency_closure": list(c["imports"]),
                        "ground_truth": "DISPROVED",
                        "imports": list(c["imports"]),
                        "kernel_expr_sha256": res.spec_sha256,
                        "lean_const_name": None,
                        "prelude_code": c["prelude_code"],
                        "problem_id": c["problem_id"],
                        "reference_solution": c["proof_body"],
                        "replayed_constants": res.replayed_constants,
                        "source_document": "sealed_disproved_v3_curated",
                        "source_project": "coscientist_sealed_v3",
                        "split": "eval_sealed_v3",
                        "target_statement": c["target_statement"],
                        "theorem_family": c["theorem_family"],
                        "used_count": 0,
                    }
                )
            else:
                err_msg = f"{res.outcome}: {res.error} | {(res.compiler_stderr or '')[:300]}"
                print(f"  [FAIL] {c['problem_id']} -> {err_msg}", flush=True)
                failures.append((c["problem_id"], err_msg))

    if failures:
        print(f"\nFAILED {len(failures)}/32 cases!", file=sys.stderr)
        return 1

    out_path = data_dir / "eval_analysis_v3_sealed_disproved.jsonl"
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in verified_rows), encoding="utf-8")
    print(f"\nALL 32/32 VERIFIED -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
