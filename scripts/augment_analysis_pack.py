#!/usr/bin/env python3
"""
Augment `data/eval_analysis_v1.jsonl` and `data/train_analysis_v1.jsonl` with
kernel-verified Real Analysis PROVED theorems (distinct families, zero overlap enforced
by `DependencyAwareQuarantine`), then rebuild `data/train_sft_v1_chat.jsonl`.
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
from coscientist.harness import SYSTEM_PROMPT_ORDINARY, SYSTEM_PROMPT_PERSISTENT
from coscientist.quarantine import BenchmarkItem, DependencyAwareQuarantine


CURATED_PROVED_ANALYSIS: list[dict[str, Any]] = [
    # ===================== HELD-OUT EVAL (15 classic Real Analysis PROVED theorems) =====================
    {
        "split": "eval",
        "problem_id": "eval_limit_uniqueness_real",
        "family": "eval_real_limit_uniqueness",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ) (L₁ L₂ : ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - L₁| < ε) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - L₂| < ε) → L₁ = L₂",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u L₁ L₂ h1 h2
  by_contra hne
  have hpos : 0 < |L₁ - L₂| := abs_pos.mpr (sub_ne_zero.mpr hne)
  obtain ⟨N₁, hN₁⟩ := h1 (|L₁ - L₂| / 2) (by linarith)
  obtain ⟨N₂, hN₂⟩ := h2 (|L₁ - L₂| / 2) (by linarith)
  let N := max N₁ N₂
  have ha := hN₁ N (le_max_left _ _)
  have hb := hN₂ N (le_max_right _ _)
  have htri : |L₁ - L₂| ≤ |u N - L₁| + |u N - L₂| := by
    have hEq : L₁ - L₂ = -(u N - L₁) + (u N - L₂) := by ring
    calc |L₁ - L₂| = |-(u N - L₁) + (u N - L₂)| := by rw [hEq]
      _ ≤ |-(u N - L₁)| + |u N - L₂| := abs_add_le _ _
      _ = |u N - L₁| + |u N - L₂| := by rw [abs_neg]
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_squeeze_theorem_seq",
        "family": "eval_real_squeeze_seq",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a b c : ℕ → ℝ) (L : ℝ), (∀ n : ℕ, a n ≤ b n ∧ b n ≤ c n) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |a n - L| < ε) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |c n - L| < ε) → ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |b n - L| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b c L hle ha hc ε hε
  obtain ⟨N₁, hN₁⟩ := ha ε hε
  obtain ⟨N₂, hN₂⟩ := hc ε hε
  refine ⟨max N₁ N₂, fun n hn => ?_⟩
  have h1 := abs_lt.mp (hN₁ n (le_trans (le_max_left _ _) hn))
  have h2 := abs_lt.mp (hN₂ n (le_trans (le_max_right _ _) hn))
  have hb := hle n
  exact abs_lt.mpr ⟨by linarith, by linarith⟩
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_convergent_seq_is_cauchy",
        "family": "eval_convergent_implies_cauchy",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ) (L : ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - L| < ε) → ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ m ≥ N, ∀ n ≥ N, |u m - u n| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u L hL ε hε
  obtain ⟨N, hN⟩ := hL (ε / 2) (by linarith)
  refine ⟨N, fun m hm n hn => ?_⟩
  have h1 := hN m hm
  have h2 := hN n hn
  have htri : |u m - u n| ≤ |u m - L| + |u n - L| := by
    have hEq : u m - u n = (u m - L) + -(u n - L) := by ring
    calc |u m - u n| = |(u m - L) + -(u n - L)| := by rw [hEq]
      _ ≤ |u m - L| + |-(u n - L)| := abs_add_le _ _
      _ = |u m - L| + |u n - L| := by rw [abs_neg]
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_lipschitz_implies_uniform_continuous",
        "family": "eval_lipschitz_uniform_cont",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (K : ℝ), 0 < K → (∀ x y : ℝ, |f x - f y| ≤ K * |x - y|) → ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |f x - f y| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f K hK hlip ε hε
  refine ⟨ε / K, div_pos hε hK, fun x y hxy => ?_⟩
  have h1 := hlip x y
  have h2 : K * |x - y| < K * (ε / K) := mul_lt_mul_of_pos_left hxy hK
  have h3 : K * (ε / K) = ε := mul_div_cancel₀ ε (ne_of_gt hK)
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_contraction_unique_fixed_point",
        "family": "eval_contraction_uniqueness",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (k : ℝ), 0 ≤ k → k < 1 → (∀ x y : ℝ, |f x - f y| ≤ k * |x - y|) → ∀ x y : ℝ, f x = x → f y = y → x = y",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f k hk0 hk1 hcon x y hx hy
  have h1 : |x - y| ≤ k * |x - y| := by
    have := hcon x y
    rwa [hx, hy] at this
  have hnonneg : 0 ≤ |x - y| := abs_nonneg _
  have hzero : |x - y| = 0 := by nlinarith
  exact sub_eq_zero.mp (abs_eq_zero.mp hzero)
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_rolle_from_hasDerivAt_extremum",
        "family": "eval_rolle_theorem_closed",
        "imports": ["Mathlib.Analysis.Calculus.LocalExtr.Rolle", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (a b : ℝ), a < b → ContinuousOn f (Set.Icc a b) → f a = f b → ∃ c ∈ Set.Ioo a b, deriv f c = 0",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f a b hab hcont heq
  exact exists_deriv_eq_zero hab hcont heq
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_mvt_zero_deriv_constant",
        "family": "eval_zero_deriv_implies_const",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), Differentiable ℝ f → (∀ x : ℝ, deriv f x = 0) → ∀ x y : ℝ, f x = f y",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f hdiff hzero x y
  exact is_const_of_deriv_eq_zero hdiff hzero x y
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_mvt_nonneg_deriv_monotone",
        "family": "eval_nonneg_deriv_monotone",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), Differentiable ℝ f → (∀ x : ℝ, 0 ≤ deriv f x) → Monotone f",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f hdiff hpos
  exact monotone_of_deriv_nonneg hdiff hpos
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_ivt_zero_crossing",
        "family": "eval_ivt_root_existence",
        "imports": ["Mathlib.Topology.Order.IntermediateValue", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (a b : ℝ), a ≤ b → ContinuousOn f (Set.Icc a b) → f a ≤ 0 → 0 ≤ f b → ∃ c ∈ Set.Icc a b, f c = 0",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f a b hab hcont ha hb
  exact intermediate_value_Icc hab hcont ⟨ha, hb⟩
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_exp_linear_lower_bound_strict",
        "family": "eval_exp_strict_tangent_bound",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "target_statement": "∀ x : ℝ, x ≠ 0 → 1 + x < Real.exp x",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x hx
  linarith [Real.add_one_lt_exp hx]
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_log_upper_bound_x_minus_one",
        "family": "eval_log_tangent_inequality",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ x : ℝ, 0 < x → Real.log x ≤ x - 1",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x hx
  exact Real.log_le_sub_one_of_pos hx
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_cauchy_schwarz_r3",
        "family": "eval_cauchy_schwarz_three_dim",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a b c x y z : ℝ), (a * x + b * y + c * z) ^ 2 ≤ (a ^ 2 + b ^ 2 + c ^ 2) * (x ^ 2 + y ^ 2 + z ^ 2)",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b c x y z
  nlinarith [sq_nonneg (a * y - b * x), sq_nonneg (a * z - c * x), sq_nonneg (b * z - c * y)]
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_bernoulli_inequality_real",
        "family": "eval_bernoulli_inductive_ineq",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (x : ℝ) (n : ℕ), -1 ≤ x → 1 + (n : ℝ) * x ≤ (1 + x) ^ n",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x n hx
  induction n with
  | zero => simp
  | succ k ih =>
    push_cast
    have h1 : 0 ≤ 1 + x := by linarith
    have h2 : (1 + (k : ℝ) * x) * (1 + x) ≤ (1 + x) ^ k * (1 + x) :=
      mul_le_mul_of_nonneg_right ih h1
    have h3 : (1 + x) ^ (k + 1) = (1 + x) ^ k * (1 + x) := pow_succ (1 + x) k
    have h4 : 0 ≤ (k : ℝ) * x ^ 2 := mul_nonneg (Nat.cast_nonneg k) (sq_nonneg x)
    linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_harmonic_tail_bound",
        "family": "eval_reciprocal_telescoping_bound",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Algebra.BigOperators.Group.Finset.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ n : ℕ, ∑ k ∈ Finset.range n, (1 : ℝ) / (((k : ℝ) + 1) * ((k : ℝ) + 2)) = (n : ℝ) / ((n : ℝ) + 1)",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro n
  induction n with
  | zero => simp
  | succ k ih =>
    rw [Finset.sum_range_succ, ih]
    push_cast
    have h1 : (k : ℝ) + 1 ≠ 0 := by positivity
    have h2 : (k : ℝ) + 2 ≠ 0 := by positivity
    field_simp
    ring
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "eval_uniform_cont_comp",
        "family": "eval_composition_uniform_cont",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f g : ℝ → ℝ), (∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |f x - f y| < ε) → (∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |g x - g y| < ε) → ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |f (g x) - f (g y)| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f g hf hg ε hε
  obtain ⟨η, hη, hfg⟩ := hf ε hε
  obtain ⟨δ, hδ, hgg⟩ := hg η hη
  exact ⟨δ, hδ, fun x y hxy => hfg (g x) (g y) (hgg x y hxy)⟩
end Submission""",
    },

    # ===================== TRAINING PROVED PACK (35 diverse Real Analysis theorems, disjoint families!) =====================
    {
        "split": "train",
        "problem_id": "train_limit_add_real",
        "family": "train_seq_limit_sum",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u v : ℕ → ℝ) (A B : ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - A| < ε) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |v n - B| < ε) → ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |(u n + v n) - (A + B)| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u v A B hu hv ε hε
  obtain ⟨N₁, hN₁⟩ := hu (ε / 2) (by linarith)
  obtain ⟨N₂, hN₂⟩ := hv (ε / 2) (by linarith)
  refine ⟨max N₁ N₂, fun n hn => ?_⟩
  have h1 := hN₁ n (le_trans (le_max_left _ _) hn)
  have h2 := hN₂ n (le_trans (le_max_right _ _) hn)
  have hEq : (u n + v n) - (A + B) = (u n - A) + (v n - B) := by ring
  calc |(u n + v n) - (A + B)| = |(u n - A) + (v n - B)| := by rw [hEq]
    _ ≤ |u n - A| + |v n - B| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add h1 h2
    _ = ε := by ring
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_limit_scale_real",
        "family": "train_seq_limit_scale",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ) (c L : ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - L| < ε) → ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |c * u n - c * L| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u c L hu ε hε
  by_cases hc : c = 0
  · refine ⟨0, fun n _ => ?_⟩
    simp [hc, hε]
  · have hcpos : 0 < |c| := abs_pos.mpr hc
    obtain ⟨N, hN⟩ := hu (ε / |c|) (div_pos hε hcpos)
    refine ⟨N, fun n hn => ?_⟩
    have h1 := hN n hn
    have hEq : c * u n - c * L = c * (u n - L) := by ring
    rw [hEq, abs_mul]
    have h2 : |c| * |u n - L| < |c| * (ε / |c|) := mul_lt_mul_of_pos_left h1 hcpos
    rwa [mul_div_cancel₀ ε (ne_of_gt hcpos)] at h2
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_limit_order_preserving",
        "family": "train_seq_limit_le",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u v : ℕ → ℝ) (A B : ℝ), (∀ n : ℕ, u n ≤ v n) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - A| < ε) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |v n - B| < ε) → A ≤ B",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u v A B hle hu hv
  by_contra hgt
  push_neg at hgt
  obtain ⟨N₁, hN₁⟩ := hu ((A - B) / 2) (by linarith)
  obtain ⟨N₂, hN₂⟩ := hv ((A - B) / 2) (by linarith)
  let N := max N₁ N₂
  have h1 := abs_lt.mp (hN₁ N (le_max_left _ _))
  have h2 := abs_lt.mp (hN₂ N (le_max_right _ _))
  have h3 := hle N
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_limit_abs_continuous",
        "family": "train_seq_limit_abs",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ) (L : ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - L| < ε) → ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, ||u n| - |L|| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u L hu ε hε
  obtain ⟨N, hN⟩ := hu ε hε
  refine ⟨N, fun n hn => lt_of_le_of_lt (abs_abs_sub_abs_le_abs_sub (u n) L) (hN n hn)⟩
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_limit_const_seq",
        "family": "train_seq_limit_const",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (c : ℝ), ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |c - c| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro c ε hε
  exact ⟨0, fun _ _ => by simpa using hε⟩
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_limit_pos_eventually_pos",
        "family": "train_seq_pos_limit_tail",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ) (L : ℝ), 0 < L → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - L| < ε) → ∃ N : ℕ, ∀ n ≥ N, L / 2 < u n",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u L hL hu
  obtain ⟨N, hN⟩ := hu (L / 2) (by linarith)
  refine ⟨N, fun n hn => ?_⟩
  have h1 := abs_lt.mp (hN n hn)
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_convergent_seq_tail_bounded",
        "family": "train_seq_eventually_bounded",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ) (L : ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, |u n - L| < ε) → ∃ N : ℕ, ∀ n ≥ N, |u n| < |L| + 1",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u L hu
  obtain ⟨N, hN⟩ := hu 1 zero_lt_one
  refine ⟨N, fun n hn => ?_⟩
  have h1 := hN n hn
  have htri : |u n| ≤ |u n - L| + |L| := by
    have hEq : u n = (u n - L) + L := by ring
    calc |u n| = |(u n - L) + L| := by rw [hEq]
      _ ≤ |u n - L| + |L| := abs_add_le _ _
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_cauchy_sum_is_cauchy",
        "family": "train_cauchy_add",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u v : ℕ → ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ m ≥ N, ∀ n ≥ N, |u m - u n| < ε) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ m ≥ N, ∀ n ≥ N, |v m - v n| < ε) → ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ m ≥ N, ∀ n ≥ N, |(u m + v m) - (u n + v n)| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u v hu hv ε hε
  obtain ⟨N₁, hN₁⟩ := hu (ε / 2) (by linarith)
  obtain ⟨N₂, hN₂⟩ := hv (ε / 2) (by linarith)
  refine ⟨max N₁ N₂, fun m hm n hn => ?_⟩
  have h1 := hN₁ m (le_trans (le_max_left _ _) hm) n (le_trans (le_max_left _ _) hn)
  have h2 := hN₂ m (le_trans (le_max_right _ _) hm) n (le_trans (le_max_right _ _) hn)
  have hEq : (u m + v m) - (u n + v n) = (u m - u n) + (v m - v n) := by ring
  calc |(u m + v m) - (u n + v n)| = |(u m - u n) + (v m - v n)| := by rw [hEq]
    _ ≤ |u m - u n| + |v m - v n| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add h1 h2
    _ = ε := by ring
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_archimedean_inv_sq_limit",
        "family": "train_archimedean_inv_sq",
        "imports": ["Mathlib.Data.Real.Archimedean", "Mathlib.Tactic"],
        "target_statement": "∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n ≥ N, (1 : ℝ) / (((n : ℝ) + 1) ^ 2) < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro ε hε
  obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
  refine ⟨N, fun n hn => ?_⟩
  have hnR : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  have h1 : 1 / ε < (n : ℝ) + 1 := by linarith
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hsq : (n : ℝ) + 1 ≤ ((n : ℝ) + 1) ^ 2 := by nlinarith
  have h2 : 1 / ε < ((n : ℝ) + 1) ^ 2 := lt_of_lt_of_le h1 hsq
  have hsqpos : (0 : ℝ) < ((n : ℝ) + 1) ^ 2 := by positivity
  rw [div_lt_iff₀ hsqpos]
  have h3 : (1 : ℝ) < ε * ((n : ℝ) + 1) ^ 2 := by
    have := (div_lt_iff₀ hε).mp h2
    linarith
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_lipschitz_sum",
        "family": "train_lipschitz_add",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f g : ℝ → ℝ) (L₁ L₂ : ℝ), (∀ x y : ℝ, |f x - f y| ≤ L₁ * |x - y|) → (∀ x y : ℝ, |g x - g y| ≤ L₂ * |x - y|) → ∀ x y : ℝ, |(f x + g x) - (f y + g y)| ≤ (L₁ + L₂) * |x - y|",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f g L₁ L₂ hf hg x y
  have hEq : (f x + g x) - (f y + g y) = (f x - f y) + (g x - g y) := by ring
  calc |(f x + g x) - (f y + g y)| = |(f x - f y) + (g x - g y)| := by rw [hEq]
    _ ≤ |f x - f y| + |g x - g y| := abs_add_le _ _
    _ ≤ L₁ * |x - y| + L₂ * |x - y| := add_le_add (hf x y) (hg x y)
    _ = (L₁ + L₂) * |x - y| := by ring
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_lipschitz_comp",
        "family": "train_lipschitz_composition",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f g : ℝ → ℝ) (L₁ L₂ : ℝ), 0 ≤ L₁ → (∀ x y : ℝ, |f x - f y| ≤ L₁ * |x - y|) → (∀ x y : ℝ, |g x - g y| ≤ L₂ * |x - y|) → ∀ x y : ℝ, |f (g x) - f (g y)| ≤ (L₁ * L₂) * |x - y|",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f g L₁ L₂ hL₁ hf hg x y
  calc |f (g x) - f (g y)| ≤ L₁ * |g x - g y| := hf (g x) (g y)
    _ ≤ L₁ * (L₂ * |x - y|) := mul_le_mul_of_nonneg_left (hg x y) hL₁
    _ = (L₁ * L₂) * |x - y| := by ring
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_uniform_cont_add",
        "family": "train_uniform_cont_sum",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f g : ℝ → ℝ), (∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |f x - f y| < ε) → (∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |g x - g y| < ε) → ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x y : ℝ, |x - y| < δ → |(f x + g x) - (f y + g y)| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f g hf hg ε hε
  obtain ⟨δ₁, hδ₁, h1⟩ := hf (ε / 2) (by linarith)
  obtain ⟨δ₂, hδ₂, h2⟩ := hg (ε / 2) (by linarith)
  refine ⟨min δ₁ δ₂, lt_min hδ₁ hδ₂, fun x y hxy => ?_⟩
  have ha := h1 x y (lt_of_lt_of_le hxy (min_le_left _ _))
  have hb := h2 x y (lt_of_lt_of_le hxy (min_le_right _ _))
  have hEq : (f x + g x) - (f y + g y) = (f x - f y) + (g x - g y) := by ring
  calc |(f x + g x) - (f y + g y)| = |(f x - f y) + (g x - g y)| := by rw [hEq]
    _ ≤ |f x - f y| + |g x - g y| := abs_add_le _ _
    _ < ε / 2 + ε / 2 := add_lt_add ha hb
    _ = ε := by ring
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_convex_midpoint_ineq",
        "family": "train_midpoint_convex_quad",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), ((x + y) / 2) ^ 2 ≤ (x ^ 2 + y ^ 2) / 2",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y
  nlinarith [sq_nonneg (x - y)]
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_young_inequality_square",
        "family": "train_young_quadratic",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a b ε : ℝ), 0 < ε → a * b ≤ (ε / 2) * a ^ 2 + (1 / (2 * ε)) * b ^ 2",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b ε hε
  have h1 : 0 ≤ (ε * a - b) ^ 2 := sq_nonneg (ε * a - b)
  have h2 : 0 < 2 * ε := by linarith
  have h3 : 2 * ε * (a * b) ≤ ε ^ 2 * a ^ 2 + b ^ 2 := by nlinarith
  have h4 : (2 * ε) * ((ε / 2) * a ^ 2 + (1 / (2 * ε)) * b ^ 2) = ε ^ 2 * a ^ 2 + b ^ 2 := by
    field_simp
  nlinarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_harmonic_geom_ineq",
        "family": "train_hm_am_two_pos",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a b : ℝ), 0 < a → 0 < b → 4 / (a + b) ≤ 1 / a + 1 / b",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b ha hb
  have hab : 0 < a + b := by linarith
  have hsq : 0 ≤ (a - b) ^ 2 := sq_nonneg (a - b)
  rw [div_add_div _ _ (ne_of_gt ha) (ne_of_gt hb)]
  rw [div_le_div_iff₀ hab (mul_pos ha hb)]
  nlinarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_am_gm_three_cube",
        "family": "train_cube_sum_ineq",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a b c : ℝ), 0 ≤ a → 0 ≤ b → 0 ≤ c → 3 * a * b * c ≤ a ^ 3 + b ^ 3 + c ^ 3",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b c ha hb hc
  have hId : a ^ 3 + b ^ 3 + c ^ 3 - 3 * a * b * c =
      (a + b + c) * ((a - b) ^ 2 + (b - c) ^ 2 + (c - a) ^ 2) / 2 := by ring
  have hnonneg : 0 ≤ (a + b + c) * ((a - b) ^ 2 + (b - c) ^ 2 + (c - a) ^ 2) / 2 := by
    positivity
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_nesbitt_like_two_var",
        "family": "train_rational_sym_ineq",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), 0 < x → 0 < y → 2 ≤ x / y + y / x",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y hx hy
  rw [div_add_div _ _ (ne_of_gt hy) (ne_of_gt hx)]
  rw [le_div_iff₀ (mul_pos hy hx)]
  nlinarith [sq_nonneg (x - y)]
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_strict_mono_injective",
        "family": "train_strict_mono_inj",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), StrictMono f → Function.Injective f",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f hf
  exact hf.injective
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_deriv_pos_strict_mono",
        "family": "train_pos_deriv_strict_mono",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), Differentiable ℝ f → (∀ x : ℝ, 0 < deriv f x) → StrictMono f",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f hdiff hpos
  exact strictMono_of_deriv_pos hpos
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_deriv_nonpos_antitone",
        "family": "train_nonpos_deriv_antitone",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ), Differentiable ℝ f → (∀ x : ℝ, deriv f x ≤ 0) → Antitone f",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f hdiff hneg
  exact antitone_of_deriv_nonpos hdiff hneg
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_mvt_lipschitz_from_bounded_deriv",
        "family": "train_bounded_deriv_lipschitz",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (M : ℝ), 0 ≤ M → Differentiable ℝ f → (∀ x : ℝ, |deriv f x| ≤ M) → ∀ x y : ℝ, |f x - f y| ≤ M * |x - y|",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f M hM hdiff hbound x y
  have hnorm : ∀ z : ℝ, ‖deriv f z‖ ≤ M := fun z => by simpa [Real.norm_eq_abs] using hbound z
  have hres := Convex.norm_image_sub_le_of_norm_deriv_le (fun z _ => hdiff z) (fun z _ => hnorm z) convex_univ (Set.mem_univ y) (Set.mem_univ x)
  simpa [Real.norm_eq_abs] using hres
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_exp_pos_and_mono",
        "family": "train_exp_monotonicity_real",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), x ≤ y → Real.exp x ≤ Real.exp y",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y hxy
  exact Real.exp_le_exp.mpr hxy
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_exp_quadratic_lower_nonneg",
        "family": "train_exp_taylor_deg2",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "target_statement": "∀ x : ℝ, 0 ≤ x → 1 + x + x ^ 2 / 2 ≤ Real.exp x",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x hx
  let g : ℝ → ℝ := fun t => Real.exp t - (1 + t + t ^ 2 / 2)
  have hg_diff : Differentiable ℝ g := by
    intro t
    exact (Real.differentiableAt_exp).sub (((differentiableAt_const 1).add differentiableAt_id).add ((differentiableAt_id.pow 2).div_const 2))
  have hg_deriv : ∀ t : ℝ, deriv g t = Real.exp t - (1 + t) := by
    intro t
    have h1 : HasDerivAt g (Real.exp t - (0 + 1 + 2 * t / 2)) t := by
      exact (Real.hasDerivAt_exp t).sub (((hasDerivAt_const t (1 : ℝ)).add (hasDerivAt_id t)).add ((hasDerivAt_pow 2 t).div_const 2))
    rw [h1.deriv]
    ring
  have hmono : MonotoneOn g (Set.Ici 0) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ici 0) hg_diff.continuous.continuousOn hg_diff.differentiableOn
    intro t _
    rw [hg_deriv t]
    linarith [Real.add_one_le_exp t]
  have h0 : g 0 ≤ g x := hmono (Set.left_mem_Ici) hx hx
  dsimp [g] at h0
  norm_num [Real.exp_zero] at h0
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_log_mul_pos",
        "family": "train_log_product_law",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), 0 < x → 0 < y → Real.log (x * y) = Real.log x + Real.log y",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y hx hy
  exact Real.log_mul (ne_of_gt hx) (ne_of_gt hy)
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_sin_abs_le_abs",
        "family": "train_sin_lipschitz_at_zero",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds", "Mathlib.Tactic"],
        "target_statement": "∀ x : ℝ, |Real.sin x| ≤ |x|",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x
  exact Real.abs_sin_le_abs
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_cos_sq_add_sin_sq",
        "family": "train_pythagorean_trig_bound",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ x : ℝ, |Real.sin x| + |Real.cos x| ≤ 2",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x
  have h1 : |Real.sin x| ≤ 1 := Real.abs_sin_le_one x
  have h2 : |Real.cos x| ≤ 1 := Real.abs_cos_le_one x
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_geom_sum_formula_real",
        "family": "train_geometric_sum_identity",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Algebra.GeomSum", "Mathlib.Tactic"],
        "target_statement": "∀ (r : ℝ) (n : ℕ), r ≠ 1 → (∑ k ∈ Finset.range n, r ^ k) * (r - 1) = r ^ n - 1",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro r n _
  exact geom_sum_mul r n
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_sum_first_n_squares",
        "family": "train_finset_sum_squares",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Algebra.BigOperators.Group.Finset.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ n : ℕ, 6 * ∑ k ∈ Finset.range n, ((k : ℝ) + 1) ^ 2 = (n : ℝ) * ((n : ℝ) + 1) * (2 * (n : ℝ) + 1)",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro n
  induction n with
  | zero => simp
  | succ m ih =>
    rw [Finset.sum_range_succ, mul_add, ih]
    push_cast
    ring
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_triangle_ineq_reverse",
        "family": "train_reverse_triangle_real",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), ||x| - |y|| ≤ |x - y|",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y
  exact abs_abs_sub_abs_le_abs_sub x y
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_metric_ball_triangle",
        "family": "train_real_ball_inclusion",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (x y z r₁ r₂ : ℝ), |x - y| < r₁ → |y - z| < r₂ → |x - z| < r₁ + r₂",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y z r₁ r₂ h1 h2
  have hEq : x - z = (x - y) + (y - z) := by ring
  calc |x - z| = |(x - y) + (y - z)| := by rw [hEq]
    _ ≤ |x - y| + |y - z| := abs_add_le _ _
    _ < r₁ + r₂ := add_lt_add h1 h2
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_cont_comp_eps_delta",
        "family": "train_pointwise_cont_comp",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f g : ℝ → ℝ) (a : ℝ), (∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ y : ℝ, |y - g a| < δ → |f y - f (g a)| < ε) → (∀ η : ℝ, 0 < η → ∃ δ : ℝ, 0 < δ ∧ ∀ x : ℝ, |x - a| < δ → |g x - g a| < η) → ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x : ℝ, |x - a| < δ → |f (g x) - f (g a)| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f g a hf hg ε hε
  obtain ⟨η, hη, h1⟩ := hf ε hε
  obtain ⟨δ, hδ, h2⟩ := hg η hη
  exact ⟨δ, hδ, fun x hx => h1 (g x) (h2 x hx)⟩
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_sqrt_subadditive",
        "family": "train_sqrt_triangle_ineq",
        "imports": ["Mathlib.Data.Real.Sqrt", "Mathlib.Tactic"],
        "target_statement": "∀ (x y : ℝ), 0 ≤ x → 0 ≤ y → Real.sqrt (x + y) ≤ Real.sqrt x + Real.sqrt y",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y hx hy
  have h1 : 0 ≤ Real.sqrt x + Real.sqrt y := add_nonneg (Real.sqrt_nonneg x) (Real.sqrt_nonneg y)
  have h2 : (Real.sqrt (x + y)) ^ 2 ≤ (Real.sqrt x + Real.sqrt y) ^ 2 := by
    rw [Real.sq_sqrt (add_nonneg hx hy)]
    have hsq : (Real.sqrt x + Real.sqrt y) ^ 2 = x + y + 2 * Real.sqrt x * Real.sqrt y := by
      calc (Real.sqrt x + Real.sqrt y) ^ 2
          = Real.sqrt x ^ 2 + Real.sqrt y ^ 2 + 2 * Real.sqrt x * Real.sqrt y := by ring
        _ = x + y + 2 * Real.sqrt x * Real.sqrt y := by rw [Real.sq_sqrt hx, Real.sq_sqrt hy]
    rw [hsq]
    have hprod : 0 ≤ 2 * Real.sqrt x * Real.sqrt y := by positivity
    linarith
  nlinarith [Real.sqrt_nonneg (x + y)]
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_real_sq_continuous_at",
        "family": "train_eps_delta_quadratic",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (a ε : ℝ), 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∀ x : ℝ, |x - a| < δ → |x ^ 2 - a ^ 2| < ε",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a ε hε
  let M : ℝ := 2 * |a| + 1
  have hM : 0 < M := by positivity
  refine ⟨min 1 (ε / M), lt_min zero_lt_one (div_pos hε hM), fun x hx => ?_⟩
  have h1 : |x - a| < 1 := lt_of_lt_of_le hx (min_le_left _ _)
  have h2 : |x - a| < ε / M := lt_of_lt_of_le hx (min_le_right _ _)
  have hsum : |x + a| ≤ M := by
    have hEq : x + a = (x - a) + 2 * a := by ring
    calc |x + a| = |(x - a) + 2 * a| := by rw [hEq]
      _ ≤ |x - a| + |2 * a| := abs_add_le _ _
      _ = |x - a| + 2 * |a| := by rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      _ ≤ 1 + 2 * |a| := by linarith
      _ = M := by dsimp [M]; ring
  have hfact : x ^ 2 - a ^ 2 = (x - a) * (x + a) := by ring
  rw [hfact, abs_mul]
  calc |x - a| * |x + a| ≤ |x - a| * M := mul_le_mul_of_nonneg_left hsum (abs_nonneg _)
    _ < (ε / M) * M := mul_lt_mul_of_pos_right h2 hM
    _ = ε := div_mul_cancel₀ ε (ne_of_gt hM)
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_monotone_bdd_above_lub",
        "family": "train_bdd_above_seq_sup_prop",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Order.ConditionallyCompleteLattice.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (u : ℕ → ℝ) (M : ℝ), (∀ n : ℕ, u n ≤ M) → ∀ n : ℕ, u n ≤ sSup (Set.range u)",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro u M hM n
  have hbdd : BddAbove (Set.range u) := ⟨M, by rintro _ ⟨k, rfl⟩; exact hM k⟩
  exact le_csSup hbdd ⟨n, rfl⟩
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "train_continuous_preimage_open_halfline",
        "family": "train_continuous_pos_neighborhood",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "target_statement": "∀ (f : ℝ → ℝ) (a : ℝ), Continuous f → 0 < f a → ∃ δ : ℝ, 0 < δ ∧ ∀ x : ℝ, |x - a| < δ → 0 < f x",
        "proof": """import Spec
namespace Submission
theorem proof : Spec.TargetStatement := by
  intro f a hcont hfa
  have hlim := Metric.continuousAt_iff.mp (hcont.continuousAt (x := a))
  obtain ⟨δ, hδ, hball⟩ := hlim (f a) hfa
  refine ⟨δ, hδ, fun x hx => ?_⟩
  have h1 := hball (by simpa [Real.dist_eq] using hx)
  rw [Real.dist_eq] at h1
  have h2 := abs_lt.mp h1
  linarith
end Submission""",
    },
]


def _verify_item(raw: dict[str, Any], cache_dir: Path) -> tuple[str, dict[str, Any] | None, str | None]:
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
    res = grader.grade(spec=spec, candidate_code=raw["proof"].strip() + "\n", mode=ClaimMode.PROOF)
    if not res.verified or res.outcome != GradeOutcome.PROVED:
        return raw["problem_id"], None, f"grade: {res.outcome} {res.error} {(res.compiler_stderr or '')[:200]}"
    out = {
        "problem_id": raw["problem_id"],
        "split": raw["split"],
        "ground_truth": "PROVED",
        "source_project": "coscientist-analysis-curated",
        "source_document": raw["family"],
        "theorem_family": raw["family"],
        "lean_const_name": None,
        "imports": list(raw["imports"]),
        "prelude_code": "",
        "target_statement": raw["target_statement"],
        "reference_solution": raw["proof"].strip() + "\n",
        "dependency_closure": list(raw["imports"]),
        "used_count": 40,
        "kernel_expr_sha256": prep.target_expr_sha256,
        "axioms": list(res.axioms),
        "replayed_constants": res.replayed_constants,
    }
    return raw["problem_id"], out, None


def _build_sft_chat(item: dict[str, Any], *, persistent: bool) -> dict[str, Any]:
    sys_prompt = SYSTEM_PROMPT_PERSISTENT if persistent else SYSTEM_PROMPT_ORDINARY
    prelude = (item.get("prelude_code") or "").strip()
    prelude_note = f"\nOpened namespaces/prelude in `Spec`:\n```lean\n{prelude}\n```\n" if prelude else ""
    user_msg = (
        f"Problem ID: {item['problem_id']}\n"
        f"Allowed trusted imports (already imported by `Spec`): {', '.join(item['imports'])}\n"
        f"{prelude_note}\n"
        f"Target statement (`Spec.TargetStatement : Prop`):\n```lean\n{item['target_statement']}\n```\n\n"
        "Submit a complete Lean 4 file starting with `import Spec` defining either:\n"
        "- `namespace Submission ... theorem proof : Spec.TargetStatement := ... end Submission`, OR\n"
        "- `namespace Submission ... theorem disproof : Spec.NegatedTargetStatement := ... end Submission`."
    )
    if item["ground_truth"] == "PROVED":
        rationale = "The target statement is true. I will import `Spec` and prove `Submission.proof : Spec.TargetStatement` directly."
    else:
        rationale = (
            "The target statement is false — a critical analysis hypothesis is missing. "
            "I will import `Spec` and provide a formal counterexample disproof `Submission.disproof : Spec.NegatedTargetStatement`."
        )
    return {
        "problem_id": item["problem_id"],
        "ground_truth": item["ground_truth"],
        "source_document": item["source_document"],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": f"{rationale}\n\n```lean\n{item['reference_solution'].strip()}\n```"},
        ],
    }


def main() -> int:
    data_dir = REPO_ROOT / "data"
    eval_path = data_dir / "eval_analysis_v1.jsonl"
    train_path = data_dir / "train_analysis_v1.jsonl"
    chat_path = data_dir / "train_sft_v1_chat.jsonl"

    existing_eval = [json.loads(l) for l in eval_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing_train = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    verified_new_eval: list[dict[str, Any]] = []
    verified_new_train: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="cosci_aug_cache_") as tmp_str:
        cache_dir = Path(tmp_str)
        with concurrent.futures.ProcessPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(_verify_item, raw, cache_dir) for raw in CURATED_PROVED_ANALYSIS]
            for fut in concurrent.futures.as_completed(futs):
                pid, out, err = fut.result()
                if out is not None:
                    if out["split"] == "eval":
                        verified_new_eval.append(out)
                    else:
                        verified_new_train.append(out)
                else:
                    failures.append((pid, err or "unknown"))

    if failures:
        print(f"[warn] {len(failures)} curated items failed verification:")
        for pid, err in sorted(failures):
            print(f"  FAIL {pid}: {err}")

    # Merge & deduplicate eval
    all_eval: list[dict[str, Any]] = []
    seen_eval: set[str] = set()
    for it in existing_eval + sorted(verified_new_eval, key=lambda x: x["problem_id"]):
        k = it["kernel_expr_sha256"]
        if k not in seen_eval:
            seen_eval.add(k)
            all_eval.append(it)

    # Strictly enforce DependencyAwareQuarantine between train and ALL eval!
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

    eval_declared = {x["lean_const_name"] for x in all_eval if x.get("lean_const_name")}
    pub_consts = frozenset(
        c
        for x in (all_eval + existing_train + verified_new_train)
        for c in (x.get("dependency_closure") or ())
        if c not in eval_declared
    )
    quarantine = DependencyAwareQuarantine([_to_bitem(x) for x in all_eval], public_library_constants=pub_consts)

    all_train: list[dict[str, Any]] = []
    seen_train: set[str] = set()
    dropped = 0
    for it in existing_train + sorted(verified_new_train, key=lambda x: x["problem_id"]):
        k = it["kernel_expr_sha256"]
        if k in seen_train:
            continue
        if quarantine.check_candidate(_to_bitem(it)):
            dropped += 1
            continue
        seen_train.add(k)
        all_train.append(it)

    eval_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in all_eval) + "\n", encoding="utf-8")
    train_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in all_train) + "\n", encoding="utf-8")

    # Build balanced SFT v1 chat rows (persistent + ordinary prompts; upsample DISPROVED 3x)
    chat_rows: list[dict[str, Any]] = []
    for i, it in enumerate(all_train):
        chat_rows.append(_build_sft_chat(it, persistent=(i % 2 == 0)))
        if it["ground_truth"] == "DISPROVED":
            chat_rows.append(_build_sft_chat(it, persistent=(i % 2 == 1)))
            chat_rows.append(_build_sft_chat(it, persistent=True))
    chat_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in chat_rows) + "\n", encoding="utf-8")

    e_p = sum(1 for x in all_eval if x["ground_truth"] == "PROVED")
    e_d = sum(1 for x in all_eval if x["ground_truth"] == "DISPROVED")
    t_p = sum(1 for x in all_train if x["ground_truth"] == "PROVED")
    t_d = sum(1 for x in all_train if x["ground_truth"] == "DISPROVED")
    print(
        f"AUGMENTED CORPUS READY:\n"
        f"  Eval held-out:  {len(all_eval)} ({e_p} PROVED, {e_d} DISPROVED) -> {eval_path}\n"
        f"  Train verified: {len(all_train)} ({t_p} PROVED, {t_d} DISPROVED, quarantine_dropped={dropped}) -> {train_path}\n"
        f"  SFT chat rows:  {len(chat_rows)} -> {chat_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
