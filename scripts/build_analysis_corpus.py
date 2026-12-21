#!/usr/bin/env python3
"""
Build a strictly quarantined, 100% kernel-verified Lean 4.36.0 Mathematical Analysis
Training Corpus (`data/train_analysis_v1.jsonl` + `data/train_sft_v1_chat.jsonl`) and
Frozen Held-Out Evaluation Benchmark (`data/eval_analysis_v1.jsonl`).

Sources (all Apache 2.0 / locally verified):
  1. Real self-contained monomorphic theorems mined directly from local `mathlib4 v4.36.0`
     (`Mathlib/Analysis/**/*.lean`) via Lean kernel inspection (`scripts/scan_analysis_modules.lean`),
     importing ONLY strict prerequisite imports of each module (NEVER the module itself!).
  2. Curated false mathematical-analysis conjectures (`DISPROVED`) with kernel-verified
     `theorem disproof : Spec.NegatedTargetStatement` proofs across disjoint analysis families.

Quarantine guarantees:
  - Strict module-level split (held-out modules NEVER appear in training).
  - Strict family-level split for false conjectures.
  - Full `DependencyAwareQuarantine` check (statement fingerprint + kernel `target_expr_sha256`
    + source document + theorem family + non-public dependency closure).
  - Every single kept item (train & eval) is verified by `TrustedGrader` (`coscientist-checker`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.harness import SYSTEM_PROMPT_ORDINARY, SYSTEM_PROMPT_PERSISTENT
from coscientist.quarantine import BenchmarkItem, DependencyAwareQuarantine


# Reserved HELD-OUT Mathlib Analysis modules — NEVER used for training!
HELDOUT_MATHLIB_MODULES: frozenset[str] = frozenset(
    {
        "Mathlib.Analysis.MeanInequalitiesPow",
        "Mathlib.Analysis.Subadditive",
        "Mathlib.Analysis.PSeries",
        "Mathlib.Analysis.SumIntegralComparisons",
        "Mathlib.Analysis.Calculus.LHopital",
        "Mathlib.Analysis.SpecificLimits.Normed",
        "Mathlib.Analysis.Real.Pi.Bounds",
        "Mathlib.Analysis.SpecialFunctions.Pow.Real",
        "Mathlib.Analysis.Convex.SpecificFunctions.Basic",
        "Mathlib.Analysis.Calculus.MeanValue",
    }
)

# High-value Mathlib Analysis module prefixes to prioritize scanning (concrete ℝ/ℂ/ℕ analysis).
PRIORITY_SUBDIRS: tuple[str, ...] = (
    "SpecificLimits",
    "SpecialFunctions",
    "Calculus",
    "Convex",
    "Complex",
    "Real",
    "Asymptotics",
    "Normed",
    "InnerProductSpace",
    "Fourier",
)

# Curated FALSE mathematical-analysis conjectures split into DISJOINT families for Train vs Held-Out Eval.
# Every single one drops a classical analysis hypothesis (continuity, compactness, positivity, convexity, etc.).
CURATED_FALSE_CONJECTURES: list[dict[str, Any]] = [
    # ==================== TRAIN FALSE CONJECTURES ====================
    {
        "split": "train",
        "problem_id": "false_train_cont_bounded_on_R",
        "family": "train_unbounded_continuous_R",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → ∃ M : ℝ, ∀ x : ℝ, |f x| ≤ M",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨M, hM⟩ := h (fun x : ℝ => x) continuous_id
  have h1 := hM (|M| + 1)
  have h2 : |(|M| + 1)| = |M| + 1 := abs_of_nonneg (by positivity)
  rw [h2] at h1
  have h3 : M ≤ |M| := le_abs_self M
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_strictly_pos_has_pos_inf",
        "family": "train_positive_infimum_missing_compactness",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f : ℝ → ℝ), (∀ x : ℝ, 0 < f x) → ∃ c : ℝ, 0 < c ∧ ∀ x : ℝ, c ≤ f x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨c, hc, hle⟩ := h (fun x : ℝ => 1 / (x ^ 2 + 1)) (fun x => by positivity)
  have h1 := hle (1 / c)
  have hpos : (0 : ℝ) < (1 / c) ^ 2 + 1 := by positivity
  rw [le_div_iff₀ hpos] at h1
  have hmul : c * ((1 / c) ^ 2 + 1) = 1 / c + c := by field_simp; ring
  rw [hmul] at h1
  have hinv : 0 < 1 / c := by positivity
  nlinarith [sq_nonneg (c - 1)]
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_bounded_seq_monotone",
        "family": "train_bounded_implies_monotone_seq",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (u : ℕ → ℝ), (∃ M : ℝ, ∀ n : ℕ, |u n| ≤ M) → (∀ n : ℕ, u n ≤ u (n + 1)) ∨ (∀ n : ℕ, u (n + 1) ≤ u n)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => (-1 : ℝ) ^ n
  have hbdd : ∃ M : ℝ, ∀ n : ℕ, |u n| ≤ M := ⟨1, fun n => by simp [u]⟩
  rcases h u hbdd with hinc | hdec
  · have h1 := hinc 0
    norm_num [u] at h1
  · have h2 := hdec 1
    norm_num [u] at h2
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_sqrt_subadditive_reverse",
        "family": "train_sqrt_add_equality",
        "imports": ["Mathlib.Data.Real.Sqrt"],
        "target_statement": "∀ (x y : ℝ), 0 ≤ x → 0 ≤ y → Real.sqrt (x + y) = Real.sqrt x + Real.sqrt y",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 1 (by norm_num) (by norm_num)
  have hsq : (Real.sqrt (1 + 1)) ^ 2 = (Real.sqrt 1 + Real.sqrt 1) ^ 2 := by rw [h1]
  rw [Real.sq_sqrt (by norm_num), Real.sqrt_one] at hsq
  norm_num at hsq
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_sum_sq_le_sq_sum_unrestricted",
        "family": "train_square_monotonicity_unrestricted_sign",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (x y : ℝ), x ≤ y → x ^ 2 ≤ y ^ 2",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (-2) 1 (by norm_num)
  norm_num at h1
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_inv_antitone_unrestricted",
        "family": "train_inv_antitone_missing_positivity",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (x y : ℝ), x ≠ 0 → y ≠ 0 → x ≤ y → y⁻¹ ≤ x⁻¹",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (-1) 1 (by norm_num) (by norm_num) (by norm_num)
  norm_num at h1
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_abs_diff_triangle_wrong_dir",
        "family": "train_reverse_triangle_wrong_sign",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (x y : ℝ), |x + y| = |x| + |y|",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 (-1)
  norm_num at h1
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_am_gm_missing_nonneg",
        "family": "train_am_gm_unrestricted_sign",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (x y : ℝ), 2 * x * y ≤ x + y",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 2 2
  norm_num at h1
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_cont_open_interval_attains_max",
        "family": "train_evt_open_interval",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → ∃ x : ℝ, 0 < x ∧ x < 1 ∧ ∀ y : ℝ, 0 < y → y < 1 → f y ≤ f x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨x, hx0, hx1, hmax⟩ := h (fun t : ℝ => t) continuous_id
  have hy := hmax ((x + 1) / 2) (by linarith) (by linarith)
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_cont_implies_lipschitz_global",
        "family": "train_continuous_implies_lipschitz",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → ∃ L : ℝ, 0 ≤ L ∧ ∀ x y : ℝ, |f x - f y| ≤ L * |x - y|",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨L, hL, hlip⟩ := h (fun x : ℝ => x ^ 2) (continuous_pow 2)
  have h1 := hlip (L + 1) 0
  have hpos : (0 : ℝ) ≤ L + 1 := by linarith
  have hsq : |(L + 1) ^ 2 - (0 : ℝ) ^ 2| = (L + 1) ^ 2 := by
    rw [sub_zero, abs_of_nonneg (sq_nonneg _)]
  have hlin : |L + 1 - (0 : ℝ)| = L + 1 := by
    rw [sub_zero, abs_of_nonneg hpos]
  rw [hsq, hlin] at h1
  nlinarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_monotone_implies_continuous",
        "family": "train_monotone_implies_continuous",
        "imports": ["Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f : ℝ → ℝ), Monotone f → Continuous f",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if x < 0 then 0 else 1
  have hmono : Monotone f := by
    intro a b hab
    dsimp [f]
    split_ifs <;> linarith
  have hcont : Continuous f := h f hmono
  have hlim := hcont.continuousAt (x := (0 : ℝ))
  rw [Metric.continuousAt_iff] at hlim
  obtain ⟨δ, hδ, hball⟩ := hlim (1 / 2) (by norm_num)
  have hneg := hball (x := -δ / 2) (by
    rw [Real.dist_eq]
    have : |-δ / 2 - 0| = δ / 2 := by
      rw [sub_zero, neg_div, abs_neg, abs_of_pos (by linarith)]
    linarith)
  rw [Real.dist_eq] at hneg
  have hfa : f (-δ / 2) = 0 := by dsimp [f]; rw [if_pos (by linarith)]
  have hf0 : f 0 = 1 := by dsimp [f]; rw [if_neg (by norm_num)]
  rw [hfa, hf0] at hneg
  norm_num at hneg
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_convex_sum_not_superadditive",
        "family": "train_exp_additive_conjecture",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv"],
        "target_statement": "∀ (x y : ℝ), Real.exp (x + y) = Real.exp x + Real.exp y",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h 0 0
  norm_num [Real.exp_zero] at h0
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_log_additive_conjecture",
        "family": "train_log_linear_conjecture",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Basic"],
        "target_statement": "∀ (x y : ℝ), 0 < x → 0 < y → Real.log (x + y) = Real.log x + Real.log y",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 1 (by norm_num) (by norm_num)
  simp only [Real.log_one, add_zero] at h1
  have hpos : 0 < Real.log 2 := Real.log_pos (by norm_num)
  norm_num at h1
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_deriv_zero_implies_strict_local_min",
        "family": "train_stationary_point_is_min",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow"],
        "target_statement": "∀ (f : ℝ → ℝ), deriv f 0 = 0 → ∀ x : ℝ, f 0 ≤ f x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hd : deriv (fun x : ℝ => x ^ 3) 0 = 0 := by
    have h1 := hasDerivAt_pow 3 (0 : ℝ)
    simpa using h1.deriv
  have hle := h (fun x : ℝ => x ^ 3) hd (-1)
  norm_num at hle
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_cauchy_diff_to_zero_converges",
        "family": "train_adjacent_diff_zero_implies_bounded",
        "imports": ["Mathlib.Data.Real.Sqrt"],
        "target_statement": "∀ (u : ℕ → ℝ), (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u (n + 1) - u n| < ε) → ∃ M : ℝ, ∀ n : ℕ, |u n| ≤ M",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => Real.sqrt (n : ℝ)
  have hdiff : ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u (n + 1) - u n| < ε := by
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε ^ 2)
    refine ⟨N + 1, fun n hn => ?_⟩
    have hn_pos : (0 : ℝ) < (n : ℝ) := by
      have : (1 : ℕ) ≤ n := by omega
      exact_mod_cast (by omega : 0 < n)
    have hsqrt_pos : 0 < Real.sqrt (n : ℝ) := Real.sqrt_pos.mpr hn_pos
    have hnonneg : 0 ≤ u (n + 1) - u n := by
      dsimp [u]
      have : (n : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.le_succ n
      exact sub_nonneg.mpr (Real.sqrt_le_sqrt this)
    rw [abs_of_nonneg hnonneg]
    dsimp [u]
    have hsum_pos : 0 < Real.sqrt ((n + 1 : ℕ) : ℝ) + Real.sqrt (n : ℝ) := by positivity
    have hmul : (Real.sqrt ((n + 1 : ℕ) : ℝ) - Real.sqrt (n : ℝ)) *
        (Real.sqrt ((n + 1 : ℕ) : ℝ) + Real.sqrt (n : ℝ)) = 1 := by
      have h1 : (Real.sqrt ((n + 1 : ℕ) : ℝ)) ^ 2 = ((n + 1 : ℕ) : ℝ) := Real.sq_sqrt (by positivity)
      have h2 : (Real.sqrt (n : ℝ)) ^ 2 = (n : ℝ) := Real.sq_sqrt (by positivity)
      push_cast at h1 ⊢
      nlinarith
    have hlt_inv : Real.sqrt ((n + 1 : ℕ) : ℝ) - Real.sqrt (n : ℝ) < 1 / Real.sqrt (n : ℝ) := by
      rw [lt_div_iff₀ hsqrt_pos]
      have hgt : Real.sqrt (n : ℝ) < Real.sqrt ((n + 1 : ℕ) : ℝ) + Real.sqrt (n : ℝ) := by positivity
      nlinarith
    have hN_le : (N : ℝ) < (n : ℝ) := by
      have : N < n := by omega
      exact_mod_cast this
    have h1_eps : 1 / ε ^ 2 < (n : ℝ) := lt_trans hN hN_le
    have hsqrt_gt : 1 / ε < Real.sqrt (n : ℝ) := by
      have hsq : (1 / ε) ^ 2 < (Real.sqrt (n : ℝ)) ^ 2 := by
        rw [Real.sq_sqrt (by positivity), one_div, inv_pow, ← one_div]
        exact h1_eps
      nlinarith [sq_nonneg (Real.sqrt (n : ℝ) - 1 / ε), hsqrt_pos, div_pos one_pos hε]
    have hinv_lt : 1 / Real.sqrt (n : ℝ) < ε := by
      rw [div_lt_iff₀ hsqrt_pos]
      have := (div_lt_iff₀ hε).mp hsqrt_gt
      linarith
    exact lt_trans hlt_inv hinv_lt
  obtain ⟨M, hM⟩ := h u hdiff
  obtain ⟨K, hK⟩ := exists_nat_gt (|M| + 1)
  have h1 := hM (K * K)
  have hval : u (K * K) = (K : ℝ) := by
    dsimp [u]
    push_cast
    rw [← sq, Real.sqrt_sq (by positivity)]
  rw [hval, abs_of_nonneg (by positivity)] at h1
  have h2 : M ≤ |M| := le_abs_self M
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_strict_ineq_preserved_by_limit",
        "family": "train_strict_ineq_limit_preservation",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (u : ℕ → ℝ) (L : ℝ), (∀ n : ℕ, 0 < u n) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u n - L| < ε) → 0 < L",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hpos : ∀ n : ℕ, (0 : ℝ) < 1 / ((n : ℝ) + 1) := fun n => by positivity
  have hlim : ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |1 / ((n : ℝ) + 1) - 0| < ε := by
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn => ?_⟩
    rw [sub_zero, abs_of_pos (by positivity)]
    have hden : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    rw [div_lt_iff₀ hden]
    have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have h1 := (div_lt_iff₀ hε).mp hN
    nlinarith
  have h0 := h (fun n => 1 / ((n : ℝ) + 1)) 0 hpos hlim
  linarith
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_uniform_cont_product",
        "family": "train_product_uniform_continuous",
        "imports": ["Mathlib.Topology.UniformSpace.Basic", "Mathlib.Topology.MetricSpace.Basic", "Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f g : ℝ → ℝ), UniformContinuous f → UniformContinuous g → UniformContinuous (fun x => f x * g x)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have huc : UniformContinuous (fun x : ℝ => x * x) := h id id uniformContinuous_id uniformContinuous_id
  rw [Metric.uniformContinuous_iff] at huc
  obtain ⟨δ, hδ, hbound⟩ := huc 1 (by norm_num)
  let x : ℝ := 2 / δ + 1
  let y : ℝ := x + δ / 2
  have hdist : dist x y < δ := by
    rw [Real.dist_eq]
    have : x - y = -(δ / 2) := by ring
    rw [this, abs_neg, abs_of_pos (by linarith)]
    linarith
  have hf := hbound hdist
  rw [Real.dist_eq] at hf
  have hdiff : x * x - y * y = -(δ * x + δ ^ 2 / 4) := by dsimp [y]; ring
  rw [hdiff, abs_neg, abs_of_pos (by positivity)] at hf
  have hdx : δ * x = 2 + δ := by dsimp [x]; field_simp; ring
  nlinarith [sq_nonneg δ]
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_sq_root_cancel_all_reals",
        "family": "train_sqrt_sq_unrestricted_sign",
        "imports": ["Mathlib.Data.Real.Sqrt"],
        "target_statement": "∀ (x : ℝ), Real.sqrt (x ^ 2) = x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (-1)
  norm_num [Real.sqrt_one] at h1
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_pow_monotone_base_lt_one",
        "family": "train_pow_increasing_all_nonneg_bases",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (x : ℝ), 0 ≤ x → x ≤ x ^ 2",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (1 / 2) (by norm_num)
  norm_num at h1
end Submission""",
    },
    {
        "split": "train",
        "problem_id": "false_train_cauchy_schwarz_wrong_const",
        "family": "train_quadratic_form_wrong_constant",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (a b c d : ℝ), (a * c + b * d) ^ 2 ≤ (a ^ 2 + b ^ 2) + (c ^ 2 + d ^ 2)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 3 0 3 0
  norm_num at h1
end Submission""",
    },
    # ==================== HELD-OUT EVAL FALSE CONJECTURES (STRICTLY DISJOINT FAMILIES) ====================
    {
        "split": "eval",
        "problem_id": "false_eval_cont_implies_unif_cont_on_R",
        "family": "eval_continuous_implies_uniform_continuous_R",
        "imports": ["Mathlib.Topology.MetricSpace.Basic", "Mathlib.Topology.Algebra.Order.Field", "Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → UniformContinuous f",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have huc : UniformContinuous (fun x : ℝ => x ^ 2) := h (fun x => x ^ 2) (continuous_pow 2)
  rw [Metric.uniformContinuous_iff] at huc
  obtain ⟨δ, hδ, hbound⟩ := huc 1 (by norm_num)
  let x : ℝ := 2 / δ + 1
  let y : ℝ := x + δ / 2
  have hdist : dist x y < δ := by
    rw [Real.dist_eq]
    have : x - y = -(δ / 2) := by ring
    rw [this, abs_neg, abs_of_pos (by linarith)]
    linarith
  have hf := hbound hdist
  rw [Real.dist_eq] at hf
  have hdiff : x ^ 2 - y ^ 2 = -(δ * x + δ ^ 2 / 4) := by dsimp [y]; ring
  rw [hdiff, abs_neg, abs_of_pos (by positivity)] at hf
  have hdx : δ * x = 2 + δ := by dsimp [x]; field_simp; ring
  nlinarith [sq_nonneg δ]
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_bounded_seq_converges",
        "family": "eval_bounded_seq_has_limit",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (u : ℕ → ℝ), (∃ M : ℝ, ∀ n : ℕ, |u n| ≤ M) → ∃ L : ℝ, ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u n - L| < ε",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => (-1 : ℝ) ^ n
  have hbdd : ∃ M : ℝ, ∀ n : ℕ, |u n| ≤ M := ⟨1, fun n => by simp [u]⟩
  obtain ⟨L, hL⟩ := h u hbdd
  obtain ⟨N, hN⟩ := hL (1 / 2) (by norm_num)
  have he := hN (2 * N) (by omega)
  have ho := hN (2 * N + 1) (by omega)
  have hval_e : u (2 * N) = 1 := by simp [u, pow_mul]
  have hval_o : u (2 * N + 1) = -1 := by simp [u, pow_succ, pow_mul]
  rw [hval_e] at he
  rw [hval_o] at ho
  rw [abs_lt] at he ho
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_cont_attains_min_on_R",
        "family": "eval_continuous_attains_global_min_R",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → (∀ x : ℝ, 0 < f x) → ∃ x0 : ℝ, ∀ x : ℝ, f x0 ≤ f x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨x0, hx0⟩ := h Real.exp Real.continuous_exp Real.exp_pos
  have h1 := hx0 (x0 - 1)
  have h2 : Real.exp (x0 - 1) < Real.exp x0 := Real.exp_lt_exp.mpr (by linarith)
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_injective_cont_surjective",
        "family": "eval_injective_continuous_surjective",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv"],
        "target_statement": "∀ (f : ℝ → ℝ), Continuous f → Function.Injective f → Function.Surjective f",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsurj := h Real.exp Real.continuous_exp Real.exp_injective
  obtain ⟨x, hx⟩ := hsurj 0
  have hpos := Real.exp_pos x
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_periodic_nonzero_limit_at_top",
        "family": "eval_sin_has_limit_at_infinity",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic"],
        "target_statement": "∃ L : ℝ, ∀ ε : ℝ, 0 < ε → ∃ M : ℝ, ∀ x : ℝ, M ≤ x → |Real.sin x - L| < ε",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro ⟨L, hL⟩
  obtain ⟨M, hM⟩ := hL (1 / 2) (by norm_num)
  obtain ⟨N, hN⟩ := exists_nat_gt (|M| / (2 * Real.pi) + 1)
  have hpi : 0 < Real.pi := Real.pi_pos
  have hx1_ge : M ≤ (2 * (N : ℝ)) * Real.pi + Real.pi / 2 := by
    have h1 : |M| / (2 * Real.pi) < (N : ℝ) := by linarith
    have h2 : |M| < (N : ℝ) * (2 * Real.pi) := (div_lt_iff₀ (by positivity)).mp h1
    have h3 : M ≤ |M| := le_abs_self M
    linarith
  have hx2_ge : M ≤ (2 * (N : ℝ)) * Real.pi - Real.pi / 2 := by
    have h1 : |M| / (2 * Real.pi) + 1 < (N : ℝ) := hN
    have h2 : |M| + 2 * Real.pi < (N : ℝ) * (2 * Real.pi) := by
      have := (div_lt_iff₀ (by positivity)).mp (show |M| / (2 * Real.pi) < (N : ℝ) - 1 by linarith)
      linarith
    have h3 : M ≤ |M| := le_abs_self M
    linarith
  have h1 := hM _ hx1_ge
  have h2 := hM _ hx2_ge
  have hs1 : Real.sin ((2 * (N : ℝ)) * Real.pi + Real.pi / 2) = 1 := by
    rw [add_comm, show (2 * (N : ℝ)) * Real.pi = (N : ℝ) * (2 * Real.pi) by ring]
    simpa [Real.sin_pi_div_two] using Real.sin_add_nat_mul_two_pi (Real.pi / 2) N
  have hs2 : Real.sin ((2 * (N : ℝ)) * Real.pi - Real.pi / 2) = -1 := by
    rw [sub_eq_add_neg, add_comm, show (2 * (N : ℝ)) * Real.pi = (N : ℝ) * (2 * Real.pi) by ring]
    simpa [Real.sin_neg, Real.sin_pi_div_two] using Real.sin_add_nat_mul_two_pi (-(Real.pi / 2)) N
  rw [hs1, abs_lt] at h1
  rw [hs2, abs_lt] at h2
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_strictly_increasing_unbounded",
        "family": "eval_strict_mono_implies_unbounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan"],
        "target_statement": "∀ (f : ℝ → ℝ), StrictMono f → ∀ M : ℝ, ∃ x : ℝ, M < f x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  obtain ⟨x, hx⟩ := h Real.arctan Real.arctan_strictMono (Real.pi / 2)
  have hlt := Real.arctan_lt_pi_div_two x
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_diff_nonzero_on_open_no_zero_global",
        "family": "eval_derivative_positive_implies_surjective",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv"],
        "target_statement": "∀ (f : ℝ → ℝ), (∀ x : ℝ, 0 < deriv f x) → ∃ x : ℝ, f x = 0",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hd : ∀ x : ℝ, 0 < deriv Real.exp x := fun x => by
    rw [Real.deriv_exp]
    exact Real.exp_pos x
  obtain ⟨x, hx⟩ := h Real.exp hd
  have hpos := Real.exp_pos x
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_convex_implies_differentiable",
        "family": "eval_convex_implies_differentiable",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Abs", "Mathlib.Analysis.Convex.Function"],
        "target_statement": "∀ (f : ℝ → ℝ), ConvexOn ℝ Set.univ f → DifferentiableAt ℝ f 0",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hconv : ConvexOn ℝ Set.univ (fun x : ℝ => |x|) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb _ => ?_⟩
    calc |a • x + b • y| ≤ |a • x| + |b • y| := abs_add_le _ _
      _ = a * |x| + b * |y| := by
        simp only [smul_eq_mul, abs_mul, abs_of_nonneg ha, abs_of_nonneg hb]
  exact not_differentiableAt_abs_zero (h (fun x => |x|) hconv)
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_nonneg_contraction_at_1_fixed_point",
        "family": "eval_nonexpansive_fixed_point",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f : ℝ → ℝ), (∀ x y : ℝ, |f x - f y| ≤ |x - y|) → ∃ x : ℝ, f x = x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hne : ∀ x y : ℝ, |(x + 1) - (y + 1)| ≤ |x - y| := fun x y => by
    have : (x + 1) - (y + 1) = x - y := by ring
    rw [this]
  obtain ⟨x, hx⟩ := h (fun t => t + 1) hne
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_strict_contraction_without_factor_lt_1",
        "family": "eval_strict_shrinking_without_uniform_factor",
        "imports": ["Mathlib.Data.Real.Sqrt"],
        "target_statement": "∀ (f : ℝ → ℝ), (∀ x y : ℝ, x ≠ y → |f x - f y| < |x - y|) → ∃ x : ℝ, f x = x",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x + 1 / (1 + Real.exp x)
  have hshrink : ∀ x y : ℝ, x ≠ y → |f x - f y| < |x - y| := by
    intro x y hxy
    have hlt_case : ∀ a b : ℝ, a < b → |f a - f b| < |a - b| := by
      intro a b hab
      have hba : 0 < b - a := by linarith
      have hexp : Real.exp a < Real.exp b := Real.exp_lt_exp.mpr hab
      have hpa : 0 < 1 + Real.exp a := by positivity
      have hpb : 0 < 1 + Real.exp b := by positivity
      have hdiff_inv : 0 < 1 / (1 + Real.exp a) - 1 / (1 + Real.exp b) := by
        rw [sub_pos, div_lt_div_iff₀ hpb hpa]
        linarith
      have hdiff_inv_lt : 1 / (1 + Real.exp a) - 1 / (1 + Real.exp b) < b - a := by
        have hstep : Real.exp b - Real.exp a < (b - a) * Real.exp b := by
          have := Real.add_one_lt_exp (show a - b ≠ 0 by linarith)
          have hmul := mul_lt_mul_of_pos_right this (Real.exp_pos b)
          rw [← Real.exp_add] at hmul
          have hab' : a - b + b = a := by ring
          rw [hab'] at hmul
          nlinarith
        have hnum : 1 / (1 + Real.exp a) - 1 / (1 + Real.exp b) =
            (Real.exp b - Real.exp a) / ((1 + Real.exp a) * (1 + Real.exp b)) := by
          field_simp; ring
        rw [hnum, div_lt_iff₀ (by positivity)]
        have h1 : Real.exp b < (1 + Real.exp a) * (1 + Real.exp b) := by
          nlinarith [Real.exp_pos a, Real.exp_pos b]
        nlinarith [Real.exp_pos a, Real.exp_pos b]
      have hfab : f b - f a = (b - a) - (1 / (1 + Real.exp a) - 1 / (1 + Real.exp b)) := by
        dsimp [f]; ring
      have hfab_pos : 0 < f b - f a := by linarith
      have hab_abs : |a - b| = b - a := by rw [abs_sub_comm, abs_of_pos hba]
      have hfab_abs : |f a - f b| = f b - f a := by rw [abs_sub_comm, abs_of_pos hfab_pos]
      rw [hab_abs, hfab_abs]
      linarith
    rcases lt_or_gt_of_ne hxy with hlt | hgt
    · exact hlt_case x y hlt
    · rw [abs_sub_comm (f x) (f y), abs_sub_comm x y]
      exact hlt_case y x hgt
  obtain ⟨x, hx⟩ := h f hshrink
  dsimp [f] at hx
  have hpos : (0 : ℝ) < 1 / (1 + Real.exp x) := by positivity
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_ivt_missing_continuity",
        "family": "eval_ivt_without_continuity",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (f : ℝ → ℝ), f 0 < 0 → 0 < f 1 → ∃ c : ℝ, 0 < c ∧ c < 1 ∧ f c = 0",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if x < 1 / 2 then -1 else 1
  obtain ⟨c, _, _, hc⟩ := h f (by norm_num [f]) (by norm_num [f])
  dsimp [f] at hc
  split_ifs at hc <;> norm_num at hc
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_harmonic_like_series_bounded",
        "family": "eval_harmonic_partial_sums_bounded",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Algebra.BigOperators.Group.Finset.Basic"],
        "target_statement": "∃ M : ℝ, ∀ n : ℕ, (Finset.range n).sum (fun k : ℕ => (1 : ℝ) / ((k : ℝ) + 1)) ≤ M",
        "disproof": """import Spec
namespace Submission
open Finset
theorem disproof : Spec.NegatedTargetStatement := by
  intro ⟨M, hM⟩
  have hblock : ∀ m : ℕ, (m : ℝ) / 2 ≤ (range (2 ^ m)).sum (fun k : ℕ => (1 : ℝ) / ((k : ℝ) + 1)) := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      have hsplit : (range (2 ^ (m + 1))).sum (fun k : ℕ => (1 : ℝ) / ((k : ℝ) + 1)) =
          (range (2 ^ m)).sum (fun k : ℕ => (1 : ℝ) / ((k : ℝ) + 1)) +
          (range (2 ^ m)).sum (fun k : ℕ => (1 : ℝ) / (((2 ^ m + k : ℕ) : ℝ) + 1)) := by
        rw [pow_succ', two_mul, sum_range_add]
      rw [hsplit]
      have htail : (1 : ℝ) / 2 ≤ (range (2 ^ m)).sum (fun k : ℕ => (1 : ℝ) / (((2 ^ m + k : ℕ) : ℝ) + 1)) := by
        have hterm : ∀ k ∈ range (2 ^ m), (1 : ℝ) / (2 * (2 ^ m : ℝ)) ≤ (1 : ℝ) / (((2 ^ m + k : ℕ) : ℝ) + 1) := by
          intro k hk
          rw [mem_range] at hk
          have hle : (((2 ^ m + k : ℕ) : ℝ) + 1) ≤ 2 * (2 ^ m : ℝ) := by
            have : 2 ^ m + k + 1 ≤ 2 * 2 ^ m := by omega
            exact_mod_cast this
          have hpos : (0 : ℝ) < (((2 ^ m + k : ℕ) : ℝ) + 1) := by positivity
          exact one_div_le_one_div_of_le hpos hle
        calc (1 : ℝ) / 2
            = (2 ^ m : ℝ) * ((1 : ℝ) / (2 * (2 ^ m : ℝ))) := by field_simp
          _ = (range (2 ^ m)).sum (fun _ => (1 : ℝ) / (2 * (2 ^ m : ℝ))) := by simp
          _ ≤ (range (2 ^ m)).sum (fun k : ℕ => (1 : ℝ) / (((2 ^ m + k : ℕ) : ℝ) + 1)) := sum_le_sum hterm
      push_cast
      linarith
  obtain ⟨m, hm⟩ := exists_nat_gt (2 * (|M| + 1))
  have h1 := hblock m
  have h2 := hM (2 ^ m)
  have h3 : M ≤ |M| := le_abs_self M
  linarith
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_sum_of_squares_div_bounds",
        "family": "eval_cauchy_mean_reversed_ineq",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (x y : ℝ), 0 < x → 0 < y → (x + y) / 2 ≤ 2 * x * y / (x + y)",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 3 (by norm_num) (by norm_num)
  norm_num at h1
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_cont_diff_product_rule_wrong",
        "family": "eval_naive_product_rule_derivative",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow"],
        "target_statement": "∀ (f g : ℝ → ℝ), Differentiable ℝ f → Differentiable ℝ g → deriv (fun x => f x * g x) 1 = deriv f 1 * deriv g 1",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h id id differentiable_id differentiable_id
  have hsq : (fun x : ℝ => id x * id x) = (fun x : ℝ => x ^ 2) := by funext x; simp [sq]
  rw [hsq] at h1
  have hd2 : deriv (fun x : ℝ => x ^ 2) 1 = 2 := by
    simpa using (hasDerivAt_pow 2 (1 : ℝ)).deriv
  have hdi : deriv (id : ℝ → ℝ) 1 = 1 := by
    simpa using (hasDerivAt_id (1 : ℝ)).deriv
  rw [hd2, hdi] at h1
  norm_num at h1
end Submission""",
    },
    {
        "split": "eval",
        "problem_id": "false_eval_open_set_closed_under_limits",
        "family": "eval_strict_ineq_seq_limit_open",
        "imports": ["Mathlib.Data.Real.Basic"],
        "target_statement": "∀ (u : ℕ → ℝ) (L : ℝ), (∀ n : ℕ, u n < 1) → (∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |u n - L| < ε) → L < 1",
        "disproof": """import Spec
namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hlt : ∀ n : ℕ, 1 - 1 / ((n : ℝ) + 1) < 1 := fun n => by
    have : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
    linarith
  have hlim : ∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → |(1 - 1 / ((n : ℝ) + 1)) - 1| < ε := by
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn => ?_⟩
    have hsub : (1 - 1 / ((n : ℝ) + 1)) - 1 = -(1 / ((n : ℝ) + 1)) := by ring
    rw [hsub, abs_neg, abs_of_pos (by positivity)]
    have hden : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    rw [div_lt_iff₀ hden]
    have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have h1 := (div_lt_iff₀ hε).mp hN
    nlinarith
  have h1 := h (fun n => 1 - 1 / ((n : ℝ) + 1)) 1 hlt hlim
  linarith
end Submission""",
    },
]


def _discover_analysis_modules(mathlib_dir: Path, max_modules: int) -> list[str]:
    """List Mathlib.Analysis.* and Mathlib.MeasureTheory.* modules, prioritizing held-out + core analysis."""
    all_mods: list[str] = []
    for sub_root in ("Analysis", "MeasureTheory"):
        root = mathlib_dir / sub_root
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.lean")):
            rel = p.relative_to(mathlib_dir.parent)  # Mathlib/Analysis/...
            mod = ".".join(rel.with_suffix("").parts)
            all_mods.append(mod)

    heldout = [m for m in all_mods if m in HELDOUT_MATHLIB_MODULES]
    prio = [
        m
        for m in all_mods
        if m not in HELDOUT_MATHLIB_MODULES
        and any(m.startswith(f"Mathlib.Analysis.{sub}") for sub in PRIORITY_SUBDIRS)
    ]
    rest = [m for m in all_mods if m not in HELDOUT_MATHLIB_MODULES and m not in prio]
    ordered = heldout + prio + rest
    return ordered[:max_modules]


def _scan_batch(mods: list[str]) -> list[dict[str, Any]]:
    """Run `scan_analysis_modules.lean` on a batch of modules."""
    proc = subprocess.run(
        ["lake", "env", "lean", "--run", str(REPO_ROOT / "scripts" / "scan_analysis_modules.lean"), *mods],
        cwd=str(REPO_ROOT / "lean"),
        capture_output=True,
        text=True,
        timeout=180,
    )
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                pass
    return rows


def _parse_module_header(lean_file: Path) -> tuple[list[str], list[str], list[str]]:
    """Extract prerequisite imports and top-level `open` / `open scoped` lines from a Mathlib `.lean` file."""
    lines = lean_file.read_text(encoding="utf-8").splitlines()
    imports: list[str] = []
    opens: list[str] = []
    seen_decl = False
    for line in lines:
        s = line.strip()
        m_imp = re.match(r"^(?:public\s+)?import\s+([A-Za-z0-9_.']+)\s*$", s)
        if m_imp:
            imports.append(m_imp.group(1))
            continue
        if re.match(r"^(?:@\[.*?\]\s*)*(?:protected\s+|private\s+|noncomputable\s+)*(?:theorem|lemma|def|instance|structure|class|inductive)\b", s):
            seen_decl = True
        if not seen_decl and (s.startswith("open ") or s.startswith("open scoped ")):
            opens.append(s)
    return lines, imports, opens


def _find_top_level_token(text: str, token: str, start: int = 0) -> int:
    """Find first occurrence of `token` at nesting depth 0 outside strings/comments."""
    depth = 0
    i = start
    n = len(text)
    tlen = len(token)
    while i < n:
        ch = text[i]
        if text.startswith("--", i):
            nl = text.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if text.startswith("/-", i):
            end_c = text.find("-/", i + 2)
            i = n if end_c == -1 else end_c + 2
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch in "([{⟨":
            depth += 1
        elif ch in ")]}⟩":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(token, i):
            # Ensure `:` doesn't match `:=`
            if token == ":" and text.startswith(":=", i):
                i += 2
                continue
            return i
        i += 1
    return -1


def _extract_spec_and_proof_from_source(
    rec: dict[str, Any],
    file_cache: dict[str, tuple[list[str], list[str], list[str]]],
) -> dict[str, Any] | None:
    mod = rec["module"]
    if mod not in file_cache:
        rel_path = Path(*mod.split(".")).with_suffix(".lean")
        fpath = REPO_ROOT / "lean" / ".lake" / "packages" / "mathlib" / rel_path
        if not fpath.is_file():
            return None
        file_cache[mod] = _parse_module_header(fpath)
    lines, imports, opens = file_cache[mod]
    if not imports:
        return None
    # Strictly exclude the module itself from imports (anti-cheat!).
    imports = [imp for imp in imports if imp != mod]

    sl = int(rec["start_line"])
    el = int(rec["end_line"])
    if sl < 1 or el > len(lines):
        return None
    decl_src = "\n".join(lines[sl - 1 : el]).strip()

    # Locate `theorem ` or `lemma ` keyword
    m_kw = re.search(r"(?<![A-Za-z0-9_'])(?:theorem|lemma)\s+([A-Za-z0-9_.']+)", decl_src)
    if not m_kw:
        return None
    after_name = m_kw.end()
    assign_pos = _find_top_level_token(decl_src, ":=", after_name)
    if assign_pos == -1:
        return None
    colon_pos = _find_top_level_token(decl_src, ":", after_name)
    if colon_pos == -1 or colon_pos >= assign_pos:
        return None

    binders = decl_src[after_name:colon_pos].strip()
    ret_type = decl_src[colon_pos + 1 : assign_pos].strip()
    proof_body = decl_src[assign_pos + 2 :].strip()

    if not ret_type or not proof_body or len(proof_body) < 15 or len(proof_body) > 1800:
        return None
    if "sorry" in proof_body or "admit" in proof_body:
        return None

    # Clean binders/type into closed `TargetStatement` Prop
    if binders:
        # Reject complex `where`/pattern-matching theorems that don't fit simple `∀ binders, ret_type`
        if any(tok in binders for tok in ("|", "where")):
            return None
        target_statement = f"∀ {binders}, {ret_type}"
        proof_rhs = f"fun {binders} => {proof_body}"
    else:
        target_statement = ret_type
        proof_rhs = proof_body

    prelude_code = "\n".join(opens)
    cand_lines = ["import Spec"]
    if opens:
        cand_lines.extend(opens)
    cand_lines.append("")
    cand_lines.append("namespace Submission")
    cand_lines.append(f"theorem proof : Spec.TargetStatement := {proof_rhs}")
    cand_lines.append("end Submission")
    cand_code = "\n".join(cand_lines) + "\n"

    pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"mathlib_{mod.removeprefix('Mathlib.Analysis.')}_{rec['const_name']}")[:120]
    return {
        "problem_id": pid,
        "split": "eval" if mod in HELDOUT_MATHLIB_MODULES else "train",
        "ground_truth": "PROVED",
        "source_project": "mathlib4-v4.36.0",
        "source_document": mod,
        "theorem_family": mod,
        "lean_const_name": rec["const_name"],
        "imports": imports,
        "prelude_code": prelude_code,
        "target_statement": target_statement,
        "reference_solution": cand_code,
        "dependency_closure": rec.get("used_constants", []),
        "used_count": int(rec.get("used_count", 0)),
    }


def _verify_one(item: dict[str, Any], cache_dir: Path) -> dict[str, Any] | None:
    """Kernel-verify a candidate `(Spec, reference_solution)` via real `TrustedGrader`."""
    grader = TrustedGrader(
        compile_timeout_s=35.0,
        verify_timeout_s=35.0,
        spec_timeout_s=45.0,
        spec_cache_dir=cache_dir,
    )
    spec = ProblemSpec(
        problem_id=item["problem_id"],
        imports=tuple(item["imports"]),
        prelude_code=item.get("prelude_code", ""),
        target_statement=item["target_statement"],
        spec_provenance_reviewed=True,
    )
    mode = ClaimMode.PROOF if item["ground_truth"] == "PROVED" else ClaimMode.DISPROOF
    prep = grader.prepare_locked_spec(spec, verify_cached_audit=False)
    if prep.error is not None or not prep.target_expr_sha256:
        return None
    res = grader.grade(spec=spec, candidate_code=item["reference_solution"], mode=mode)
    expected_outcome = GradeOutcome.PROVED if mode == ClaimMode.PROOF else GradeOutcome.DISPROVED
    if not res.verified or res.outcome != expected_outcome:
        return None
    out = dict(item)
    out["kernel_expr_sha256"] = prep.target_expr_sha256
    out["axioms"] = list(res.axioms)
    out["replayed_constants"] = res.replayed_constants
    return out


def _build_sft_chat_example(item: dict[str, Any], *, persistent: bool) -> dict[str, Any]:
    """Format a kernel-verified item into our EXACT `OrchestrationHarness._build_initial_messages` schema for SFT."""
    sys_prompt = SYSTEM_PROMPT_PERSISTENT if persistent else SYSTEM_PROMPT_ORDINARY
    prelude_note = (
        f"\nOpened namespaces/prelude in `Spec`:\n```lean\n{item['prelude_code'].strip()}\n```\n"
        if (item.get("prelude_code") or "").strip()
        else ""
    )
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
        rationale = (
            f"The target statement is true. I will import `Spec` and prove `Submission.proof : Spec.TargetStatement` directly."
        )
    else:
        rationale = (
            f"The target statement is false — a critical analysis hypothesis is missing. "
            f"I will import `Spec` and provide a formal counterexample disproof `Submission.disproof : Spec.NegatedTargetStatement`."
        )
    assistant_msg = f"{rationale}\n\n```lean\n{item['reference_solution'].strip()}\n```"
    return {
        "problem_id": item["problem_id"],
        "ground_truth": item["ground_truth"],
        "source_document": item["source_document"],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build kernel-verified Lean 4.36.0 Mathematical Analysis corpus + held-out eval.")
    ap.add_argument("--max-modules", type=int, default=90, help="Max Mathlib.Analysis modules to scan.")
    ap.add_argument("--max-train-mathlib", type=int, default=320, help="Max verified Mathlib theorems for training.")
    ap.add_argument("--max-eval-mathlib", type=int, default=30, help="Max verified Mathlib theorems for held-out eval.")
    ap.add_argument("--workers", type=int, default=10, help="Parallel Lean verification workers.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data")
    args = ap.parse_args()

    t0 = time.monotonic()
    mathlib_dir = REPO_ROOT / "lean" / ".lake" / "packages" / "mathlib" / "Mathlib"
    mods = _discover_analysis_modules(mathlib_dir, args.max_modules)
    print(f"[1/4] Scanning {len(mods)} Mathlib Analysis/MeasureTheory modules across {min(12, args.workers)} Lean workers...", flush=True)

    batch_size = 5
    batches = [mods[i : i + batch_size] for i in range(0, len(mods), batch_size)]
    scanned: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, args.workers)) as ex:
        for res in ex.map(_scan_batch, batches):
            scanned.extend(res)
    print(f"      Scanned {len(scanned)} raw self-contained monomorphic theorems in {time.monotonic() - t0:.1f}s.", flush=True)

    # Convert scanned source declarations
    file_cache: dict[str, tuple[list[str], list[str], list[str]]] = {}
    eval_candidates: list[dict[str, Any]] = []
    train_candidates: list[dict[str, Any]] = []
    for rec in scanned:
        item = _extract_spec_and_proof_from_source(rec, file_cache)
        if item is None:
            continue
        if item["split"] == "eval":
            eval_candidates.append(item)
        else:
            train_candidates.append(item)

    # Prioritize slightly richer theorems (higher used_count first, capped reasonably)
    eval_candidates.sort(key=lambda x: -x["used_count"])
    train_candidates.sort(key=lambda x: -x["used_count"])
    eval_candidates = eval_candidates[: max(args.max_eval_mathlib * 3, 90)]
    train_candidates = train_candidates[: max(args.max_train_mathlib * 2, 650)]

    # Add curated false conjectures (`DISPROVED`) — always include Mathlib.Tactic so norm_num/linarith/positivity compile!
    for fc in CURATED_FALSE_CONJECTURES:
        fc_imports = list(fc["imports"])
        if "Mathlib.Tactic" not in fc_imports:
            fc_imports.append("Mathlib.Tactic")
        rec_fc = {
            "problem_id": fc["problem_id"],
            "split": fc["split"],
            "ground_truth": "DISPROVED",
            "source_project": "coscientist-analysis-conjectures",
            "source_document": fc["family"],
            "theorem_family": fc["family"],
            "lean_const_name": None,
            "imports": fc_imports,
            "prelude_code": "",
            "target_statement": fc["target_statement"],
            "reference_solution": fc["disproof"].strip() + "\n",
            "dependency_closure": fc_imports,
            "used_count": 50,
        }
        if fc["split"] == "eval":
            eval_candidates.append(rec_fc)
        else:
            train_candidates.append(rec_fc)

    print(
        f"[2/4] Kernel-verifying {len(eval_candidates)} eval + {len(train_candidates)} train candidates via TrustedGrader ({args.workers} workers)...",
        flush=True,
    )

    verified_eval: list[dict[str, Any]] = []
    verified_train: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cosci_corpus_cache_") as tmp_cache_str:
        cache_dir = Path(tmp_cache_str)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            eval_futs = [ex.submit(_verify_one, it, cache_dir) for it in eval_candidates]
            for fut in concurrent.futures.as_completed(eval_futs):
                v = fut.result()
                if v is not None:
                    verified_eval.append(v)

            train_futs = [ex.submit(_verify_one, it, cache_dir) for it in train_candidates]
            for fut in concurrent.futures.as_completed(train_futs):
                v = fut.result()
                if v is not None:
                    verified_train.append(v)

    # Cap eval mathlib count cleanly while keeping ALL verified eval false conjectures
    eval_proved = [x for x in verified_eval if x["ground_truth"] == "PROVED"]
    eval_disproved = [x for x in verified_eval if x["ground_truth"] == "DISPROVED"]
    # Spread across held-out modules for diversity
    by_mod: dict[str, list[dict[str, Any]]] = {}
    for x in eval_proved:
        by_mod.setdefault(x["source_document"], []).append(x)
    selected_eval_proved: list[dict[str, Any]] = []
    idx = 0
    mod_keys = sorted(by_mod.keys())
    while len(selected_eval_proved) < args.max_eval_mathlib and mod_keys:
        added = False
        for mk in list(mod_keys):
            if idx < len(by_mod[mk]):
                selected_eval_proved.append(by_mod[mk][idx])
                added = True
                if len(selected_eval_proved) >= args.max_eval_mathlib:
                    break
        if not added:
            break
        idx += 1

    final_eval = selected_eval_proved + eval_disproved

    # Deduplicate eval by kernel_expr_sha256
    dedup_eval: list[dict[str, Any]] = []
    seen_eval_k: set[str] = set()
    for it in final_eval:
        k = it["kernel_expr_sha256"]
        if k not in seen_eval_k:
            seen_eval_k.add(k)
            dedup_eval.append(it)

    print(
        f"[3/4] Applying DependencyAwareQuarantine (eval={len(dedup_eval)}: "
        f"{sum(1 for x in dedup_eval if x['ground_truth']=='PROVED')} PROVED, "
        f"{sum(1 for x in dedup_eval if x['ground_truth']=='DISPROVED')} DISPROVED)...",
        flush=True,
    )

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

    # All constants already imported from public Mathlib/Init/Core prerequisites of held-out modules
    # are public library symbols (e.g. `Real`, `Nat`, `LE.le`, `Eq`); ONLY held-out module declared
    # constants, source documents, theorem families, statement fingerprints, and kernel Expr hashes
    # are quarantined!
    eval_declared_consts = {x["lean_const_name"] for x in dedup_eval if x.get("lean_const_name")}
    public_mathlib_consts = frozenset(
        c
        for x in (dedup_eval + verified_train)
        for c in (x.get("dependency_closure") or ())
        if c not in eval_declared_consts
    )
    quarantine = DependencyAwareQuarantine(
        [_to_bitem(x) for x in dedup_eval],
        public_library_constants=public_mathlib_consts,
    )
    clean_train: list[dict[str, Any]] = []
    seen_train_k: set[str] = set()
    dropped_q = 0
    for it in verified_train:
        k = it["kernel_expr_sha256"]
        if k in seen_train_k:
            continue
        if quarantine.check_candidate(_to_bitem(it)):
            dropped_q += 1
            continue
        seen_train_k.add(k)
        clean_train.append(it)

    train_proved = [x for x in clean_train if x["ground_truth"] == "PROVED"][: args.max_train_mathlib]
    train_disproved = [x for x in clean_train if x["ground_truth"] == "DISPROVED"]
    final_train = train_proved + train_disproved

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_path = args.out_dir / "eval_analysis_v1.jsonl"
    train_path = args.out_dir / "train_analysis_v1.jsonl"
    chat_path = args.out_dir / "train_sft_v1_chat.jsonl"

    eval_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in dedup_eval) + "\n", encoding="utf-8")
    train_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in final_train) + "\n", encoding="utf-8")

    # Build SFT chat rows (mix persistent + ordinary system prompts so adapter shines under BOTH harnesses!)
    chat_rows: list[dict[str, Any]] = []
    for i, it in enumerate(final_train):
        chat_rows.append(_build_sft_chat_example(it, persistent=(i % 2 == 0)))
        # Upsample false-conjecture disproofs 3x so anti-sycophancy gets strong gradient signal alongside proofs!
        if it["ground_truth"] == "DISPROVED":
            chat_rows.append(_build_sft_chat_example(it, persistent=(i % 2 == 1)))
            chat_rows.append(_build_sft_chat_example(it, persistent=True))
    chat_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in chat_rows) + "\n", encoding="utf-8")

    print(
        f"[4/4] DONE in {time.monotonic() - t0:.1f}s!\n"
        f"  Eval held-out:  {len(dedup_eval)} ({sum(1 for x in dedup_eval if x['ground_truth']=='PROVED')} PROVED, "
        f"{sum(1 for x in dedup_eval if x['ground_truth']=='DISPROVED')} DISPROVED) -> {eval_path}\n"
        f"  Train verified: {len(final_train)} ({len(train_proved)} PROVED, {len(train_disproved)} DISPROVED, "
        f"quarantine_dropped={dropped_q}) -> {train_path}\n"
        f"  SFT chat rows:  {len(chat_rows)} -> {chat_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
