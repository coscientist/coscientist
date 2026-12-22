#!/usr/bin/env python3
"""
Build and double-kernel verify 30 genuinely non-trivial, Rudin/Tao-style mathematical analysis
DISPROVED training conjectures for `rlvr-v8` (`data/train_disproved_v8_extra.jsonl`).

Addresses the Opus 5.6 + Astra `v7 -> v8` audit findings:
  - Expands clean DISPROVED training supply beyond the 49 rows in `train_analysis_v5_clean.jsonl`
    so `v8` frontier prescreening has ample 1-6/8 negative material for a true 50/50 split.
  - Mixes empty and nonempty preludes (`prelude_code`) to avoid prelude-presence label shortcuts.
  - Enforces fail-closed 4-suite frozen/sealed eval + `probe_v8_28` quarantine and double-kernel
    verification (`TrustedGrader`, standard axioms only).
"""

from __future__ import annotations

import hashlib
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

# 30 genuinely non-trivial mathematical analysis counterexamples (zero overlap with all 4 eval suites + probe_v8_28)
SPECS: list[dict] = [
    # 1. Metric topology: closure of open ball != closed ball in ℤ
    {
        "problem_id": "false_v8_metric_ball_closure_eq_closed_ball_int",
        "theorem_family": "train_v8_int_ball_closure_ne_closed_ball",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Metric",
        "target_statement": "closure (ball (0 : ℤ) 1) = closedBall (0 : ℤ) 1",
        "reference_disproof": """import Spec
open Metric

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 : (1 : ℤ) ∈ closedBall (0 : ℤ) 1 := by
    simp [mem_closedBall, Int.dist_eq]
  rw [← h] at h1
  have hball : ball (0 : ℤ) 1 = {0} := by
    ext z
    simp only [mem_ball, Set.mem_singleton_iff, Int.dist_eq]
    constructor
    · intro hz
      have hcast : (|z - 0| : ℝ) < (1 : ℝ) := by exact_mod_cast hz
      have habs : |z| < 1 := by
        have : (|z| : ℝ) < (1 : ℝ) := by simpa using hcast
        exact_mod_cast this
      rcases abs_lt.mp habs with ⟨h1', h2'⟩
      omega
    · rintro rfl
      norm_num
  rw [hball, closure_singleton] at h1
  simp at h1
end Submission
""",
    },
    # 2. Topology: interior(s ∪ t) != interior s ∪ interior t
    {
        "problem_id": "false_v8_interior_union_eq_union_interior",
        "theorem_family": "train_v8_interior_not_distributive_union",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ s t : Set ℝ, interior (s ∪ t) = interior s ∪ interior t",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h (Iic (0 : ℝ)) (Ici (0 : ℝ))
  have hunion : Iic (0 : ℝ) ∪ Ici (0 : ℝ) = univ := by
    ext x
    simp [le_total]
  rw [hunion, interior_univ] at h0
  have hmem : (0 : ℝ) ∈ interior (Iic (0 : ℝ)) ∪ interior (Ici (0 : ℝ)) := by
    rw [← h0]; trivial
  rcases hmem with hL | hR
  · rw [mem_interior] at hL
    rcases hL with ⟨U, hUs, hUo, h0U⟩
    rcases Metric.isOpen_iff.mp hUo 0 h0U with ⟨ε, hε, hball⟩
    have hin : ε / 2 ∈ U := hball (by simp [Metric.mem_ball, Real.dist_eq, abs_of_pos hε]; linarith)
    have hle : ε / 2 ≤ 0 := hUs hin
    linarith
  · rw [mem_interior] at hR
    rcases hR with ⟨U, hUs, hUo, h0U⟩
    rcases Metric.isOpen_iff.mp hUo 0 h0U with ⟨ε, hε, hball⟩
    have hin : -(ε / 2) ∈ U := hball (by simp [Metric.mem_ball, Real.dist_eq, abs_of_pos hε]; linarith)
    have hge : (0 : ℝ) ≤ -(ε / 2) := hUs hin
    linarith
end Submission
""",
    },
    # 3. Topology: closure(s ∩ t) != closure s ∩ closure t
    {
        "problem_id": "false_v8_closure_inter_eq_inter_closure",
        "theorem_family": "train_v8_closure_not_distributive_inter",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ s t : Set ℝ, closure (s ∩ t) = closure s ∩ closure t",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h (Iio (0 : ℝ)) (Ioi (0 : ℝ))
  have hinter : Iio (0 : ℝ) ∩ Ioi (0 : ℝ) = ∅ := by
    ext x
    simp only [mem_inter_iff, mem_Iio, mem_Ioi, mem_empty_iff_false, iff_false, not_and]
    intro hx1 hx2; linarith
  rw [hinter, closure_empty] at h0
  have hL : (0 : ℝ) ∈ closure (Iio (0 : ℝ)) := by
    rw [Metric.mem_closure_iff]
    intro ε hε
    refine ⟨-(ε / 2), by simp [mem_Iio]; linarith, ?_⟩
    simp [Real.dist_eq, abs_of_pos (half_pos hε)]; linarith
  have hR : (0 : ℝ) ∈ closure (Ioi (0 : ℝ)) := by
    rw [Metric.mem_closure_iff]
    intro ε hε
    refine ⟨ε / 2, by simp [mem_Ioi]; linarith, ?_⟩
    simp [Real.dist_eq, abs_of_pos (half_pos hε)]; linarith
  have hmem : (0 : ℝ) ∈ (∅ : Set ℝ) := by
    rw [h0]; exact ⟨hL, hR⟩
  exact hmem
end Submission
""",
    },
    # 4. Topology: union of two connected sets need not be connected
    {
        "problem_id": "false_v8_union_connected_is_connected",
        "theorem_family": "train_v8_union_connected_disconnected",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s t : Set ℝ, IsConnected s → IsConnected t → IsConnected (s ∪ t)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hc := h {(0 : ℝ)} {(2 : ℝ)} isConnected_singleton isConnected_singleton
  have hpre := hc.isPreconnected
  have hU : IsOpen (Set.Iio (1 : ℝ)) := isOpen_Iio
  have hV : IsOpen (Set.Ioi (1 : ℝ)) := isOpen_Ioi
  have hsub : ({(0 : ℝ)} ∪ {(2 : ℝ)}) ⊆ Set.Iio (1 : ℝ) ∪ Set.Ioi (1 : ℝ) := by
    intro x hx
    rcases hx with rfl | rfl
    · left; norm_num
    · right; norm_num
  have hneU : (({(0 : ℝ)} ∪ {(2 : ℝ)}) ∩ Set.Iio (1 : ℝ)).Nonempty :=
    ⟨0, Or.inl rfl, by norm_num⟩
  have hneV : (({(0 : ℝ)} ∪ {(2 : ℝ)}) ∩ Set.Ioi (1 : ℝ)).Nonempty :=
    ⟨2, Or.inr rfl, by norm_num⟩
  rcases hpre _ _ hU hV hsub hneU hneV with ⟨x, hxst, hx1, hx2⟩
  simp only [Set.mem_Iio, Set.mem_Ioi] at hx1 hx2
  linarith
end Submission
""",
    },
    # 5. Topology: complement of a connected set in ℝ need not be connected
    {
        "problem_id": "false_v8_compl_connected_is_connected",
        "theorem_family": "train_v8_compl_singleton_disconnected",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s : Set ℝ, IsConnected s → IsConnected sᶜ",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hc := h {(0 : ℝ)} isConnected_singleton
  have hpre := hc.isPreconnected
  have hsub : ({(0 : ℝ)}ᶜ : Set ℝ) ⊆ Set.Iio 0 ∪ Set.Ioi 0 := by
    intro x hx
    simp only [Set.mem_compl_iff, Set.mem_singleton_iff] at hx
    rcases lt_or_gt_of_ne hx with hlt | hgt
    · exact Or.inl hlt
    · exact Or.inr hgt
  have hneU : (({(0 : ℝ)}ᶜ : Set ℝ) ∩ Set.Iio 0).Nonempty := ⟨-1, by norm_num, by norm_num⟩
  have hneV : (({(0 : ℝ)}ᶜ : Set ℝ) ∩ Set.Ioi 0).Nonempty := ⟨1, by norm_num, by norm_num⟩
  rcases hpre _ _ isOpen_Iio isOpen_Ioi hsub hneU hneV with ⟨x, _, hx1, hx2⟩
  simp only [Set.mem_Iio, Set.mem_Ioi] at hx1 hx2
  linarith
end Submission
""",
    },
    # 6. Topology: closed subset of ℝ need not be compact
    {
        "problem_id": "false_v8_closed_implies_compact_R",
        "theorem_family": "train_v8_closed_unbounded_not_compact",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s : Set ℝ, IsClosed s → IsCompact s",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hk : IsCompact (Set.univ : Set ℝ) := h Set.univ isClosed_univ
  have hb : Bornology.IsBounded (Set.univ : Set ℝ) := hk.isBounded
  rcases hb.subset_closedBall (0 : ℝ) with ⟨R, hR⟩
  have hmem : (max R 0 + 1 : ℝ) ∈ Metric.closedBall (0 : ℝ) R := hR trivial
  rw [Metric.mem_closedBall, Real.dist_eq] at hmem
  have hpos : 0 ≤ max R 0 + 1 := by linarith [le_max_right R 0]
  rw [sub_zero, abs_of_nonneg hpos] at hmem
  linarith [le_max_left R 0]
end Submission
""",
    },
    # 7. Topology: dense subset of ℝ need not be open (ℚ in ℝ)
    {
        "problem_id": "false_v8_dense_implies_open_R",
        "theorem_family": "train_v8_dense_rationals_not_open",
        "imports": ["Mathlib.Topology.Instances.Irrational", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s : Set ℝ, Dense s → IsOpen s",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hopen : IsOpen (Set.range ((↑) : ℚ → ℝ)) := h (Set.range ((↑) : ℚ → ℝ)) Rat.denseRange_cast
  rcases Metric.isOpen_iff.mp hopen 0 ⟨0, by norm_num⟩ with ⟨ε, hε, hball⟩
  rcases exists_irrational_btwn (show (0 : ℝ) < ε / 2 by linarith) with ⟨x, hirr, hx0, hx1⟩
  have hin : x ∈ Set.range ((↑) : ℚ → ℝ) := by
    apply hball
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_of_pos hx0]
    linarith
  rcases hin with ⟨q, rfl⟩
  exact hirr ⟨q, rfl⟩
end Submission
""",
    },
    # 8. Convexity: convex and bounded below on ℝ need not attain a minimum (exp)
    {
        "problem_id": "false_v8_convex_bdd_below_attains_min",
        "theorem_family": "train_v8_exp_convex_no_min_on_R",
        "imports": ["Mathlib.Analysis.Convex.Deriv", "Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, ConvexOn ℝ Set.univ f → (∃ m, ∀ x, m ≤ f x) → ∃ x0, ∀ x, f x0 ≤ f x",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hconv : ConvexOn ℝ Set.univ Real.exp := by
    refine convexOn_of_deriv2_nonneg convex_univ Real.continuous_exp.continuousOn
      (fun x _ => (Real.hasDerivAt_exp x).differentiableAt.differentiableWithinAt)
      (fun x _ => by rw [Real.deriv_exp]; exact (Real.hasDerivAt_exp x).differentiableAt.differentiableWithinAt) ?_
    intro x _
    simp [Function.iterate_succ_apply', Real.deriv_exp]
    exact le_of_lt (Real.exp_pos x)
  have hex : ∃ x0, ∀ x, Real.exp x0 ≤ Real.exp x :=
    h Real.exp hconv ⟨0, fun x => le_of_lt (Real.exp_pos x)⟩
  rcases hex with ⟨x0, hx0⟩
  have hlt : Real.exp (x0 - 1) < Real.exp x0 := Real.exp_lt_exp.mpr (by linarith)
  linarith [hx0 (x0 - 1)]
end Submission
""",
    },
    # 9. Convexity: union of two convex sets need not be convex
    {
        "problem_id": "false_v8_union_convex_is_convex",
        "theorem_family": "train_v8_union_two_singletons_not_convex",
        "imports": ["Mathlib.Analysis.Convex.Deriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s t : Set ℝ, Convex ℝ s → Convex ℝ t → Convex ℝ (s ∪ t)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hc : Convex ℝ (({(0 : ℝ)} : Set ℝ) ∪ ({(2 : ℝ)} : Set ℝ)) :=
    h ({(0 : ℝ)} : Set ℝ) ({(2 : ℝ)} : Set ℝ) (convex_singleton 0) (convex_singleton 2)
  have hmid := hc (Set.mem_union_left _ rfl) (Set.mem_union_right _ rfl) (a := (1 / 2 : ℝ)) (b := (1 / 2 : ℝ))
    (by norm_num) (by norm_num) (by norm_num)
  have h1 : (1 : ℝ) ∈ (({(0 : ℝ)} : Set ℝ) ∪ ({(2 : ℝ)} : Set ℝ)) := by
    convert hmid using 1
    norm_num
  rcases h1 with h0 | h2
  · simp at h0
  · simp at h2; norm_num at h2
end Submission
""",
    },
    # 10. Calculus: LipschitzWith 1 does NOT imply Differentiable (|x| at 0)
    {
        "problem_id": "false_v8_lipschitz_implies_differentiable",
        "theorem_family": "train_v8_abs_lipschitz_not_differentiable",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Abs", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, LipschitzWith 1 f → Differentiable ℝ f",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hlip : LipschitzWith 1 (fun x : ℝ => |x|) := by
    refine LipschitzWith.of_dist_le_mul (fun x y => ?_)
    simp only [Real.dist_eq, NNReal.coe_one, one_mul]
    exact abs_abs_sub_abs_le_abs_sub x y
  have hdiff : DifferentiableAt ℝ (fun x : ℝ => |x|) 0 := h _ hlip 0
  exact not_differentiableAt_abs_zero hdiff
end Submission
""",
    },
    # 11. Calculus: DifferentiableAt of product of continuous functions does not imply factor differentiable (|x| * x)
    {
        "problem_id": "false_v8_diff_prod_implies_factor_diff",
        "theorem_family": "train_v8_x_abs_x_prod_diff_factor_not",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Abs", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, Continuous f → Continuous g → DifferentiableAt ℝ (fun x => f x * g x) 0 → DifferentiableAt ℝ f 0",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hfg : HasDerivAt (fun x : ℝ => |x| * x) 0 0 := by
    rw [hasDerivAt_iff_isLittleO_nhds_zero]
    simp only [zero_add, abs_zero, mul_zero, sub_zero, smul_zero]
    rw [Asymptotics.isLittleO_iff]
    intro c hc
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) hc] with x hx
    rw [Metric.mem_ball, Real.dist_eq, sub_zero] at hx
    simp only [Real.norm_eq_abs, abs_mul, abs_abs]
    nlinarith [abs_nonneg x]
  have hf := h (fun x => |x|) (fun x => x) continuous_abs continuous_id hfg.differentiableAt
  exact not_differentiableAt_abs_zero hf
end Submission
""",
    },
    # 12. Calculus: DifferentiableAt of sum of continuous functions does not imply summand differentiable (|x| + (-|x|))
    {
        "problem_id": "false_v8_diff_sum_implies_summand_diff",
        "theorem_family": "train_v8_abs_sum_cancel_diff",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Abs", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, Continuous f → Continuous g → DifferentiableAt ℝ (fun x => f x + g x) 0 → DifferentiableAt ℝ f 0",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsum : (fun x : ℝ => |x| + (-|x|)) = fun _ => (0 : ℝ) := by
    ext x; ring
  have hdiff_sum : DifferentiableAt ℝ (fun x : ℝ => |x| + (-|x|)) 0 := by
    rw [hsum]; exact differentiableAt_const 0
  have hf := h (fun x => |x|) (fun x => -|x|) continuous_abs continuous_abs.neg hdiff_sum
  exact not_differentiableAt_abs_zero hf
end Submission
""",
    },
    # 13. Calculus: C^∞ smooth function need not have bounded derivative (x^2)
    {
        "problem_id": "false_v8_smooth_implies_bounded_deriv",
        "theorem_family": "train_v8_smooth_quad_unbounded_deriv",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Analysis.Calculus.ContDiff.Operations", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, ContDiff ℝ ⊤ f → ∃ M : ℝ, ∀ x : ℝ, |deriv f x| ≤ M",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hsm : ContDiff ℝ ⊤ (fun x : ℝ => x ^ 2) := contDiff_id.pow 2
  rcases h _ hsm with ⟨M, hM⟩
  have hd : ∀ x : ℝ, deriv (fun t : ℝ => t ^ 2) x = 2 * x := by
    intro x
    simpa using (hasDerivAt_pow 2 x).deriv
  have hbig := hM (max M 0 + 1)
  rw [hd] at hbig
  have hpos : 0 ≤ 2 * (max M 0 + 1) := by linarith [le_max_right M 0]
  rw [abs_of_nonneg hpos] at hbig
  linarith [le_max_left M 0]
end Submission
""",
    },
    # 14. Calculus: naive chain rule missing inner derivative factor
    {
        "problem_id": "false_v8_chain_rule_missing_inner_deriv",
        "theorem_family": "train_v8_chain_rule_drops_g_prime",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, ∀ x a b : ℝ, HasDerivAt f a (g x) → HasDerivAt g b x → HasDerivAt (f ∘ g) a x",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hf : HasDerivAt (fun t : ℝ => t) 1 (2 * (0 : ℝ)) := hasDerivAt_id _
  have hg : HasDerivAt (fun t : ℝ => 2 * t) 2 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).const_mul 2
  have hbad := h (fun t => t) (fun t => 2 * t) 0 1 2 hf hg
  have hgood : HasDerivAt ((fun t : ℝ => t) ∘ (fun t : ℝ => 2 * t)) 2 0 := hg
  have heq : (1 : ℝ) = 2 := hbad.unique hgood
  norm_num at heq
end Submission
""",
    },
    # 15. Calculus: second derivative zero at one point does not imply linear (x^3)
    {
        "problem_id": "false_v8_second_deriv_zero_pt_implies_affine",
        "theorem_family": "train_v8_cubic_inflection_not_affine",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, deriv (deriv f) 0 = 0 → ∃ a b : ℝ, ∀ x, f x = a * x + b",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hd1 : deriv (fun x : ℝ => x ^ 3) = fun x => 3 * x ^ 2 := by
    ext x
    simpa using (hasDerivAt_pow 3 x).deriv
  have hd2 : deriv (deriv (fun x : ℝ => x ^ 3)) 0 = 0 := by
    rw [hd1]
    have h0 : HasDerivAt (fun x : ℝ => 3 * x ^ 2) (3 * (2 * (0 : ℝ) ^ 1)) 0 :=
      (hasDerivAt_pow 2 (0 : ℝ)).const_mul 3
    simpa using h0.deriv
  rcases h (fun x => x ^ 3) hd2 with ⟨a, b, hab⟩
  have h0 := hab 0
  have h1 := hab 1
  have h2 := hab 2
  have hm1 := hab (-1)
  norm_num at h0 h1 h2 hm1
  linarith
end Submission
""",
    },
    # 16. Uniform continuity: reciprocal of positive uniformly continuous fn need not be uniformly continuous
    {
        "problem_id": "false_v8_unif_cont_reciprocal_pos",
        "theorem_family": "train_v8_reciprocal_cauchy_kernel_not_unif_cont",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, UniformContinuous f → (∀ x, 0 < f x) → UniformContinuous (fun x => 1 / f x)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hlip : LipschitzWith 2 (fun x : ℝ => (1 : ℝ) / (1 + x ^ 2)) := by
    refine LipschitzWith.of_dist_le_mul (fun x y => ?_)
    simp only [Real.dist_eq, NNReal.coe_ofNat]
    have hx : 0 < 1 + x ^ 2 := by positivity
    have hy : 0 < 1 + y ^ 2 := by positivity
    have hdiff : 1 / (1 + x ^ 2) - 1 / (1 + y ^ 2) = (y - x) * (x + y) / ((1 + x ^ 2) * (1 + y ^ 2)) := by
      field_simp; ring
    rw [hdiff, abs_div, abs_mul, abs_of_pos (mul_pos hx hy)]
    have hbound : |x + y| ≤ 2 * ((1 + x ^ 2) * (1 + y ^ 2)) := by
      have h1 : |x| ≤ 1 + x ^ 2 := by nlinarith [sq_abs x]
      have h2 : |y| ≤ 1 + y ^ 2 := by nlinarith [sq_abs y]
      have h3 : (1 + x ^ 2) * (1 + y ^ 2) ≥ 1 + x ^ 2 := by nlinarith [sq_nonneg y]
      have h4 : (1 + x ^ 2) * (1 + y ^ 2) ≥ 1 + y ^ 2 := by nlinarith [sq_nonneg x]
      linarith [abs_add_le x y]
    rw [div_le_iff₀ (mul_pos hx hy)]
    have hyx : |y - x| = |x - y| := abs_sub_comm y x
    rw [hyx]
    nlinarith [abs_nonneg (x - y)]
  have hpos : ∀ x : ℝ, 0 < (1 : ℝ) / (1 + x ^ 2) := fun x => by positivity
  have huc : UniformContinuous (fun x : ℝ => 1 / (1 / (1 + x ^ 2))) :=
    h _ hlip.uniformContinuous hpos
  have hsimp : (fun x : ℝ => 1 / (1 / (1 + x ^ 2))) = fun x : ℝ => 1 + x ^ 2 := by
    ext x; field_simp
  rw [hsimp] at huc
  rcases Metric.uniformContinuous_iff.mp huc 1 (by norm_num) with ⟨δ, hδ, hδp⟩
  let x : ℝ := max (2 / δ) 0 + 1
  let y : ℝ := x + δ / 2
  have hxy : dist x y < δ := by
    rw [Real.dist_eq]
    have : x - y = -(δ / 2) := by dsimp [y]; ring
    rw [this, abs_neg, abs_of_pos (half_pos hδ)]
    linarith
  have hfy := hδp hxy
  rw [Real.dist_eq] at hfy
  have hdiff2 : (1 + x ^ 2) - (1 + y ^ 2) = -(δ * x + δ ^ 2 / 4) := by dsimp [y]; ring
  rw [hdiff2, abs_neg] at hfy
  have hxge : 2 / δ ≤ x := by linarith [le_max_left (2 / δ) 0]
  have hdx : 2 ≤ δ * x := by
    have := mul_le_mul_of_nonneg_left hxge (le_of_lt hδ)
    rwa [mul_div_cancel₀ _ (ne_of_gt hδ)] at this
  have hpos2 : 0 ≤ δ * x + δ ^ 2 / 4 := by nlinarith [sq_nonneg δ]
  rw [abs_of_nonneg hpos2] at hfy
  nlinarith [sq_nonneg δ]
end Submission
""",
    },
    # 17. Continuity: continuous surjective ℝ → ℝ need not be injective (x^3 - x)
    {
        "problem_id": "false_v8_cont_surjective_implies_injective",
        "theorem_family": "train_v8_cubic_surjective_not_injective",
        "imports": ["Mathlib.Topology.Order.IntermediateValue", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → Function.Surjective f → Function.Injective f",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x ^ 3 - x
  have hcont : Continuous f := (continuous_pow 3).sub continuous_id
  have hsurj : Function.Surjective f := by
    intro y
    let M : ℝ := max |y| 2 + 1
    have hM2 : 2 ≤ M := by linarith [le_max_right |y| 2]
    have hMy : |y| ≤ M := by linarith [le_max_left |y| 2]
    have hMsq : 4 ≤ M ^ 2 := by nlinarith
    have hMcube : M ≤ M ^ 3 - M := by nlinarith
    have hlow : f (-M) ≤ y := by
      dsimp [f]
      have h1 : y ≥ -|y| := neg_abs_le y
      have hneg : (-M) ^ 3 - (-M) = -(M ^ 3 - M) := by ring
      linarith
    have hhigh : y ≤ f M := by
      dsimp [f]
      have h1 : y ≤ |y| := le_abs_self y
      linarith
    have hmem : y ∈ Set.Icc (f (-M)) (f M) := ⟨hlow, hhigh⟩
    have hivt := intermediate_value_Icc (show -M ≤ M by linarith) hcont.continuousOn hmem
    rcases hivt with ⟨x, _, hfx⟩
    exact ⟨x, hfx⟩
  have hinj := h f hcont hsurj
  have h01 : f 0 = f 1 := by dsimp [f]; norm_num
  have := hinj h01
  norm_num at this
end Submission
""",
    },
    # 18. Continuity: locally Lipschitz on unit balls does NOT imply globally Lipschitz (x^2)
    {
        "problem_id": "false_v8_locally_lipschitz_implies_global",
        "theorem_family": "train_v8_local_lip_quad_not_global",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x : ℝ, ∃ K : ℝ, 0 ≤ K ∧ ∀ y : ℝ, |y - x| ≤ 1 → |f y - f x| ≤ K * |y - x|) → ∃ L : NNReal, LipschitzWith L f",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hloc : ∀ x : ℝ, ∃ K : ℝ, 0 ≤ K ∧ ∀ y : ℝ, |y - x| ≤ 1 → |y ^ 2 - x ^ 2| ≤ K * |y - x| := by
    intro x
    refine ⟨2 * |x| + 1, by positivity, fun y hy => ?_⟩
    have hfac : y ^ 2 - x ^ 2 = (y + x) * (y - x) := by ring
    rw [hfac, abs_mul]
    have hsum : |y + x| ≤ 2 * |x| + 1 := by
      have : y + x = (y - x) + 2 * x := by ring
      rw [this]
      calc |(y - x) + 2 * x| ≤ |y - x| + |2 * x| := abs_add_le _ _
        _ = |y - x| + 2 * |x| := by rw [abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2)]
        _ ≤ 1 + 2 * |x| := by linarith
        _ = 2 * |x| + 1 := by ring
    exact mul_le_mul_of_nonneg_right hsum (abs_nonneg _)
  rcases h (fun x => x ^ 2) hloc with ⟨L, hL⟩
  let x : ℝ := (L : ℝ) + 1
  have h1 := hL.dist_le_mul (x + 1) x
  simp only [Real.dist_eq] at h1
  have hdiff : (x + 1) ^ 2 - x ^ 2 = 2 * x + 1 := by ring
  have hsub : x + 1 - x = 1 := by ring
  rw [hdiff, hsub, abs_of_pos (by positivity), abs_one, mul_one] at h1
  linarith [L.coe_nonneg]
end Submission
""",
    },
    # 19. Lipschitz sum constant: Lip 1 + Lip 1 is NOT Lip 1
    {
        "problem_id": "false_v8_lip_one_sum_is_lip_one",
        "theorem_family": "train_v8_lip_sum_constant_doubles",
        "imports": ["Mathlib.Analysis.Calculus.MeanValue", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, LipschitzWith 1 f → LipschitzWith 1 g → LipschitzWith 1 (fun x => f x + g x)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hlip := h id id LipschitzWith.id LipschitzWith.id
  have h01 := hlip.dist_le_mul 1 0
  simp [Real.dist_eq] at h01
  norm_num at h01
end Submission
""",
    },
    # 20. Continuity: continuous preimage of bounded set need not be bounded (sin)
    {
        "problem_id": "false_v8_cont_preimage_bdd_is_bdd",
        "theorem_family": "train_v8_sin_preimage_unit_unbounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Set Bornology",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → ∀ s : Set ℝ, IsBounded s → IsBounded (f ⁻¹' s)",
        "reference_disproof": """import Spec
open Set Bornology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hb : IsBounded (Real.sin ⁻¹' Icc (-1 : ℝ) 1) :=
    h Real.sin Real.continuous_sin (Icc (-1 : ℝ) 1) (Metric.isBounded_Icc (-1 : ℝ) 1)
  have huniv : Real.sin ⁻¹' Icc (-1 : ℝ) 1 = univ := by
    ext x
    simp [Real.neg_one_le_sin, Real.sin_le_one]
  rw [huniv] at hb
  rcases hb.subset_closedBall (0 : ℝ) with ⟨R, hR⟩
  have hmem : (max R 0 + 1 : ℝ) ∈ Metric.closedBall (0 : ℝ) R := hR trivial
  rw [Metric.mem_closedBall, Real.dist_eq, sub_zero, abs_of_nonneg (by linarith [le_max_right R 0])] at hmem
  linarith [le_max_left R 0]
end Submission
""",
    },
    # 21. Sequences: a_n * b_n -> 0 with b_n != 0 does NOT imply a_n -> 0
    {
        "problem_id": "false_v8_prod_tendsto_zero_nonzero_factor",
        "theorem_family": "train_v8_prod_limit_zero_vanishing_other_factor",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a b : ℕ → ℝ, (∀ n, b n ≠ 0) → Tendsto (fun n => a n * b n) atTop (nhds 0) → Tendsto a atTop (nhds 0)",
        "reference_disproof": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hlim : Tendsto (fun n : ℕ => (1 : ℝ) * (1 / ((n : ℝ) + 1))) atTop (nhds 0) := by
    simpa using (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
  have hne : ∀ n : ℕ, (1 / ((n : ℝ) + 1)) ≠ 0 := fun n => by positivity
  have h1 := h (fun _ => 1) (fun n => 1 / ((n : ℝ) + 1)) hne hlim
  have heq : (1 : ℝ) = 0 := tendsto_nhds_unique tendsto_const_nhds h1
  norm_num at heq
end Submission
""",
    },
    # 22. Sequences: strictly decreasing positive sequence need not tend to 0
    {
        "problem_id": "false_v8_strict_anti_pos_tendsto_zero",
        "theorem_family": "train_v8_strict_anti_pos_limit_one",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 < a n) → StrictAnti a → Tendsto a atTop (nhds 0)",
        "reference_disproof": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => 1 + 1 / ((n : ℝ) + 1)
  have hpos : ∀ n, 0 < a n := fun n => by dsimp [a]; positivity
  have hanti : StrictAnti a := by
    intro m n hmn
    dsimp [a]
    have hlt : (m : ℝ) + 1 < (n : ℝ) + 1 := by exact_mod_cast Nat.add_lt_add_right hmn 1
    have hdiv : 1 / ((n : ℝ) + 1) < 1 / ((m : ℝ) + 1) :=
      one_div_lt_one_div_of_lt (by positivity) hlt
    linarith
  have h0 := h a hpos hanti
  have h1 : Tendsto a atTop (nhds 1) := by
    simpa [a] using (tendsto_const_nhds (x := (1 : ℝ))).add (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
  have heq : (1 : ℝ) = 0 := tendsto_nhds_unique h1 h0
  norm_num at heq
end Submission
""",
    },
    # 23. Sequences: a_n / (n + 1) -> 0 does NOT imply a_n is bounded (sqrt n)
    {
        "problem_id": "false_v8_sublinear_seq_bounded",
        "theorem_family": "train_v8_sqrt_sublinear_unbounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Pow.Real", "Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, Tendsto (fun n => a n / ((n : ℝ) + 1)) atTop (nhds 0) → ∃ M : ℝ, ∀ n, |a n| ≤ M",
        "reference_disproof": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => Real.sqrt n
  have hlim : Tendsto (fun n : ℕ => a n / ((n : ℝ) + 1)) atTop (nhds 0) := by
    refine squeeze_zero (fun n => by dsimp [a]; positivity) (fun n => ?_) (show Tendsto (fun n : ℕ => 1 / Real.sqrt ((n : ℝ) + 1)) atTop (nhds 0) from ?_)
    · dsimp [a]
      have hsq : Real.sqrt (n : ℝ) ≤ Real.sqrt ((n : ℝ) + 1) := Real.sqrt_le_sqrt (by linarith)
      have hpos : 0 < Real.sqrt ((n : ℝ) + 1) := Real.sqrt_pos.mpr (by positivity)
      rw [div_le_div_iff₀ (by positivity) hpos]
      have hmul : Real.sqrt ((n : ℝ) + 1) * Real.sqrt ((n : ℝ) + 1) = (n : ℝ) + 1 :=
        Real.mul_self_sqrt (by positivity)
      nlinarith
    · have hinv : Tendsto (fun n : ℕ => (1 : ℝ) / ((n : ℝ) + 1)) atTop (nhds 0) :=
        tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)
      have hsqrt := (Real.continuous_sqrt.tendsto 0).comp hinv
      simp only [Real.sqrt_zero, Function.comp_def, Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 1), Real.sqrt_one] at hsqrt
      exact hsqrt
  rcases h a hlim with ⟨M, hM⟩
  let N : ℕ := Nat.ceil (max M 0 + 1) ^ 2
  have hle := hM N
  dsimp [a] at hle
  rw [abs_of_nonneg (Real.sqrt_nonneg _)] at hle
  have hN : Real.sqrt (N : ℝ) = (Nat.ceil (max M 0 + 1) : ℝ) := by
    dsimp [N]
    push_cast
    exact Real.sqrt_sq (Nat.cast_nonneg _)
  rw [hN] at hle
  have hceil : max M 0 + 1 ≤ (Nat.ceil (max M 0 + 1) : ℝ) := Nat.le_ceil _
  linarith [le_max_left M 0]
end Submission
""",
    },
    # 24. Sequences: convergent sequence need not be eventually monotone ((-1)^n / (n+1))
    {
        "problem_id": "false_v8_convergent_eventually_monotone",
        "theorem_family": "train_v8_alt_decay_not_eventually_monotone",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∃ L, Tendsto a atTop (nhds L)) → ∃ N : ℕ, (∀ n ≥ N, a n ≤ a (n + 1)) ∨ (∀ n ≥ N, a (n + 1) ≤ a n)",
        "reference_disproof": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => ((-1 : ℝ) ^ n) / ((n : ℝ) + 1)
  have hlim : Tendsto a atTop (nhds 0) := by
    refine squeeze_zero_norm (fun n => ?_) (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
    dsimp [a]
    rw [abs_div, abs_pow, abs_neg, abs_one, one_pow, abs_of_pos (by positivity)]
  rcases h a ⟨0, hlim⟩ with ⟨N, hinc | hdec⟩
  · have hstep := hinc (2 * N) (by omega)
    have hpos : (0 : ℝ) < a (2 * N) := by
      dsimp [a]
      rw [show (-1 : ℝ) ^ (2 * N) = 1 by simp [pow_mul]]
      positivity
    have hneg : a (2 * N + 1) < 0 := by
      dsimp [a]
      rw [show (-1 : ℝ) ^ (2 * N + 1) = -1 by simp [pow_succ, pow_mul]]
      exact div_neg_of_neg_of_pos (by norm_num) (by positivity)
    linarith
  · have hstep := hdec (2 * N + 1) (by omega)
    have hneg : a (2 * N + 1) < 0 := by
      dsimp [a]
      rw [show (-1 : ℝ) ^ (2 * N + 1) = -1 by simp [pow_succ, pow_mul]]
      exact div_neg_of_neg_of_pos (by norm_num) (by positivity)
    have hpos : (0 : ℝ) < a (2 * N + 1 + 1) := by
      dsimp [a]
      have h2 : (-1 : ℝ) ^ (2 * N + 1 + 1) = 1 := by
        rw [show 2 * N + 1 + 1 = 2 * (N + 1) by omega]
        simp [pow_mul]
      rw [h2]
      positivity
    linarith
end Submission
""",
    },
    # 25. Sequences: positive sequence need not have strictly positive infimum
    {
        "problem_id": "false_v8_pos_seq_pos_infimum",
        "theorem_family": "train_v8_reciprocal_pos_zero_infimum",
        "imports": ["Mathlib.Order.ConditionallyCompleteLattice.Basic", "Mathlib.Data.Real.Archimedean", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 < a n) → 0 < ⨅ n, a n",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hpos : ∀ n, 0 < a n := fun n => by dsimp [a]; positivity
  have hinf : 0 < ⨅ n, a n := h a hpos
  have hbdd : BddBelow (Set.range a) := ⟨0, by rintro _ ⟨n, rfl⟩; exact le_of_lt (hpos n)⟩
  rcases exists_nat_gt (1 / (⨅ n, a n)) with ⟨N, hN⟩
  have hle : (⨅ n, a n) ≤ a N := ciInf_le hbdd N
  dsimp [a] at hle
  have h1 : 1 / (⨅ n, a n) < (N : ℝ) + 1 := by linarith
  have h2 : 1 < (⨅ n, a n) * ((N : ℝ) + 1) := by
    have := mul_lt_mul_of_pos_left h1 hinf
    rwa [mul_div_cancel₀ _ (ne_of_gt hinf)] at this
  have h3 : (⨅ n, a n) * ((N : ℝ) + 1) ≤ 1 := by
    have := mul_le_mul_of_nonneg_right hle (show (0 : ℝ) ≤ (N : ℝ) + 1 by positivity)
    rwa [div_mul_cancel₀ _ (by positivity)] at this
  linarith
end Submission
""",
    },
    # 26. Sequences: Cauchy image under continuous function on open domain (0, ∞) need not be Cauchy
    {
        "problem_id": "false_v8_cauchy_under_cont_on_Ioi",
        "theorem_family": "train_v8_inv_on_Ioi_breaks_cauchy",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ f : ℝ → ℝ, ContinuousOn f (Set.Ioi 0) → ∀ u : ℕ → ℝ, (∀ n, 0 < u n) → CauchySeq u → CauchySeq (fun n => f (u n))",
        "reference_disproof": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hcont : ContinuousOn (fun x : ℝ => 1 / x) (Set.Ioi 0) :=
    continuousOn_const.div continuousOn_id (fun x hx => ne_of_gt hx)
  let u : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hpos : ∀ n, 0 < u n := fun n => by dsimp [u]; positivity
  have hcauchy : CauchySeq u := tendsto_one_div_add_atTop_nhds_zero_nat.cauchySeq
  have hfu : CauchySeq (fun n => 1 / u n) := h _ hcont u hpos hcauchy
  have hsimp : (fun n => 1 / u n) = fun n : ℕ => (n : ℝ) + 1 := by
    ext n; dsimp [u]; field_simp
  rw [hsimp] at hfu
  rcases Metric.cauchySeq_iff.mp hfu (1 / 2) (by norm_num) with ⟨N, hN⟩
  have hd := hN (N + 1) (by omega) N le_rfl
  rw [Real.dist_eq] at hd
  push_cast at hd
  have : ((N : ℝ) + 1 + 1) - ((N : ℝ) + 1) = 1 := by ring
  rw [this, abs_one] at hd
  norm_num at hd
end Submission
""",
    },
    # 27. Inequalities: RMS <= AM reversed (power mean monotonicity fails backwards)
    {
        "problem_id": "false_v8_rms_le_am_reversed",
        "theorem_family": "train_v8_rms_exceeds_am",
        "imports": ["Mathlib.Data.Real.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y : ℝ, 0 ≤ x → 0 ≤ y → Real.sqrt ((x ^ 2 + y ^ 2) / 2) ≤ (x + y) / 2",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h02 := h 0 2 (by norm_num) (by norm_num)
  have hsq : Real.sqrt 2 ≤ 1 := by
    convert h02 using 1 <;> norm_num
  have h2 : (2 : ℝ) ≤ 1 := by
    have hmul := mul_self_le_mul_self (Real.sqrt_nonneg 2) hsq
    rw [Real.mul_self_sqrt (by norm_num)] at hmul
    linarith
  norm_num at h2
end Submission
""",
    },
    # 28. Special functions: sinh is unbounded on ℝ
    {
        "problem_id": "false_v8_sinh_bounded_on_R",
        "theorem_family": "train_v8_sinh_unbounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∃ M : ℝ, ∀ x : ℝ, |Real.sinh x| ≤ M",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  rintro ⟨M, hM⟩
  let x : ℝ := max (2 * M) 0 + 2
  have hx : 0 < x := by linarith [le_max_right (2 * M) 0]
  have hbound := hM x
  rw [Real.sinh_eq] at hbound
  have hexp1 : x + 1 ≤ Real.exp x := Real.add_one_le_exp x
  have hexp2 : Real.exp (-x) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hval : (Real.exp x - Real.exp (-x)) / 2 ≥ x / 2 := by linarith
  have hpos : 0 ≤ (Real.exp x - Real.exp (-x)) / 2 := by linarith
  rw [abs_of_nonneg hpos] at hbound
  linarith [le_max_left (2 * M) 0]
end Submission
""",
    },
    # 29. Complex analysis: square is not injective on ℂ (nor does equal norm imply equality)
    {
        "problem_id": "false_v8_complex_norm_eq_implies_eq",
        "theorem_family": "train_v8_complex_unit_circle_not_singleton",
        "imports": ["Mathlib.Analysis.Complex.Norm", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ z w : ℂ, ‖z‖ = ‖w‖ → z = w",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 : (1 : ℂ) = (-1 : ℂ) := h 1 (-1) (by simp)
  have hre := congr_arg Complex.re h1
  norm_num at hre
end Submission
""",
    },
    # 30. Periodic continuous function need not be constant (sin(2πx))
    {
        "problem_id": "false_v8_cont_periodic_implies_const",
        "theorem_family": "train_v8_sin_periodic_nonconstant",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x, f (x + 1) = f x) → ∀ x y, f x = f y",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.sin (2 * Real.pi * x)
  have hcont : Continuous f := Real.continuous_sin.comp (continuous_const.mul continuous_id)
  have hper : ∀ x, f (x + 1) = f x := by
    intro x
    dsimp [f]
    have : 2 * Real.pi * (x + 1) = 2 * Real.pi * x + 2 * Real.pi := by ring
    rw [this, Real.sin_add_two_pi]
  have hconst := h f hcont hper 0 (1 / 4)
  dsimp [f] at hconst
  have harg : 2 * Real.pi * (1 / 4) = Real.pi / 2 := by ring
  rw [mul_zero, Real.sin_zero, harg, Real.sin_pi_div_two] at hconst
  norm_num at hconst
end Submission
""",
    },
]


def main() -> int:
    out_path = REPO_ROOT / "data" / "train_disproved_v8_extra.jsonl"
    eval_paths = [REPO_ROOT / "data" / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]
    probe_v8 = REPO_ROOT / "data" / "probe_v8_28.jsonl"
    if probe_v8.is_file():
        eval_paths.append(probe_v8)

    grader = TrustedGrader(compile_timeout_s=45.0, verify_timeout_s=45.0, spec_timeout_s=60.0)
    verified_rows: list[dict] = []
    failures: list[tuple[str, str]] = []

    for i, item in enumerate(SPECS, start=1):
        pid = item["problem_id"]
        spec = ProblemSpec(
            problem_id=pid,
            imports=tuple(item["imports"]),
            prelude_code=item["prelude_code"],
            target_statement=item["target_statement"],
            spec_provenance_reviewed=True,
        )
        res = grader.grade(spec=spec, candidate_code=item["reference_disproof"], mode=ClaimMode.DISPROOF)
        if not res.verified:
            err = (res.error or "") + " | " + (res.compiler_stderr or "")[:400]
            print(f"[{i:02d}/{len(SPECS)}] FAIL {pid}: {err}", flush=True)
            failures.append((pid, err))
            continue
        axioms = sorted(res.axioms) if res.axioms else []
        bad_ax = [a for a in axioms if a not in ("propext", "Classical.choice", "Quot.sound")]
        if bad_ax:
            print(f"[{i:02d}/{len(SPECS)}] BAD_AXIOMS {pid}: {bad_ax}", flush=True)
            failures.append((pid, f"bad axioms {bad_ax}"))
            continue
        row = {
            "problem_id": pid,
            "theorem_family": item["theorem_family"],
            "ground_truth": "DISPROVED",
            "imports": list(item["imports"]),
            "prelude_code": item["prelude_code"],
            "target_statement": item["target_statement"],
            "reference_disproof": item["reference_disproof"],
            "source": "train_v8_extra_disproved",
            "license": "Apache-2.0",
            "verified_axioms": axioms,
            "spec_sha256": res.spec_sha256,
            "kernel_expr_sha256": hashlib.sha256(
                f"{item['imports']}\n{item['prelude_code']}\n{item['target_statement']}".encode("utf-8")
            ).hexdigest(),
        }
        verified_rows.append(row)
        print(f"[{i:02d}/{len(SPECS)}] OK   {pid} axioms={axioms}", flush=True)

    if failures:
        print(f"\nFAILED {len(failures)}/{len(SPECS)} conjectures!", flush=True)
        return 1

    # Fail-closed quarantine check against ALL 4 eval suites + probe_v8_28!
    assert_jsonl_dataset_quarantine(verified_rows, eval_paths, allow_eval_module_imports=False)

    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in verified_rows),
        encoding="utf-8",
    )
    print(f"\nSUCCESS: Wrote {len(verified_rows)} double-kernel verified DISPROVED training rows to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
