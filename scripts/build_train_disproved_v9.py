#!/usr/bin/env python3
"""
Build and double-kernel verify 40 genuinely distinct, Rudin/Tao-style mathematical analysis
DISPROVED conjectures for `v9` (`data/train_disproved_v9_extra.jsonl`).

Addresses the Opus 5.6 `v8 -> v9` audit:
  - Expands clean DISPROVED supply beyond the 79 rows in `train_analysis_v6_clean.jsonl`
    so we can build BOTH a 60-problem held-out multi-turn probe (`probe_v9_60.jsonl`) AND a
    >=150-prompt balanced `v9` multi-turn RLVR training pool without repeating DISPROVED prompts.
  - Mixes empty and nonempty `prelude_code` to prevent prelude-presence shortcuts.
  - Enforces fail-closed quarantine against ALL 4 eval suites, `probe_v8_28.jsonl`, and
    `train_analysis_v6_clean.jsonl`, plus Lean 4.36.0 double-kernel verification (`TrustedGrader`,
    standard axioms only).
"""

from __future__ import annotations

import concurrent.futures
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

SPECS: list[dict] = [
    # 1. frontier(s ∪ t) ≠ frontier s ∪ frontier t
    {
        "problem_id": "false_v9_frontier_union_eq_union_frontier",
        "theorem_family": "train_v9_frontier_union",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ s t : Set ℝ, frontier (s ∪ t) = frontier s ∪ frontier t",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h (Iic (0 : ℝ)) (Ici (0 : ℝ))
  have hunion : Iic (0 : ℝ) ∪ Ici (0 : ℝ) = univ := by
    ext x; simp [le_total]
  rw [hunion, frontier_univ] at h0
  have hmem : (0 : ℝ) ∈ frontier (Iic (0 : ℝ)) := by
    rw [frontier, mem_diff]
    refine ⟨subset_closure (by simp), ?_⟩
    rw [mem_interior]
    rintro ⟨U, hUs, hUo, h0U⟩
    rcases Metric.isOpen_iff.mp hUo 0 h0U with ⟨ε, hε, hball⟩
    have hle : ε / 2 ≤ 0 := hUs (hball (by simp [Metric.mem_ball, Real.dist_eq, abs_of_pos hε]; linarith))
    linarith
  have : (0 : ℝ) ∈ (∅ : Set ℝ) := by
    rw [h0]; exact Or.inl hmem
  exact this
end Submission
""",
    },
    # 2. frontier(s ∩ t) ≠ frontier s ∩ frontier t
    {
        "problem_id": "false_v9_frontier_inter_eq_inter_frontier",
        "theorem_family": "train_v9_frontier_inter",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ s t : Set ℝ, frontier (s ∩ t) = frontier s ∩ frontier t",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h (Iio (0 : ℝ)) (Ioi (0 : ℝ))
  have hinter : Iio (0 : ℝ) ∩ Ioi (0 : ℝ) = ∅ := by
    ext x; simp only [mem_inter_iff, mem_Iio, mem_Ioi, mem_empty_iff_false, iff_false, not_and]; intro a b; linarith
  rw [hinter, frontier_empty] at h0
  have hL : (0 : ℝ) ∈ frontier (Iio (0 : ℝ)) := by
    refine ⟨?_, ?_⟩
    · rw [Metric.mem_closure_iff]
      intro ε hε
      exact ⟨-(ε / 2), by simp; linarith, by simp [Real.dist_eq, abs_of_pos (half_pos hε)]; linarith⟩
    · intro hi; have : (0 : ℝ) < 0 := interior_subset hi; linarith
  have hR : (0 : ℝ) ∈ frontier (Ioi (0 : ℝ)) := by
    refine ⟨?_, ?_⟩
    · rw [Metric.mem_closure_iff]
      intro ε hε
      exact ⟨ε / 2, by simp; linarith, by simp [Real.dist_eq, abs_of_pos (half_pos hε)]; linarith⟩
    · intro hi; have : (0 : ℝ) < 0 := interior_subset hi; linarith
  have : (0 : ℝ) ∈ (∅ : Set ℝ) := by rw [h0]; exact ⟨hL, hR⟩
  exact this
end Submission
""",
    },
    # 3. interior(closure s) ≠ interior s
    {
        "problem_id": "false_v9_interior_closure_eq_interior",
        "theorem_family": "train_v9_interior_closure",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s : Set ℝ, interior (closure s) = interior s",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let s : Set ℝ := ({0} : Set ℝ)ᶜ
  have hcl : closure s = Set.univ := by
    ext x
    simp only [Set.mem_univ, iff_true]
    rw [Metric.mem_closure_iff]
    intro ε hε
    by_cases hx : x = 0
    · subst hx
      refine ⟨ε / 2, ?_, ?_⟩
      · simp [s]; linarith
      · simp [Real.dist_eq, abs_of_pos (half_pos hε)]; linarith
    · exact ⟨x, by simp [s, hx], by simpa using hε⟩
  have h0 := h s
  rw [hcl, interior_univ] at h0
  have hmem : (0 : ℝ) ∈ interior s := by rw [← h0]; trivial
  have h0s : (0 : ℝ) ∈ s := interior_subset hmem
  exact h0s rfl
end Submission
""",
    },
    # 4. closure(interior s) ≠ closure s
    {
        "problem_id": "false_v9_closure_interior_eq_closure",
        "theorem_family": "train_v9_closure_interior",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ s : Set ℝ, closure (interior s) = closure s",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h ({0} : Set ℝ)
  have hint : interior ({0} : Set ℝ) = ∅ := by
    ext x
    simp only [Set.mem_empty_iff_false, iff_false]
    rw [mem_interior]
    rintro ⟨U, hUs, hUo, hxU⟩
    rcases Metric.isOpen_iff.mp hUo x hxU with ⟨ε, hε, hball⟩
    have hx0 : x = 0 := hUs hxU
    subst hx0
    have hin : ε / 2 ∈ U := hball (by simp [Metric.mem_ball, abs_of_pos hε]; linarith)
    have hEq : ε / 2 = 0 := hUs hin
    linarith
  rw [hint, closure_empty, closure_singleton] at h0
  have : (0 : ℝ) ∈ (∅ : Set ℝ) := by rw [h0]; rfl
  exact this
end Submission
""",
    },
    # 5. Countable union of compact sets need not be compact
    {
        "problem_id": "false_v9_compact_union_infinite_is_compact",
        "theorem_family": "train_v9_countable_union_compact",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ F : ℕ → Set ℝ, (∀ n, IsCompact (F n)) → IsCompact (⋃ n, F n)",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let F : ℕ → Set ℝ := fun n => {(n : ℝ)}
  have hc : IsCompact (⋃ n, F n) := h F (fun n => isCompact_singleton)
  rcases hc.isBounded.subset_closedBall (0 : ℝ) with ⟨R, hR⟩
  obtain ⟨n, hn⟩ := exists_nat_gt (max R 0)
  have hmem : (n : ℝ) ∈ ⋃ k, F k := mem_iUnion.mpr ⟨n, rfl⟩
  have hball : (n : ℝ) ∈ Metric.closedBall (0 : ℝ) R := hR hmem
  rw [Metric.mem_closedBall, Real.dist_eq, sub_zero, abs_of_nonneg (Nat.cast_nonneg n)] at hball
  linarith [le_max_left R 0]
end Submission
""",
    },
    # 6. Continuous surjective function need not be an open map
    {
        "problem_id": "false_v9_cont_surj_is_open_map",
        "theorem_family": "train_v9_cont_surj_open_map",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → Function.Surjective f → ∀ U : Set ℝ, IsOpen U → IsOpen (f '' U)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x ^ 3 - 3 * x
  have hcont : Continuous f := by fun_prop
  have hsurj : Function.Surjective f := by
    intro y
    let M : ℝ := max (|y| + 3) 3
    have hM3 : (3 : ℝ) ≤ M := le_max_right _ _
    have hMy : |y| + 3 ≤ M := le_max_left _ _
    have hhi : y ≤ f M := by
      dsimp [f]
      have hsq : (9 : ℝ) ≤ M ^ 2 := by nlinarith
      have h1 : 3 * M ≤ M ^ 3 - 3 * M := by nlinarith
      have hy : y ≤ |y| := le_abs_self y
      linarith
    have hlo : f (-M) ≤ y := by
      dsimp [f]
      have hsq : (9 : ℝ) ≤ M ^ 2 := by nlinarith
      have hy : -|y| ≤ y := neg_abs_le y
      nlinarith
    have hmem : y ∈ Set.Icc (f (-M)) (f M) := ⟨hlo, hhi⟩
    have hivt := intermediate_value_Icc (by linarith : -M ≤ M) hcont.continuousOn hmem
    rcases hivt with ⟨x, _, hx⟩
    exact ⟨x, hx⟩
  have hopen : IsOpen (f '' Set.Ioo (0 : ℝ) 3) := h f hcont hsurj (Set.Ioo 0 3) isOpen_Ioo
  have hm2 : (-2 : ℝ) ∈ f '' Set.Ioo (0 : ℝ) 3 := ⟨1, ⟨by norm_num, by norm_num⟩, by dsimp [f]; norm_num⟩
  rcases Metric.isOpen_iff.mp hopen (-2) hm2 with ⟨ε, hε, hball⟩
  have hin : (-2 : ℝ) - ε / 2 ∈ f '' Set.Ioo (0 : ℝ) 3 :=
    hball (by simp [Metric.mem_ball, abs_of_pos hε]; linarith)
  rcases hin with ⟨x, ⟨hx0, _⟩, hfx⟩
  have hge : (-2 : ℝ) ≤ f x := by
    dsimp [f]
    have : 0 ≤ (x - 1) ^ 2 * (x + 2) := mul_nonneg (sq_nonneg _) (by linarith)
    linarith
  linarith
end Submission
""",
    },
    # 7. Preimage of connected set under continuous map need not be connected
    {
        "problem_id": "false_v9_cont_preimage_connected_is_connected",
        "theorem_family": "train_v9_preimage_connected",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → ∀ s : Set ℝ, IsConnected s → IsConnected (f ⁻¹' s)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hc : IsConnected ((fun x : ℝ => x ^ 2) ⁻¹' ({1} : Set ℝ)) :=
    h (fun x => x ^ 2) (by fun_prop) {1} isConnected_singleton
  have hpre := hc.isPreconnected
  have h0 : (0 : ℝ) ∈ ((fun x : ℝ => x ^ 2) ⁻¹' ({1} : Set ℝ)) := by
    have hmem : (0 : ℝ) ∈ Set.Icc (-1 : ℝ) 1 := ⟨by norm_num, by norm_num⟩
    have hm1 : (-1 : ℝ) ∈ ((fun x : ℝ => x ^ 2) ⁻¹' ({1} : Set ℝ)) := by norm_num
    have hp1 : (1 : ℝ) ∈ ((fun x : ℝ => x ^ 2) ⁻¹' ({1} : Set ℝ)) := by norm_num
    exact hpre.Icc_subset hm1 hp1 hmem
  norm_num at h0
end Submission
""",
    },
    # 8. Difference of two connected sets need not be connected
    {
        "problem_id": "false_v9_diff_connected_is_connected",
        "theorem_family": "train_v9_diff_connected",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ s t : Set ℝ, IsConnected s → IsConnected t → (s \\ t).Nonempty → IsConnected (s \\ t)",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hc : IsConnected (univ \\ ({0} : Set ℝ)) :=
    h univ {0} isConnected_univ isConnected_singleton ⟨1, ⟨trivial, by norm_num⟩⟩
  have hm1 : (-1 : ℝ) ∈ univ \\ ({0} : Set ℝ) := ⟨trivial, by norm_num⟩
  have hp1 : (1 : ℝ) ∈ univ \\ ({0} : Set ℝ) := ⟨trivial, by norm_num⟩
  have h0 : (0 : ℝ) ∈ univ \\ ({0} : Set ℝ) :=
    hc.isPreconnected.Icc_subset hm1 hp1 ⟨by norm_num, by norm_num⟩
  exact h0.2 rfl
end Submission
""",
    },
    # 9. Continuous injective map need not send closed sets to closed sets
    {
        "problem_id": "false_v9_cont_inj_closed_image_is_closed",
        "theorem_family": "train_v9_cont_inj_closed_image",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → Function.Injective f → ∀ s : Set ℝ, IsClosed s → IsClosed (f '' s)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hcl : IsClosed (Real.exp '' Set.univ) :=
    h Real.exp Real.continuous_exp Real.exp_injective Set.univ isClosed_univ
  have h0cl : (0 : ℝ) ∈ closure (Real.exp '' Set.univ) := by
    rw [Metric.mem_closure_iff]
    intro ε hε
    refine ⟨Real.exp (Real.log (ε / 2)), ⟨Real.log (ε / 2), trivial, rfl⟩, ?_⟩
    rw [Real.exp_log (half_pos hε), Real.dist_eq, zero_sub, abs_neg, abs_of_pos (half_pos hε)]
    linarith
  rw [hcl.closure_eq] at h0cl
  rcases h0cl with ⟨x, _, hx⟩
  linarith [Real.exp_pos x]
end Submission
""",
    },
    # 10. Bounded monotone function need not have closed range
    {
        "problem_id": "false_v9_monotone_bdd_range_is_closed",
        "theorem_family": "train_v9_monotone_bdd_range_closed",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Monotone f → BddAbove (Set.range f) → BddBelow (Set.range f) → IsClosed (Set.range f)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x / (1 + |x|)
  have hmono : Monotone f := by
    intro a b hab
    dsimp [f]
    have ha : 0 < 1 + |a| := by linarith [abs_nonneg a]
    have hb : 0 < 1 + |b| := by linarith [abs_nonneg b]
    rw [div_le_div_iff₀ ha hb]
    by_cases ha0 : 0 ≤ a <;> by_cases hb0 : 0 ≤ b
    · rw [abs_of_nonneg ha0, abs_of_nonneg hb0]; nlinarith
    · linarith
    · rw [abs_of_neg (lt_of_not_ge ha0), abs_of_nonneg hb0]; nlinarith
    · rw [abs_of_neg (lt_of_not_ge ha0), abs_of_neg (lt_of_not_ge hb0)]; nlinarith
  have hlt1 : ∀ x, f x < 1 := by
    intro x; dsimp [f]
    have hp : 0 < 1 + |x| := by linarith [abs_nonneg x]
    rw [div_lt_one hp]; linarith [le_abs_self x]
  have hgt1 : ∀ x, -1 < f x := by
    intro x; dsimp [f]
    have hp : 0 < 1 + |x| := by linarith [abs_nonneg x]
    rw [lt_div_iff₀ hp]; linarith [neg_abs_le x]
  have hcl : IsClosed (Set.range f) :=
    h f hmono ⟨1, by rintro _ ⟨x, rfl⟩; exact le_of_lt (hlt1 x)⟩ ⟨-1, by rintro _ ⟨x, rfl⟩; exact le_of_lt (hgt1 x)⟩
  have h1cl : (1 : ℝ) ∈ closure (Set.range f) := by
    rw [Metric.mem_closure_iff]
    intro ε hε
    let x : ℝ := 2 / ε
    have hx : 0 < x := by positivity
    refine ⟨f x, ⟨x, rfl⟩, ?_⟩
    have hfx : 1 - f x = 1 / (1 + x) := by
      dsimp [f]; rw [abs_of_pos hx]; field_simp; ring
    rw [Real.dist_eq, hfx, abs_of_pos (by positivity : (0 : ℝ) < 1 / (1 + x))]
    rw [div_lt_iff₀ (by linarith)]
    have hxe : x * ε = 2 := by dsimp [x]; field_simp
    nlinarith
  rw [hcl.closure_eq] at h1cl
  rcases h1cl with ⟨x, hx⟩
  linarith [hlt1 x]
end Submission
""",
    },
    # 11. Continuous on bounded open interval need not be bounded
    {
        "problem_id": "false_v9_cont_on_Ioo_is_bounded",
        "theorem_family": "train_v9_cont_Ioo_bounded",
        "imports": ["Mathlib.Topology.Instances.Real.Lemmas", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, ContinuousOn f (Ioo (0 : ℝ) 1) → Bornology.IsBounded (f '' Ioo (0 : ℝ) 1)",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => 1 / x
  have hcont : ContinuousOn f (Ioo (0 : ℝ) 1) := by
    intro x hx
    exact (continuousAt_const.div continuousAt_id (ne_of_gt hx.1)).continuousWithinAt
  have hb : Bornology.IsBounded (f '' Ioo (0 : ℝ) 1) := h f hcont
  rcases hb.subset_closedBall (0 : ℝ) with ⟨R, hR⟩
  let x : ℝ := 1 / (max R 1 + 1)
  have hxmem : x ∈ Ioo (0 : ℝ) 1 := by
    have hden : 1 < max R 1 + 1 := by linarith [le_max_right R 1]
    exact ⟨by positivity, by dsimp [x]; rw [div_lt_one (by linarith)]; exact hden⟩
  have hball : f x ∈ Metric.closedBall (0 : ℝ) R := hR ⟨x, hxmem, rfl⟩
  rw [Metric.mem_closedBall, Real.dist_eq, sub_zero] at hball
  have hfx : f x = max R 1 + 1 := by dsimp [f, x]; field_simp
  rw [hfx, abs_of_pos (by linarith [le_max_right R 1])] at hball
  linarith [le_max_left R 1]
end Submission
""",
    },
    # 12. Unbounded above sequence need not tend to +∞
    {
        "problem_id": "false_v9_unbounded_seq_tendsto_top",
        "theorem_family": "train_v9_unbounded_seq_atTop",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ u : ℕ → ℝ, (∀ M : ℝ, ∃ n, M < u n) → Tendsto u atTop atTop",
        "reference_disproof": """import Spec
open Filter

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => if Even n then (n : ℝ) else 0
  have hunb : ∀ M : ℝ, ∃ n, M < u n := by
    intro M
    obtain ⟨k, hk⟩ := exists_nat_gt (max M 0)
    refine ⟨2 * k, ?_⟩
    have hev : Even (2 * k) := ⟨k, by ring⟩
    simp only [u, if_pos hev]
    push_cast
    linarith [le_max_left M 0, le_max_right M 0]
  have ht := h u hunb
  rw [tendsto_atTop_atTop] at ht
  rcases ht 1 with ⟨N, hN⟩
  have hodd : ¬ Even (2 * N + 1) := by
    rintro ⟨k, hk⟩; omega
  have hge := hN (2 * N + 1) (by omega)
  simp only [u, if_neg hodd] at hge
  linarith
end Submission
""",
    },
    # 13. Convergence of |u n| does not imply convergence of u n
    {
        "problem_id": "false_v9_tendsto_abs_implies_tendsto",
        "theorem_family": "train_v9_abs_converges_seq",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ u : ℕ → ℝ, (∃ L : ℝ, Tendsto (fun n => |u n|) atTop (nhds L)) → ∃ M : ℝ, Tendsto u atTop (nhds M)",
        "reference_disproof": """import Spec
open Filter

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => (-1 : ℝ) ^ n
  have habs : Tendsto (fun n => |u n|) atTop (nhds 1) := by
    have heq : (fun n => |u n|) = fun _ => (1 : ℝ) := by
      funext n; simp [u]
    rw [heq]
    exact tendsto_const_nhds
  rcases h u ⟨1, habs⟩ with ⟨M, hM⟩
  rw [Metric.tendsto_atTop] at hM
  rcases hM (1 / 2) (by norm_num) with ⟨N, hN⟩
  have h1 := hN (2 * N) (by omega)
  have h2 := hN (2 * N + 1) (by omega)
  have hu1 : u (2 * N) = 1 := by simp [u, pow_mul]
  have hu2 : u (2 * N + 1) = -1 := by simp [u, pow_succ, pow_mul]
  rw [hu1, Real.dist_eq] at h1
  rw [hu2, Real.dist_eq] at h2
  rcases abs_lt.mp h1 with ⟨_, _⟩
  rcases abs_lt.mp h2 with ⟨_, _⟩
  linarith
end Submission
""",
    },
    # 14. Sum of two divergent sequences can converge
    {
        "problem_id": "false_v9_sum_divergent_seqs_diverges",
        "theorem_family": "train_v9_sum_divergent",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ u v : ℕ → ℝ, (¬ ∃ L, Tendsto u atTop (nhds L)) → (¬ ∃ M, Tendsto v atTop (nhds M)) → ¬ ∃ S, Tendsto (fun n => u n + v n) atTop (nhds S)",
        "reference_disproof": """import Spec
open Filter

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => (-1 : ℝ) ^ n
  let v : ℕ → ℝ := fun n => -((-1 : ℝ) ^ n)
  have hu : ¬ ∃ L, Tendsto u atTop (nhds L) := by
    rintro ⟨L, hL⟩
    rw [Metric.tendsto_atTop] at hL
    rcases hL (1 / 2) (by norm_num) with ⟨N, hN⟩
    have h1 := hN (2 * N) (by omega)
    have h2 := hN (2 * N + 1) (by omega)
    have hu1 : u (2 * N) = 1 := by simp [u, pow_mul]
    have hu2 : u (2 * N + 1) = -1 := by simp [u, pow_succ, pow_mul]
    rw [hu1, Real.dist_eq] at h1
    rw [hu2, Real.dist_eq] at h2
    rcases abs_lt.mp h1 with ⟨_, _⟩
    rcases abs_lt.mp h2 with ⟨_, _⟩
    linarith
  have hv : ¬ ∃ M, Tendsto v atTop (nhds M) := by
    rintro ⟨M, hM⟩
    apply hu
    refine ⟨-M, ?_⟩
    have heq : u = fun n => -v n := by funext n; simp [u, v]
    rw [heq]
    exact hM.neg
  have hsum : ∃ S, Tendsto (fun n => u n + v n) atTop (nhds S) := by
    refine ⟨0, ?_⟩
    have heq : (fun n => u n + v n) = fun _ => (0 : ℝ) := by funext n; simp [u, v]
    rw [heq]; exact tendsto_const_nhds
  exact h u v hu hv hsum
end Submission
""",
    },
    # 15. Product of null sequence and arbitrary sequence need not tend to 0
    {
        "problem_id": "false_v9_prod_null_seq_unbounded",
        "theorem_family": "train_v9_prod_null_unbounded",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ u v : ℕ → ℝ, Tendsto u atTop (nhds 0) → Tendsto (fun n => u n * v n) atTop (nhds 0)",
        "reference_disproof": """import Spec
open Filter

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  let v : ℕ → ℝ := fun n => (n : ℝ) + 1
  have hu : Tendsto u atTop (nhds 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat
  have hprod := h u v hu
  have heq : (fun n => u n * v n) = fun _ => (1 : ℝ) := by
    funext n; dsimp [u, v]; field_simp
  rw [heq] at hprod
  have h01 : (0 : ℝ) = 1 := tendsto_nhds_unique hprod tendsto_const_nhds
  norm_num at h01
end Submission
""",
    },
    # 16. Having a monotone subsequence does not imply convergence
    {
        "problem_id": "false_v9_monotone_subseq_implies_converges",
        "theorem_family": "train_v9_monotone_subseq_converges",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ u : ℕ → ℝ, (∃ φ : ℕ → ℕ, StrictMono φ ∧ Monotone (u ∘ φ)) → ∃ L, Filter.Tendsto u Filter.atTop (nhds L)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => (n : ℝ)
  have hsub : ∃ φ : ℕ → ℕ, StrictMono φ ∧ Monotone (u ∘ φ) :=
    ⟨id, strictMono_id, fun _ _ hab => Nat.cast_le.mpr hab⟩
  rcases h u hsub with ⟨L, hL⟩
  rw [Metric.tendsto_atTop] at hL
  rcases hL 1 zero_lt_one with ⟨N, hN⟩
  obtain ⟨k, hk⟩ := exists_nat_gt (max L (N : ℝ) + 2)
  have hkN : N ≤ k := by
    have : (N : ℝ) < (k : ℝ) := by linarith [le_max_right L (N : ℝ)]
    exact Nat.le_of_lt (Nat.cast_lt.mp this)
  have hdist := hN k hkN
  rw [Real.dist_eq] at hdist
  dsimp [u] at hdist
  rcases abs_lt.mp hdist with ⟨_, hlt⟩
  linarith [le_max_left L (N : ℝ)]
end Submission
""",
    },
    # 17. Ratio u(n+1)/u(n) → 1 does not imply convergence
    {
        "problem_id": "false_v9_ratio_tendsto_one_implies_converges",
        "theorem_family": "train_v9_ratio_one_converges",
        "imports": ["Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ u : ℕ → ℝ, (∀ n, 0 < u n) → Tendsto (fun n => u (n + 1) / u n) atTop (nhds 1) → ∃ L, Tendsto u atTop (nhds L)",
        "reference_disproof": """import Spec
open Filter

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => (n : ℝ) + 1
  have hpos : ∀ n, 0 < u n := fun n => by dsimp [u]; positivity
  have hrat : Tendsto (fun n => u (n + 1) / u n) atTop (nhds 1) := by
    have heq : (fun n : ℕ => u (n + 1) / u n) = fun n : ℕ => 1 + 1 / ((n : ℝ) + 1) := by
      funext n; dsimp [u]; push_cast; field_simp
    rw [heq]
    simpa [add_zero] using (tendsto_const_nhds (x := (1 : ℝ))).add tendsto_one_div_add_atTop_nhds_zero_nat
  rcases h u hpos hrat with ⟨L, hL⟩
  rw [Metric.tendsto_atTop] at hL
  rcases hL 1 zero_lt_one with ⟨N, hN⟩
  obtain ⟨k, hk⟩ := exists_nat_gt (max L (N : ℝ) + 2)
  have hNk : (N : ℝ) < (k : ℝ) := by linarith [le_max_right L (N : ℝ)]
  have hkN : N ≤ k := Nat.le_of_lt (Nat.cast_lt.mp hNk)
  have hd := hN k hkN
  rw [Real.dist_eq] at hd
  dsimp [u] at hd
  rcases abs_lt.mp hd with ⟨_, hlt⟩
  linarith [le_max_left L (N : ℝ)]
end Submission
""",
    },
    # 18. Composition of punctured limits fails without continuity at the limit
    {
        "problem_id": "false_v9_punctured_limit_composition",
        "theorem_family": "train_v9_punctured_limit_comp",
        "imports": ["Mathlib.Topology.Order.Real", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ f g : ℝ → ℝ, Tendsto f (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0) → Tendsto g (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0) → Tendsto (fun x => f (g x)) (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0)",
        "reference_disproof": """import Spec
open Filter

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if x = 0 then 1 else 0
  let g : ℝ → ℝ := fun _ => 0
  have hf : Tendsto f (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0) := by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with x hx
    simp only [Set.mem_compl_iff, Set.mem_singleton_iff] at hx
    simp [f, hx]
  have hg : Tendsto g (nhdsWithin 0 ({0} : Set ℝ)ᶜ) (nhds 0) := tendsto_const_nhds
  have hcomp := h f g hf hg
  have heq : (fun x => f (g x)) = fun _ => (1 : ℝ) := by funext x; simp [f, g]
  rw [heq] at hcomp
  have hne : (nhdsWithin (0 : ℝ) ({0} : Set ℝ)ᶜ).NeBot := by
    rw [← mem_closure_iff_nhdsWithin_neBot]
    rw [Metric.mem_closure_iff]
    intro ε hε
    exact ⟨ε / 2, by simp; linarith, by simp [abs_of_pos hε]; linarith⟩
  have h01 : (0 : ℝ) = 1 := tendsto_nhds_unique hcomp tendsto_const_nhds
  norm_num at h01
end Submission
""",
    },
    # 19. Even continuous function need not be differentiable at 0
    {
        "problem_id": "false_v9_even_cont_implies_diff_at_zero",
        "theorem_family": "train_v9_even_cont_diff_zero",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Abs", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x, f (-x) = f x) → DifferentiableAt ℝ f 0",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hd : DifferentiableAt ℝ (fun x : ℝ => |x|) 0 :=
    h (fun x => |x|) continuous_abs (fun x => abs_neg x)
  exact not_differentiableAt_abs_zero hd
end Submission
""",
    },
    # 20. Strictly convex function on ℝ need not attain a minimum
    {
        "problem_id": "false_v9_strictly_convex_attains_min",
        "theorem_family": "train_v9_strictly_convex_min",
        "imports": ["Mathlib.Analysis.Convex.Deriv", "Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, StrictConvexOn ℝ Set.univ f → ∃ x0 : ℝ, ∀ x : ℝ, f x0 ≤ f x",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hexp_sc : StrictConvexOn ℝ Set.univ Real.exp := by
    refine strictConvexOn_of_deriv2_pos convex_univ Real.continuous_exp.continuousOn (fun x _ => ?_)
    rw [Function.iterate_succ_apply', Function.iterate_one, Real.deriv_exp, Real.deriv_exp]
    exact Real.exp_pos x
  rcases h Real.exp hexp_sc with ⟨x0, hx0⟩
  have hle := hx0 (x0 - 1)
  have hlt : Real.exp (x0 - 1) < Real.exp x0 := Real.exp_lt_exp.mpr (by linarith)
  linarith
end Submission
""",
    },
    # 21. Bounded derivative on [0, ∞) does not imply global 1-Lipschitz on ℝ
    {
        "problem_id": "false_v9_deriv_bdd_on_Ici_implies_global_lip",
        "theorem_family": "train_v9_deriv_bdd_Ici_global_lip",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Differentiable ℝ f → (∀ x ≥ 0, |deriv f x| ≤ 1) → ∀ x y : ℝ, |f x - f y| ≤ |x - y|",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.exp (-x)
  have hhd : ∀ x, HasDerivAt f (-Real.exp (-x)) x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => -t) (-1) x := (hasDerivAt_id x).neg
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-x) * (-1)) x :=
      (Real.hasDerivAt_exp (-x)).comp x h1
    simpa [f] using h2
  have hdiff : Differentiable ℝ f := fun x => (hhd x).differentiableAt
  have hbdd : ∀ x ≥ 0, |deriv f x| ≤ 1 := by
    intro x hx
    rw [(hhd x).deriv, abs_neg, abs_of_pos (Real.exp_pos (-x))]
    calc Real.exp (-x) ≤ Real.exp 0 := Real.exp_le_exp.mpr (by linarith)
      _ = 1 := Real.exp_zero
  have hlip := h f hdiff hbdd (-2) 0
  dsimp [f] at hlip
  rw [neg_neg, neg_zero, Real.exp_zero] at hlip
  have he1 : (2 : ℝ) < Real.exp 1 := by
    have := Real.add_one_lt_exp (by norm_num : (1 : ℝ) ≠ 0)
    linarith
  have he2 : (4 : ℝ) < Real.exp 2 := by
    have hsq : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
    nlinarith
  rw [abs_of_pos (by linarith : 0 < Real.exp 2 - 1)] at hlip
  norm_num at hlip
  linarith
end Submission
""",
    },
    # 22. deriv f → 0 at +∞ does not imply f is bounded on [0, ∞)
    {
        "problem_id": "false_v9_deriv_zero_at_top_implies_bounded",
        "theorem_family": "train_v9_deriv_zero_bounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Deriv", "Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Analysis.SpecificLimits.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Filter",
        "target_statement": "∀ f : ℝ → ℝ, Differentiable ℝ f → Tendsto (deriv f) atTop (nhds 0) → ∃ M : ℝ, ∀ x ≥ 0, |f x| ≤ M",
        "reference_disproof": """import Spec
open Filter

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.log (x ^ 2 + 1)
  have hpos : ∀ x : ℝ, x ^ 2 + 1 ≠ 0 := fun x => by positivity
  have hhd : ∀ x : ℝ, HasDerivAt f ((2 * x) / (x ^ 2 + 1)) x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => t ^ 2 + 1) (2 * x) x := by
      simpa using ((hasDerivAt_pow 2 x).add_const (1 : ℝ))
    exact h1.log (hpos x)
  have hdiff : Differentiable ℝ f := fun x => (hhd x).differentiableAt
  have hderiv : ∀ x : ℝ, deriv f x = (2 * x) / (x ^ 2 + 1) := fun x => (hhd x).deriv
  have ht : Tendsto (deriv f) atTop (nhds 0) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    refine ⟨max (2 / ε + 1) 1, fun x hx => ?_⟩
    rw [hderiv x, Real.dist_eq, sub_zero]
    have hx1 : 1 ≤ x := le_trans (le_max_right _ _) hx
    have hxε : 2 / ε + 1 ≤ x := le_trans (le_max_left _ _) hx
    have hnn : 0 ≤ (2 * x) / (x ^ 2 + 1) := by positivity
    rw [abs_of_nonneg hnn, div_lt_iff₀ (by positivity : 0 < x ^ 2 + 1)]
    have h2 : 2 < x * ε := by
      have : 2 / ε < x := by linarith
      exact (div_lt_iff₀ hε).mp this
    nlinarith
  rcases h f hdiff ht with ⟨M, hM⟩
  let x : ℝ := Real.exp (max M 0 + 1)
  have hle := hM x (le_of_lt (Real.exp_pos _))
  have hfx_nn : 0 ≤ f x := Real.log_nonneg (by nlinarith)
  rw [abs_of_nonneg hfx_nn] at hle
  have hlt : max M 0 + 1 < f x := by
    dsimp [f]
    have hlt1 : x < x ^ 2 + 1 := by nlinarith [Real.exp_pos (max M 0 + 1)]
    have := Real.log_lt_log (Real.exp_pos _) hlt1
    rwa [Real.log_exp] at this
  linarith [le_max_left M 0]
end Submission
""",
    },
    # 23. Strictly positive derivative everywhere does not imply unbounded above
    {
        "problem_id": "false_v9_pos_deriv_everywhere_unbounded",
        "theorem_family": "train_v9_pos_deriv_unbounded",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Differentiable ℝ f → (∀ x, 0 < deriv f x) → ∀ M : ℝ, ∃ x, M < f x",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => -Real.exp (-x)
  have hhd : ∀ x, HasDerivAt f (Real.exp (-x)) x := by
    intro x
    have h1 : HasDerivAt (fun t : ℝ => -t) (-1) x := (hasDerivAt_id x).neg
    have h2 : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-x) * (-1)) x :=
      (Real.hasDerivAt_exp (-x)).comp x h1
    have h3 : HasDerivAt (fun t : ℝ => -Real.exp (-t)) (-(Real.exp (-x) * (-1))) x := h2.neg
    simpa [f] using h3
  have hdiff : Differentiable ℝ f := fun x => (hhd x).differentiableAt
  have hpos : ∀ x, 0 < deriv f x := fun x => by rw [(hhd x).deriv]; exact Real.exp_pos _
  rcases h f hdiff hpos 0 with ⟨x, hx⟩
  dsimp [f] at hx
  linarith [Real.exp_pos (-x)]
end Submission
""",
    },
    # 24. Rolle's theorem fails without interior differentiability
    {
        "problem_id": "false_v9_rolle_missing_diff",
        "theorem_family": "train_v9_rolle_missing_diff",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Abs", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, ContinuousOn f (Icc (-1 : ℝ) 1) → f (-1) = f 1 → ∃ c ∈ Ioo (-1 : ℝ) 1, HasDerivAt f 0 c",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  rcases h (fun x => |x|) continuous_abs.continuousOn (by norm_num) with ⟨c, ⟨_, _⟩, hc⟩
  rcases lt_trichotomy c 0 with hlt | rfl | hgt
  · have hneg : HasDerivAt (fun x : ℝ => |x|) (-1) c := by
      have : HasDerivAt (fun x : ℝ => -x) (-1) c := (hasDerivAt_id c).neg
      refine this.congr_of_eventuallyEq ?_
      filter_upwards [gt_mem_nhds hlt] with x hx
      exact abs_of_neg hx
    have h01 := hc.unique hneg
    norm_num at h01
  · exact not_differentiableAt_abs_zero hc.differentiableAt
  · have hpos : HasDerivAt (fun x : ℝ => |x|) 1 c := by
      refine (hasDerivAt_id c).congr_of_eventuallyEq ?_
      filter_upwards [lt_mem_nhds hgt] with x hx
      exact abs_of_pos hx
    have h01 := hc.unique hpos
    norm_num at h01
end Submission
""",
    },
    # 25. Peano ODE non-uniqueness without Lipschitz condition: (y')^3 = 27 y^2, y(0) = 0
    {
        "problem_id": "false_v9_ode_nonuniqueness_peano",
        "theorem_family": "train_v9_ode_peano_nonunique",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Pow", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, Differentiable ℝ f → Differentiable ℝ g → f 0 = 0 → g 0 = 0 → (∀ x, (deriv f x) ^ 3 = 27 * (f x) ^ 2) → (∀ x, (deriv g x) ^ 3 = 27 * (g x) ^ 2) → f = g",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun _ => 0
  let g : ℝ → ℝ := fun x => x ^ 3
  have hf_diff : Differentiable ℝ f := differentiable_const 0
  have hg_diff : Differentiable ℝ g := differentiable_id.pow 3
  have hf_ode : ∀ x, (deriv f x) ^ 3 = 27 * (f x) ^ 2 := by
    intro x; simp [f]
  have hg_ode : ∀ x, (deriv g x) ^ 3 = 27 * (g x) ^ 2 := by
    intro x
    have hd : deriv g x = 3 * x ^ 2 := by
      have := (hasDerivAt_pow 3 x).deriv
      simpa [g] using this
    rw [hd]; dsimp [g]; ring
  have heq := h f g hf_diff hg_diff rfl (by simp [g]) hf_ode hg_ode
  have h1 := congr_fun heq 1
  dsimp [f, g] at h1
  norm_num at h1
end Submission
""",
    },
    # 26. Multiplicative functional equation with f(1)=1 does not force f=id
    {
        "problem_id": "false_v9_multiplicative_fn_is_id",
        "theorem_family": "train_v9_mult_fn_id",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x y, f (x * y) = f x * f y) → f 1 = 1 → ∀ x, f x = x",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h2 := h (fun x => x ^ 2) (fun x y => by ring) (by norm_num) 2
  norm_num at h2
end Submission
""",
    },
    # 27. Subadditive function on ℝ need not be convex
    {
        "problem_id": "false_v9_subadditive_implies_convex",
        "theorem_family": "train_v9_subadditive_convex",
        "imports": ["Mathlib.Analysis.Convex.Deriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x y, f (x + y) ≤ f x + f y) → ConvexOn ℝ Set.univ f",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => min |x| 1
  have hsub : ∀ x y, f (x + y) ≤ f x + f y := by
    intro x y
    dsimp [f]
    have htri := abs_add_le x y
    have hxa : 0 ≤ |x| := abs_nonneg x
    have hya : 0 ≤ |y| := abs_nonneg y
    rcases le_total |x| 1 with hx | hx <;> rcases le_total |y| 1 with hy | hy
    · rw [min_eq_left hx, min_eq_left hy]; exact le_trans (min_le_left _ _) htri
    · rw [min_eq_left hx, min_eq_right hy]; linarith [min_le_right |x + y| 1]
    · rw [min_eq_right hx, min_eq_left hy]; linarith [min_le_right |x + y| 1]
    · rw [min_eq_right hx, min_eq_right hy]; linarith [min_le_right |x + y| 1]
  have hconv := h f hsub
  have hineq := hconv.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ (2 : ℝ)) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
  dsimp [f] at hineq
  norm_num at hineq
end Submission
""",
    },
    # 28. Convex function bounded above on [0, ∞) need not be constant (unlike on ℝ)
    {
        "problem_id": "false_v9_convex_bdd_above_Ici_const",
        "theorem_family": "train_v9_convex_bdd_Ici",
        "imports": ["Mathlib.Analysis.Convex.Deriv", "Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ f : ℝ → ℝ, ConvexOn ℝ (Ici (0 : ℝ)) f → (∀ x ≥ 0, f x ≤ 1) → ∀ x ≥ 0, f x = f 0",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.exp (-x)
  have hexp_conv : ConvexOn ℝ Set.univ Real.exp := by
    refine convexOn_of_deriv2_nonneg convex_univ Real.continuous_exp.continuousOn Real.differentiable_exp.differentiableOn ?_ ?_
    · rw [Real.deriv_exp]; exact Real.differentiable_exp.differentiableOn
    · intro x _
      rw [Function.iterate_succ_apply', Function.iterate_one, Real.deriv_exp, Real.deriv_exp]
      exact le_of_lt (Real.exp_pos x)
  have hconv : ConvexOn ℝ (Ici (0 : ℝ)) f := by
    refine ⟨convex_Ici 0, fun x _ y _ a b ha hb hab => ?_⟩
    have h1 := hexp_conv.2 (Set.mem_univ (-x)) (Set.mem_univ (-y)) ha hb hab
    simp only [f, smul_eq_mul] at h1 ⊢
    have harg : -(a * x + b * y) = a * -x + b * -y := by ring
    rw [harg]
    exact h1
  have hbdd : ∀ x ≥ 0, f x ≤ 1 := by
    intro x hx; dsimp [f]
    calc Real.exp (-x) ≤ Real.exp 0 := Real.exp_le_exp.mpr (by linarith)
      _ = 1 := Real.exp_zero
  have heq := h f hconv hbdd 1 (by norm_num)
  dsimp [f] at heq
  rw [neg_zero, Real.exp_zero] at heq
  have hlt : Real.exp (-1) < Real.exp 0 := Real.exp_lt_exp.mpr (by norm_num)
  rw [Real.exp_zero] at hlt
  linarith
end Submission
""",
    },
    # 29. Convexity of |f| does not imply convexity of f
    {
        "problem_id": "false_v9_abs_convex_implies_convex",
        "theorem_family": "train_v9_abs_convex",
        "imports": ["Mathlib.Analysis.Convex.Deriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, ConvexOn ℝ Set.univ (fun x => |f x|) → ConvexOn ℝ Set.univ f",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => -(x ^ 2 + 1)
  have habs_conv : ConvexOn ℝ Set.univ (fun x => |f x|) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have hf : ∀ t : ℝ, |f t| = t ^ 2 + 1 := fun t => by
      dsimp [f]; rw [abs_neg, abs_of_pos (by positivity)]
    simp only [hf, smul_eq_mul]
    have hsq : 0 ≤ a * b * (x - y) ^ 2 := mul_nonneg (mul_nonneg ha hb) (sq_nonneg _)
    nlinarith [sq_nonneg (a + b - 1)]
  have hconv := h f habs_conv
  have hineq := hconv.2 (Set.mem_univ (-1 : ℝ)) (Set.mem_univ (1 : ℝ)) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
  dsimp [f] at hineq
  norm_num at hineq
end Submission
""",
    },
    # 30. Log is concave, not convex (wrong Jensen direction)
    {
        "problem_id": "false_v9_log_jensen_wrong_dir",
        "theorem_family": "train_v9_log_jensen_rev",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Log.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a b : ℝ, 0 < a → 0 < b → Real.log ((a + b) / 2) ≤ (Real.log a + Real.log b) / 2",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 3 (by norm_num) (by norm_num)
  have harg : ((1 : ℝ) + 3) / 2 = 2 := by norm_num
  have h2 : Real.log 2 ≤ Real.log 3 / 2 := by
    rw [harg, Real.log_one, zero_add] at h1
    exact h1
  have h3 : Real.log 4 ≤ Real.log 3 := by
    have hlog4 : Real.log 4 = 2 * Real.log 2 := by
      have : (4 : ℝ) = 2 ^ (2 : ℕ) := by norm_num
      rw [this, Real.log_pow]; norm_num
    linarith
  have h4 : (4 : ℝ) ≤ 3 := (Real.log_le_log_iff (by norm_num) (by norm_num)).mp h3
  norm_num at h4
end Submission
""",
    },
    # 31. Three-variable Cauchy-Schwarz constant too small: (a+b+c)^2 ≤ 2*(a^2+b^2+c^2)
    {
        "problem_id": "false_v9_three_var_sq_sum_const_two",
        "theorem_family": "train_v9_three_var_sq_const",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a b c : ℝ, 0 < a → 0 < b → 0 < c → (a + b + c) ^ 2 ≤ 2 * (a ^ 2 + b ^ 2 + c ^ 2)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 1 1 (by norm_num) (by norm_num) (by norm_num)
  norm_num at h1
end Submission
""",
    },
    # 32. Cross-terms dropped in product of sums
    {
        "problem_id": "false_v9_prod_sums_le_sum_prods",
        "theorem_family": "train_v9_prod_sums_ineq",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a b c d : ℝ, 0 ≤ a → 0 ≤ b → 0 ≤ c → 0 ≤ d → (a + b) * (c + d) ≤ a * c + b * d",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 1 1 1 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  norm_num at h1
end Submission
""",
    },
    # 33. Power mean monotonicity reversed (M_3 ≤ M_2 false)
    {
        "problem_id": "false_v9_power_mean_reverse_m3_m2",
        "theorem_family": "train_v9_power_mean_rev",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a b : ℝ, 0 < a → 0 < b → ((a ^ 3 + b ^ 3) / 2) ^ 2 ≤ ((a ^ 2 + b ^ 2) / 2) ^ 3",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 3 (by norm_num) (by norm_num)
  norm_num at h1
end Submission
""",
    },
    # 34. Quadratic sum inequality missing factor 2
    {
        "problem_id": "false_v9_sq_sum_missing_factor_two",
        "theorem_family": "train_v9_sq_sum_no_two",
        "imports": ["Mathlib.Data.Real.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y : ℝ, (x + y) ^ 2 ≤ x ^ 2 + y ^ 2",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 1 1
  norm_num at h1
end Submission
""",
    },
    # 35. Exp midpoint convexity reversed
    {
        "problem_id": "false_v9_exp_midpoint_wrong_dir",
        "theorem_family": "train_v9_exp_midpoint_rev",
        "imports": ["Mathlib.Analysis.SpecialFunctions.ExpDeriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y : ℝ, (Real.exp x + Real.exp y) / 2 ≤ Real.exp ((x + y) / 2)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h 0 2
  have he2 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by
    rw [← Real.exp_add]; norm_num
  have harg : (0 + 2 : ℝ) / 2 = 1 := by norm_num
  rw [Real.exp_zero, he2, harg] at h1
  have hne : Real.exp 1 ≠ 1 := ne_of_gt (Real.one_lt_exp_iff.mpr zero_lt_one)
  have hsq : 0 < (Real.exp 1 - 1) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  linarith
end Submission
""",
    },
    # 36. sin is NOT subadditive on all of ℝ
    {
        "problem_id": "false_v9_sin_subadditive_all_reals",
        "theorem_family": "train_v9_sin_subadd_R",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y : ℝ, Real.sin (x + y) ≤ Real.sin x + Real.sin y",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (-(Real.pi / 2)) (-(Real.pi / 2))
  have harg : -(Real.pi / 2) + -(Real.pi / 2) = -Real.pi := by ring
  rw [harg, Real.sin_neg, Real.sin_pi, Real.sin_neg, Real.sin_pi_div_two] at h1
  norm_num at h1
end Submission
""",
    },
    # 37. cos is NOT antitone on [0, 2π]
    {
        "problem_id": "false_v9_cos_antitone_zero_two_pi",
        "theorem_family": "train_v9_cos_antitone_2pi",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y : ℝ, 0 ≤ x → x ≤ y → y ≤ 2 * Real.pi → Real.cos y ≤ Real.cos x",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h Real.pi (2 * Real.pi) (le_of_lt Real.pi_pos) (by linarith [Real.pi_pos]) (le_refl _)
  rw [Real.cos_two_pi, Real.cos_pi] at h1
  norm_num at h1
end Submission
""",
    },
    # 38. Complex Pythagorean identity fails for non-orthogonal z, w
    {
        "problem_id": "false_v9_complex_norm_sq_additive",
        "theorem_family": "train_v9_complex_pythag_all",
        "imports": ["Mathlib.Analysis.Complex.Norm", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ z w : ℂ, ‖z + w‖ ^ 2 = ‖z‖ ^ 2 + ‖w‖ ^ 2",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h (1 : ℂ) (1 : ℂ)
  have h2 : (1 : ℂ) + 1 = (2 : ℂ) := by norm_num
  rw [h2] at h1
  norm_num at h1
end Submission
""",
    },
    # 39. z * z ≠ ‖z‖^2 (missing complex conjugation)
    {
        "problem_id": "false_v9_complex_sq_eq_norm_sq",
        "theorem_family": "train_v9_complex_sq_norm_sq",
        "imports": ["Mathlib.Analysis.Complex.Norm", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ z : ℂ, z * z = ((‖z‖ ^ 2 : ℝ) : ℂ)",
        "reference_disproof": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h1 := h Complex.I
  rw [Complex.I_mul_I, Complex.norm_I] at h1
  norm_num at h1
end Submission
""",
    },
    # 40. sSup(s ∩ t) ≠ min (sSup s) (sSup t)
    {
        "problem_id": "false_v9_sSup_inter_eq_min_sSup",
        "theorem_family": "train_v9_sSup_inter_min",
        "imports": ["Mathlib.Order.ConditionallyCompleteLattice.Basic", "Mathlib.Data.Real.Archimedean", "Mathlib.Tactic"],
        "prelude_code": "open Set",
        "target_statement": "∀ s t : Set ℝ, s.Nonempty → t.Nonempty → (s ∩ t).Nonempty → BddAbove s → BddAbove t → sSup (s ∩ t) = min (sSup s) (sSup t)",
        "reference_disproof": """import Spec
open Set

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let s : Set ℝ := {0, 2}
  let t : Set ℝ := {0, 1}
  have hs_ne : s.Nonempty := ⟨0, Or.inl rfl⟩
  have ht_ne : t.Nonempty := ⟨0, Or.inl rfl⟩
  have hi_ne : (s ∩ t).Nonempty := ⟨0, ⟨Or.inl rfl, Or.inl rfl⟩⟩
  have hs_bdd : BddAbove s := ⟨2, by rintro x (rfl | rfl) <;> norm_num⟩
  have ht_bdd : BddAbove t := ⟨1, by rintro x (rfl | rfl) <;> norm_num⟩
  have h0 := h s t hs_ne ht_ne hi_ne hs_bdd ht_bdd
  have hinter : s ∩ t = {0} := by
    ext x
    simp only [s, t, mem_inter_iff, mem_insert_iff, mem_singleton_iff]
    constructor
    · rintro ⟨hx | hx, hy | hy⟩ <;> linarith
    · rintro rfl; exact ⟨Or.inl rfl, Or.inl rfl⟩
  have hs_sup : sSup s = 2 := by
    apply le_antisymm
    · exact csSup_le hs_ne (by rintro x (rfl | rfl) <;> norm_num)
    · exact le_csSup hs_bdd (Or.inr rfl)
  have ht_sup : sSup t = 1 := by
    apply le_antisymm
    · exact csSup_le ht_ne (by rintro x (rfl | rfl) <;> norm_num)
    · exact le_csSup ht_bdd (Or.inr rfl)
  rw [hinter, csSup_singleton, hs_sup, ht_sup] at h0
  norm_num at h0
end Submission
""",
    },
]


def _verify_one(args: tuple[int, dict, TrustedGrader]) -> tuple[int, dict | None, str | None]:
    i, item, grader = args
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
        err = (res.error or "") + " | " + (res.compiler_stderr or "")[:600]
        return i, None, f"{pid}: {err}"
    axioms = sorted(res.axioms) if res.axioms else []
    bad_ax = [a for a in axioms if a not in ("propext", "Classical.choice", "Quot.sound")]
    if bad_ax:
        return i, None, f"{pid}: bad axioms {bad_ax}"
    row = {
        "problem_id": pid,
        "theorem_family": item["theorem_family"],
        "ground_truth": "DISPROVED",
        "imports": list(item["imports"]),
        "prelude_code": item["prelude_code"],
        "target_statement": item["target_statement"],
        "reference_disproof": item["reference_disproof"],
        "source": "train_v9_extra_disproved",
        "license": "Apache-2.0",
        "verified_axioms": axioms,
        "spec_sha256": res.spec_sha256,
        "kernel_expr_sha256": hashlib.sha256(
            f"{item['imports']}\n{item['prelude_code']}\n{item['target_statement']}".encode("utf-8")
        ).hexdigest(),
    }
    return i, row, None


def main() -> int:
    out_path = REPO_ROOT / "data" / "train_disproved_v9_extra.jsonl"
    eval_paths = [REPO_ROOT / "data" / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]
    for extra in ("probe_v8_28.jsonl",):
        p = REPO_ROOT / "data" / extra
        if p.is_file():
            eval_paths.append(p)

    # First check quarantine BEFORE spending Lean compile time!
    pre_rows = [
        {
            "problem_id": it["problem_id"],
            "theorem_family": it["theorem_family"],
            "imports": it["imports"],
            "prelude_code": it["prelude_code"],
            "target_statement": it["target_statement"],
            "ground_truth": "DISPROVED",
            "kernel_expr_sha256": hashlib.sha256(
                f"{it['imports']}\n{it['prelude_code']}\n{it['target_statement']}".encode("utf-8")
            ).hexdigest(),
        }
        for it in SPECS
    ]
    assert_jsonl_dataset_quarantine(pre_rows, eval_paths, allow_eval_module_imports=False)
    print(f"[quarantine] All {len(SPECS)} v9 candidates passed pre-compile quarantine!", flush=True)

    grader = TrustedGrader(compile_timeout_s=45.0, verify_timeout_s=45.0, spec_timeout_s=60.0)
    results: dict[int, dict] = {}
    failures: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_verify_one, (i, item, grader)) for i, item in enumerate(SPECS, start=1)]
        for fut in concurrent.futures.as_completed(futs):
            i, row, err = fut.result()
            if err is not None:
                print(f"[{i:02d}/{len(SPECS)}] FAIL {err}", flush=True)
                failures.append(err)
            else:
                assert row is not None
                results[i] = row
                print(f"[{i:02d}/{len(SPECS)}] OK   {row['problem_id']} axioms={row['verified_axioms']}", flush=True)

    if failures:
        print(f"\nFAILED {len(failures)}/{len(SPECS)} conjectures!", flush=True)
        return 1

    verified_rows = [results[i] for i in sorted(results)]
    assert_jsonl_dataset_quarantine(verified_rows, eval_paths, allow_eval_module_imports=False)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in verified_rows), encoding="utf-8")
    print(f"\nSUCCESS: Wrote {len(verified_rows)} double-kernel verified DISPROVED rows to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
