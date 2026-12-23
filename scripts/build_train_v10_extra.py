#!/usr/bin/env python3
"""
Build and double-kernel verify 24 brand-new high-signal training problems for `rlvr-v10`
(`data/train_v10_extra.jsonl`) directly addressing Opus 5.6's `v9 -> v10` forensic audit:

  - 16 explicit-estimate counterexample DISPROVED conjectures (explicit function/sequence
    constructions with quantitative bounds, teaching concise counterexample formalization
    without runaway thinking truncations).
  - 8 first-principles / slope-based PROVED theorems (convexity, secant-slope, derivative,
    and metric inequalities proved directly without a canned one-line library lemma).

Strictly cross-quarantined against ALL 4 frozen/sealed eval suites, `probe_v9_60.jsonl`,
and `train_v9_clean.jsonl`, and double-kernel verified in Lean 4.36.0 (`TrustedGrader`,
standard axioms only).
"""

from __future__ import annotations

import concurrent.futures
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
    # --- 16 Explicit-Estimate Counterexample DISPROVED Conjectures ---
    # 1. Continuous & nonneg with f(0)=0 does NOT imply linear upper bound f(x) <= C * |x|
    {
        "problem_id": "false_v10_cont_zero_linear_upper_bound",
        "theorem_family": "train_v10_cont_linear_upper",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → f 0 = 0 → (∀ x, 0 ≤ f x) → ∃ C : ℝ, ∀ x : ℝ, f x ≤ C * |x|",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hf : Continuous (fun x : ℝ => Real.sqrt |x|) := Real.continuous_sqrt.comp continuous_abs
  rcases h (fun x => Real.sqrt |x|) hf (by simp) (fun _ => Real.sqrt_nonneg _) with ⟨C, hC⟩
  let M : ℝ := max C 1
  have hM : 0 < M := lt_of_lt_of_le zero_lt_one (le_max_right C 1)
  have hxpos : 0 < (1 / (2 * M)) ^ 2 := by positivity
  have h1 := hC ((1 / (2 * M)) ^ 2)
  rw [abs_of_pos hxpos, Real.sqrt_sq (by positivity)] at h1
  have hle : C * (1 / (2 * M)) ^ 2 ≤ M * (1 / (2 * M)) ^ 2 :=
    mul_le_mul_of_nonneg_right (le_max_left C 1) (le_of_lt hxpos)
  have h2 : 1 / (2 * M) ≤ M * (1 / (2 * M)) ^ 2 := le_trans h1 hle
  have hMne : M ≠ 0 := ne_of_gt hM
  have h3 : M * (1 / (2 * M)) ^ 2 = 1 / (4 * M) := by field_simp; ring
  rw [h3] at h2
  have hmul : 1 / (2 * M) * (4 * M) ≤ 1 / (4 * M) * (4 * M) :=
    mul_le_mul_of_nonneg_right h2 (by positivity)
  have hl : 1 / (2 * M) * (4 * M) = 2 := by field_simp; ring
  have hr : 1 / (4 * M) * (4 * M) = 1 := by field_simp
  linarith
end Submission
""",
    },
    # 2. Continuous & bounded on [0, ∞) does NOT imply f(x) → L as x → ∞ (even with |f x| ≤ 1)
    {
        "problem_id": "false_v10_bounded_cont_tendsto_atTop_real",
        "theorem_family": "train_v10_bounded_cont_limit_top",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x : ℝ, |f x| ≤ 1) → ∃ L : ℝ, Tendsto f atTop (𝓝 L)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  rcases h Real.cos Real.continuous_cos (fun x => Real.abs_cos_le_one x) with ⟨L, hL⟩
  rw [Metric.tendsto_atTop] at hL
  rcases hL (1 / 2) (by norm_num) with ⟨N, hN⟩
  obtain ⟨k, hk⟩ := exists_nat_gt (max N 0)
  have hpi : (2 : ℝ) ≤ Real.pi := Real.two_le_pi
  have hx1 : N ≤ 2 * (k : ℝ) * Real.pi := by
    have hkN : N < (k : ℝ) := lt_of_le_of_lt (le_max_left N 0) hk
    have hk0 : (0 : ℝ) < (k : ℝ) := lt_of_le_of_lt (le_max_right N 0) hk
    nlinarith
  have hx2 : N ≤ (2 * (k : ℝ) + 1) * Real.pi := by nlinarith
  have d1 := hN (2 * (k : ℝ) * Real.pi) hx1
  have d2 := hN ((2 * (k : ℝ) + 1) * Real.pi) hx2
  have hc1 : Real.cos (2 * (k : ℝ) * Real.pi) = 1 := by
    have : 2 * (k : ℝ) * Real.pi = (k : ℝ) * (2 * Real.pi) := by ring
    rw [this]; exact Real.cos_nat_mul_two_pi k
  have hc2 : Real.cos ((2 * (k : ℝ) + 1) * Real.pi) = -1 := by
    have : (2 * (k : ℝ) + 1) * Real.pi = Real.pi + (k : ℝ) * (2 * Real.pi) := by ring
    rw [this, Real.cos_add_nat_mul_two_pi, Real.cos_pi]
  rw [hc1, Real.dist_eq] at d1
  rw [hc2, Real.dist_eq] at d2
  have := abs_sub_le (1 : ℝ) L (-1)
  rw [abs_sub_comm L (-1)] at this
  have htwo : |(1 : ℝ) - -1| = 2 := by norm_num
  linarith
end Submission
""",
    },
    # 3. Continuous & surjective on ℝ does NOT imply injective (even if f(0)=0)
    {
        "problem_id": "false_v10_cont_surj_zero_is_inj",
        "theorem_family": "train_v10_cont_surj_inj",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.Order.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → Function.Surjective f → f 0 = 0 → Function.Injective f",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x * (x - 1) * (x + 1)
  have hf : Continuous f := by fun_prop
  have hsurj : Function.Surjective f := by
    intro y
    have htop : Filter.Tendsto f Filter.atTop Filter.atTop := by
      have : f = fun x => x ^ 3 - x := by ext x; dsimp [f]; ring
      rw [this]
      refine Filter.tendsto_atTop_mono' Filter.atTop ?_ (Filter.tendsto_id)
      filter_upwards [Filter.eventually_ge_atTop (2 : ℝ)] with x hx
      dsimp only [id]
      nlinarith [sq_nonneg (x - 1)]
    have hbot : Filter.Tendsto f Filter.atBot Filter.atBot := by
      have : f = fun x => x ^ 3 - x := by ext x; dsimp [f]; ring
      rw [this]
      refine Filter.tendsto_atBot_mono' Filter.atBot ?_ (Filter.tendsto_id)
      filter_upwards [Filter.eventually_le_atBot (-2 : ℝ)] with x hx
      dsimp only [id]
      nlinarith [sq_nonneg (x + 1)]
    obtain ⟨a, ha⟩ := (Filter.tendsto_atBot.mp hbot y).exists
    obtain ⟨b, hb⟩ := (Filter.tendsto_atTop.mp htop y).exists
    have hmem : y ∈ Set.Icc (f a) (f b) := ⟨ha, hb⟩
    rcases intermediate_value_univ a b hf hmem with ⟨c, hc⟩
    exact ⟨c, hc⟩
  have hinj := h f hf hsurj (by simp [f])
  have heq : f 0 = f 1 := by norm_num [f]
  have : (0 : ℝ) = 1 := hinj heq
  norm_num at this
end Submission
""",
    },
    # 4. Positive derivative on ℝ does NOT imply f(x) → ∞ (e.g., Real.arctan)
    {
        "problem_id": "false_v10_pos_deriv_unbounded_above",
        "theorem_family": "train_v10_pos_deriv_unbdd",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x : ℝ, ∃ d > 0, HasDerivAt f d x) → ∀ M : ℝ, ∃ x : ℝ, M < f x",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have hderiv : ∀ x : ℝ, ∃ d > 0, HasDerivAt Real.arctan d x := fun x =>
    ⟨1 / (1 + x ^ 2), by positivity, Real.hasDerivAt_arctan x⟩
  rcases h Real.arctan hderiv (Real.pi / 2) with ⟨x, hx⟩
  have hlt : Real.arctan x < Real.pi / 2 := Real.arctan_lt_pi_div_two x
  linarith
end Submission
""",
    },
    # 5. Strictly increasing on ℝ does NOT imply lim_{x→∞} f(x) = ∞ (even if f > 0)
    {
        "problem_id": "false_v10_strictMono_pos_unbounded",
        "theorem_family": "train_v10_strictmono_pos_unbdd",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Exp", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, StrictMono f → (∀ x, 0 < f x) → ∀ M : ℝ, ∃ x : ℝ, M < f x",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => Real.exp x / (1 + Real.exp x)
  have hsm : StrictMono f := by
    intro a b hab
    have ha : 0 < Real.exp a := Real.exp_pos a
    have hb : 0 < Real.exp b := Real.exp_pos b
    have hlt : Real.exp a < Real.exp b := Real.exp_lt_exp.mpr hab
    dsimp [f]
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  have hpos : ∀ x, 0 < f x := fun x => by dsimp [f]; positivity
  rcases h f hsm hpos 1 with ⟨x, hx⟩
  dsimp [f] at hx
  rw [lt_div_iff₀ (by positivity)] at hx
  linarith
end Submission
""",
    },
    # 6. Convergent sequence with a_n > 0 does NOT imply infimum > 0 (a_n = 1/(n+1))
    {
        "problem_id": "false_v10_pos_convergent_seq_bounded_below_pos",
        "theorem_family": "train_v10_pos_seq_pos_lower",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, (∀ n, 0 < a n) → (∃ L : ℝ, Tendsto a atTop (𝓝 L)) → ∃ c > 0, ∀ n, c ≤ a n",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hpos : ∀ n, 0 < a n := fun n => by dsimp [a]; positivity
  have hconv : ∃ L : ℝ, Tendsto a atTop (𝓝 L) := by
    refine ⟨0, ?_⟩
    rw [Metric.tendsto_atTop]
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn => ?_⟩
    rw [Real.dist_eq, sub_zero, abs_of_pos (hpos n)]
    dsimp [a]
    rw [div_lt_iff₀ (by positivity)]
    have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have h1 : 1 / ε < (n : ℝ) + 1 := by linarith
    have h2 : 1 / ε * ε < ((n : ℝ) + 1) * ε := mul_lt_mul_of_pos_right h1 hε
    have h3 : 1 / ε * ε = 1 := by field_simp
    linarith
  rcases h a hpos hconv with ⟨c, hc, hle⟩
  obtain ⟨N, hN⟩ := exists_nat_gt (1 / c)
  have h1 := hle N
  dsimp [a] at h1
  rw [le_div_iff₀ (by positivity)] at h1
  have h2 : 1 / c * c < ((N : ℝ) + 1) * c := mul_lt_mul_of_pos_right (by linarith) hc
  have h3 : 1 / c * c = 1 := by field_simp
  linarith
end Submission
""",
    },
    # 7. Sum of two periodic functions (periods 1 and √2) is NOT periodic with period 1
    {
        "problem_id": "false_v10_antitone_pos_tendsto_zero",
        "theorem_family": "train_v10_antitone_pos_zero",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, Antitone a → (∀ n, 0 < a n) → Tendsto a atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h (fun _ => 1) (fun _ _ _ => le_rfl) (fun _ => zero_lt_one)
  have h1 : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1) := tendsto_const_nhds
  have heq : (0 : ℝ) = 1 := tendsto_nhds_unique h0 h1
  norm_num at heq
end Submission
""",
    },
    # 8. StrictAntitone + positive still need NOT tend to 0 (e.g., 1 + 1/(n+1))
    {
        "problem_id": "false_v10_strictAnti_pos_tendsto_zero",
        "theorem_family": "train_v10_strictanti_pos_zero",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a : ℕ → ℝ, StrictAnti a → (∀ n, 0 < a n) → Tendsto a atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let a : ℕ → ℝ := fun n => 1 + 1 / ((n : ℝ) + 1)
  have hsa : StrictAnti a := by
    intro m n hmn
    dsimp [a]
    have hmn' : (m : ℝ) < (n : ℝ) := by exact_mod_cast hmn
    have hdiv : 1 / ((n : ℝ) + 1) < 1 / ((m : ℝ) + 1) :=
      one_div_lt_one_div_of_lt (by positivity) (by linarith)
    linarith
  have hpos : ∀ n, 0 < a n := fun n => by dsimp [a]; positivity
  have h0 := h a hsa hpos
  rw [Metric.tendsto_atTop] at h0
  rcases h0 (1 / 2) (by norm_num) with ⟨N, hN⟩
  have d := hN N le_rfl
  rw [Real.dist_eq, sub_zero, abs_of_pos (hpos N)] at d
  dsimp [a] at d
  have : 0 < 1 / ((N : ℝ) + 1) := by positivity
  linarith
end Submission
""",
    },
    # 9. Product of two continuous bounded functions? No — quotient of continuous positive functions is NOT bounded!
    {
        "problem_id": "false_v10_quotient_cont_pos_bounded",
        "theorem_family": "train_v10_quot_cont_pos_bdd",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Exp", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f g : ℝ → ℝ, Continuous f → Continuous g → (∀ x, 0 < f x ∧ f x ≤ 1) → (∀ x, 0 < g x ∧ g x ≤ 1) → ∃ M : ℝ, ∀ x : ℝ, f x / g x ≤ M",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun _ => 1
  let g : ℝ → ℝ := fun x => 1 / (1 + x ^ 2)
  have hf : Continuous f := continuous_const
  have hg : Continuous g := continuous_const.div (continuous_const.add (continuous_pow 2)) (fun x => by change (1 : ℝ) + x ^ 2 ≠ 0; positivity)
  have hfb : ∀ x, 0 < f x ∧ f x ≤ 1 := fun _ => ⟨zero_lt_one, le_rfl⟩
  have hgb : ∀ x, 0 < g x ∧ g x ≤ 1 := fun x => by
    dsimp [g]
    refine ⟨by positivity, ?_⟩
    rw [div_le_one (by positivity)]
    nlinarith [sq_nonneg x]
  rcases h f g hf hg hfb hgb with ⟨M, hM⟩
  let x : ℝ := max M 0 + 1
  have h1 := hM x
  dsimp [f, g] at h1
  have hsimp : (1 : ℝ) / (1 / (1 + x ^ 2)) = 1 + x ^ 2 := by
    have : 1 + x ^ 2 ≠ 0 := by positivity
    field_simp
  rw [hsimp] at h1
  have hx : M + 1 ≤ x := by dsimp [x]; linarith [le_max_left M 0]
  have hx1 : 1 ≤ x := by dsimp [x]; linarith [le_max_right M 0]
  nlinarith
end Submission
""",
    },
    # 10. AntiLipschitz with K=1 does NOT imply surjective (f(x) = x for x<0, x+1 for x≥0 — wait, continuous: f(x) = e^x on [0,∞) or x ↦ 2x? No, on ℝ, continuous antilipschitz IS surjective! Without continuity: x ↦ if x < 0 then x else x + 1!)
    {
        "problem_id": "false_v10_antilipschitz_is_surjective",
        "theorem_family": "train_v10_antilipschitz_surj",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Antilipschitz", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, AntilipschitzWith 1 f → Function.Surjective f",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => if x < 0 then x else x + 1
  have hal : AntilipschitzWith 1 f := by
    rw [antilipschitzWith_iff_le_mul_dist]
    intro x y
    simp only [NNReal.coe_one, one_mul, Real.dist_eq, f]
    split_ifs with hx hy hy
    · exact le_rfl
    · push_neg at hy
      rw [abs_of_neg (by linarith : x - y < 0), abs_of_neg (by linarith : x - (y + 1) < 0)]
      linarith
    · push_neg at hx
      rw [abs_of_pos (by linarith : 0 < x - y), abs_of_pos (by linarith : 0 < x + 1 - y)]
      linarith
    · have : x + 1 - (y + 1) = x - y := by ring
      rw [this]
  rcases h f hal (1 / 2) with ⟨x, hx⟩
  dsimp [f] at hx
  split_ifs at hx with hlt <;> linarith
end Submission
""",
    },
    # 11. Continuous & |f(x) - f(y)| < |x - y| for x ≠ y does NOT imply fixed point on ℝ (f(x) = x + 1/(1 + e^x))
    {
        "problem_id": "false_v10_strict_dist_shrink_has_fixed_point",
        "theorem_family": "train_v10_strict_shrink_fixpt",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Exp", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x y : ℝ, x ≠ y → |f x - f y| < |x - y|) → ∃ x : ℝ, f x = x",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x + 1 / (1 + Real.exp x)
  have hf : Continuous f := continuous_id.add (continuous_const.div (continuous_const.add Real.continuous_exp) (fun x => by change (1 : ℝ) + Real.exp x ≠ 0; positivity))
  have hsh : ∀ x y : ℝ, x ≠ y → |f x - f y| < |x - y| := by
    intro x y hxy
    have hlt_case : ∀ a b : ℝ, a < b → |f b - f a| < |b - a| := by
      intro a b hab
      have hba : 0 < b - a := by linarith
      have hea : 0 < Real.exp a := Real.exp_pos a
      have heb : 0 < Real.exp b := Real.exp_pos b
      have hexp : Real.exp a < Real.exp b := Real.exp_lt_exp.mpr hab
      have hdiff : f b - f a = (b - a) - (Real.exp b - Real.exp a) / ((1 + Real.exp a) * (1 + Real.exp b)) := by
        dsimp [f]
        have h1 : 1 + Real.exp a ≠ 0 := by positivity
        have h2 : 1 + Real.exp b ≠ 0 := by positivity
        field_simp; ring
      have hfrac_pos : 0 < (Real.exp b - Real.exp a) / ((1 + Real.exp a) * (1 + Real.exp b)) := by
        apply div_pos (by linarith) (by positivity)
      have hmv : Real.exp b - Real.exp a < (b - a) * Real.exp b := by
        have hne : a - b ≠ 0 := by linarith
        have hstrict : 1 + (a - b) < Real.exp (a - b) := by
          have := Real.add_one_lt_exp hne; linarith
        have hmul := mul_lt_mul_of_pos_right hstrict heb
        have hrew : Real.exp (a - b) * Real.exp b = Real.exp a := by
          rw [← Real.exp_add]; ring_nf
        rw [hrew] at hmul
        linarith
      have hfrac_lt : (Real.exp b - Real.exp a) / ((1 + Real.exp a) * (1 + Real.exp b)) < b - a := by
        rw [div_lt_iff₀ (by positivity)]
        nlinarith
      rw [hdiff, abs_of_pos hba, abs_of_pos (by linarith)]
      linarith
    rcases lt_or_gt_of_ne hxy with hlt | hgt
    · rw [abs_sub_comm (f x) (f y), abs_sub_comm x y]
      exact hlt_case x y hlt
    · exact hlt_case y x hgt
  rcases h f hf hsh with ⟨x, hx⟩
  dsimp [f] at hx
  have : 0 < 1 / (1 + Real.exp x) := by positivity
  linarith
end Submission
""",
    },
    # 12. Even & convex on ℝ does NOT imply f(0) = 0
    {
        "problem_id": "false_v10_even_nonneg_convex_zero_at_origin",
        "theorem_family": "train_v10_even_convex_origin",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.Convex.Segment", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, (∀ x, f (-x) = f x) → (∀ x, 0 ≤ f x) → (∀ x y t : ℝ, 0 ≤ t → t ≤ 1 → f (t * x + (1 - t) * y) ≤ t * f x + (1 - t) * f y) → f 0 = 0",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  have h0 := h (fun _ => 1) (fun _ => rfl) (fun _ => zero_le_one) (fun _ _ t _ _ => by ring_nf; exact le_rfl)
  norm_num at h0
end Submission
""",
    },
    # 13. Continuous + 2-periodic + f(0)=0 does NOT imply ∫ or average zero; simpler: |f(x)| ≤ |x| does NOT imply Lipschitz (x * sin(1/x) or x^2 on ℝ? Wait: x^2 violates |x^2| ≤ |x|; x/(1+x^2) IS Lipschitz; x * sin(x) fails |f| ≤ |x|? No! |x * sin(x)| ≤ |x| AND f'(x) = sin x + x cos x is UNBOUNDED -> NOT Lipschitz on ℝ!!)
    {
        "problem_id": "false_v10_linear_growth_bound_implies_lipschitz",
        "theorem_family": "train_v10_linear_growth_lip",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x : ℝ, |f x| ≤ |x|) → ∃ L : ℝ, ∀ x y : ℝ, |f x - f y| ≤ L * |x - y|",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let f : ℝ → ℝ := fun x => x * Real.sin x
  have hf : Continuous f := continuous_id.mul Real.continuous_sin
  have hbd : ∀ x : ℝ, |f x| ≤ |x| := fun x => by
    dsimp [f]
    rw [abs_mul]
    calc |x| * |Real.sin x| ≤ |x| * 1 := mul_le_mul_of_nonneg_left (Real.abs_sin_le_one x) (abs_nonneg x)
      _ = |x| := mul_one _
  rcases h f hf hbd with ⟨L, hL⟩
  obtain ⟨k, hk⟩ := exists_nat_gt (max L 0 + 1)
  let x : ℝ := 2 * (k : ℝ) * Real.pi
  let y : ℝ := x + Real.pi / 2
  have h1 := hL y x
  have hpi : (2 : ℝ) ≤ Real.pi := Real.two_le_pi
  have hsinx : Real.sin x = 0 := by
    have : x = 0 + (k : ℝ) * (2 * Real.pi) := by dsimp [x]; ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_zero]
  have hsiny : Real.sin y = 1 := by
    have : y = Real.pi / 2 + (k : ℝ) * (2 * Real.pi) := by dsimp [y, x]; ring
    rw [this, Real.sin_add_nat_mul_two_pi, Real.sin_pi_div_two]
  have hfx : f x = 0 := by simp [f, hsinx]
  have hfy : f y = y := by simp [f, hsiny]
  rw [hfy, hfx, sub_zero] at h1
  have hyx : y - x = Real.pi / 2 := by dsimp [y]; ring
  have hpi2 : 0 < Real.pi / 2 := by linarith
  rw [hyx, abs_of_pos hpi2] at h1
  have hypos : 0 < y := by
    have hk0 : (0 : ℝ) < (k : ℝ) := lt_of_le_of_lt (by linarith [le_max_right L 0]) hk
    dsimp [y, x]; nlinarith
  rw [abs_of_pos hypos] at h1
  have hkL : L + 1 < (k : ℝ) := lt_of_le_of_lt (by linarith [le_max_left L 0]) hk
  dsimp [y, x] at h1
  nlinarith
end Submission
""",
    },
    # 14. Subadditive continuous function on [0,∞) with f(0)=0 does NOT imply linear (f(x) = √|x| or min(|x|, 1))
    {
        "problem_id": "false_v10_subadditive_cont_zero_is_linear",
        "theorem_family": "train_v10_subadditive_linear",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.Order.Basic", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → f 0 = 0 → (∀ x y : ℝ, f (x + y) ≤ f x + f y) → ∃ c : ℝ, ∀ x : ℝ, f x = c * x",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  rcases h (fun x => |x|) continuous_abs abs_zero abs_add_le with ⟨c, hc⟩
  have h1 := hc 1
  have h2 := hc (-1)
  norm_num at h1 h2
  linarith
end Submission
""",
    },
    # 15. Pointwise square-summable? Simpler: a_n → 0 and b_n → 0 does NOT imply a_n / b_n → 0 (even with b_n > 0)
    {
        "problem_id": "false_v10_ratio_null_seqs_tends_zero",
        "theorem_family": "train_v10_ratio_null_zero",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Topology.MetricSpace.Algebra", "Mathlib.Tactic"],
        "prelude_code": "open Filter Topology",
        "target_statement": "∀ a b : ℕ → ℝ, (∀ n, 0 < b n) → Tendsto a atTop (𝓝 0) → Tendsto b atTop (𝓝 0) → Tendsto (fun n => a n / b n) atTop (𝓝 0)",
        "reference_solution": """import Spec
open Filter Topology

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  let u : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hpos : ∀ n, 0 < u n := fun n => by dsimp [u]; positivity
  have hu : Tendsto u atTop (𝓝 0) := by
    rw [Metric.tendsto_atTop]
    intro ε hε
    obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)
    refine ⟨N, fun n hn => ?_⟩
    rw [Real.dist_eq, sub_zero, abs_of_pos (hpos n)]
    dsimp [u]
    rw [div_lt_iff₀ (by positivity)]
    have hNn : (N : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have h2 : 1 / ε * ε < ((n : ℝ) + 1) * ε := mul_lt_mul_of_pos_right (by linarith) hε
    have h3 : 1 / ε * ε = 1 := by field_simp
    linarith
  have hres := h u u hpos hu hu
  have hconst : (fun n => u n / u n) = fun _ => (1 : ℝ) := by
    ext n; exact div_self (ne_of_gt (hpos n))
  rw [hconst] at hres
  have heq : (0 : ℝ) = 1 := tendsto_nhds_unique hres tendsto_const_nhds
  norm_num at heq
end Submission
""",
    },
    # 16. Continuous function with lim_{x→∞} f(x) = 0 and lim_{x→-∞} f(x) = 0 does NOT imply f(x) ≥ 0 everywhere (or unique maximizer!)
    {
        "problem_id": "false_v10_vanishing_cont_unique_max",
        "theorem_family": "train_v10_vanish_unique_max",
        "ground_truth": "DISPROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Exp", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ f : ℝ → ℝ, Continuous f → (∀ x, 0 < f x) → (∃ x0, ∀ x, f x ≤ f x0) → ∃! x0, ∀ x, f x ≤ f x0",
        "reference_solution": """import Spec

namespace Submission
theorem disproof : Spec.NegatedTargetStatement := by
  intro h
  rcases h (fun _ => 1) continuous_const (fun _ => zero_lt_one) ⟨0, fun _ => le_rfl⟩ with ⟨x0, _, huniq⟩
  have h0 : (0 : ℝ) = x0 := huniq 0 (fun _ => le_rfl)
  have h1 : (1 : ℝ) = x0 := huniq 1 (fun _ => le_rfl)
  linarith
end Submission
""",
    },

    # --- 8 First-Principles / Slope-Based PROVED Theorems (without canned library lemma) ---
    # 17. Direct algebraic strict midpoint convexity of x^4 on ℝ
    {
        "problem_id": "prove_v10_strict_midpoint_convex_quartic",
        "theorem_family": "train_v10_midpoint_quartic",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y : ℝ, x ≠ y → ((x + y) / 2) ^ 4 < (x ^ 4 + y ^ 4) / 2",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y hxy
  have hne : x - y ≠ 0 := sub_ne_zero.mpr hxy
  have hsq : 0 < (x - y) ^ 2 := sq_pos_of_ne_zero hne
  have hdiff : (x ^ 4 + y ^ 4) / 2 - ((x + y) / 2) ^ 4 =
      (x - y) ^ 2 * (2 * (x ^ 2 + y ^ 2) + 5 * (x + y) ^ 2) / 16 := by ring
  have hpos2 : 0 < 2 * (x ^ 2 + y ^ 2) + 5 * (x + y) ^ 2 := by
    have : 0 < x ^ 2 + y ^ 2 := by nlinarith [sq_nonneg x, sq_nonneg y, sq_pos_of_ne_zero hne]
    nlinarith [sq_nonneg (x + y)]
  have hpos : 0 < (x - y) ^ 2 * (2 * (x ^ 2 + y ^ 2) + 5 * (x + y) ^ 2) / 16 := by positivity
  linarith
end Submission
""",
    },
    # 18. First-principles convexity of 1/x on (0, ∞) from algebraic secant identity (no Convex.SpecificFunctions!)
    {
        "problem_id": "prove_v10_strict_convex_inv_Ioi_algebraic",
        "theorem_family": "train_v10_convex_inv_ioi",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y t : ℝ, 0 < x → 0 < y → x ≠ y → 0 < t → t < 1 → 1 / (t * x + (1 - t) * y) < t * (1 / x) + (1 - t) * (1 / y)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y t hx hy hxy ht0 ht1
  have hden : 0 < t * x + (1 - t) * y := by nlinarith
  have hne : x - y ≠ 0 := sub_ne_zero.mpr hxy
  have hsq : 0 < (x - y) ^ 2 := sq_pos_of_ne_zero hne
  rw [div_lt_iff₀ hden]
  have hid : (t * (1 / x) + (1 - t) * (1 / y)) * (t * x + (1 - t) * y) - 1 =
      t * (1 - t) * (x - y) ^ 2 / (x * y) := by
    have hx0 : x ≠ 0 := ne_of_gt hx
    have hy0 : y ≠ 0 := ne_of_gt hy
    field_simp
    ring
  have hpos : 0 < t * (1 - t) * (x - y) ^ 2 / (x * y) := by positivity
  linarith
end Submission
""",
    },
    # 19. First-principles strict concavity of √x on (0, ∞) from algebraic identity
    {
        "problem_id": "prove_v10_strict_concave_sqrt_Ioi_algebraic",
        "theorem_family": "train_v10_concave_sqrt_ioi",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y t : ℝ, 0 ≤ x → 0 ≤ y → x ≠ y → 0 < t → t < 1 → t * Real.sqrt x + (1 - t) * Real.sqrt y < Real.sqrt (t * x + (1 - t) * y)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y t hx hy hxy ht0 ht1
  have hlhs_nonneg : 0 ≤ t * Real.sqrt x + (1 - t) * Real.sqrt y := by
    nlinarith [Real.sqrt_nonneg x, Real.sqrt_nonneg y]
  have hrhs_nonneg : 0 ≤ t * x + (1 - t) * y := by nlinarith
  have hne : Real.sqrt x ≠ Real.sqrt y := by
    intro heq
    apply hxy
    have := congrArg (fun u => u ^ 2) heq
    simpa [Real.sq_sqrt hx, Real.sq_sqrt hy] using this
  have hsq_pos : 0 < (Real.sqrt x - Real.sqrt y) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  have hsq_lt : (t * Real.sqrt x + (1 - t) * Real.sqrt y) ^ 2 < t * x + (1 - t) * y := by
    have hid : (t * x + (1 - t) * y) - (t * Real.sqrt x + (1 - t) * Real.sqrt y) ^ 2 =
        t * (1 - t) * (Real.sqrt x - Real.sqrt y) ^ 2 := by
      nlinarith [Real.sq_sqrt hx, Real.sq_sqrt hy]
    have hpos : 0 < t * (1 - t) * (Real.sqrt x - Real.sqrt y) ^ 2 := by positivity
    linarith
  have h := Real.sqrt_lt_sqrt (sq_nonneg _) hsq_lt
  rwa [Real.sqrt_sq hlhs_nonneg] at h
end Submission
""",
    },
    # 20. Elementary exponential secant convexity from add_one_lt_exp (zero Convex.SpecificFunctions!)
    {
        "problem_id": "prove_v10_exp_weighted_am_gm_strict",
        "theorem_family": "train_v10_exp_secant_strict",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.SpecialFunctions.Exp", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y t : ℝ, x ≠ y → 0 < t → t < 1 → Real.exp (t * x + (1 - t) * y) < t * Real.exp x + (1 - t) * Real.exp y",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y t hxy ht0 ht1
  let m : ℝ := t * x + (1 - t) * y
  have hxm : x - m ≠ 0 := by
    dsimp [m]; intro heq; apply hxy; nlinarith
  have hym : y - m ≠ 0 := by
    dsimp [m]; intro heq; apply hxy; nlinarith
  have h1 : 1 + (x - m) < Real.exp (x - m) := by
    have := Real.add_one_lt_exp hxm; linarith
  have h2 : 1 + (y - m) < Real.exp (y - m) := by
    have := Real.add_one_lt_exp hym; linarith
  have hm_pos : 0 < Real.exp m := Real.exp_pos m
  have hcomb : t * (1 + (x - m)) + (1 - t) * (1 + (y - m)) < t * Real.exp (x - m) + (1 - t) * Real.exp (y - m) := by
    nlinarith
  have hlhs : t * (1 + (x - m)) + (1 - t) * (1 + (y - m)) = 1 := by dsimp [m]; ring
  rw [hlhs] at hcomb
  have hmul := mul_lt_mul_of_pos_right hcomb hm_pos
  have hrew : (t * Real.exp (x - m) + (1 - t) * Real.exp (y - m)) * Real.exp m =
      t * Real.exp x + (1 - t) * Real.exp y := by
    calc (t * Real.exp (x - m) + (1 - t) * Real.exp (y - m)) * Real.exp m
        = t * (Real.exp (x - m) * Real.exp m) + (1 - t) * (Real.exp (y - m) * Real.exp m) := by ring
      _ = t * Real.exp ((x - m) + m) + (1 - t) * Real.exp ((y - m) + m) := by rw [← Real.exp_add, ← Real.exp_add]
      _ = t * Real.exp x + (1 - t) * Real.exp y := by ring_nf
  rw [hrew, one_mul] at hmul
  exact hmul
end Submission
""",
    },
    # 21. Secant slope monotonicity for x^3 on [0, ∞)
    {
        "problem_id": "prove_v10_secant_slope_cubic_nonneg",
        "theorem_family": "train_v10_secant_cubic",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ a b c : ℝ, 0 ≤ a → a < b → b < c → (b ^ 3 - a ^ 3) / (b - a) < (c ^ 3 - a ^ 3) / (c - a)",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro a b c ha hab hbc
  have hba : b - a ≠ 0 := by linarith
  have hca : c - a ≠ 0 := by linarith
  have hl : (b ^ 3 - a ^ 3) / (b - a) = b ^ 2 + a * b + a ^ 2 := by
    field_simp; ring
  have hr : (c ^ 3 - a ^ 3) / (c - a) = c ^ 2 + a * c + a ^ 2 := by
    field_simp; ring
  rw [hl, hr]
  nlinarith
end Submission
""",
    },
    # 22. Sharp quadratic lower bound for exp on [0, ∞) via direct derivative/algebra? Even cleaner: 1/(1+x) ≥ 1 - x + x^2 - x^3 for x ≥ 0? Wait: 1/(1+x) - (1-x) = x^2/(1+x) ≥ 0, and (1-x+x^2) - 1/(1+x) = x^3/(1+x) ≥ 0!
    {
        "problem_id": "prove_v10_rational_alternating_sandwich",
        "theorem_family": "train_v10_rat_alt_sandwich",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x : ℝ, 0 ≤ x → 1 - x ≤ 1 / (1 + x) ∧ 1 / (1 + x) ≤ 1 - x + x ^ 2",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x hx
  have hden : 0 < 1 + x := by linarith
  constructor
  · rw [le_div_iff₀ hden]; nlinarith [sq_nonneg x]
  · rw [div_le_iff₀ hden]; nlinarith [sq_nonneg x]
end Submission
""",
    },
    # 23. Quantitative Lipschitz constant of x / (1 + |x|) on ℝ (L = 1)
    {
        "problem_id": "prove_v10_softsign_1_lipschitz",
        "theorem_family": "train_v10_softsign_lip",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x y : ℝ, |x / (1 + |x|) - y / (1 + |y|)| ≤ |x - y|",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x y
  have hx : 0 < 1 + |x| := by positivity
  have hy : 0 < 1 + |y| := by positivity
  have hdiff : x / (1 + |x|) - y / (1 + |y|) = (x - y + x * |y| - y * |x|) / ((1 + |x|) * (1 + |y|)) := by
    have h1 : 1 + |x| ≠ 0 := ne_of_gt hx
    have h2 : 1 + |y| ≠ 0 := ne_of_gt hy
    field_simp; ring
  rw [hdiff, abs_div, abs_of_pos (mul_pos hx hy), div_le_iff₀ (mul_pos hx hy)]
  have hcase : abs (x * |y| - y * |x|) ≤ |x - y| * (|x| + |y|) := by
    by_cases hxs : 0 ≤ x <;> by_cases hys : 0 ≤ y
    · rw [abs_of_nonneg hxs, abs_of_nonneg hys]
      have h0 : x * y - y * x = 0 := by ring
      rw [h0, abs_zero]
      nlinarith [abs_nonneg (x - y)]
    · have hyn : y < 0 := lt_of_not_ge hys
      rw [abs_of_nonneg hxs, abs_of_neg hyn]
      have h1 : x * -y - y * x = 2 * x * (-y) := by ring
      rw [h1, abs_of_nonneg (by nlinarith)]
      rw [abs_of_nonneg (by linarith : 0 ≤ x - y)]
      nlinarith [sq_nonneg x, sq_nonneg y]
    · have hxn : x < 0 := lt_of_not_ge hxs
      rw [abs_of_neg hxn, abs_of_nonneg hys]
      have h1 : x * y - y * -x = -(2 * (-x) * y) := by ring
      rw [h1, abs_neg, abs_of_nonneg (by nlinarith)]
      rw [abs_of_neg (by linarith : x - y < 0)]
      nlinarith [sq_nonneg x, sq_nonneg y]
    · have hxn : x < 0 := lt_of_not_ge hxs
      have hyn : y < 0 := lt_of_not_ge hys
      rw [abs_of_neg hxn, abs_of_neg hyn]
      have h0 : x * -y - y * -x = 0 := by ring
      rw [h0, abs_zero]
      nlinarith [abs_nonneg (x - y)]
  have htri : abs (x - y + x * |y| - y * |x|) ≤ |x - y| + abs (x * |y| - y * |x|) := by
    have : x - y + x * |y| - y * |x| = (x - y) + (x * |y| - y * |x|) := by ring
    rw [this]; exact abs_add_le _ _
  have hxy_nn : 0 ≤ |x - y| * (|x| * |y|) := by positivity
  nlinarith
end Submission
""",
    },
    # 24. Derivative slope comparison via HasDerivAt: if f' = 2x + 1 on ℝ and f(0)=0 then f(x) = x^2 + x? Better: explicit HasDerivAt of x/(1+x^2) with exact upper bound |f'(x)| ≤ 1!
    {
        "problem_id": "prove_v10_deriv_bound_rational_unit",
        "theorem_family": "train_v10_deriv_bound_rat",
        "ground_truth": "PROVED",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.ZPow", "Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "∀ x : ℝ, ∃ d : ℝ, HasDerivAt (fun t : ℝ => t / (1 + t ^ 2)) d x ∧ |d| ≤ 1",
        "reference_solution": """import Spec

namespace Submission
theorem proof : Spec.TargetStatement := by
  intro x
  have hden : 1 + x ^ 2 ≠ 0 := by positivity
  have hnum : HasDerivAt (fun t : ℝ => t) 1 x := hasDerivAt_id x
  have hsq : HasDerivAt (fun t : ℝ => 1 + t ^ 2) (0 + 2 * x) x := by
    have h1 : HasDerivAt (fun _ : ℝ => (1 : ℝ)) 0 x := hasDerivAt_const x (1 : ℝ)
    have h2 : HasDerivAt (fun t : ℝ => t ^ 2) (2 * x) x := by
      simpa using (hasDerivAt_pow 2 x)
    exact h1.add h2
  have hd : HasDerivAt (fun t : ℝ => t / (1 + t ^ 2)) ((1 * (1 + x ^ 2) - x * (0 + 2 * x)) / (1 + x ^ 2) ^ 2) x :=
    hnum.div hsq hden
  refine ⟨(1 - x ^ 2) / (1 + x ^ 2) ^ 2, ?_, ?_⟩
  · convert hd using 1; ring
  · have hden2 : 0 < (1 + x ^ 2) ^ 2 := by positivity
    rw [abs_div, abs_of_pos hden2, div_le_one hden2, abs_le]
    constructor <;> nlinarith [sq_nonneg x, sq_nonneg (x ^ 2)]
end Submission
""",
    },
]


def main() -> int:
    data_dir = REPO_ROOT / "data"
    eval_paths = [
        data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES
    ] + [data_dir / "probe_v9_60.jsonl"]

    # 1. Fail-closed quarantine check BEFORE spending Lean verification CPU
    assert_jsonl_dataset_quarantine(SPECS, eval_paths, allow_eval_module_imports=False)
    assert_jsonl_dataset_quarantine(SPECS, [data_dir / "train_v9_clean.jsonl"], allow_eval_module_imports=True)
    print(f"[quarantine] PASS: all {len(SPECS)} v10 extra specs strictly disjoint from evals, probe_v9_60, and train_v9_clean!", flush=True)

    # 2. Double-kernel verify every single problem in Lean 4.36.0 (`TrustedGrader`, standard axioms only)
    grader = TrustedGrader(compile_timeout_s=45.0, verify_timeout_s=45.0, spec_timeout_s=60.0)

    def _verify_one(item: dict) -> tuple[str, bool, str | None]:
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
        err = None if ok else f"{res.outcome}: {res.error}\n{(res.compiler_stderr or '')[:500]}"
        return item["problem_id"], ok, err

    failures: list[tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for pid, ok, err in ex.map(_verify_one, SPECS):
            if ok:
                print(f"  [OK]   {pid}", flush=True)
            else:
                print(f"  [FAIL] {pid}: {err}", flush=True)
                failures.append((pid, err or "failed"))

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
            "source": "train_v10_extra_verified",
        }
        for s in SPECS
    ]
    out_path = data_dir / "train_v10_extra.jsonl"
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    pro = sum(1 for r in out_rows if r["ground_truth"] == "PROVED")
    dis = sum(1 for r in out_rows if r["ground_truth"] == "DISPROVED")
    print(f"SUCCESS: Verified and wrote {len(out_rows)} specs (PROVED={pro}, DISPROVED={dis}) to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
