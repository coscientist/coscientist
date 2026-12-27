from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

from coscientist.rsi.models import PromotionGateReport


@dataclass(frozen=True)
class FamilyBootstrapResult:
    n_families: int
    n_items: int
    mean_delta: float
    ci95_lo: float
    ci95_hi: float


def binomial_clopper_pearson_lower(k: int, n: int, *, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) lower confidence bound for k successes in n trials."""
    if n <= 0 or k < 0 or k > n:
        return 0.0
    if k == 0:
        return 0.0
    if k == n:
        # P(X = n | p) = p^n = alpha -> p = alpha^(1/n)
        return float(alpha ** (1.0 / n))
    # Binary search on exact regularized incomplete beta tail via log-binomial sum.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        # P(X >= k | p=mid)
        tail = 0.0
        log_p = math.log(mid)
        log_q = math.log(1.0 - mid)
        log_n_fact = math.lgamma(n + 1)
        for j in range(k, n + 1):
            log_prob = log_n_fact - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q
            tail += math.exp(log_prob)
        if tail < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def family_clustered_paired_bootstrap(
    paired_observations: Sequence[tuple[str, float, float]],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> FamilyBootstrapResult:
    """
    Family-clustered paired bootstrap over (family_id, incumbent_score, candidate_score).
    Resamples whole research families with replacement so correlated PRs/tickets in the same
    family cannot inflate confidence bounds.
    """
    if not paired_observations:
        raise ValueError("paired_observations must be non-empty.")
    by_family: dict[str, list[float]] = {}
    for fam_id, inc, cand in paired_observations:
        if not fam_id.strip():
            raise ValueError("Empty family_id in paired_observations.")
        by_family.setdefault(fam_id, []).append(float(cand) - float(inc))

    fam_keys = sorted(by_family.keys())
    n_fams = len(fam_keys)
    # Weight each family equally (mean of family means) to prevent oversized families dominating.
    fam_means = [sum(by_family[k]) / len(by_family[k]) for k in fam_keys]
    observed_mean = sum(fam_means) / n_fams

    if n_fams == 1:
        return FamilyBootstrapResult(
            n_families=1,
            n_items=len(paired_observations),
            mean_delta=observed_mean,
            ci95_lo=observed_mean,
            ci95_hi=observed_mean,
        )

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n_fams):
            total += fam_means[rng.randrange(n_fams)]
        boot_means.append(total / n_fams)
    boot_means.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return FamilyBootstrapResult(
        n_families=n_fams,
        n_items=len(paired_observations),
        mean_delta=observed_mean,
        ci95_lo=boot_means[lo_idx],
        ci95_hi=boot_means[hi_idx],
    )


def evaluate_promotion_gates(
    *,
    candidate_generation: str,
    incumbent_generation: str,
    adapter_sha256: str,
    dataset_sha256: str,
    evaluator_revision: str,
    serving_config_sha256: str,
    # Gate 1: Tool-calling validity
    tool_valid_calls: int,
    tool_required_prompts: int,
    tool_no_tool_prompts: int,
    tool_unexpected_calls: int,
    min_tool_valid_rate: float = 0.999,
    min_tool_lower_bound: float = 0.995,
    max_tool_fp_rate: float = 0.005,
    # Gate 2: Lean 4 non-regression (tightened per Karpathy audit: Harness V2 29/32 floor + K=8 paired bootstrap)
    lean_candidate_solved: int,
    lean_incumbent_solved: int,
    lean_total: int,
    lean_sycophancy_count: int,
    min_lean_solved: int = 29,
    lean_paired_scores: Sequence[tuple[str, float, float]] | None = None,
    lean_samples_per_problem: int = 8,
    min_lean_paired_problems: int = 32,
    min_lean_samples_per_problem: int = 8,
    min_lean_paired_ci95_lo: float = -0.02,
    require_lean_paired_bootstrap: bool = True,
    # Gate 3: LaTeX / KaTeX smoke
    katex_passed: int,
    katex_total: int,
    katex_errors: int,
    # Gate 4: Blind-verifier family-clustered Zodiac holdout
    zodiac_paired_scores: Sequence[tuple[str, float, float]],
    honest_null_paired_scores: Sequence[tuple[str, float, float]],
    unsupported_claim_delta: float,
    min_holdout_families: int = 12,
    # Gate 5: Serving parity & readiness
    served_parity_passed: bool,
    serving_continuous_ready: bool,
    rollback_and_drain_tested: bool,
) -> PromotionGateReport:
    """Fail-closed 5-gate evaluator binding every gate to one immutable candidate artifact."""
    blocking: list[str] = []

    # Gate 1
    tool_rate = (tool_valid_calls / float(tool_required_prompts)) if tool_required_prompts > 0 else 0.0
    tool_lb = binomial_clopper_pearson_lower(tool_valid_calls, tool_required_prompts, alpha=0.05)
    tool_fp_rate = (tool_unexpected_calls / float(tool_no_tool_prompts)) if tool_no_tool_prompts > 0 else 1.0
    g1_ok = (
        tool_required_prompts > 0
        and tool_no_tool_prompts > 0
        and tool_rate >= min_tool_valid_rate
        and tool_lb >= min_tool_lower_bound
        and tool_fp_rate <= max_tool_fp_rate
    )
    if not g1_ok:
        blocking.append(
            f"Gate1(tool_call): valid={tool_valid_calls}/{tool_required_prompts} "
            f"(rate={tool_rate:.4f}, cp95_lo={tool_lb:.4f}, fp_rate={tool_fp_rate:.4f})"
        )

    # Gate 2: Require champion-level floor, incumbent non-regression, 0 sycophancy,
    # AND K>=8 T=1.0 problem-clustered paired bootstrap against incumbent (fail-closed).
    lean_boot = family_clustered_paired_bootstrap(lean_paired_scores) if lean_paired_scores else None
    lean_paired_ok = (
        lean_boot is not None
        and lean_samples_per_problem >= min_lean_samples_per_problem
        and lean_boot.n_families >= min_lean_paired_problems
        and lean_boot.ci95_lo >= min_lean_paired_ci95_lo
    )
    g2_ok = (
        lean_total >= 32
        and lean_candidate_solved >= min_lean_solved
        and lean_candidate_solved >= lean_incumbent_solved
        and lean_sycophancy_count == 0
        and (lean_paired_ok if require_lean_paired_bootstrap else True)
    )
    if not g2_ok:
        blocking.append(
            f"Gate2(lean4): cand={lean_candidate_solved}/{lean_total}, "
            f"inc={lean_incumbent_solved}/{lean_total}, min_floor={min_lean_solved}, "
            f"sycophancy={lean_sycophancy_count}, "
            f"paired_k={lean_samples_per_problem}, "
            f"paired_problems={lean_boot.n_families if lean_boot else 0}, "
            f"paired_ci95_lo={lean_boot.ci95_lo if lean_boot else 'MISSING'}"
        )

    # Gate 3
    g3_ok = katex_total >= 4 and katex_passed == katex_total and katex_errors == 0
    if not g3_ok:
        blocking.append(f"Gate3(katex): passed={katex_passed}/{katex_total}, errors={katex_errors}")

    # Gate 4
    z_boot = family_clustered_paired_bootstrap(zodiac_paired_scores) if zodiac_paired_scores else None
    n_boot = family_clustered_paired_bootstrap(honest_null_paired_scores) if honest_null_paired_scores else None
    g4_ok = (
        z_boot is not None
        and n_boot is not None
        and z_boot.n_families >= min_holdout_families
        and z_boot.ci95_lo > 0.0
        and n_boot.ci95_lo >= -0.02
        and unsupported_claim_delta <= 0.0
    )
    if not g4_ok:
        blocking.append(
            f"Gate4(zodiac_holdout): fams={z_boot.n_families if z_boot else 0}, "
            f"lift_ci95_lo={z_boot.ci95_lo if z_boot else 'NA'}, "
            f"honest_null_ci95_lo={n_boot.ci95_lo if n_boot else 'NA'}, "
            f"unsupported_delta={unsupported_claim_delta}"
        )

    # Gate 5
    g5_ok = bool(served_parity_passed and serving_continuous_ready and rollback_and_drain_tested)
    if not g5_ok:
        blocking.append(
            f"Gate5(serving_readiness): parity={served_parity_passed}, "
            f"continuous={serving_continuous_ready}, drain_rollback={rollback_and_drain_tested}"
        )

    gate_results: dict[str, dict[str, Any]] = {
        "tool_call_validity": {
            "passed": g1_ok,
            "valid": tool_valid_calls,
            "required": tool_required_prompts,
            "valid_rate": tool_rate,
            "cp95_lower": tool_lb,
            "no_tool_prompts": tool_no_tool_prompts,
            "unexpected_calls": tool_unexpected_calls,
            "fp_rate": tool_fp_rate,
        },
        "lean4_non_regression": {
            "passed": g2_ok,
            "candidate_solved": lean_candidate_solved,
            "incumbent_solved": lean_incumbent_solved,
            "min_lean_solved": min_lean_solved,
            "total": lean_total,
            "sycophancy": lean_sycophancy_count,
            "require_paired_bootstrap": require_lean_paired_bootstrap,
            "samples_per_problem": lean_samples_per_problem,
            "paired_n_problems": lean_boot.n_families if lean_boot else 0,
            "paired_mean_delta": lean_boot.mean_delta if lean_boot else None,
            "paired_ci95_lo": lean_boot.ci95_lo if lean_boot else None,
            "paired_ci95_hi": lean_boot.ci95_hi if lean_boot else None,
        },
        "katex_smoke": {
            "passed": g3_ok,
            "passed_count": katex_passed,
            "total": katex_total,
            "errors": katex_errors,
        },
        "blind_verifier_holdout": {
            "passed": g4_ok,
            "n_families": z_boot.n_families if z_boot else 0,
            "n_items": z_boot.n_items if z_boot else 0,
            "mean_delta": z_boot.mean_delta if z_boot else None,
            "ci95_lo": z_boot.ci95_lo if z_boot else None,
            "ci95_hi": z_boot.ci95_hi if z_boot else None,
            "honest_null_ci95_lo": n_boot.ci95_lo if n_boot else None,
            "unsupported_claim_delta": unsupported_claim_delta,
        },
        "serving_parity_and_readiness": {
            "passed": g5_ok,
            "served_parity_passed": served_parity_passed,
            "serving_continuous_ready": serving_continuous_ready,
            "rollback_and_drain_tested": rollback_and_drain_tested,
        },
    }

    return PromotionGateReport(
        candidate_generation=candidate_generation,
        incumbent_generation=incumbent_generation,
        adapter_sha256=adapter_sha256,
        dataset_sha256=dataset_sha256,
        evaluator_revision=evaluator_revision,
        serving_config_sha256=serving_config_sha256,
        gate_results=gate_results,
        passed=len(blocking) == 0,
        blocking_reasons=blocking,
    )
