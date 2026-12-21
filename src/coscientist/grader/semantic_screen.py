from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from coscientist.grader.models import ClaimMode, GradeOutcome, JunkValueFinding, JunkValueReport, ProblemSpec

if TYPE_CHECKING:
    from coscientist.grader.trusted_grader import TrustedGrader


class StructuredAnalysisProblem(BaseModel):
    """
    Structured representation for synthetic or mutated statements so that the non-vacuity
    `witness_statement` (`∃ binders, hyps`) is mechanically derived from the EXACT SAME
    hypotheses used to generate `target_statement` (`∀ binders, hyps → conclusion`).
    Eliminates disconnected `WitnessStatement := True` bypasses.
    """

    model_config = ConfigDict(frozen=True)

    problem_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    imports: tuple[str, ...] = ("Mathlib",)
    prelude_code: str = ""
    binders: tuple[str, ...] = Field(..., min_length=1, description="Typed Lean binders, e.g. ('(x : ℝ)', '(f : ℝ → ℝ)')")
    hypotheses: tuple[str, ...] = Field(..., min_length=1, description="Hypothesis Prop expressions.")
    conclusion: str = Field(..., min_length=1, description="Conclusion Prop expression.")
    source: str = "synthetic"

    def to_problem_spec(self) -> ProblemSpec:
        binder_str = " ".join(self.binders)
        hyp_implication = " → ".join(f"({h})" for h in self.hypotheses)
        hyp_conjunction = " ∧ ".join(f"({h})" for h in self.hypotheses)
        target_statement = f"∀ {binder_str}, {hyp_implication} → ({self.conclusion})"
        witness_statement = f"∃ {binder_str}, {hyp_conjunction}"
        return ProblemSpec(
            problem_id=self.problem_id,
            imports=self.imports,
            prelude_code=self.prelude_code,
            target_statement=target_statement,
            witness_statement=witness_statement,
            source=self.source,
            is_synthetic_or_mutated=True,
        )


# Hard unconditional trap patterns that are ALWAYS flagged high-risk regardless of unrelated guards.
_UNCONDITIONAL_TRAPS: list[tuple[str, str, re.Pattern[str], str, str]] = [
    (
        "MATHLIB_LITERAL_DIV_ZERO",
        "literal division by zero (`/ 0` or `0⁻¹`)",
        re.compile(r"/\s*\(?0(?:\s*:\s*[^)]+)?\)?(?!\s*\.\d)|\b0\s*⁻¹"),
        "Literal division by zero evaluates to 0 in Mathlib.",
        "Remove literal zero denominator or reformulate cleanly.",
    ),
    (
        "MATHLIB_SQRT_NONPOS_TRAP",
        "Real.sqrt on nonpositive premise",
        re.compile(r"≤\s*0.*Real\.sqrt|Real\.sqrt.*≤\s*0|<\s*0.*Real\.sqrt"),
        "In Mathlib, `Real.sqrt x = 0` for `x ≤ 0`; combining `x ≤ 0` with `Real.sqrt` is a classic junk-value trap.",
        "Restrict domain to `0 ≤ x` (and confirm variable matches the `Real.sqrt` argument).",
    ),
    (
        "MATHLIB_LOG_NONPOS_TRAP",
        "Real.log on nonpositive premise",
        re.compile(r"≤\s*0.*Real\.log|<\s*0.*Real\.log"),
        "In Mathlib, `Real.log 0 = 0` and `Real.log (-x) = Real.log x`.",
        "Require `0 < x` on the exact argument passed to `Real.log`.",
    ),
]


# Construct rules: note regex cannot prove operand-binding formally; when a construct appears
# alongside a global guard keyword, we mark `advisory_review_required=True` rather than claiming
# formal semantic faithfulness.
_JUNK_VALUE_RULES: list[tuple[str, str, str, re.Pattern[str], re.Pattern[str], str, str]] = [
    (
        "MATHLIB_DIV_ZERO",
        "high",
        "division / inverse",
        re.compile(r"(?<!/)/(?![/*])|⁻¹"),
        re.compile(r"(≠\s*0|0\s*<|0\s*≠|NeZero|IsUnit|pos|nz|nonzero)", re.IGNORECASE),
        "In Mathlib, `x / 0 = 0` and `0⁻¹ = 0`; unguarded division can make mistranslated analysis statements vacuously or spuriously true.",
        "Explicitly assert nonzero denominator (`≠ 0`, `0 < ...`, or `NeZero`) bound to the exact denominator.",
    ),
    (
        "MATHLIB_BOCHNER_INTEGRAL",
        "high",
        "Bochner / Lebesgue integral (∫)",
        re.compile(r"∫|\bMeasureTheory\.integral\b|\bintervalIntegral\.integral\b"),
        re.compile(r"\b(Integrable|IntervalIntegrable|ContinuousOn|Continuous|Measurable)\b"),
        "In Mathlib, `∫ x, f x` evaluates to `0` whenever `f` is not integrable.",
        "Include explicit `Integrable` / `IntervalIntegrable` (or continuity on compact domain) hypothesis for the integrand.",
    ),
    (
        "MATHLIB_TSUM",
        "high",
        "infinite sum (∑' / tsum)",
        re.compile(r"∑'|\btsum\b"),
        re.compile(r"\b(Summable|HasSum)\b"),
        "In Mathlib, `∑' n, f n` evaluates to `0` when `f` is not `Summable`.",
        "Include explicit `Summable` or `HasSum` hypothesis for the summand.",
    ),
    (
        "MATHLIB_REAL_LOG_SQRT",
        "high",
        "Real.log / Real.sqrt / Real.rpow",
        re.compile(r"\bReal\.(log|sqrt|rpow)\b"),
        re.compile(r"(0\s*<|0\s*≤|Nonneg|Pos|≠\s*0)"),
        "In Mathlib, `Real.log 0 = 0`, `Real.log (-x) = Real.log x`, and `Real.sqrt x = 0` for `x ≤ 0`.",
        "Explicitly guard domain (`0 < x` for `Real.log`, `0 ≤ x` for `Real.sqrt`) on the exact operand.",
    ),
    (
        "MATHLIB_SSUP_SINF",
        "high",
        "sSup / iSup / sInf / iInf",
        re.compile(r"\b(sSup|iSup|sInf|iInf|csSup|ciSup|csInf|ciInf)\b"),
        re.compile(r"\b(BddAbove|BddBelow|Nonempty|IsCompact|Bornology\.IsBounded)\b"),
        "On conditionally complete lattices like `ℝ`, `sSup`/`sInf` return `0` on empty or unbounded sets.",
        "Explicitly include `Nonempty` and `BddAbove`/`BddBelow` (or compactness) hypotheses for the target set.",
    ),
    (
        "MATHLIB_DERIV",
        "high",
        "deriv / fderiv",
        re.compile(r"\b(deriv|fderiv|iteratedDeriv)\b"),
        re.compile(r"\b(Differentiable|DifferentiableAt|DifferentiableOn|HasDerivAt|HasFDerivAt|ContDiff)\b"),
        "In Mathlib, `deriv f x = 0` whenever `f` is not differentiable at `x`.",
        "Include explicit `DifferentiableAt`/`DifferentiableOn`/`HasDerivAt`/`ContDiff` hypothesis for `f` at `x`.",
    ),
    (
        "MATHLIB_NAT_SUB",
        "medium",
        "Nat truncated subtraction",
        re.compile(r":\s*(?:ℕ|Nat)\b.*(?:\s-\s)|\(\s*[a-zA-Z0-9_]+\s*:\s*(?:ℕ|Nat)\s*\).*\s-\s"),
        re.compile(r"(≤|<|≥|>)"),
        "In Lean, `a - b = 0` on `ℕ` whenever `a ≤ b` (truncated subtraction).",
        "Confirm order guard (`b ≤ a`) or cast to `ℤ`/`ℝ` before subtracting.",
    ),
    (
        "MATHLIB_LIM_DEFAULT",
        "high",
        "limUnder / Filter.lim",
        re.compile(r"\b(limUnder|Filter\.lim)\b"),
        re.compile(r"\b(Tendsto|Cauchy|Converges|Exists)\b"),
        "In Mathlib, `limUnder` returns `Classical.arbitrary` (often `0`) when no limit exists.",
        "Use `Filter.Tendsto` directly or include explicit existence of a limit.",
    ),
    (
        "MATHLIB_ENNREAL_TOREAL",
        "high",
        "ENNReal.toReal",
        re.compile(r"\bENNReal\.toReal\b|\.toReal\b"),
        re.compile(r"(≠\s*⊤|<\s*⊤|ne_top|lt_top|Finite)"),
        "In Mathlib, `(⊤ : ENNReal).toReal = 0`.",
        "Explicitly assert `≠ ⊤` or `< ⊤` on the ENNReal expression before calling `.toReal`.",
    ),
]


def _strip_lean_comments(src: str) -> str:
    """Remove `--` line comments and nested `/- ... -/` block comments conservatively."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        elif depth == 0:
            out.append(src[i])
            i += 1
        else:
            if src[i] == "\n":
                out.append("\n")
            i += 1
    return "".join(out)


def screen_mathlib_junk_values(statement: str) -> JunkValueReport:
    """
    Advisory triage screener for Mathlib total-default ('junk value') traps.
    - Unconditional traps (e.g. `/ 0`, `x ≤ 0 → Real.sqrt x`) and unguarded high-risk constructs
      produce `passed=False`, `status="blocked_high_risk"`.
    - When a risky construct appears alongside a syntactic guard keyword, regex cannot formally
      prove that the guard binds the exact operand (e.g. `0 < x → y / z`), so the report sets
      `advisory_review_required=True` and `status="needs_semantic_review"` for independent
      statement-faithfulness verification (Section 5.3).
    """
    cleaned = _strip_lean_comments(statement)
    findings: list[JunkValueFinding] = []
    lines = cleaned.splitlines() or [cleaned]
    advisory_review_required = False

    for rule_id, construct, trap_re, rationale, required_guard in _UNCONDITIONAL_TRAPS:
        if trap_re.search(cleaned):
            first_line = 1
            snippet = cleaned.strip()[:120]
            for idx, line in enumerate(lines, start=1):
                if trap_re.search(line):
                    first_line = idx
                    snippet = line.strip()[:120]
                    break
            findings.append(
                JunkValueFinding(
                    rule_id=rule_id,
                    severity="high",
                    syntax_construct=construct,
                    line=first_line,
                    snippet=snippet,
                    rationale=rationale,
                    required_guard=required_guard,
                )
            )

    for rule_id, severity, construct, trigger_re, guard_re, rationale, required_guard in _JUNK_VALUE_RULES:
        if not trigger_re.search(cleaned):
            continue
        if guard_re.search(cleaned):
            # Guard keyword exists somewhere in statement, but regex cannot guarantee operand binding.
            advisory_review_required = True
            continue
        first_line = 1
        snippet = cleaned.strip()[:120]
        for idx, line in enumerate(lines, start=1):
            if trigger_re.search(line):
                first_line = idx
                snippet = line.strip()[:120]
                break
        findings.append(
            JunkValueFinding(
                rule_id=rule_id,
                severity=severity,  # type: ignore[arg-type]
                syntax_construct=construct,
                line=first_line,
                snippet=snippet,
                rationale=rationale,
                required_guard=required_guard,
            )
        )

    high_count = sum(1 for f in findings if f.severity == "high")
    if high_count > 0:
        status = "blocked_high_risk"
        advisory_review_required = True
    elif advisory_review_required or findings:
        status = "needs_semantic_review"
        advisory_review_required = True
    else:
        status = "clean"

    return JunkValueReport(
        passed=(high_count == 0),
        status=status,
        high_risk_count=high_count,
        advisory_review_required=advisory_review_required,
        findings=tuple(findings),
    )


def verify_non_vacuity(
    grader: TrustedGrader,
    spec: ProblemSpec,
    witness_candidate_code: str,
) -> tuple[bool, str]:
    """
    Enforce non-vacuity for synthetic or mutated statements beyond heuristic tactics:
    requires a kernel-verified witness theorem `Submission.witness : Spec.WitnessStatement`
    checked through the same isolated Trusted Grader.
    """
    if not spec.witness_statement:
        return (
            False,
            "Non-vacuity failed: synthetic/mutated ProblemSpec must define an explicit `witness_statement`.",
        )
    res = grader.grade(
        spec=spec,
        candidate_code=witness_candidate_code,
        mode=ClaimMode.WITNESS,
    )
    if res.verified and res.outcome == GradeOutcome.WITNESS_VERIFIED:
        return True, f"Kernel-verified non-vacuity witness (axioms={list(res.axioms)})."
    return False, f"Non-vacuity witness rejected ({res.outcome}): {res.error}"
