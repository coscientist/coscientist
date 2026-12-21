from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, field_validator

from coscientist.grader.models import ClaimMode, GradeOutcome, JunkValueFinding, JunkValueReport, ProblemSpec

if TYPE_CHECKING:
    from coscientist.grader.trusted_grader import TrustedGrader


_FORBIDDEN_SYNTH_PRELUDE_RE = re.compile(
    r"\b(?:notation|infix|infixl|infixr|prefix|postfix|macro|syntax|elab|run_cmd)\b"
)
_LEAN_BINDER_IDENT_RE = re.compile(r"^(?:_|[^\W\d_][\w']*)$", re.UNICODE)


def _has_balanced_delimiters(expr: str) -> bool:
    cleaned = strip_lean_comments_and_strings(expr)
    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closing = set(pairs.values())
    stack: list[str] = []
    for ch in cleaned:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                return False
            stack.pop()
    return len(stack) == 0


def _validate_single_typed_binder(raw_binder: str) -> str:
    """
    Enforce that every element of `StructuredAnalysisProblem.binders` is ONE single
    well-formed Lean binder (`(x y : T)`, `{x : T}`, or `[Inst T]`) whose opening
    delimiter matches ONLY the final character — making it syntactically impossible for
    a malformed binder to break out of the quantifier and inject `, True ∨ ...` (closes Astra H9).
    """
    b = raw_binder.strip()
    cleaned = strip_lean_comments_and_strings(b).strip()
    if len(cleaned) < 3:
        raise ValueError(f"Malformed Lean binder {raw_binder!r}: expected explicit typed binder like '(x : ℝ)'.")
    open_ch = cleaned[0]
    close_map = {"(": ")", "{": "}", "[": "]"}
    if open_ch not in close_map or cleaned[-1] != close_map[open_ch]:
        raise ValueError(
            f"Malformed Lean binder {raw_binder!r}: must be enclosed in a single '(...)', '{{...}}', or '[...]' group."
        )

    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closing = set(pairs.values())
    stack: list[str] = []
    top_level_colon_idx: int | None = None
    for idx, ch in enumerate(cleaned):
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                raise ValueError(f"Malformed Lean binder {raw_binder!r}: unbalanced delimiters.")
            stack.pop()
            if not stack and idx != len(cleaned) - 1:
                raise ValueError(
                    f"Malformed Lean binder {raw_binder!r}: outer binder closed early before end of string."
                )
        elif len(stack) == 1:
            if ch == ",":
                raise ValueError(f"Malformed Lean binder {raw_binder!r}: top-level comma disallowed inside binder.")
            if ch == ":" and cleaned[idx : idx + 2] == ":=":
                raise ValueError(f"Malformed Lean binder {raw_binder!r}: ':=' default/let term disallowed inside binder.")
            if ch == ":" and top_level_colon_idx is None:
                top_level_colon_idx = idx

    if stack:
        raise ValueError(f"Malformed Lean binder {raw_binder!r}: unclosed delimiter.")

    inner = cleaned[1:-1].strip()
    if not inner:
        raise ValueError(f"Malformed Lean binder {raw_binder!r}: empty binder body.")

    if open_ch in ("(", "{"):
        if top_level_colon_idx is None:
            raise ValueError(f"Malformed Lean binder {raw_binder!r}: explicit binder must include ': <Type>'.")
        lhs = cleaned[1:top_level_colon_idx].strip()
        rhs = cleaned[top_level_colon_idx + 1 : -1].strip()
        if not lhs or not rhs:
            raise ValueError(f"Malformed Lean binder {raw_binder!r}: missing binder variable name or type.")
        names = lhs.split()
        if not names or not all(_LEAN_BINDER_IDENT_RE.fullmatch(nm) for nm in names):
            raise ValueError(
                f"Malformed Lean binder {raw_binder!r}: left-hand side {lhs!r} must contain only Lean identifiers."
            )
    else:
        # Typeclass `[...]` binder: optional `name : ClassType` or bare `ClassType`.
        if top_level_colon_idx is not None:
            lhs = cleaned[1:top_level_colon_idx].strip()
            rhs = cleaned[top_level_colon_idx + 1 : -1].strip()
            if not rhs or (lhs and not _LEAN_BINDER_IDENT_RE.fullmatch(lhs)):
                raise ValueError(f"Malformed instance binder {raw_binder!r}.")

    return b


class StructuredAnalysisProblem(BaseModel):
    """
    Structured representation for synthetic or mutated statements so that the non-vacuity
    `witness_statement` is mechanically derived from the EXACT SAME hypotheses as
    `target_statement`, using `_root_.And` (immune to infix `∧` hijacking — Astra H9),
    strict single-group typed binders, balanced hypothesis/conclusion expressions,
    and forbidding notation/macro overrides in synthetic preludes.
    """

    model_config = ConfigDict(frozen=True)

    problem_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    imports: tuple[str, ...] = ("Mathlib",)
    prelude_code: str = ""
    binders: tuple[str, ...] = Field(..., min_length=1, description="Typed Lean binders, e.g. ('(x : ℝ)', '(f : ℝ → ℝ)')")
    hypotheses: tuple[str, ...] = Field(..., min_length=1, description="Hypothesis Prop expressions.")
    conclusion: str = Field(..., min_length=1, description="Conclusion Prop expression.")
    source: str = "synthetic"

    @field_validator("prelude_code")
    @classmethod
    def _reject_notation_override_in_synthetic_prelude(cls, v: str) -> str:
        if v.strip() and _FORBIDDEN_SYNTH_PRELUDE_RE.search(strip_lean_comments_and_strings(v)):
            raise ValueError(
                "StructuredAnalysisProblem.prelude_code may not declare custom notation/infix/prefix/macro/elab."
            )
        return v

    @field_validator("binders")
    @classmethod
    def _validate_binders(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_validate_single_typed_binder(b) for b in v)

    @field_validator("hypotheses")
    @classmethod
    def _validate_hypotheses(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        validated: list[str] = []
        for h in v:
            hs = h.strip()
            if not hs or not _has_balanced_delimiters(hs):
                raise ValueError(f"Malformed hypothesis {h!r}: must be non-empty with balanced delimiters.")
            validated.append(hs)
        return tuple(validated)

    @field_validator("conclusion")
    @classmethod
    def _validate_conclusion(cls, v: str) -> str:
        cs = v.strip()
        if not cs or not _has_balanced_delimiters(cs):
            raise ValueError(f"Malformed conclusion {v!r}: must be non-empty with balanced delimiters.")
        return cs

    def to_problem_spec(self) -> ProblemSpec:
        binder_str = " ".join(self.binders)
        hyp_implication = " → ".join(f"({h})" for h in self.hypotheses)
        # Right-nested `_root_.And` is structurally immune to `local infixr " ∧ "` overrides (Astra H9)!
        conj = f"({self.hypotheses[-1]})"
        for h in reversed(self.hypotheses[:-1]):
            conj = f"(_root_.And ({h}) {conj})"
        target_statement = f"∀ {binder_str}, {hyp_implication} → ({self.conclusion})"
        witness_statement = f"∃ {binder_str}, {conj}"
        return ProblemSpec(
            problem_id=self.problem_id,
            imports=self.imports,
            prelude_code=self.prelude_code,
            target_statement=target_statement,
            witness_statement=witness_statement,
            source=self.source,
            is_synthetic_or_mutated=True,
        )


def strip_lean_comments_and_strings(src: str) -> str:
    """
    Strip `--` line comments, nested `/- ... -/` block comments, double-quoted string
    literals, AND Lean single-quoted character literals (`'"'`, `'\''`, `'a'`) —
    replacing stripped spans with spaces so adjacent tokens never merge and `'"'` never
    breaks string tracking (closes Astra H6, M5, M6).
    """
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    in_string = False
    while i < n:
        if depth == 0 and not in_string:
            # Lean char literal: `'\\.'` or `'[^'\\]'` when NOT preceded by identifier char (e.g. `x'` prime!)
            if src[i] == "'" and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in "_'")):
                if i + 3 < n and src[i + 1] == "\\" and src[i + 3] == "'":
                    out.append(" ")
                    i += 4
                    continue
                if i + 2 < n and src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                    out.append(" ")
                    i += 3
                    continue
            if src[i] == '"':
                in_string = True
                out.append(" ")
                i += 1
            elif src[i : i + 2] == "--":
                out.append(" ")
                while i < n and src[i] != "\n":
                    i += 1
            elif src[i : i + 2] == "/-":
                depth = 1
                out.append(" ")
                i += 2
            else:
                out.append(src[i])
                i += 1
        elif in_string:
            if src[i] == "\\" and i + 1 < n:
                i += 2
            elif src[i] == '"':
                in_string = False
                out.append(" ")
                i += 1
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
        else:
            if src[i : i + 2] == "/-":
                depth += 1
                i += 2
            elif src[i : i + 2] == "-/":
                depth -= 1
                if depth == 0:
                    out.append(" ")
                i += 2
            else:
                if src[i] == "\n":
                    out.append("\n")
                i += 1
    return "".join(out)


def _strip_lean_comments(src: str) -> str:
    return strip_lean_comments_and_strings(src)


def _has_literal_div_by_zero(cleaned: str) -> tuple[bool, int]:
    """
    Precise literal-zero division/inverse detector (closes Astra M6):
    - Catches `/ 0`, `(x / 0) = 0`, `x / 0 + 1 = 1`, `y / ((0 : ℝ)) = 0`, `0⁻¹`, `(0 : ℝ)⁻¹`.
    - Does NOT falsely flag `x / (0 + 1)` or `10⁻¹` or `x / 0.5`.
    """
    # 1. Literal 0⁻¹ (must not be preceded by digit/dot like `10⁻¹` or `0.0⁻¹`? Wait 0.0 is zero, 10 is not!)
    inv_re = re.compile(r"(?<![0-9A-Za-z_.])(\(*)\s*0(?:\s*:\s*[A-Za-z0-9_.ℝℚℤℕℂ]+)?\s*(\)*)\s*⁻¹")
    for m in inv_re.finditer(cleaned):
        if len(m.group(1)) == len(m.group(2)):
            return True, cleaned[: m.start()].count("\n") + 1

    # 2. Division `/` followed by literal zero (bare or evenly parenthesized), not decimal `0.5` or `(0 + 1)`.
    div_re = re.compile(r"(?<!/)/(?![/*])\s*(\(*)\s*0(?:\s*:\s*[A-Za-z0-9_.ℝℚℤℕℂ]+)?\s*(\)*)")
    for m in div_re.finditer(cleaned):
        open_p, close_p = m.group(1), m.group(2)
        after = cleaned[m.end() :]
        # Reject decimal like `0.5`
        if after.startswith(".") and len(after) > 1 and after[1].isdigit():
            continue
        # If there are unclosed parens (e.g. `/ (0 + 1)`), open_p > close_p -> NOT a literal zero denominator!
        if len(open_p) > len(close_p):
            continue
        # Extra closing parens (e.g. `(x / 0) = 0` where open_p="" and close_p=")") ARE literal zero!
        # Bare `/ 0 + 1` (open_p="" and close_p="") IS `(x / 0) + 1` in Lean operator precedence!
        if after and re.match(r"^[0-9A-Za-z_]", after):
            continue
        return True, cleaned[: m.start()].count("\n") + 1
    return False, 0


_UNCONDITIONAL_TRAPS: list[tuple[str, str, re.Pattern[str], str, str]] = [
    (
        "MATHLIB_SQRT_NONPOS_TRAP",
        "Real.sqrt on nonpositive premise",
        re.compile(r"(?:≤\s*0|<\s*0).*?\bReal\.sqrt\b|\bReal\.sqrt\b.*?(?:≤\s*0|<\s*0)", re.DOTALL),
        "In Mathlib, `Real.sqrt x = 0` for `x ≤ 0`; combining `x ≤ 0` with `Real.sqrt` is a classic junk-value trap.",
        "Restrict domain to `0 ≤ x` (and confirm variable matches the `Real.sqrt` argument).",
    ),
    (
        "MATHLIB_LOG_NONPOS_TRAP",
        "Real.log on nonpositive premise",
        re.compile(r"(?:≤\s*0|<\s*0).*?\bReal\.log\b", re.DOTALL),
        "In Mathlib, `Real.log 0 = 0` and `Real.log (-x) = Real.log x`.",
        "Require `0 < x` on the exact argument passed to `Real.log`.",
    ),
]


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
        re.compile(r":\s*(?:ℕ|Nat)\b.*(?:\s-\s)|\(\s*[a-zA-Z0-9_]+\s*:\s*(?:ℕ|Nat)\s*\).*\s-\s", re.DOTALL),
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


def screen_mathlib_junk_values(statement: str) -> JunkValueReport:
    cleaned = strip_lean_comments_and_strings(statement)
    findings: list[JunkValueFinding] = []
    lines = cleaned.splitlines() or [cleaned]
    advisory_review_required = False

    has_lit_zero, zero_line = _has_literal_div_by_zero(cleaned)
    if has_lit_zero:
        findings.append(
            JunkValueFinding(
                rule_id="MATHLIB_LITERAL_DIV_ZERO",
                severity="high",
                syntax_construct="literal division by zero (`/ 0` or `0⁻¹`)",
                line=zero_line,
                snippet=lines[min(zero_line - 1, len(lines) - 1)].strip()[:120],
                rationale="Literal division by zero evaluates to 0 in Mathlib.",
                required_guard="Remove literal zero denominator or reformulate cleanly.",
            )
        )

    for rule_id, construct, trap_re, rationale, required_guard in _UNCONDITIONAL_TRAPS:
        m = trap_re.search(cleaned)
        if m is not None:
            first_line = cleaned[: m.start()].count("\n") + 1
            snippet = lines[min(first_line - 1, len(lines) - 1)].strip()[:120]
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
    problem: StructuredAnalysisProblem,
    witness_candidate_code: str,
) -> tuple[bool, str]:
    if not isinstance(problem, StructuredAnalysisProblem):
        return (
            False,
            "Non-vacuity failed: synthetic/mutated statements must be verified via StructuredAnalysisProblem.",
        )
    spec = problem.to_problem_spec()
    res = grader.grade(
        spec=spec,
        candidate_code=witness_candidate_code,
        mode=ClaimMode.WITNESS,
    )
    if res.verified and res.outcome == GradeOutcome.WITNESS_VERIFIED:
        return True, f"Kernel-verified bound non-vacuity witness (axioms={list(res.axioms)})."
    return False, f"Non-vacuity witness rejected ({res.outcome}): {res.error}"
