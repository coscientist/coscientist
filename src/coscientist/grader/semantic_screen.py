from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, field_validator

from coscientist.grader.models import ClaimMode, GradeOutcome, JunkValueFinding, JunkValueReport, ProblemSpec

if TYPE_CHECKING:
    from coscientist.grader.trusted_grader import TrustedGrader


_FORBIDDEN_SYNTH_PRELUDE_RE = re.compile(
    r"\b(?:notation|infix|infixl|infixr|prefix|postfix|macro|macro_rules|syntax|syntax_cat|"
    r"declare_syntax_cat|elab|elab_rules|run_cmd|scoped|local|attribute|set_option|open|"
    r"universe|axiom|unsafe|partial|implemented_by)\b"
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


def _parse_explicit_typed_binder(raw_binder: str) -> tuple[tuple[str, ...], str]:
    """
    Strictly validate and parse ONE single explicit parenthesized typed Lean binder
    `(<ident1> [<ident2> ...] : <Type>)` (closes Astra Pass 4 H9 & Pass 5 M2):
      - Rejects `{...}` and `[...]` (invalid in `∃` / `_root_.Exists` syntax).
      - Rejects early closing `)`, top-level `,`, `:=`, or unbalanced delimiters.
      - Returns `(variable_names, type_expr)` so `to_problem_spec()` can emit kernel-direct
        `_root_.Exists (fun (v : T) => ...)` immune to `macro_rules` on `∃` (closes Astra Pass 5 H1!).
    """
    b = raw_binder.strip()
    cleaned = strip_lean_comments_and_strings(b).strip()
    if len(cleaned) < 5 or not (cleaned.startswith("(") and cleaned.endswith(")")):
        raise ValueError(
            f"Malformed Lean binder {raw_binder!r}: expected single explicit parenthesized typed binder '(x : T)'."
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
    if top_level_colon_idx is None:
        raise ValueError(f"Malformed Lean binder {raw_binder!r}: explicit binder must include ': <Type>'.")

    lhs = cleaned[1:top_level_colon_idx].strip()
    rhs = cleaned[top_level_colon_idx + 1 : -1].strip()
    if not lhs or not rhs:
        raise ValueError(f"Malformed Lean binder {raw_binder!r}: missing binder variable name or type.")
    names = tuple(lhs.split())
    if not names or not all(_LEAN_BINDER_IDENT_RE.fullmatch(nm) for nm in names):
        raise ValueError(
            f"Malformed Lean binder {raw_binder!r}: left-hand side {lhs!r} must contain only Lean identifiers."
        )
    return names, rhs


class StructuredAnalysisProblem(BaseModel):
    """
    Structured representation for synthetic or mutated statements so that the non-vacuity
    `witness_statement` is mechanically derived from the EXACT SAME hypotheses as
    `target_statement`, using core `_root_.Exists` and `_root_.And` (immune to `macro_rules` /
    `infix` overrides on `∃` and `∧` — closes Astra Pass 5 H1 & M2!).
    """

    model_config = ConfigDict(frozen=True)

    problem_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    imports: tuple[str, ...] = ("Mathlib",)
    prelude_code: str = ""
    binders: tuple[str, ...] = Field(..., min_length=1, description="Explicit parenthesized typed Lean binders, e.g. ('(x : ℝ)', '(f : ℝ → ℝ)')")
    hypotheses: tuple[str, ...] = Field(..., min_length=1, description="Hypothesis Prop expressions.")
    conclusion: str = Field(..., min_length=1, description="Conclusion Prop expression.")
    source: str = "synthetic"

    @field_validator("prelude_code")
    @classmethod
    def _reject_notation_override_in_synthetic_prelude(cls, v: str) -> str:
        if v.strip() and _FORBIDDEN_SYNTH_PRELUDE_RE.search(strip_lean_comments_and_strings(v)):
            raise ValueError(
                "StructuredAnalysisProblem.prelude_code may not declare custom notation/infix/prefix/macro/macro_rules/syntax/elab/options."
            )
        return v

    @field_validator("binders")
    @classmethod
    def _validate_binders(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        validated: list[str] = []
        for b in v:
            _parse_explicit_typed_binder(b)
            validated.append(b.strip())
        return tuple(validated)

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
        # Right-nested `_root_.And` is structurally immune to `local infixr " ∧ "` overrides.
        conj = f"({self.hypotheses[-1]})"
        for h in reversed(self.hypotheses[:-1]):
            conj = f"(_root_.And ({h}) {conj})"

        # Emit nested `_root_.Exists (fun (v : T) => ...)` directly so `macro_rules` on `∃`
        # cannot alter existential elaboration (closes Astra Pass 5 H1!).
        flat_binders: list[tuple[str, str]] = []
        for b in self.binders:
            names, ty = _parse_explicit_typed_binder(b)
            for nm in names:
                flat_binders.append((nm, ty))

        witness_expr = conj
        for nm, ty in reversed(flat_binders):
            witness_expr = f"(_root_.Exists (fun ({nm} : {ty}) => {witness_expr}))"

        target_statement = f"∀ {binder_str}, {hyp_implication} → ({self.conclusion})"
        return ProblemSpec(
            problem_id=self.problem_id,
            imports=self.imports,
            prelude_code=self.prelude_code,
            target_statement=target_statement,
            witness_statement=witness_expr,
            source=self.source,
            is_synthetic_or_mutated=True,
        )


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_'"


def _scan_lean_code(src: str, start: int, stop_on_rbrace: bool = False) -> tuple[str, int]:
    """
    Full Lean 4 lexical stripper handling:
      - `--` line comments
      - Nested `/- ... -/` block comments
      - Raw string literals `r#*"..."#*` (k >= 0 `#` chars, no backslash escaping — closes Astra Pass 5 H2!)
      - Interpolated strings `s!"..."` and `m!"..."` with nested `{ ... }` expressions
      - Regular double-quoted string literals `"..."`
      - Single-quoted character literals `'\\.'` / `'[^'\\]'` (preserving identifier primes like `x'`)
    """
    out: list[str] = []
    i = start
    n = len(src)
    brace_depth = 0

    while i < n:
        ch = src[i]
        if stop_on_rbrace:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                if brace_depth == 0:
                    return "".join(out), i + 1
                brace_depth -= 1

        # 1. Line comment `-- ...`
        if src[i : i + 2] == "--":
            out.append(" ")
            while i < n and src[i] != "\n":
                i += 1
            continue

        # 2. Nested block comment `/- ... -/`
        if src[i : i + 2] == "/-":
            depth = 1
            out.append(" ")
            i += 2
            while i < n and depth > 0:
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
            continue

        # 3. Lean 4 raw string literal: `r#*"..."#*` (k >= 0 `#` chars, not preceded by identifier char!)
        if ch == "r" and (i == 0 or not _is_ident_char(src[i - 1])):
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - (i + 1)
                closing_seq = '"' + ("#" * hashes)
                out.append(" ")
                i = j + 1
                while i < n:
                    if src.startswith(closing_seq, i):
                        out.append(" ")
                        i += len(closing_seq)
                        break
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
                continue

        # 4. Interpolated string literal `s!"..."` or `m!"..."` (with nested `{ ... }` expressions!)
        if (
            ch in ("s", "m")
            and i + 2 < n
            and src[i + 1] == "!"
            and src[i + 2] == '"'
            and (i == 0 or not _is_ident_char(src[i - 1]))
        ):
            out.append(" ")
            i += 3
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    i += 2
                elif c == "{":
                    out.append(" ")
                    inner_stripped, next_i = _scan_lean_code(src, i + 1, stop_on_rbrace=True)
                    out.append(inner_stripped)
                    out.append(" ")
                    i = next_i
                elif c == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    if c == "\n":
                        out.append("\n")
                    i += 1
            continue

        # 5. Single-quoted char literal (`'"'`, `'\''`, `'a'`) not preceded by identifier char
        if ch == "'" and (i == 0 or not _is_ident_char(src[i - 1])):
            if i + 3 < n and src[i + 1] == "\\" and src[i + 3] == "'":
                out.append(" ")
                i += 4
                continue
            if i + 2 < n and src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                out.append(" ")
                i += 3
                continue

        # 6. Regular double-quoted string literal `"..."`
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                elif src[i] == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out), i


def strip_lean_comments_and_strings(src: str) -> str:
    """
    Strip comments, raw strings (`r#*"..."#*`), interpolated strings (`s!"..."`),
    regular strings, and char literals from Lean 4 source while preserving line numbers
    and token boundaries (closes Astra H2, H6, M5, M6).
    """
    stripped, _ = _scan_lean_code(src, 0, stop_on_rbrace=False)
    return stripped


def _strip_lean_comments(src: str) -> str:
    return strip_lean_comments_and_strings(src)


def _match_parenthesized_zero_at(text: str, pos: int) -> tuple[bool, int]:
    """
    Starting at `pos`, match an arbitrarily whitespace-separated parenthesized literal zero:
    `0`, `(0)`, `( (0 : ℝ) )`, `((0 : Real))`, etc.
    Returns `(matched, end_pos)` where `end_pos` sits right after the matching closing parens.
    Rejects decimals (`0.5`), non-zero compound expressions (`(0 + 1)`), and identifiers (`0x`).
    """
    n = len(text)
    i = pos
    while i < n and text[i].isspace():
        i += 1

    open_count = 0
    while i < n and text[i] == "(":
        open_count += 1
        i += 1
        while i < n and text[i].isspace():
            i += 1

    if i >= n or text[i] != "0":
        return False, pos
    # Reject multi-digit numbers or identifiers like `00`, `01`, `0x1`, or decimals like `0.5`
    if i + 1 < n and (text[i + 1].isalnum() or text[i + 1] == "_"):
        return False, pos
    if i + 1 < n and text[i + 1] == "." and i + 2 < n and text[i + 2].isdigit():
        return False, pos
    i += 1

    # Optional type ascription `: <Type>` ONLY when inside at least one paren (e.g. `(0 : ℝ)`)
    j = i
    while j < n and text[j].isspace():
        j += 1
    if open_count > 0 and j < n and text[j] == ":" and not text.startswith(":=", j):
        k = j + 1
        while k < n and text[k].isspace():
            k += 1
        ty_start = k
        while k < n and (text[k].isalnum() or text[k] in "_.ℝℚℤℕℂ"):
            k += 1
        if k > ty_start:
            i = k

    # Must match EXACTLY `open_count` closing parens (with arbitrary whitespace between them!)
    closed = 0
    while closed < open_count:
        while i < n and text[i].isspace():
            i += 1
        if i >= n or text[i] != ")":
            return False, pos
        closed += 1
        i += 1

    return True, i


def _has_literal_div_by_zero(cleaned: str) -> tuple[bool, int]:
    """
    Precise literal-zero division/inverse detector (closes Astra M6 & Pass 5 M3):
    - Catches `/ 0`, `(x / 0) = 0`, `x / 0 + 1 = 1`, `y / ((0 : ℝ)) = 0`, `x / ( (0 : ℝ) )`, `0⁻¹`, `( (0 : ℝ) )⁻¹`.
    - Does NOT falsely flag `x / (0 + 1)`, `x / (0 : ℝ) ^ 0`, `x / 0 ^ 0`, `10⁻¹`, or `x / 0.5`.
    """
    n = len(cleaned)

    # 1. Literal zero followed by `⁻¹` (respecting arbitrarily spaced matching parens, rejecting `10⁻¹`).
    idx = 0
    while idx < n:
        pos = cleaned.find("⁻¹", idx)
        if pos == -1:
            break
        # Walk backwards over whitespace and closing parens to find candidate start.
        j = pos - 1
        while j >= 0 and cleaned[j].isspace():
            j -= 1
        close_parens = 0
        while j >= 0 and cleaned[j] == ")":
            close_parens += 1
            j -= 1
            while j >= 0 and cleaned[j].isspace():
                j -= 1
        # Scan backwards over optional type ascription and `0`, plus matching `(`
        scan = j
        # Find nearest `0` or `(` boundary up to 64 chars back and validate forward via `_match_parenthesized_zero_at`.
        win_start = max(0, pos - 64)
        for cand in range(win_start, pos):
            if cand > 0 and (cleaned[cand - 1].isalnum() or cleaned[cand - 1] in "_."):
                continue
            ok, end_p = _match_parenthesized_zero_at(cleaned, cand)
            if ok and cleaned[end_p:pos].strip() == "":
                return True, cleaned[:cand].count("\n") + 1
        idx = pos + 2

    # 2. Division `/` followed by literal zero (bare or arbitrarily spaced nested parens),
    #    excluding higher-precedence `^` (e.g. `x / (0 : ℝ) ^ 0 = x / 1` — Astra Pass 5 M3!).
    for m in re.finditer(r"(?<!/)/(?![/*])", cleaned):
        ok, end_p = _match_parenthesized_zero_at(cleaned, m.end())
        if not ok:
            continue
        tail = cleaned[end_p:].lstrip()
        # Exponentiation `^` binds tighter than `/`, so `x / 0 ^ 0` is `x / (0 ^ 0)`, NOT `x / 0`!
        if tail.startswith("^"):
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
        "In Mathlib, `∑' n, f n = 0` whenever `f` is not `Summable`.",
        "Include an explicit `Summable` / `HasSum` hypothesis before asserting identities on `∑'`.",
    ),
    (
        "MATHLIB_LIM_SUP_INF",
        "medium",
        "Filter.lim / sSup / sInf / iSup / iInf",
        re.compile(r"\b(sSup|sInf|iSup|iInf|Filter\.lim|limUnder)\b"),
        re.compile(r"\b(BddAbove|BddBelow|Nonempty|Tendsto|IsCompact)\b"),
        "In Mathlib, conditionally complete lattice `sSup`/`sInf` return junk default `0` on empty or unbounded sets.",
        "Include explicit `Nonempty` and `BddAbove`/`BddBelow` (or `IsCompact`) preconditions.",
    ),
    (
        "MATHLIB_REAL_SQRT_LOG",
        "medium",
        "Real.sqrt / Real.log / Real.rpow",
        re.compile(r"\b(Real\.sqrt|Real\.log|Real\.rpow)\b"),
        re.compile(r"(0\s*≤|0\s*<|≥\s*0|>\s*0|Nonneg|Pos)"),
        "In Mathlib, `Real.sqrt x = 0` for `x ≤ 0`, `Real.log 0 = 0`, and `Real.log (-x) = Real.log x`.",
        "Assert explicit non-negativity (`0 ≤ x`) for `Real.sqrt` and positivity (`0 < x`) for `Real.log`/`Real.rpow`.",
    ),
    (
        "MATHLIB_NAT_SUB",
        "medium",
        "Nat / ENNReal truncated subtraction",
        re.compile(r":\s*(?:ℕ|Nat|ENNReal)\b.*?-"),
        re.compile(r"(≤|<|≥|>)"),
        "In Lean 4, natural number subtraction truncates at 0 (`a - b = 0` when `a ≤ b`).",
        "Include ordering guard (`b ≤ a`) or cast to `ℤ`/`ℝ` before subtracting.",
    ),
]


def screen_mathlib_junk_values(statement: str) -> JunkValueReport:
    """
    Screen a Lean 4 mathematical analysis statement for Mathlib total-default / junk-value traps
    (Section 5.3; closes Astra M6 & Pass 5 M3).
    """
    cleaned = strip_lean_comments_and_strings(statement)
    findings: list[JunkValueFinding] = []

    lit_zero, lit_line = _has_literal_div_by_zero(cleaned)
    if lit_zero:
        lines = cleaned.splitlines()
        snippet = lines[lit_line - 1].strip()[:140] if 0 < lit_line <= len(lines) else cleaned[:140]
        findings.append(
            JunkValueFinding(
                rule_id="MATHLIB_LITERAL_DIV_ZERO",
                severity="high",
                syntax_construct="literal division/inversion by zero",
                line=lit_line,
                snippet=snippet,
                rationale="Direct division or inversion by literal `0` exploits Mathlib's `x / 0 = 0` / `0⁻¹ = 0` total default.",
                required_guard="Remove literal division by zero; nonzero premises on unrelated variables cannot justify `/ 0`.",
            )
        )

    for rule_id, construct, trap_re, rationale, guard in _UNCONDITIONAL_TRAPS:
        m = trap_re.search(cleaned)
        if m:
            line_no = cleaned[: m.start()].count("\n") + 1
            snippet = cleaned[max(0, m.start() - 20) : min(len(cleaned), m.end() + 40)].replace("\n", " ").strip()[:140]
            findings.append(
                JunkValueFinding(
                    rule_id=rule_id,
                    severity="high",
                    syntax_construct=construct,
                    line=line_no,
                    snippet=snippet,
                    rationale=rationale,
                    required_guard=guard,
                )
            )

    for rule_id, severity, construct, trig_re, guard_re, rationale, req_guard in _JUNK_VALUE_RULES:
        m = trig_re.search(cleaned)
        if m and not guard_re.search(cleaned):
            line_no = cleaned[: m.start()].count("\n") + 1
            lines = cleaned.splitlines()
            snippet = lines[line_no - 1].strip()[:140] if 0 < line_no <= len(lines) else cleaned[:140]
            findings.append(
                JunkValueFinding(
                    rule_id=rule_id,
                    severity=severity,
                    syntax_construct=construct,
                    line=line_no,
                    snippet=snippet,
                    rationale=rationale,
                    required_guard=req_guard,
                )
            )

    high_count = sum(1 for f in findings if f.severity == "high")
    if high_count > 0:
        status = "blocked_high_risk"
    elif findings:
        status = "advisory_warning"
    else:
        status = "clean"

    return JunkValueReport(
        passed=(high_count == 0),
        status=status,
        high_risk_count=high_count,
        advisory_review_required=True,
        findings=tuple(findings),
    )


def verify_non_vacuity(
    grader: TrustedGrader,
    problem: StructuredAnalysisProblem,
    witness_candidate_code: str,
) -> tuple[bool, str]:
    """
    Bound non-vacuity verifier (Section 5.2; closes Astra H9 & Pass 5 H1):
    Accepts ONLY a `StructuredAnalysisProblem` whose `witness_statement` is mechanically
    derived from the exact same typed binders and hypotheses via `_root_.Exists` and `_root_.And`.
    """
    if not isinstance(problem, StructuredAnalysisProblem):
        return (
            False,
            "Non-vacuity check requires a `StructuredAnalysisProblem` so `WitnessStatement` is "
            "mechanically bound to `TargetStatement`'s hypotheses (raw `ProblemSpec` rejected).",
        )
    spec = problem.to_problem_spec()
    res = grader.grade(spec=spec, candidate_code=witness_candidate_code, mode=ClaimMode.WITNESS)
    if res.verified and res.outcome == GradeOutcome.WITNESS_VERIFIED:
        return True, f"Kernel-verified bound non-vacuity witness (axioms={list(res.axioms)})."
    return False, f"Non-vacuity witness rejected ({res.outcome}): {res.error or res.compiler_stderr}"
