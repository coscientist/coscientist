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
    r"universe|axiom|unsafe|partial|implemented_by|native_decide)\b"
)
_RESERVED_SPEC_SYMBOL_RE = re.compile(
    r"(?<![A-Za-z0-9_'])(?:TargetStatement|NegatedTargetStatement|WitnessStatement|WitnessBinderCount|WitnessHypothesisCount)(?![A-Za-z0-9_'])"
)
_LEAN_BINDER_IDENT_RE = re.compile(r"^(?:_|[^\W\d_][\w']*)$", re.UNICODE)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_'"


def _scan_lean_code_mask(src: str, start: int, stop_on_rbrace: bool = False) -> tuple[list[str], int]:
    """
    1-to-1 length-preserving Lean 4 lexical masker (closes Astra Pass 6 H1 & H2):
    Replaces every character inside comments/strings/char-literals/guillemet-identifiers
    with a single space `' '` (preserving `\\n` for exact line numbers), so `len(masked) == len(src)`
    and every character index in `masked` matches `src` identically!

    Handles ALL Lean 4 lexical forms that can legally contain `"` or comment tokens:
      - `--` line comments
      - Nested `/- ... -/` block comments
      - Guillemet quoted identifiers `«...»` (which may legally contain `"`)
      - Raw string literals `r#*"..."#*` (k >= 0 `#` chars, no backslash escaping)
      - ANY interpolated string `<ident>!"..."` (`s!`, `m!`, `f!`, or custom prefix!) with nested `{...}`
      - Single-quoted character literals `'\\.'` / `'[^'\\]'` (preserving identifier primes `x'`)
      - Regular double-quoted string literals `"..."`
    """
    out: list[str] = []
    i = start
    n = len(src)
    brace_depth = 0

    def _emit_masked_span(a: int, b: int) -> None:
        for idx in range(a, b):
            out.append("\n" if src[idx] == "\n" else " ")

    while i < n:
        ch = src[i]
        if stop_on_rbrace:
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                if brace_depth == 0:
                    out.append(" ")
                    return out, i + 1
                brace_depth -= 1

        # 1. Line comment `-- ...`
        if src[i : i + 2] == "--":
            j = i
            while j < n and src[j] != "\n":
                j += 1
            _emit_masked_span(i, j)
            i = j
            continue

        # 2. Nested block comment `/- ... -/`
        if src[i : i + 2] == "/-":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if src[j : j + 2] == "/-":
                    depth += 1
                    j += 2
                elif src[j : j + 2] == "-/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            _emit_masked_span(i, j)
            i = j
            continue

        # 3. Lean 4 French-guillemet quoted identifier `«...»` (may legally contain `"`! — Astra Pass 6 H2)
        if ch == "«":
            j = i + 1
            while j < n and src[j] != "»":
                j += 1
            if j < n and src[j] == "»":
                j += 1
            # Preserve guillemets as non-string identifier characters (mask internal `"`/`/`/`-` safely as `_`!)
            for idx in range(i, j):
                c_in = src[idx]
                if c_in in ('"', "'", "/", "-", "{", "}"):
                    out.append("_")
                elif c_in == "\n":
                    out.append("\n")
                else:
                    out.append(c_in)
            i = j
            continue

        # 4. Lean 4 raw string literal: `r#*"..."#*` (k >= 0 `#` chars, not preceded by identifier char)
        if ch == "r" and (i == 0 or not _is_ident_char(src[i - 1])):
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - (i + 1)
                closing_seq = '"' + ("#" * hashes)
                k = j + 1
                while k < n:
                    if src.startswith(closing_seq, k):
                        k += len(closing_seq)
                        break
                    k += 1
                _emit_masked_span(i, k)
                i = k
                continue

        # 5. ANY interpolated string `<ident>!<trivia>*"..."` (`s!"..."`, `s! /- hi -/ "..."`, `s!\n"..."`)
        #    MUST be preceded by an identifier char so boolean negation `!"{"` stays a normal string (Astra Pass 7 H2)!
        #    Skips ALL Lean trivia (spaces, tabs, newlines, `--` line comments, nested `/- ... -/` comments — Astra Pass 8 H8.2)!
        if ch == "!" and i > 0 and _is_ident_char(src[i - 1]):
            j = i + 1
            while j < n:
                if src[j] in (" ", "\t", "\r", "\n"):
                    j += 1
                elif src[j : j + 2] == "--":
                    j += 2
                    while j < n and src[j] != "\n":
                        j += 1
                elif src[j : j + 2] == "/-":
                    cdepth = 1
                    j += 2
                    while j < n and cdepth > 0:
                        if src[j : j + 2] == "/-":
                            cdepth += 1
                            j += 2
                        elif src[j : j + 2] == "-/":
                            cdepth -= 1
                            j += 2
                        else:
                            j += 1
                else:
                    break
            if j < n and src[j] == '"':
                _emit_masked_span(i, j + 1)
                i = j + 1
                while i < n:
                    c = src[i]
                    if c == "\\" and i + 1 < n:
                        _emit_masked_span(i, i + 2)
                        i += 2
                    elif c == "{":
                        out.append(" ")
                        inner_chars, next_i = _scan_lean_code_mask(src, i + 1, stop_on_rbrace=True)
                        out.extend(inner_chars)
                        i = next_i
                    elif c == '"':
                        out.append(" ")
                        i += 1
                        break
                    else:
                        out.append("\n" if c == "\n" else " ")
                        i += 1
                continue

        # 6. Single-quoted char literal (`'"'`, `'\''`, `'a'`) not preceded by identifier char
        if ch == "'" and (i == 0 or not _is_ident_char(src[i - 1])):
            if i + 3 < n and src[i + 1] == "\\" and src[i + 3] == "'":
                _emit_masked_span(i, i + 4)
                i += 4
                continue
            if i + 2 < n and src[i + 1] != "'" and src[i + 1] != "\n" and src[i + 2] == "'":
                _emit_masked_span(i, i + 3)
                i += 3
                continue

        # 7. Regular double-quoted string literal `"..."`
        if ch == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                elif src[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            _emit_masked_span(i, j)
            i = j
            continue

        out.append(ch)
        i += 1

    return out, i


def strip_lean_comments_and_strings(src: str) -> str:
    """
    1-to-1 length-preserving Lean 4 lexical stripper handling comments, raw strings,
    ALL `<ident>!"..."` interpolated strings (`s!`, `m!`, `f!`, ...), `«...»` quoted identifiers,
    regular strings, and char literals (closes Astra H2, H6, M5, M6, Pass 6 H1/H2).
    """
    chars, _ = _scan_lean_code_mask(src, 0, stop_on_rbrace=False)
    return "".join(chars)


def _strip_lean_comments(src: str) -> str:
    return strip_lean_comments_and_strings(src)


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
    `(<ident1> [<ident2> ...] : <Type>)` while slicing the type expression directly from
    the UNSTRIPPED original source via 1-to-1 lexical masking (closes Astra Pass 6 H1 & M2!):
      - Rejects `{...}` and `[...]` (invalid in existential syntax).
      - Rejects early closing `)`, top-level `,`, `:=`, repeated top-level `:`, or unbalanced delimiters.
      - Preserves literal-bearing types (e.g. `if ["a"] = [] then Unit else Empty`) byte-for-byte
        identically between `TargetStatement` and `WitnessStatement`!
    """
    b = raw_binder.strip()
    masked = strip_lean_comments_and_strings(b)
    assert len(masked) == len(b)
    if len(b) < 5 or not (b.startswith("(") and b.endswith(")")) or masked[0] != "(" or masked[-1] != ")":
        raise ValueError(
            f"Malformed Lean binder {raw_binder!r}: expected single explicit parenthesized typed binder '(x : T)'."
        )

    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closing = set(pairs.values())
    stack: list[str] = []
    top_level_colons: list[int] = []
    for idx, ch in enumerate(masked):
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                raise ValueError(f"Malformed Lean binder {raw_binder!r}: unbalanced delimiters.")
            stack.pop()
            if not stack and idx != len(masked) - 1:
                raise ValueError(
                    f"Malformed Lean binder {raw_binder!r}: outer binder closed early before end of string."
                )
        elif len(stack) == 1:
            if ch == ",":
                raise ValueError(f"Malformed Lean binder {raw_binder!r}: top-level comma disallowed inside binder.")
            if ch == ":" and masked[idx : idx + 2] == ":=":
                raise ValueError(f"Malformed Lean binder {raw_binder!r}: ':=' default/let term disallowed inside binder.")
            if ch == ":" and (idx == 0 or masked[idx - 1] != ":") and (idx + 1 >= len(masked) or masked[idx + 1] != ":"):
                top_level_colons.append(idx)

    if stack:
        raise ValueError(f"Malformed Lean binder {raw_binder!r}: unclosed delimiter.")
    if len(top_level_colons) != 1:
        raise ValueError(
            f"Malformed Lean binder {raw_binder!r}: explicit binder must contain exactly one top-level ': <Type>'."
        )

    colon_idx = top_level_colons[0]
    lhs_raw = b[1:colon_idx].strip()
    lhs_masked = masked[1:colon_idx].strip()
    # Reject comments/strings hiding tokens inside binder variable names!
    if lhs_raw != lhs_masked:
        raise ValueError(f"Malformed Lean binder {raw_binder!r}: comments/literals disallowed in binder variable names.")
    # Slice RHS from ORIGINAL unstripped `b` so literal-bearing types match TargetStatement identically (Astra Pass 6 H1)!
    rhs_raw = b[colon_idx + 1 : -1].strip()
    if not lhs_raw or not rhs_raw:
        raise ValueError(f"Malformed Lean binder {raw_binder!r}: missing binder variable name or type.")
    names = tuple(lhs_raw.split())
    if not names or not all(_LEAN_BINDER_IDENT_RE.fullmatch(nm) for nm in names):
        raise ValueError(
            f"Malformed Lean binder {raw_binder!r}: left-hand side {lhs_raw!r} must contain only Lean identifiers."
        )
    return names, rhs_raw


class StructuredAnalysisProblem(BaseModel):
    """
    Structured representation for synthetic or mutated statements so that the non-vacuity
    `witness_statement` is mechanically derived from the EXACT SAME typed binders and
    hypotheses as `target_statement`, using core `_root_.Exists` and `_root_.And`.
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
        if v.strip():
            cleaned = strip_lean_comments_and_strings(v)
            if _FORBIDDEN_SYNTH_PRELUDE_RE.search(cleaned):
                raise ValueError(
                    "StructuredAnalysisProblem.prelude_code may not declare custom notation/infix/prefix/macro/macro_rules/syntax/elab/options."
                )
            if _RESERVED_SPEC_SYMBOL_RE.search(cleaned):
                raise ValueError(
                    "StructuredAnalysisProblem.prelude_code may not declare or reference reserved Spec symbols."
                )
        return v

    @field_validator("binders")
    @classmethod
    def _validate_binders(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        validated: list[str] = []
        for b in v:
            _parse_explicit_typed_binder(b)
            if _RESERVED_SPEC_SYMBOL_RE.search(strip_lean_comments_and_strings(b)):
                raise ValueError(f"StructuredAnalysisProblem binder {b!r} may not reference reserved Spec symbols.")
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
            if _RESERVED_SPEC_SYMBOL_RE.search(strip_lean_comments_and_strings(hs)):
                raise ValueError(f"StructuredAnalysisProblem hypothesis {h!r} may not reference reserved Spec symbols.")
            validated.append(hs)
        return tuple(validated)

    @field_validator("conclusion")
    @classmethod
    def _validate_conclusion(cls, v: str) -> str:
        cs = v.strip()
        if not cs or not _has_balanced_delimiters(cs):
            raise ValueError(f"Malformed conclusion {v!r}: must be non-empty with balanced delimiters.")
        if _RESERVED_SPEC_SYMBOL_RE.search(strip_lean_comments_and_strings(cs)):
            raise ValueError(f"StructuredAnalysisProblem conclusion {v!r} may not reference reserved Spec symbols.")
        return cs

    def to_problem_spec(self) -> ProblemSpec:
        binder_str = " ".join(self.binders)
        hyp_implication = " → ".join(f"({h})" for h in self.hypotheses)
        conj = f"({self.hypotheses[-1]})"
        for h in reversed(self.hypotheses[:-1]):
            conj = f"(_root_.And ({h}) {conj})"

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
            witness_binder_count=len(flat_binders),
            witness_hypothesis_count=len(self.hypotheses),
            source=self.source,
            is_synthetic_or_mutated=True,
        )


def _consume_balanced_type_ascription(text: str, colon_pos: int) -> tuple[bool, int]:
    """Consume `: <Type>` inside a parenthesized expression up to its closing `)` (rejects top-level `,`, `;`, `:=`)."""
    n = len(text)
    if colon_pos >= n or text[colon_pos] != ":" or text.startswith(":=", colon_pos):
        return False, colon_pos
    k = colon_pos + 1
    while k < n and text[k].isspace():
        k += 1
    ty_start = k
    ty_stack: list[str] = []
    ty_pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    ty_closing = set(ty_pairs.values())
    while k < n:
        ch_t = text[k]
        if not ty_stack:
            if ch_t == ")":
                break
            if ch_t in (",", ";") or text.startswith(":=", k):
                return False, colon_pos
        if ch_t in ty_pairs:
            ty_stack.append(ty_pairs[ch_t])
            k += 1
        elif ch_t in ty_closing:
            if not ty_stack or ty_stack[-1] != ch_t:
                return False, colon_pos
            ty_stack.pop()
            k += 1
        else:
            k += 1
    if ty_stack or text[ty_start:k].strip() == "":
        return False, colon_pos
    return True, k


_LEAN_INT_LIT_RE = re.compile(
    r"(?:0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*|0[bB][01](?:_?[01])*|0[oO][0-7](?:_?[0-7])*|[0-9](?:_?[0-9])*)"
)


def _eval_nonneg_int_expr_at(text: str, pos: int) -> tuple[bool, int, int]:
    """
    Exact `{0, >=1}` right-associative evaluator for Lean 4 non-negative integer literal expressions
    (closes Astra Pass 10 H10.4 & Pass 11 H11.2!):
      - Parses ALL valid Lean 4 integer numeral spellings: `0`, `02`, `1_0`, `0_0`, `0x10`, `0b10`, `0o10`.
      - Rejects decimals (`0.5`, `2.5`) and compound non-power expressions (`0 + 1`, `(0 ^ 2 + 1)`).
      - Handles arbitrarily nested parenthesized & typed numerals: `(0 : ℝ)`, `(0 : (ℝ × ℝ))`, `((2 : ℕ))`.
      - Evaluates `a ^ b` **RIGHT-ASSOCIATIVELY** (matching Lean 4's `^`!), so:
          * `0 ^ 2 ^ 0` = `0 ^ (2 ^ 0)` = `0 ^ 1` = `0`
          * `0 ^ 0 ^ 0` = `0 ^ (0 ^ 0)` = `0 ^ 1` = `0`
          * `0 ^ 0 ^ 2` = `0 ^ (0 ^ 2)` = `0 ^ 0` = `1`
          * `0 ^ 02` = `0`, `0 ^ 1_0` = `0`, `0 ^ 0` = `1`!
    Returns `(ok, val_clamped_0_or_1, end_pos)` where `val == 0` iff exact literal zero, `val == 1` iff `>= 1`.
    """
    n = len(text)
    i = pos
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return False, 0, pos

    atom_ok = False
    atom_val = 0
    atom_end = pos

    # 1. Unary negation of exact literal zero (`-0`, `-(0 : ℝ)`)
    if text[i] == "-":
        ok_neg, val_neg, end_neg = _eval_nonneg_int_expr_at(text, i + 1)
        if ok_neg and val_neg == 0:
            return True, 0, end_neg
        return False, 0, pos

    # 2. Parenthesized expression `( <int_expr> [ : <Type> ] )`
    if text[i] == "(":
        ok_in, val_in, end_in = _eval_nonneg_int_expr_at(text, i + 1)
        if not ok_in:
            return False, 0, pos
        j = end_in
        while j < n and text[j].isspace():
            j += 1
        if j < n and text[j] == ":" and not text.startswith(":=", j):
            ok_ty, end_ty = _consume_balanced_type_ascription(text, j)
            if not ok_ty:
                return False, 0, pos
            j = end_ty
            while j < n and text[j].isspace():
                j += 1
        # Must close IMMEDIATELY at `)` — cleanly rejecting `((0 : ℝ) ^ 2 + 1)`!
        if j < n and text[j] == ")":
            atom_ok, atom_val, atom_end = True, val_in, j + 1
    else:
        # 2. Lean integer numeral literal (`0`, `02`, `1_0`, `0x10`, `0b1`, `0o7`)
        m_num = _LEAN_INT_LIT_RE.match(text, i)
        if m_num is not None:
            j = m_num.end()
            # Reject trailing identifier characters; accept exact-zero decimals/scientific literals
            # (`0.0`, `0.00`, `0.0e1`, `0.0e-3`, `0e5`, `0.00E+2`) as 0, reject non-zero decimals/exponents (`0.5`, `1.0e1`).
            if j < n and text[j] == "." and j + 1 < n and text[j + 1].isdigit():
                k_frac = j + 1
                while k_frac < n and (text[k_frac].isdigit() or text[k_frac] == "_"):
                    k_frac += 1
                k_end = k_frac
                if k_end < n and text[k_end] in ("e", "E"):
                    m_exp = re.match(r"[eE][+-]?\d(?:[0-9_]*\d)?", text[k_end:])
                    if m_exp is None:
                        return False, 0, pos
                    k_end += m_exp.end()
                if k_end < n and (text[k_end].isalnum() or text[k_end] == "_"):
                    return False, 0, pos
                frac_digits = text[j + 1 : k_frac].replace("_", "")
                raw_int = m_num.group(0).replace("_", "")
                if raw_int.isdigit() and int(raw_int) == 0 and frac_digits and all(ch == "0" for ch in frac_digits):
                    atom_ok, atom_val, atom_end = True, 0, k_end
                else:
                    return False, 0, pos
            elif j < n and text[j] in ("e", "E") and not m_num.group(0).startswith(("0x", "0X")):
                m_exp = re.match(r"[eE][+-]?\d(?:[0-9_]*\d)?", text[j:])
                if m_exp is None:
                    return False, 0, pos
                k_end = j + m_exp.end()
                if k_end < n and (text[k_end].isalnum() or text[k_end] == "_"):
                    return False, 0, pos
                raw_int = m_num.group(0).replace("_", "")
                if raw_int.isdigit() and int(raw_int) == 0:
                    atom_ok, atom_val, atom_end = True, 0, k_end
                else:
                    return False, 0, pos
            else:
                if j < n and (text[j].isalnum() or text[j] == "_"):
                    return False, 0, pos
                raw_num = m_num.group(0).replace("_", "")
                try:
                    if raw_num.startswith(("0x", "0X")):
                        parsed_int = int(raw_num, 16)
                    elif raw_num.startswith(("0b", "0B")):
                        parsed_int = int(raw_num, 2)
                    elif raw_num.startswith(("0o", "0O")):
                        parsed_int = int(raw_num, 8)
                    else:
                        parsed_int = int(raw_num, 10)
                except ValueError:
                    return False, 0, pos
                atom_ok, atom_val, atom_end = True, (0 if parsed_int == 0 else 1), j

    if not atom_ok:
        return False, 0, pos

    # 3. Right-associative exponentiation `atom ^ rhs`!
    j = atom_end
    while j < n and text[j].isspace():
        j += 1
    if j < n and text[j] == "^":
        ok_exp, exp_val, end_exp = _eval_nonneg_int_expr_at(text, j + 1)
        if not ok_exp:
            # Unknown/symbolic exponent (e.g. `0 ^ n`): cannot prove literal zero statically.
            return False, 0, pos
        # Exact arithmetic in `{0, >=1}`: `x ^ 0 = 1`; `0 ^ (>=1) = 0`; `(>=1) ^ (>=1) = >=1`.
        res_val = 1 if exp_val == 0 else atom_val
        return True, res_val, end_exp

    return True, atom_val, atom_end


def _match_parenthesized_zero_at(text: str, pos: int) -> tuple[bool, int]:
    """Match any Lean literal expression evaluating identically to zero (via exact right-associative evaluator)."""
    ok, val, end_pos = _eval_nonneg_int_expr_at(text, pos)
    if ok and val == 0:
        return True, end_pos
    return False, pos


def _has_literal_div_by_zero(cleaned: str) -> tuple[bool, int]:
    """
    Structurally sound literal-zero division/inverse detector (closes Astra Pass 10 H10.4):
    - Catches `/ 0`, `x / ((0 : ℝ) ^ 2)`, `x / (0 : ℝ) ^ ((2 : ℕ))`, `(((0 : ℝ) ^ 2))⁻¹`,
      `0⁻¹`, and arbitrarily spaced/typed nested zero expressions.
    - Allows `x / (0 : ℝ) ^ 0`, `((0 : ℝ) ^ 2 + 1)⁻¹`, `x / (0 + 1)`, `10⁻¹`, `x / 0.5`.
    """
    n = len(cleaned)

    # 1. Literal zero expression followed by `⁻¹` (unbounded balanced-paren scan backwards)
    idx = 0
    while idx < n:
        pos = cleaned.find("⁻¹", idx)
        if pos == -1:
            break
        j = pos - 1
        while j >= 0 and cleaned[j].isspace():
            j -= 1
        cand_start: int | None = None
        if j >= 0 and cleaned[j] == ")":
            depth = 1
            k = j - 1
            while k >= 0 and depth > 0:
                if cleaned[k] == ")":
                    depth += 1
                elif cleaned[k] == "(":
                    depth -= 1
                k -= 1
            if depth == 0:
                cand_start = k + 1
        elif j >= 0 and (cleaned[j].isalnum() or cleaned[j] == "_"):
            # Exact anchored Lean numeric literal match at the end of `cleaned[:j + 1]`
            # so adjacent variable+operator tokens like `e+0.0e1⁻¹` NEVER swallow `e+` (closes Astra Pass 13 H13.4)!
            m_tail = re.search(
                r"(?<![A-Za-z0-9_.'])(?:"
                r"0[xX][0-9a-fA-F][0-9a-fA-F_]*"
                r"|0[bB][01][01_]*"
                r"|0[oO][0-7][0-7_]*"
                r"|\d(?:[0-9_]*\d)?(?:\.\d(?:[0-9_]*\d)?)?(?:[eE][+-]?\d(?:[0-9_]*\d)?)?"
                r")$",
                cleaned[: j + 1],
            )
            if m_tail is not None:
                cand_start = m_tail.start()

        if cand_start is not None:
            ok, end_p = _match_parenthesized_zero_at(cleaned, cand_start)
            if ok and cleaned[end_p:pos].strip() == "":
                return True, cleaned[:cand_start].count("\n") + 1
        idx = pos + 2

    # 2. Division `/` followed by literal zero expression (including `(0 : ℝ) ^ 2`, `((0 : ℝ) ^ 2)`, `(0 : ℝ) ^ ((2 : ℕ))`)
    for m in re.finditer(r"(?<!/)/(?![/*])", cleaned):
        ok, _end_p = _match_parenthesized_zero_at(cleaned, m.end())
        if ok:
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
    (Section 5.3; closes Astra M6, Pass 5 M3 & Pass 6 M4).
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
        status = "needs_semantic_review"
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
    Bound non-vacuity verifier (Section 5.2; closes Astra H9, Pass 5 H1 & Pass 6 H1):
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
