from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from coscientist.grader.semantic_screen import strip_lean_comments_and_strings


# Matches Unicode Lean identifiers (including Greek letters like ε, δ, α, β — closes Astra H8).
_IDENT_RE = re.compile(r"[^\W\d_][\w']*|_[\w']+", re.UNICODE)
_BOUNDED_QUANT_OP_RE = re.compile(r"^(?:<=|>=|!=|<|>|≤|≥|≠|∈|∉|⊆|⊂|⊇|⊃|=)")


def _match_raw_string_end(src: str, pos: int) -> int | None:
    """Match a Lean 4 raw string literal `r#*"..."#*` starting at `pos`; return end index or None (Astra Pass 11 H11.3)."""
    n = len(src)
    if pos >= n or src[pos] != "r":
        return None
    if pos > 0 and (src[pos - 1].isalnum() or src[pos - 1] in "_'"):
        return None
    j = pos + 1
    while j < n and src[j] == "#":
        j += 1
    if j >= n or src[j] != '"':
        return None
    hashes = j - (pos + 1)
    closing = '"' + ("#" * hashes)
    k = j + 1
    while k < n:
        if src.startswith(closing, k):
            return k + len(closing)
        k += 1
    return n


def _strip_comments_preserve_literals(src: str) -> str:
    """
    Strip ONLY Lean `--` line comments and nested `/- ... -/` block comments while PRESERVING
    string literals (`"abc"` != `"def"`), raw strings (`r#*"..."#*`), and guillemet identifiers verbatim
    (closes Astra Pass 10 H10.2 & Pass 11 H11.3!).
    """
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue
        if src[i : i + 2] == "/-":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i : i + 2] == "/-":
                    depth += 1
                    i += 2
                elif src[i : i + 2] == "-/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
            continue
        if ch == "«":
            j = i + 1
            while j < n and src[j] != "»":
                j += 1
            if j < n:
                j += 1
            out.append(src[i:j])
            i = j
            continue
        raw_end = _match_raw_string_end(src, i)
        if raw_end is not None:
            out.append(src[i:raw_end])
            i = raw_end
            continue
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
            out.append(src[i:j])
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _split_top_level_colon(inner: str) -> tuple[str, str] | None:
    """Split a balanced binder body on the first top-level single `:` (not `:=` or `::`)."""
    depth = 0
    n = len(inner)
    for i, ch in enumerate(inner):
        if ch in "([{⟨":
            depth += 1
        elif ch in ")]}⟩":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == ":":
            if (i > 0 and inner[i - 1] == ":") or (i + 1 < n and inner[i + 1] in (":", "=")):
                continue
            return inner[:i], inner[i + 1 :]
    return None


def _expand_binder_segment(
    seg: str,
    env: dict[str, str],
    counter: list[int],
) -> tuple[list[str], dict[str, str]]:
    """
    Lexically-scoped, canonical binder-list normalizer returning a LIST of individual binder atoms
    so `∀ x y : Nat, body` and `∀ a : Nat, ∀ b : Nat, body` curry into IDENTICAL strings
    (closes Astra H8, Pass 8 H8.7, Pass 9 H9.4 & Pass 10 H10.2/H10.3!):
    - Handles bounded quantifiers (`∀ n < x, ...`, `∃ n ∈ s, ...`) WITHOUT binding RHS free vars (`x`/`s`)!
    - Handles explicit `(...)`, implicit `{...}`, instance `[...]`, AND unparenthesized `x y : Nat`.
    - ALWAYS allocates fresh `__v{k}` in a child lexical scope so shadowed binders never collide.
    """
    s = seg.strip()
    child_env = dict(env)
    out_binders: list[str] = []

    def _emit_group(open_d: str, close_d: str, inner: str) -> None:
        nonlocal child_env
        split_res = _split_top_level_colon(inner)
        if split_res is not None:
            lhs, rhs = split_res
            norm_rhs = _rename_expr_scoped(rhs.strip(), child_env, counter)
            lhs_toks = [t for t in lhs.split() if t]
            if lhs_toks and all(_IDENT_RE.fullmatch(t) for t in lhs_toks):
                for tok in lhs_toks:
                    counter[0] += 1
                    fresh = f"__v{counter[0]}"
                    child_env[tok] = fresh
                    out_binders.append(f"{open_d}{fresh} : {norm_rhs}{close_d}")
                return
            out_binders.append(f"{open_d}{_rename_expr_scoped(lhs.strip(), child_env, counter)} : {norm_rhs}{close_d}")
            return

        if open_d == "[" and inner.strip():
            # Unnamed instance binder `[AddCommMonoid α]`: rename free vars inside without binding!
            out_binders.append(f"[{_rename_expr_scoped(inner.strip(), child_env, counter)}]")
            return

        # Bounded quantifier check (`n < x`, `n ≤ x`, `x ∈ s`): ONLY bind the LHS variable before the
        # relation operator, and rename the RHS bound expression using the OUTER/CURRENT `child_env` (Astra Pass 10 H10.2)!
        m_var = _IDENT_RE.match(inner)
        if m_var is not None:
            rest_after_var = inner[m_var.end() :].lstrip()
            m_op = _BOUNDED_QUANT_OP_RE.match(rest_after_var)
            if m_op is not None:
                bound_var = m_var.group(0)
                op_str = m_op.group(0)
                rhs_bound = rest_after_var[m_op.end() :].strip()
                norm_rhs_bound = _rename_expr_scoped(rhs_bound, child_env, counter)
                counter[0] += 1
                fresh = f"__v{counter[0]}"
                child_env[bound_var] = fresh
                atom = f"{fresh} {op_str} {norm_rhs_bound}"
                out_binders.append(f"{open_d}{atom}{close_d}" if open_d != "(" else atom)
                return

        for tok in [t for t in inner.split() if t]:
            if _IDENT_RE.fullmatch(tok):
                counter[0] += 1
                fresh = f"__v{counter[0]}"
                child_env[tok] = fresh
                out_binders.append(f"{open_d}{fresh}{close_d}" if open_d != "(" else fresh)
            else:
                out_binders.append(tok)

    i = 0
    n = len(s)
    bracket_pairs = {"(": ")", "{": "}", "[": "]"}

    if s and s[0] in bracket_pairs:
        while i < n:
            while i < n and s[i].isspace():
                i += 1
            if i >= n:
                break
            ch = s[i]
            if ch in bracket_pairs:
                close_d = bracket_pairs[ch]
                depth = 1
                j = i + 1
                while j < n and depth > 0:
                    if s[j] in "([{⟨":
                        depth += 1
                    elif s[j] in ")]}⟩":
                        depth -= 1
                    j += 1
                inner = s[i + 1 : j - 1].strip() if depth == 0 else s[i + 1 :].strip()
                _emit_group(ch, close_d, inner)
                i = j
            else:
                j = i
                while j < n and not s[j].isspace() and s[j] not in bracket_pairs:
                    j += 1
                tok = s[i:j]
                if _IDENT_RE.fullmatch(tok):
                    counter[0] += 1
                    fresh = f"__v{counter[0]}"
                    child_env[tok] = fresh
                    out_binders.append(fresh)
                else:
                    out_binders.append(tok)
                i = j
        return out_binders, child_env

    _emit_group("(", ")", s)
    return out_binders, child_env


def _rename_expr_scoped(text: str, env: dict[str, str], counter: list[int], *, base_col: int = 0) -> str:
    """
    Lexically-scoped recursive alpha-renamer for Lean expressions (closes Astra Pass 9 H9.4, Pass 10 H10.2/H10.3 & Pass 14 H14.5):
    - Preserves string literals verbatim without renaming words inside quotes!
    - Curries multi-binder `∀`/`∃` into nested single-binder `∀ b1, ∀ b2, body`.
    - Alpha-renames `let <x> [: T] := <val>; <body>` (and multiline/nested RHS `let`) with exact
      original-line column tracking via `base_col`!
    - Tracks balanced delimiters so inner quantifiers never leak across sibling conjuncts.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}

    def _col_at(idx: int) -> int:
        last_nl = text.rfind("\n", 0, idx)
        if last_nl == -1:
            return base_col + idx
        return idx - (last_nl + 1)

    while i < n:
        ch = text[i]

        # 0. Preserve raw strings (`r#*"..."#*`) and regular string literals verbatim (Astra Pass 11 H11.3!)
        raw_end = _match_raw_string_end(text, i)
        if raw_end is not None:
            out.append(text[i:raw_end])
            i = raw_end
            continue
        if ch == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out.append(text[i:j])
            i = j
            continue

        # 1. `let <x> [: T] := <val>; <body>` (and multiline `let <x> [: T] := <val>\n<body>`) alpha-renaming (Astra Pass 10 H10.3 & Pass 11 H11.3)!
        if text.startswith("let", i):
            prev_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "_'")
            next_ok = i + 3 < n and text[i + 3].isspace()
            if prev_ok and next_ok:
                j = i + 3
                while j < n and text[j].isspace():
                    j += 1
                m_nm = _IDENT_RE.match(text, j)
                if m_nm is not None:
                    let_var = m_nm.group(0)
                    k = m_nm.end()
                    depth = 0
                    assign_pos = -1
                    while k < n:
                        ck = text[k]
                        raw_e = _match_raw_string_end(text, k)
                        if raw_e is not None:
                            k = raw_e
                            continue
                        if ck == '"':
                            k += 1
                            while k < n:
                                if text[k] == "\\" and k + 1 < n:
                                    k += 2
                                elif text[k] == '"':
                                    k += 1
                                    break
                                else:
                                    k += 1
                            continue
                        if ck in "([{⟨":
                            depth += 1
                        elif ck in ")]}⟩":
                            depth = max(0, depth - 1)
                        elif depth == 0 and text.startswith(":=", k):
                            assign_pos = k
                            break
                        k += 1
                    if assign_pos != -1:
                        ann_raw = text[m_nm.end() : assign_pos].strip()
                        val_start = assign_pos + 2
                        let_col = _col_at(i)
                        _cont_suffixes = (
                            ":=", "=>", "⇒", "->", "<->", "++", "::",
                            "+", "-", "*", "/", "^", "=", "≠", "<", ">", "≤", "≥",
                            "∧", "∨", "→", "↔", "|", ",",
                        )
                        k2 = val_start
                        depth2 = 0
                        nested_lets = 0
                        semi_pos = -1
                        while k2 < n:
                            ck2 = text[k2]
                            raw_e2 = _match_raw_string_end(text, k2)
                            if raw_e2 is not None:
                                k2 = raw_e2
                                continue
                            if ck2 == '"':
                                k2 += 1
                                while k2 < n:
                                    if text[k2] == "\\" and k2 + 1 < n:
                                        k2 += 2
                                    elif text[k2] == '"':
                                        k2 += 1
                                        break
                                    else:
                                        k2 += 1
                                continue
                            if ck2 in "([{⟨":
                                depth2 += 1
                            elif ck2 in ")]}⟩":
                                depth2 = max(0, depth2 - 1)
                            elif depth2 == 0 and text.startswith("let", k2):
                                p_ok = k2 == val_start or not (text[k2 - 1].isalnum() or text[k2 - 1] in "_'")
                                n_ok = k2 + 3 < n and text[k2 + 3].isspace()
                                if p_ok and n_ok:
                                    nested_lets += 1
                                    k2 += 3
                                    continue
                            elif depth2 == 0 and ck2 == ";":
                                if nested_lets > 0:
                                    nested_lets -= 1
                                elif text[val_start:k2].strip():
                                    semi_pos = k2
                                    break
                            elif depth2 == 0 and ck2 == "\n":
                                # Layout-aware multiline `let` RHS boundary (closes Astra Pass 11 H11.3, Pass 12 & Pass 14 H14.5):
                                # Do NOT split when RHS ends with a continuation operator (`1 +\n  2`) OR when the
                                # next non-blank line is indented strictly right of `let_col`!
                                lhs_so_far = text[val_start:k2].rstrip()
                                if lhs_so_far:
                                    ends_cont = any(lhs_so_far.endswith(op) for op in _cont_suffixes)
                                    p_next = k2 + 1
                                    while p_next < n:
                                        line_end = text.find("\n", p_next)
                                        if line_end == -1:
                                            line_end = n
                                        line_slice = text[p_next:line_end]
                                        if line_slice.strip():
                                            next_col = len(line_slice) - len(line_slice.lstrip(" \t"))
                                            break
                                        p_next = line_end + 1
                                    else:
                                        next_col = let_col
                                    if not ends_cont and next_col <= let_col:
                                        semi_pos = k2
                                        break
                            k2 += 1
                        if semi_pos != -1:
                            # Preserve original line column offset for BOTH RHS (nested `let`!) and body!
                            val_off = val_start
                            while val_off < semi_pos and text[val_off] == "\n":
                                val_off += 1
                            val_raw = text[val_off:semi_pos].rstrip()
                            val_base_col = _col_at(val_off)
                            body_off = semi_pos + 1
                            while body_off < n and text[body_off] == "\n":
                                body_off += 1
                            body_raw = text[body_off:]
                            body_base_col = _col_at(body_off)
                            norm_ann = f" {_rename_expr_scoped(ann_raw, env, counter)}" if ann_raw else ""
                            norm_val = _rename_expr_scoped(val_raw, env, counter, base_col=val_base_col).strip()
                            counter[0] += 1
                            fresh = f"__v{counter[0]}"
                            child_env = dict(env)
                            child_env[let_var] = fresh
                            norm_body = _rename_expr_scoped(body_raw, child_env, counter, base_col=body_base_col).lstrip()
                            out.append(f"let {fresh}{norm_ann} := {norm_val}; {norm_body}")
                            return "".join(out)

        # 2. Quantifier `∀`, `∃`, or keyword `fun`
        matched_quant: str | None = None
        for q in ("∀", "∃"):
            if text.startswith(q, i):
                matched_quant = q
                break
        if matched_quant is None and text.startswith("fun", i):
            prev_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "_'")
            next_ok = i + 3 < n and text[i + 3].isspace()
            if prev_ok and next_ok:
                matched_quant = "fun"

        if matched_quant is not None:
            j = i + len(matched_quant)
            while j < n and text[j].isspace():
                j += 1
            bstart = j
            depth = 0
            sep: str | None = None
            while j < n:
                cj = text[j]
                if cj in "([{⟨":
                    depth += 1
                    j += 1
                elif cj in ")]}⟩":
                    depth = max(0, depth - 1)
                    j += 1
                elif depth == 0:
                    if matched_quant in ("∀", "∃") and cj == ",":
                        sep = ","
                        break
                    if matched_quant == "fun" and text.startswith("=>", j):
                        sep = "=>"
                        break
                    j += 1
                else:
                    j += 1
            if sep is not None:
                bseg = text[bstart:j].strip()
                binder_atoms, child_env = _expand_binder_segment(bseg, env, counter)
                rest_start = j + len(sep)
                body_rest = _rename_expr_scoped(
                    text[rest_start:], child_env, counter, base_col=_col_at(rest_start)
                ).lstrip()
                if sep == "=>":
                    out.append(f"{matched_quant} {' '.join(binder_atoms)} => {body_rest}")
                else:
                    # Curry every multi-binder `∀`/`∃` into canonical nested `∀ b1, ∀ b2, body` (Astra Pass 10 H10.3)!
                    prefix = " ".join(f"{matched_quant} {b}," for b in binder_atoms)
                    out.append(f"{prefix} {body_rest}")
                return "".join(out)

        # 3. Balanced delimited sub-expression: recurse in lexical scope so inner quantifiers cannot leak out!
        if ch in pairs:
            close_ch = pairs[ch]
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if text[j] == '"':
                    j += 1
                    while j < n:
                        if text[j] == "\\" and j + 1 < n:
                            j += 2
                        elif text[j] == '"':
                            j += 1
                            break
                        else:
                            j += 1
                    continue
                if text[j] in pairs:
                    depth += 1
                elif text[j] in ")]}⟩":
                    depth -= 1
                j += 1
            if depth == 0:
                inner_renamed = _rename_expr_scoped(
                    text[i + 1 : j - 1], env, counter, base_col=_col_at(i + 1)
                )
                out.append(f"{ch}{inner_renamed}{close_ch}")
                i = j
                continue

        # 4. Identifier token (skipping dot-qualified field/method projections like `.length`)
        m_id = _IDENT_RE.match(text, i)
        if m_id is not None:
            tok = m_id.group(0)
            is_proj = i > 0 and text[i - 1] == "."
            out.append(tok if is_proj else env.get(tok, tok))
            i = m_id.end()
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _normalize_outside_strings(text: str, transform) -> str:
    """Apply a regex/string normalization ONLY to non-string segments so `"abc"` and `r#*"..."#*` stay exact (Astra Pass 11 H11.3)!"""
    parts: list[str] = []
    i = 0
    n = len(text)
    seg_start = 0
    while i < n:
        raw_end = _match_raw_string_end(text, i)
        if raw_end is not None:
            if i > seg_start:
                parts.append(transform(text[seg_start:i]))
            parts.append(text[i:raw_end])
            i = raw_end
            seg_start = raw_end
            continue
        if text[i] == '"':
            if i > seg_start:
                parts.append(transform(text[seg_start:i]))
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                elif text[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            parts.append(text[i:j])
            i = j
            seg_start = j
            continue
        i += 1
    if seg_start < n:
        parts.append(transform(text[seg_start:n]))
    return "".join(parts)


def normalize_lean_statement(statement: str) -> str:
    """
    Canonicalize comments, whitespace (preserving multiline `let` line breaks until `let` alpha-renaming!),
    ASCII/Unicode quantifiers & logical operators (`forall`->`∀`, `exists`->`∃`, `->`->`→`, `<->`->`↔`,
    `/\\`->`∧`, `\\/`->`∨`), arithmetic/logical/binder spacing, and lexically-scoped curried bound variables
    while PRESERVING regular & raw string literals and bounded quantifier RHS variables verbatim
    (closes Astra H8 & Pass 5–11 quarantine findings).
    """
    cleaned = _strip_comments_preserve_literals(statement)

    def _norm_code(seg: str) -> str:
        # Preserve `\n` AND leading line indentation so layout-sensitive multiline `let` RHS continuations
        # (e.g. `let x := Nat.succ\n  1\nx = 2`) retain true column offsets until `_rename_expr_scoped`
        # converts them to `;` (closes Astra Pass 11 H11.3 & Pass 13 H13.5)!
        t = seg.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "  ")
        t = re.sub(r"[ ]+\n", "\n", t)
        t = re.sub(r"(?<=[^ \n])[ ]+", " ", t)
        t = re.sub(r"\bforall\b", "∀", t)
        t = re.sub(r"\bexists\b", "∃", t)
        t = re.sub(r"[ ]*<->[ ]*", " ↔ ", t)
        t = re.sub(r"[ ]*->[ ]*", " → ", t)
        t = re.sub(r"[ ]*/\\[ ]*", " ∧ ", t)
        t = re.sub(r"[ ]*\\/[ ]*", " ∨ ", t)
        t = re.sub(r"\)[ ]*\(", ") (", t)
        t = re.sub(r"\([ ]+", "(", t)
        t = re.sub(r"[ ]+\)", ")", t)
        t = re.sub(r"\{[ ]+", "{", t)
        t = re.sub(r"[ ]+\}", "}", t)
        t = re.sub(r"[ ]*,[ ]*", ", ", t)
        t = re.sub(r"[ ]*;[ ]*", "; ", t)
        t = re.sub(
            r"(?<=[^ \n])[ ]*(:=|!=|<=|>=|=>|→|↔|∧|∨|≤|≥|≠|∈|∉|⊆|⊂|=|<|>|\+|\*|/|\^)[ ]*",
            r" \1 ",
            t,
        )
        t = re.sub(r"(?<=[\w\)'\]])[ ]*-[ ]*(?=[\w\(\[\-]|[^\x00-\x7F])", " - ", t)
        t = re.sub(r"(?<=[^ \n:])[ ]*:[ ]*(?!=)", " : ", t)
        return re.sub(r"(?<=[^ \n])[ ]+", " ", t)

    text = _normalize_outside_strings(cleaned, _norm_code).strip("\n")
    text = _rename_expr_scoped(text, {}, [0])
    # Now collapse remaining non-string newlines/spaces after multiline `let` has been canonicalized to `;`!
    text = _normalize_outside_strings(text, lambda s: re.sub(r"\s*,\s*", ", ", re.sub(r"\s+", " ", s)))
    return text.strip()


def statement_fingerprint(statement: str) -> str:
    return hashlib.sha256(normalize_lean_statement(statement).encode("utf-8")).hexdigest()


class BenchmarkItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_id: str
    project: str
    source_document: str
    theorem_family: str
    lean_const_name: str | None = None
    statement: str
    dependency_closure: frozenset[str] = Field(
        default_factory=frozenset,
        description="Lean constants in this item's extracted dependency closure.",
    )
    proof_referenced_constants: frozenset[str] = Field(
        default_factory=frozenset,
        description="Lean constants referenced inside the item's proof term.",
    )
    # Fail-closed default: caller must positively attest dependency extraction completed (Astra H8).
    dependency_extraction_complete: bool = False
    kernel_expr_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Optional Lean kernel de Bruijn Expr SHA-256 hash for exact kernel-level quarantine collision detection.",
    )


@dataclass(frozen=True)
class QuarantineViolation:
    candidate_id: str
    matched_eval_id: str
    reason: str


class DependencyAwareQuarantine:
    """
    Dependency-aware evaluation quarantine (Section 5.4).
    Validates BOTH evaluation and training items fail-closed on dependency extraction completeness.
    """

    def __init__(
        self,
        eval_items: list[BenchmarkItem],
        *,
        public_library_prefixes: tuple[str, ...] = ("Init.", "Std.", "Mathlib.", "Batteries."),
        public_library_constants: frozenset[str] = frozenset(),
        require_dependency_extraction: bool = True,
    ) -> None:
        self._eval_items = list(eval_items)
        self._public_prefixes = public_library_prefixes
        self._public_constants = public_library_constants
        self._require_extraction = require_dependency_extraction

        self._fp_to_eval: dict[str, str] = {}
        self._kernel_fp_to_eval: dict[str, str] = {}
        self._doc_to_eval: dict[tuple[str, str], str] = {}
        self._family_to_eval: dict[str, str] = {}
        self._const_to_eval: dict[str, str] = {}
        self._private_dep_to_eval: dict[str, str] = {}

        for item in self._eval_items:
            if self._require_extraction and not item.dependency_extraction_complete:
                raise ValueError(
                    f"Eval item {item.item_id!r} has dependency_extraction_complete=False; "
                    "cannot construct fail-closed quarantine over unextracted eval items."
                )
            self._fp_to_eval[statement_fingerprint(item.statement)] = item.item_id
            if item.kernel_expr_sha256:
                self._kernel_fp_to_eval[item.kernel_expr_sha256] = item.item_id
            self._doc_to_eval[(item.project.lower(), item.source_document.lower())] = item.item_id
            self._family_to_eval[item.theorem_family.lower()] = item.item_id
            if item.lean_const_name:
                self._const_to_eval[item.lean_const_name] = item.item_id
            for dep in set(item.dependency_closure) | set(item.proof_referenced_constants):
                if not self._is_public_library(dep):
                    self._private_dep_to_eval[dep] = item.item_id

    def _is_public_library(self, const_name: str) -> bool:
        if const_name in self._public_constants:
            return True
        return const_name.startswith(self._public_prefixes)

    def check_candidate(
        self,
        candidate: BenchmarkItem,
        *,
        referenced_constants_in_proof: set[str] | frozenset[str] | None = None,
    ) -> list[QuarantineViolation]:
        violations: list[QuarantineViolation] = []

        if self._require_extraction and not candidate.dependency_extraction_complete:
            violations.append(
                QuarantineViolation(
                    candidate_id=candidate.item_id,
                    matched_eval_id="*",
                    reason="Dependency extraction incomplete; fail-closed quarantine refuses unextracted candidates.",
                )
            )

        fp = statement_fingerprint(candidate.statement)
        if fp in self._fp_to_eval:
            violations.append(
                QuarantineViolation(
                    candidate_id=candidate.item_id,
                    matched_eval_id=self._fp_to_eval[fp],
                    reason="Alpha-normalized statement fingerprint collides with frozen eval item.",
                )
            )
        if candidate.kernel_expr_sha256 and candidate.kernel_expr_sha256 in self._kernel_fp_to_eval:
            violations.append(
                QuarantineViolation(
                    candidate_id=candidate.item_id,
                    matched_eval_id=self._kernel_fp_to_eval[candidate.kernel_expr_sha256],
                    reason="Lean-kernel canonical Expr hash collides with frozen eval item.",
                )
            )

        doc_key = (candidate.project.lower(), candidate.source_document.lower())
        if doc_key in self._doc_to_eval:
            violations.append(
                QuarantineViolation(
                    candidate_id=candidate.item_id,
                    matched_eval_id=self._doc_to_eval[doc_key],
                    reason=f"Source document {doc_key} is quarantined for evaluation.",
                )
            )

        fam_key = candidate.theorem_family.lower()
        if fam_key in self._family_to_eval:
            violations.append(
                QuarantineViolation(
                    candidate_id=candidate.item_id,
                    matched_eval_id=self._family_to_eval[fam_key],
                    reason=f"Theorem family {candidate.theorem_family!r} is quarantined for evaluation.",
                )
            )

        if candidate.lean_const_name:
            if candidate.lean_const_name in self._const_to_eval:
                violations.append(
                    QuarantineViolation(
                        candidate_id=candidate.item_id,
                        matched_eval_id=self._const_to_eval[candidate.lean_const_name],
                        reason=f"Lean constant {candidate.lean_const_name!r} is a frozen eval target.",
                    )
                )
            if candidate.lean_const_name in self._private_dep_to_eval:
                violations.append(
                    QuarantineViolation(
                        candidate_id=candidate.item_id,
                        matched_eval_id=self._private_dep_to_eval[candidate.lean_const_name],
                        reason=(
                            f"Reverse dependency leak: frozen eval item depends on candidate declaration "
                            f"{candidate.lean_const_name!r}."
                        ),
                    )
                )

        all_deps = (
            set(candidate.dependency_closure)
            | set(candidate.proof_referenced_constants)
            | set(referenced_constants_in_proof or ())
        )
        for dep in sorted(all_deps):
            if dep in self._const_to_eval:
                violations.append(
                    QuarantineViolation(
                        candidate_id=candidate.item_id,
                        matched_eval_id=self._const_to_eval[dep],
                        reason=f"Circular dependency leak: training item references eval theorem {dep!r}.",
                    )
                )
            elif dep in self._private_dep_to_eval:
                violations.append(
                    QuarantineViolation(
                        candidate_id=candidate.item_id,
                        matched_eval_id=self._private_dep_to_eval[dep],
                        reason=f"Domain-private dependency closure overlap on {dep!r}.",
                    )
                )

        return violations

    def filter_training_set(
        self, candidates: list[BenchmarkItem]
    ) -> tuple[list[BenchmarkItem], list[QuarantineViolation]]:
        clean: list[BenchmarkItem] = []
        all_violations: list[QuarantineViolation] = []
        for cand in candidates:
            v = self.check_candidate(cand)
            if v:
                all_violations.extend(v)
            else:
                clean.append(cand)
        return clean, all_violations


# Confirmed semantic duplicates / near-siblings of frozen evaluation items (audited by Opus 5.6 + Astra).
SEMANTIC_EVAL_DENYLIST_IDS: frozenset[str] = frozenset(
    {
        "false_train_v2_harmonic_exceeds_arithmetic",
        "false_train_v2_rolle_missing_endpoints_eq",
        "train_harmonic_geom_ineq",
        "sib_train_harmonic_geom_ineq_drop_hyp_0",
        "false_train_strict_ineq_preserved_by_limit",
        "false_v10_strict_dist_shrink_has_fixed_point",
        "prove_v10_exp_weighted_am_gm_strict",
    }
)

DEFAULT_FROZEN_EVAL_FILENAMES: tuple[str, ...] = (
    "eval_analysis_v1.jsonl",
    "eval_analysis_v2_fresh.jsonl",
    "eval_analysis_v3_sealed.jsonl",
    "eval_analysis_v3_sealed_disproved.jsonl",
    "eval_analysis_v3_1_sealed_disproved.jsonl",
    "eval_analysis_v4_sealed_100.jsonl",
)


def find_jsonl_quarantine_violations(
    train_rows: list[dict[str, object]],
    eval_paths: list[object],
    *,
    allow_eval_module_imports: bool = False,
    extra_denylist_ids: frozenset[str] = frozenset(),
) -> list[QuarantineViolation]:
    """
    Fail-closed quarantine validator across ALL frozen/fresh/sealed JSONL evaluation files.
    Checks:
      1. All eval paths exist and are non-empty.
      2. 100% unique `problem_id`s inside `train_rows`.
      3. Zero collisions on `problem_id`, `kernel_expr_sha256`, alpha-normalized `statement_fingerprint`,
         `theorem_family`, `lean_const_name`, direct/reverse proof dependencies, semantic denylist,
         and (by default) direct imports of any evaluation `theorem_family` module.
    """
    import json
    from pathlib import Path

    if not eval_paths:
        raise ValueError("eval_paths must be non-empty for fail-closed quarantine.")

    eval_rows: list[dict[str, object]] = []
    for raw_p in eval_paths:
        p = Path(str(raw_p))
        if not p.is_file():
            raise FileNotFoundError(f"Fail-closed quarantine: required eval file missing: {p}")
        loaded = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not loaded:
            raise ValueError(f"Fail-closed quarantine: eval file is empty: {p}")
        eval_rows.extend(loaded)

    denylist = SEMANTIC_EVAL_DENYLIST_IDS | extra_denylist_ids
    eval_ids: set[str] = set()
    eval_hashes: dict[str, str] = {}
    eval_fps: dict[str, str] = {}
    eval_families: dict[str, str] = {}
    eval_consts: dict[str, str] = {}
    eval_rev_deps: dict[str, str] = {}
    eval_ref_pairs: list[tuple[str, str]] = []

    for er in eval_rows:
        eid = str(er.get("problem_id", ""))
        eval_ids.add(eid)
        kh = er.get("kernel_expr_sha256")
        if isinstance(kh, str) and kh:
            eval_hashes[kh] = eid
        stmt = str(er.get("target_statement", ""))
        if stmt:
            eval_fps[statement_fingerprint(stmt)] = eid
        fam = str(er.get("theorem_family", "") or "")
        if fam:
            eval_families[fam.lower()] = eid
        cn = str(er.get("lean_const_name", "") or "")
        if cn:
            eval_consts[cn] = eid
        for dep in (er.get("dependency_closure") or []):
            if isinstance(dep, str) and dep:
                eval_rev_deps[dep] = eid
        ref = str(er.get("reference_solution", "") or "")
        if ref:
            eval_ref_pairs.append((eid, ref))

    violations: list[QuarantineViolation] = []
    seen_train_ids: set[str] = set()

    for tr in train_rows:
        pid = str(tr.get("problem_id", ""))
        if not pid:
            violations.append(QuarantineViolation(candidate_id="", matched_eval_id="*", reason="Empty training problem_id."))
            continue
        if pid in seen_train_ids:
            violations.append(
                QuarantineViolation(
                    candidate_id=pid,
                    matched_eval_id=pid,
                    reason=f"Duplicate training problem_id {pid!r} inside training set.",
                )
            )
        seen_train_ids.add(pid)

        if pid in denylist:
            violations.append(
                QuarantineViolation(
                    candidate_id=pid,
                    matched_eval_id="denylist",
                    reason=f"Training item {pid!r} is on the semantic evaluation denylist.",
                )
            )
        if pid in eval_ids:
            violations.append(
                QuarantineViolation(candidate_id=pid, matched_eval_id=pid, reason="Exact problem_id overlap with eval.")
            )
        kh = tr.get("kernel_expr_sha256")
        if isinstance(kh, str) and kh in eval_hashes:
            violations.append(
                QuarantineViolation(
                    candidate_id=pid,
                    matched_eval_id=eval_hashes[kh],
                    reason="Exact kernel_expr_sha256 overlap with eval.",
                )
            )
        stmt = str(tr.get("target_statement", ""))
        if stmt:
            fp = statement_fingerprint(stmt)
            if fp in eval_fps:
                violations.append(
                    QuarantineViolation(
                        candidate_id=pid,
                        matched_eval_id=eval_fps[fp],
                        reason="Alpha-normalized statement fingerprint overlap with eval.",
                    )
                )
        fam = str(tr.get("theorem_family", "") or "")
        if fam and fam.lower() in eval_families:
            violations.append(
                QuarantineViolation(
                    candidate_id=pid,
                    matched_eval_id=eval_families[fam.lower()],
                    reason=f"Theorem family {fam!r} overlaps quarantined eval family.",
                )
            )
        if not allow_eval_module_imports:
            for imp in (tr.get("imports") or []):
                if isinstance(imp, str) and imp.lower() in eval_families:
                    violations.append(
                        QuarantineViolation(
                            candidate_id=pid,
                            matched_eval_id=eval_families[imp.lower()],
                            reason=f"Training import {imp!r} directly imports quarantined eval family module.",
                        )
                    )
                    break
        cn = str(tr.get("lean_const_name", "") or "")
        if cn:
            if cn in eval_consts:
                violations.append(
                    QuarantineViolation(
                        candidate_id=pid,
                        matched_eval_id=eval_consts[cn],
                        reason=f"Training lean_const_name {cn!r} collides with eval target constant.",
                    )
                )
            elif cn in eval_rev_deps:
                violations.append(
                    QuarantineViolation(
                        candidate_id=pid,
                        matched_eval_id=eval_rev_deps[cn],
                        reason=f"Reverse dependency leak: eval item depends on {cn!r}.",
                    )
                )
            else:
                const_pat = re.compile(rf"(?<![\w'.]){re.escape(cn)}(?![\w'])")
                for eid, ref in eval_ref_pairs:
                    if const_pat.search(ref):
                        violations.append(
                            QuarantineViolation(
                                candidate_id=pid,
                                matched_eval_id=eid,
                                reason=f"Reverse proof-reference leak: eval {eid!r} reference cites {cn!r}.",
                            )
                        )
                        break

        tr_deps = set(d for d in (tr.get("dependency_closure") or []) if isinstance(d, str))
        tr_ref = str(tr.get("reference_solution", "") or "")
        for ec, eid in eval_consts.items():
            if ec in tr_deps or (tr_ref and re.search(rf"(?<![\w'.]){re.escape(ec)}(?![\w'])", tr_ref)):
                violations.append(
                    QuarantineViolation(
                        candidate_id=pid,
                        matched_eval_id=eid,
                        reason=f"Direct dependency leak: training item references eval target {ec!r}.",
                    )
                )
                break

    return violations


def assert_jsonl_dataset_quarantine(
    train_rows: list[dict[str, object]],
    eval_paths: list[object],
    *,
    allow_eval_module_imports: bool = False,
    extra_denylist_ids: frozenset[str] = frozenset(),
) -> None:
    violations = find_jsonl_quarantine_violations(
        train_rows,
        eval_paths,
        allow_eval_module_imports=allow_eval_module_imports,
        extra_denylist_ids=extra_denylist_ids,
    )
    if violations:
        preview = "; ".join(f"{v.candidate_id} vs {v.matched_eval_id}: {v.reason}" for v in violations[:5])
        raise RuntimeError(
            f"Fail-closed quarantine blocked {len(violations)} violation(s): {preview}"
        )
