from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from coscientist.grader.semantic_screen import strip_lean_comments_and_strings


# Matches Unicode Lean identifiers (including Greek letters like ε, δ, α, β — closes Astra H8).
_IDENT_RE = re.compile(r"[^\W\d_][\w']*|_[\w']+", re.UNICODE)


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
) -> tuple[str, dict[str, str]]:
    """
    Lexically-scoped, canonical binder-list normalizer (closes Astra H8, Pass 8 H8.7 & Pass 9 H9.4):
    - Handles explicit `(...)`, implicit `{...}`, instance `[...]`, AND unparenthesized `x y : Nat`.
    - Expands multi-variable binder groups (`∀ x y : Nat` / `∀ (x y : Nat)`) into individual
      canonical single-variable binders `(__v1 : Nat) (__v2 : Nat)` (or `{__v1 : Nat}` for implicit)
      so `∀ x y : Nat` and `∀ (a : Nat) (b : Nat)` produce IDENTICAL fingerprints!
    - ALWAYS allocates a fresh `__v{k}` in a child scope `child_env` so inner shadowed binders
      (`∀ x : Nat, (∃ x : Nat, x = 0) ∧ x = x`) alpha-match (`∀ a : Nat, (∃ b : Nat, b = 0) ∧ a = a`)!
    """
    s = seg.strip()
    child_env = dict(env)
    out_parts: list[str] = []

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
                    out_parts.append(f"{open_d}{fresh} : {norm_rhs}{close_d}")
                return
            out_parts.append(f"{open_d}{_rename_expr_scoped(lhs.strip(), child_env, counter)} : {norm_rhs}{close_d}")
        else:
            toks = [t for t in inner.split() if t]
            if open_d == "[" and toks:
                # Unnamed instance binder `[AddCommMonoid α]`: rename free vars inside without binding!
                out_parts.append(f"[{_rename_expr_scoped(inner.strip(), child_env, counter)}]")
                return
            for tok in toks:
                if _IDENT_RE.fullmatch(tok):
                    counter[0] += 1
                    fresh = f"__v{counter[0]}"
                    child_env[tok] = fresh
                    out_parts.append(f"{open_d}{fresh}{close_d}" if open_d != "(" else fresh)
                else:
                    out_parts.append(tok)

    i = 0
    n = len(s)
    bracket_pairs = {"(": ")", "{": "}", "[": "]"}

    # Check if segment starts with a bracketed binder group (`(...)`, `{...}`, `[...]`)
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
                # Bare variable(s) between bracketed groups
                j = i
                while j < n and not s[j].isspace() and s[j] not in bracket_pairs:
                    j += 1
                tok = s[i:j]
                if _IDENT_RE.fullmatch(tok):
                    counter[0] += 1
                    fresh = f"__v{counter[0]}"
                    child_env[tok] = fresh
                    out_parts.append(fresh)
                else:
                    out_parts.append(tok)
                i = j
        return " ".join(out_parts), child_env

    # Unparenthesized binder segment: e.g. `x y : Nat` -> canonical `(__v1 : Nat) (__v2 : Nat)`!
    _emit_group("(", ")", s)
    return " ".join(out_parts), child_env


def _rename_expr_scoped(text: str, env: dict[str, str], counter: list[int]) -> str:
    """
    Lexically-scoped recursive alpha-renamer for Lean expressions (closes Astra Pass 9 H9.4):
    - Tracks balanced `(...)`/`{...}`/`[...]` so inner quantifiers (`(∃ x : Nat, x = 0)`) ONLY
      shadow inside their own balanced scope and NEVER leak across sibling conjuncts!
    - Replaces identifier tokens using the active lexical `env` (skipping field projections `.foo`).
    """
    out: list[str] = []
    i = 0
    n = len(text)
    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}

    while i < n:
        # 1. Quantifier `∀`, `∃`, or keyword `fun`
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
                ch = text[j]
                if ch in "([{⟨":
                    depth += 1
                    j += 1
                elif ch in ")]}⟩":
                    depth = max(0, depth - 1)
                    j += 1
                elif depth == 0:
                    if matched_quant in ("∀", "∃") and ch == ",":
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
                new_seg, child_env = _expand_binder_segment(bseg, env, counter)
                # Quantifier scope extends to the end of the current balanced sub-expression!
                body_rest = _rename_expr_scoped(text[j + len(sep) :], child_env, counter)
                if sep == "=>":
                    out.append(f"{matched_quant} {new_seg} => {body_rest.lstrip()}")
                else:
                    out.append(f"{matched_quant} {new_seg}, {body_rest.lstrip()}")
                return "".join(out)

        # 2. Balanced delimited sub-expression: recurse in a fresh lexical scope so inner quantifiers cannot leak out!
        ch = text[i]
        if ch in pairs:
            close_ch = pairs[ch]
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if text[j] in pairs:
                    depth += 1
                elif text[j] in ")]}⟩":
                    depth -= 1
                j += 1
            if depth == 0:
                inner_renamed = _rename_expr_scoped(text[i + 1 : j - 1], env, counter)
                out.append(f"{ch}{inner_renamed}{close_ch}")
                i = j
                continue

        # 3. Identifier token (skipping dot-qualified field/method projections like `.length`)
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


def normalize_lean_statement(statement: str) -> str:
    """
    Canonicalize comments, whitespace, ASCII/Unicode logical arrows (`->`->`→`, `<->`->`↔`),
    arithmetic/logical/binder punctuation spacing (including `x- -1` -> `x - -1`), and lexically-scoped
    bound variable names (`∀`/`∃`/`fun`, explicit/implicit/instance/unparenthesized/shadowed,
    ASCII or Greek/Unicode) for statement fingerprinting (closes Astra H8 & Pass 5–9 quarantine findings).
    """
    cleaned = strip_lean_comments_and_strings(statement)
    text = re.sub(r"\s+", " ", cleaned).strip()
    # Normalize ASCII arrows to canonical Unicode FIRST so `(f : Nat -> Nat)` matches `(f : Nat → Nat)`
    # and `->` cannot interfere with binary subtraction normalization (Astra Pass 8 H8.7)!
    text = re.sub(r"\s*<->\s*", " ↔ ", text)
    text = re.sub(r"\s*->\s*", " → ", text)
    text = re.sub(r"\)\s*\(", ") (", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    text = re.sub(r"\{\s+", "{", text)
    text = re.sub(r"\s+\}", "}", text)
    text = re.sub(r"\s*,\s*", ", ", text)
    text = re.sub(r"\s*;\s*", "; ", text)
    text = re.sub(
        r"\s*(:=|!=|<=|>=|=>|→|↔|≤|≥|≠|=|<|>|\+|\*|/|\^)\s*",
        r" \1 ",
        text,
    )
    # Normalize binary subtraction including negative right operands (`x- -1` -> `x - -1`, `x-0` -> `x - 0`)
    # without disturbing unary `-1` at expression start or after an operator!
    text = re.sub(r"(?<=[\w\)'\]])\s*-\s*(?=[\w\(\[\-]|[^\x00-\x7F])", " - ", text)
    text = re.sub(r"(?<!:)\s*:\s*(?!=)", " : ", text)
    text = re.sub(r"\s+", " ", text).strip()

    text = _rename_expr_scoped(text, {}, [0])
    text = re.sub(r"\s*,\s*", ", ", text)
    return re.sub(r"\s+", " ", text).strip()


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
