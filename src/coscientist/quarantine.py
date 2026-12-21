from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from coscientist.grader.semantic_screen import strip_lean_comments_and_strings


# Matches Unicode Lean identifiers (including Greek letters like ε, δ, α, β — closes Astra H8).
_IDENT_RE = re.compile(r"[^\W\d_][\w']*|\b_[\w']+", re.UNICODE)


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


def _rename_binder_lhs(lhs: str, var_map: dict[str, str], counter: list[int]) -> str:
    renamed: list[str] = []
    for tok in lhs.split():
        if _IDENT_RE.fullmatch(tok):
            if tok not in var_map:
                counter[0] += 1
                var_map[tok] = f"__v{counter[0]}"
            renamed.append(var_map[tok])
        else:
            renamed.append(tok)
    return " ".join(renamed)


def _canonicalize_binders_in_segment(seg: str, var_map: dict[str, str], counter: list[int]) -> str:
    """
    Balanced-delimiter binder canonicalizer (closes Astra H8 & Pass 8 H8.7):
    - Handles arbitrarily nested types inside parens like `(x : Fin (2 + 2))` and `(f : (Nat → Nat) → Nat)`.
    - Strips redundant outer parens around a single typed binder group (`(g : ℝ → ℝ)` -> `g : ℝ → ℝ`).
    - Handles unparenthesized binder lists (`x y : ℝ`, `f : Nat → Nat`, `ε : ℝ`).
    """
    s = seg.strip()
    # Peel outer parens ONLY if the opening `(` at index 0 matches the closing `)` at the very end!
    if s.startswith("(") and s.endswith(")"):
        depth = 0
        single_outer = True
        for idx, ch in enumerate(s):
            if ch in "([{⟨":
                depth += 1
            elif ch in ")]}⟩":
                depth -= 1
                if depth == 0 and idx != len(s) - 1:
                    single_outer = False
                    break
        if single_outer and depth == 0:
            s = s[1:-1].strip()

    # If segment consists of one or more top-level parenthesized binder groups `(a : T1) (b : T2)`, parse balanced!
    if s.startswith("("):
        out_parts: list[str] = []
        i = 0
        n = len(s)
        while i < n:
            while i < n and s[i].isspace():
                i += 1
            if i >= n:
                break
            if s[i] == "(":
                depth = 1
                j = i + 1
                while j < n and depth > 0:
                    if s[j] in "([{⟨":
                        depth += 1
                    elif s[j] in ")]}⟩":
                        depth -= 1
                    j += 1
                inner = s[i + 1 : j - 1].strip() if depth == 0 else s[i + 1 :].strip()
                split_res = _split_top_level_colon(inner)
                if split_res is not None:
                    lhs, rhs = split_res
                    out_parts.append(f"({_rename_binder_lhs(lhs, var_map, counter)} : {rhs.strip()})")
                else:
                    out_parts.append(f"({_rename_binder_lhs(inner, var_map, counter)})")
                i = j
            else:
                j = i
                while j < n and not s[j].isspace() and s[j] != "(":
                    j += 1
                out_parts.append(_rename_binder_lhs(s[i:j], var_map, counter))
                i = j
        return " ".join(out_parts)

    split_res = _split_top_level_colon(s)
    if split_res is not None:
        lhs, rhs = split_res
        return f"{_rename_binder_lhs(lhs, var_map, counter)} : {rhs.strip()}"

    return _rename_binder_lhs(s, var_map, counter)


def _canonicalize_quantifiers(text: str, var_map: dict[str, str], counter: list[int]) -> str:
    """
    Balanced-delimiter quantifier scanner for `∀`, `∃`, and `fun` so `,` or `=>` or `→` inside
    nested binder types (`(x : Fin (2 + 2))`, `(f : Nat → Nat)`) never truncate binder capture (Astra Pass 8 H8.7)!
    """
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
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
                new_seg = _canonicalize_binders_in_segment(bseg, var_map, counter)
                if sep == "=>":
                    out.append(f"{matched_quant} {new_seg} =>")
                else:
                    out.append(f"{matched_quant} {new_seg},")
                i = j + len(sep)
                continue

        out.append(text[i])
        i += 1
    return "".join(out)


def normalize_lean_statement(statement: str) -> str:
    """
    Canonicalize comments, whitespace, ASCII/Unicode logical arrows (`->`->`→`, `<->`->`↔`),
    arithmetic/logical/binder punctuation spacing (including `x- -1` -> `x - -1`), and bound
    variable names (`∀`/`∃`/`fun`, arbitrarily nested binder types, ASCII or Greek/Unicode)
    for statement fingerprinting (closes Astra H8, Pass 5 H8, Pass 6 H6, Pass 7 H6 & Pass 8 H8.7).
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

    var_map: dict[str, str] = {}
    counter = [0]
    text = _canonicalize_quantifiers(text, var_map, counter)
    for orig, canon in sorted(var_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        text = re.sub(rf"(?<![\w'.]){re.escape(orig)}(?![\w'])", canon, text, flags=re.UNICODE)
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
