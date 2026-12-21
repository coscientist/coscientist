from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


_BINDER_GROUP_RE = re.compile(r"(∀|∃|fun)\s+((?:\([^()]+\)|[A-Za-z_][A-Za-z0-9_']*)+)\s*(,|=>)")


def normalize_lean_statement(statement: str) -> str:
    """
    Canonicalize comments, whitespace, and simple bound variable names (`∀`/`∃`/`fun`)
    so trivial alpha-renaming (`∀ x : ℝ, ...` vs `∀ y : ℝ, ...`) produces matching fingerprints.
    Note: full semantic equivalence still relies on theorem-family and elaborated-dependency quarantine.
    """
    no_line_comments = re.sub(r"--[^\n]*", "", statement)
    no_block_comments = re.sub(r"/-.*?-/", "", no_line_comments, flags=re.DOTALL)
    text = re.sub(r"\s+", " ", no_block_comments).strip()

    # Alpha-canonicalize bound variable identifiers in binder groups.
    var_map: dict[str, str] = {}
    counter = 0

    def _collect_binders(match: re.Match[str]) -> str:
        nonlocal counter
        quant, binder_part, sep = match.group(1), match.group(2), match.group(3)

        def _ren_paren(pm: re.Match[str]) -> str:
            nonlocal counter
            inner = pm.group(1)
            if ":" in inner:
                lhs, rhs = inner.split(":", 1)
                names = lhs.split()
                renamed = []
                for nm in names:
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", nm):
                        if nm not in var_map:
                            counter += 1
                            var_map[nm] = f"__v{counter}"
                        renamed.append(var_map[nm])
                    else:
                        renamed.append(nm)
                return f"({' '.join(renamed)} :{rhs})"
            return pm.group(0)

        if "(" in binder_part:
            new_binders = re.sub(r"\(([^()]+)\)", _ren_paren, binder_part)
        else:
            parts = []
            for nm in binder_part.split():
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", nm):
                    if nm not in var_map:
                        counter += 1
                        var_map[nm] = f"__v{counter}"
                    parts.append(var_map[nm])
                else:
                    parts.append(nm)
            new_binders = " ".join(parts)
        return f"{quant} {new_binders} {sep}"

    text = _BINDER_GROUP_RE.sub(_collect_binders, text)
    for orig, canon in sorted(var_map.items(), key=lambda kv: len(kv[0]), reverse=True):
        text = re.sub(rf"(?<![A-Za-z0-9_.']){re.escape(orig)}(?![A-Za-z0-9_'])", canon, text)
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
    dependency_extraction_complete: bool = Field(
        default=True,
        description="Must be True when fail-closed dependency extraction enforcement is active.",
    )


@dataclass(frozen=True)
class QuarantineViolation:
    candidate_id: str
    matched_eval_id: str
    reason: str


class DependencyAwareQuarantine:
    """
    Dependency-aware evaluation quarantine (Section 5.4).
    Enforces five orthogonal isolation boundaries:
      1. Alpha-normalized statement fingerprint collision
      2. Project + source document isolation
      3. Theorem family isolation (catches reformulations & mutations)
      4. Forward & circular dependency isolation (training references eval target or domain-private helper)
      5. Reverse dependency isolation (training defines a helper that an eval target depends on!)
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
        # Note: if an eval item itself lives inside Mathlib, it is ALREADY tracked in `_const_to_eval`,
        # so direct/circular references to Mathlib eval theorems are still caught via `_const_to_eval`.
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
            # Reverse dependency leak: eval theorem depends on this candidate helper!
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
