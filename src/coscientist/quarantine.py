from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel, Field


def normalize_lean_statement(statement: str) -> str:
    """Canonicalize whitespace, comments, and simple binder spacing for statement fingerprinting."""
    no_line_comments = re.sub(r"--[^\n]*", "", statement)
    no_block_comments = re.sub(r"/-.*?-/", "", no_line_comments, flags=re.DOTALL)
    collapsed = re.sub(r"\s+", " ", no_block_comments).strip()
    return collapsed


def statement_fingerprint(statement: str) -> str:
    return hashlib.sha256(normalize_lean_statement(statement).encode("utf-8")).hexdigest()


class BenchmarkItem(BaseModel):
    item_id: str
    project: str
    source_document: str
    theorem_family: str
    lean_const_name: str | None = None
    statement: str
    dependency_closure: set[str] = Field(
        default_factory=set,
        description="Non-core domain/project Lean constants in this item's dependency closure.",
    )


@dataclass(frozen=True)
class QuarantineViolation:
    candidate_id: str
    matched_eval_id: str
    reason: str


class DependencyAwareQuarantine:
    """
    Dependency-aware evaluation quarantine (Section 5.4).
    Prevents data leakage across four independent boundaries:
      1. Exact / normalized statement fingerprint collision
      2. Project + source document isolation
      3. Theorem family isolation (catches reformulations & mutations)
      4. Dependency-closure & circular retrieval isolation (catches training items that
         cite an eval theorem constant or share domain-private helper closures)
    """

    def __init__(
        self,
        eval_items: list[BenchmarkItem],
        *,
        shared_library_prefixes: tuple[str, ...] = ("Init.", "Std.", "Mathlib.", "Batteries."),
    ) -> None:
        self._eval_items = list(eval_items)
        self._shared_prefixes = shared_library_prefixes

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
            for dep in item.dependency_closure:
                if not dep.startswith(self._shared_prefixes):
                    self._private_dep_to_eval[dep] = item.item_id

    def check_candidate(
        self,
        candidate: BenchmarkItem,
        *,
        referenced_constants_in_proof: set[str] | None = None,
    ) -> list[QuarantineViolation]:
        violations: list[QuarantineViolation] = []

        fp = statement_fingerprint(candidate.statement)
        if fp in self._fp_to_eval:
            violations.append(
                QuarantineViolation(
                    candidate_id=candidate.item_id,
                    matched_eval_id=self._fp_to_eval[fp],
                    reason="Normalized statement fingerprint collides with frozen eval item.",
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

        if candidate.lean_const_name and candidate.lean_const_name in self._const_to_eval:
            violations.append(
                QuarantineViolation(
                    candidate_id=candidate.item_id,
                    matched_eval_id=self._const_to_eval[candidate.lean_const_name],
                    reason=f"Lean constant {candidate.lean_const_name!r} is a frozen eval target.",
                )
            )

        all_deps = set(candidate.dependency_closure) | (referenced_constants_in_proof or set())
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
