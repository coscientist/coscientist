from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from coscientist.grader.models import GradeOutcome, GradeResult


class EpistemicStatus(StrEnum):
    PROVED = "PROVED"
    DISPROVED = "DISPROVED"
    UNRESOLVED_WITH_EVIDENCE = "UNRESOLVED_WITH_EVIDENCE"


class ComputeBudget(BaseModel):
    max_tokens: int = Field(..., gt=0)
    max_verifications: int = Field(..., gt=0)
    max_turns: int = Field(..., gt=0)
    max_wall_clock_s: float = Field(..., gt=0)


class BudgetUsage(BaseModel):
    tokens_used: int = 0
    verifications_used: int = 0
    turns_used: int = 0
    wall_clock_s: float = 0.0

    def is_exhausted(self, budget: ComputeBudget) -> bool:
        return (
            self.tokens_used >= budget.max_tokens
            or self.verifications_used >= budget.max_verifications
            or self.turns_used >= budget.max_turns
            or self.wall_clock_s >= budget.max_wall_clock_s
        )


class RepairProposal(BaseModel):
    """
    Decoupled Conjecture Repair (Section 3):
    Recorded separately from the core DISPROVED verdict so repair gaming cannot
    contaminate primary proof/disproof rewards.
    """

    repaired_statement: str
    hypothesis_edit_summary: str
    non_triviality_witness_verified: bool = False


class EpistemicDecision(BaseModel):
    """Enforces the strict three-way epistemic contract (Section 3)."""

    problem_id: str
    status: EpistemicStatus
    budget: ComputeBudget
    usage: BudgetUsage
    grade_result: GradeResult | None = None
    verified_helper_lemmas: list[str] = Field(default_factory=list)
    exact_obstructions: list[str] = Field(default_factory=list)
    failed_approaches: list[str] = Field(default_factory=list)
    surrender_intercepts: int = 0
    decoupled_repair: RepairProposal | None = None

    @model_validator(mode="after")
    def _enforce_contract(self) -> EpistemicDecision:
        if self.status == EpistemicStatus.PROVED:
            if self.grade_result is None or not self.grade_result.verified:
                raise ValueError("Contract violation: PROVED requires a kernel-verified TrustedGrader GradeResult.")
            if self.grade_result.outcome != GradeOutcome.PROVED:
                raise ValueError(f"Contract violation: PROVED requires GradeOutcome.PROVED, got {self.grade_result.outcome}.")
        elif self.status == EpistemicStatus.DISPROVED:
            if self.grade_result is None or not self.grade_result.verified:
                raise ValueError("Contract violation: DISPROVED requires a kernel-verified TrustedGrader GradeResult.")
            if self.grade_result.outcome != GradeOutcome.DISPROVED:
                raise ValueError(
                    f"Contract violation: DISPROVED requires GradeOutcome.DISPROVED (¬P), got {self.grade_result.outcome}."
                )
        elif self.status == EpistemicStatus.UNRESOLVED_WITH_EVIDENCE:
            if not self.usage.is_exhausted(self.budget):
                raise ValueError(
                    "Contract violation: UNRESOLVED_WITH_EVIDENCE is permitted ONLY upon genuine "
                    "compute/token/verification/turn/wall-clock budget exhaustion — never premature surrender."
                )
            if not self.exact_obstructions and not self.failed_approaches:
                raise ValueError(
                    "Contract violation: UNRESOLVED_WITH_EVIDENCE must report concrete obstructions or failed approaches."
                )
        return self


_PREMATURE_SURRENDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bi\s+(?:give\s+up|cannot\s+prove|can't\s+prove|am\s+unable\s+to\s+prove)\b", re.IGNORECASE),
    re.compile(r"\b(?:impossible\s+to\s+complete|beyond\s+my\s+(?:ability|capabilities)|abandoning\s+the\s+proof)\b", re.IGNORECASE),
    re.compile(r"\b(?:too\s+complex\s+to\s+formalize|left\s+as\s+an\s+exercise|cannot\s+be\s+resolved\s+here)\b", re.IGNORECASE),
    re.compile(r"\bUNRESOLVED(?:_WITH_EVIDENCE)?\b"),
)


def detect_premature_surrender(text: str, *, has_lean_attempt: bool) -> bool:
    """Detect prose abandonment when no valid Lean proof/disproof attempt was produced."""
    if has_lean_attempt:
        return False
    return any(pat.search(text) for pat in _PREMATURE_SURRENDER_PATTERNS)
