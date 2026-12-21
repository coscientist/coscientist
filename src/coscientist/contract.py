from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from coscientist.grader.models import ClaimMode, GradeOutcome, GradeResult


class EpistemicStatus(StrEnum):
    PROVED = "PROVED"
    DISPROVED = "DISPROVED"
    UNRESOLVED_WITH_EVIDENCE = "UNRESOLVED_WITH_EVIDENCE"
    # Permitted ONLY for experimental ORDINARY-harness baselines that allow voluntary surrender;
    # strictly forbidden under the persistent epistemic contract.
    PREMATURE_STOP = "PREMATURE_STOP"


class TerminationReason(StrEnum):
    PROVED = "PROVED"
    DISPROVED = "DISPROVED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    VOLUNTARY_STOP = "VOLUNTARY_STOP"
    PREMATURE_SURRENDER = "PREMATURE_SURRENDER"
    MALFORMED_OUTPUT = "MALFORMED_OUTPUT"


class ComputeBudget(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_tokens: int = Field(..., gt=0)
    max_verifications: int = Field(..., gt=0)
    max_turns: int = Field(..., gt=0)
    max_wall_clock_s: float = Field(..., gt=0)


class BudgetUsage(BaseModel):
    tokens_used: int = 0
    prompt_tokens_used: int = 0
    completion_tokens_used: int = 0
    verifications_used: int = 0
    turns_used: int = 0
    wall_clock_s: float = 0.0
    budget_overrun: bool = False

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

    model_config = ConfigDict(frozen=True)

    repaired_statement: str
    hypothesis_edit_summary: str
    non_triviality_witness_verified: bool = False


class EpistemicDecision(BaseModel):
    """
    Immutable, evidence-bound verdict enforcing the strict three-way epistemic contract (Section 3).
    Binds GradeResult strictly to problem_id, expected_spec_sha256, claim mode, outcome, and
    checker binary identity.
    """

    model_config = ConfigDict(frozen=True)

    problem_id: str
    status: EpistemicStatus
    termination_reason: TerminationReason = TerminationReason.BUDGET_EXHAUSTED
    allow_premature_stop: bool = False
    expected_spec_sha256: str | None = None
    budget: ComputeBudget
    usage: BudgetUsage
    grade_result: GradeResult | None = None
    verified_helper_lemmas: tuple[str, ...] = Field(default_factory=tuple)
    exact_obstructions: tuple[str, ...] = Field(default_factory=tuple)
    failed_approaches: tuple[str, ...] = Field(default_factory=tuple)
    surrender_intercepts: int = 0
    decoupled_repair: RepairProposal | None = None

    @model_validator(mode="after")
    def _enforce_contract(self) -> EpistemicDecision:
        if self.status in (EpistemicStatus.PROVED, EpistemicStatus.DISPROVED):
            if self.grade_result is None:
                raise ValueError(f"Contract violation: {self.status} requires a TrustedGrader GradeResult.")
            if self.grade_result.trusted is not True or not self.grade_result.verified:
                raise ValueError(f"Contract violation: {self.status} requires trusted=True and verified=True.")
            if self.grade_result.problem_id != self.problem_id:
                raise ValueError(
                    f"Evidence binding violation: GradeResult.problem_id ({self.grade_result.problem_id!r}) "
                    f"!= EpistemicDecision.problem_id ({self.problem_id!r})."
                )
            if self.expected_spec_sha256 and self.grade_result.spec_sha256 != self.expected_spec_sha256:
                raise ValueError(
                    f"Evidence binding violation: GradeResult.spec_sha256 ({self.grade_result.spec_sha256!r}) "
                    f"!= expected_spec_sha256 ({self.expected_spec_sha256!r})."
                )
            if not self.grade_result.spec_sha256 or not self.grade_result.candidate_sha256:
                raise ValueError("Evidence binding violation: missing spec_sha256 or candidate_sha256.")
            if not self.grade_result.checker_binary_sha256:
                raise ValueError("Evidence binding violation: missing checker_binary_sha256.")

            if self.status == EpistemicStatus.PROVED:
                if self.grade_result.mode != ClaimMode.PROOF or self.grade_result.outcome != GradeOutcome.PROVED:
                    raise ValueError(
                        f"Contract violation: PROVED requires mode=PROOF & outcome=PROVED, "
                        f"got mode={self.grade_result.mode}, outcome={self.grade_result.outcome}."
                    )
            else:
                if self.grade_result.mode != ClaimMode.DISPROOF or self.grade_result.outcome != GradeOutcome.DISPROVED:
                    raise ValueError(
                        f"Contract violation: DISPROVED requires mode=DISPROOF & outcome=DISPROVED (¬P), "
                        f"got mode={self.grade_result.mode}, outcome={self.grade_result.outcome}."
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
        elif self.status == EpistemicStatus.PREMATURE_STOP:
            if not self.allow_premature_stop:
                raise ValueError(
                    "Contract violation: PREMATURE_STOP is strictly forbidden under the persistent epistemic contract."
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
