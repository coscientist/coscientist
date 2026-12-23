from __future__ import annotations

import math
import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from coscientist.grader.models import ClaimMode, GradeOutcome, GradeResult


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ZERO_SHA256 = "0" * 64


def _is_valid_nonzero_sha256(val: str | None) -> bool:
    return bool(val and _SHA256_RE.fullmatch(val) and val != _ZERO_SHA256)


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
    PROMPT_EXCEEDS_BUDGET = "PROMPT_EXCEEDS_BUDGET"
    VOLUNTARY_STOP = "VOLUNTARY_STOP"
    PREMATURE_SURRENDER = "PREMATURE_SURRENDER"
    MALFORMED_OUTPUT = "MALFORMED_OUTPUT"
    SPEC_ERROR = "SPEC_ERROR"
    INFRASTRUCTURE_FAILURE = "INFRASTRUCTURE_FAILURE"


class ComputeBudget(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_tokens: int = Field(..., gt=0)
    max_verifications: int = Field(..., gt=0)
    max_turns: int = Field(..., gt=0)
    max_wall_clock_s: float = Field(..., gt=0)


class BudgetUsage(BaseModel):
    """Strictly immutable, nonnegative compute usage accounting (closes Astra H10)."""

    model_config = ConfigDict(frozen=True)

    tokens_used: int = Field(default=0, ge=0)
    prompt_tokens_used: int = Field(default=0, ge=0)
    completion_tokens_used: int = Field(default=0, ge=0)
    verifications_used: int = Field(default=0, ge=0)
    turns_used: int = Field(default=0, ge=0)
    wall_clock_s: float = Field(default=0.0, ge=0.0)
    budget_overrun: bool = False
    infrastructure_failures: int = Field(default=0, ge=0)

    def is_exhausted(self, budget: ComputeBudget) -> bool:
        return (
            self.tokens_used >= budget.max_tokens
            or self.verifications_used >= budget.max_verifications
            or self.turns_used >= budget.max_turns
            or self.wall_clock_s >= budget.max_wall_clock_s
        )


class TurnTrace(BaseModel):
    """
    Immutable per-turn trajectory record preserving token-native IDs, logprobs,
    clean/malformed termination status, and grading outcome for Gate 4/5 curation (closes Astra Gate 3).
    """

    model_config = ConfigDict(frozen=True)

    turn_index: int = Field(..., ge=1)
    prompt_tokens: int = Field(..., ge=0)
    completion_tokens: int = Field(..., ge=0)
    prompt_token_ids: tuple[int, ...] | None = None
    completion_token_ids: tuple[int, ...] | None = None
    completion_logprobs: tuple[float, ...] | None = None
    text: str = ""
    termination_clean: bool = True
    termination_raw: str | None = None
    extraction_status: str = ""
    claim_mode: str | None = None
    grade_outcome: str | None = None
    grade_error: str | None = None
    feedback_message: str | None = None
    infrastructure_failure: bool = False
    spliced_answer: bool = False

    @field_validator("completion_logprobs", mode="before")
    @classmethod
    def _validate_finite_logprobs(cls, v: object) -> object:
        if v is None:
            return None
        if not isinstance(v, (list, tuple)):
            raise ValueError("completion_logprobs must be a sequence of finite floats.")
        validated: list[float] = []
        for idx, lp in enumerate(v):
            if isinstance(lp, bool) or not isinstance(lp, (int, float)) or not math.isfinite(float(lp)):
                raise ValueError(f"Non-finite or boolean completion_logprob at index {idx}: {lp!r}")
            validated.append(float(lp))
        return tuple(validated)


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
    Immutable, strictly evidence-bound verdict enforcing the three-way epistemic contract (Section 3).
    Closes Astra H10: requires non-zero 64-hex digests, independently supplied expected_spec_sha256
    and expected_checker_binary_sha256, consistent termination_reason, zero infrastructure_failure,
    zero budget overrun / within-budget usage, and positive usage on PROVED/DISPROVED.
    """

    model_config = ConfigDict(frozen=True)

    problem_id: str
    status: EpistemicStatus
    termination_reason: TerminationReason = TerminationReason.BUDGET_EXHAUSTED
    allow_premature_stop: bool = False
    expected_spec_sha256: str | None = None
    expected_checker_binary_sha256: str | None = None
    budget: ComputeBudget
    usage: BudgetUsage
    grade_result: GradeResult | None = None
    turn_traces: tuple[TurnTrace, ...] = Field(default_factory=tuple)
    verified_helper_lemmas: tuple[str, ...] = Field(default_factory=tuple)
    exact_obstructions: tuple[str, ...] = Field(default_factory=tuple)
    failed_approaches: tuple[str, ...] = Field(default_factory=tuple)
    surrender_intercepts: int = Field(default=0, ge=0)
    decoupled_repair: RepairProposal | None = None

    @model_validator(mode="after")
    def _enforce_contract(self) -> EpistemicDecision:
        if self.status in (EpistemicStatus.PROVED, EpistemicStatus.DISPROVED):
            if self.grade_result is None:
                raise ValueError(f"Contract violation: {self.status} requires a TrustedGrader GradeResult.")
            if self.grade_result.trusted is not True or not self.grade_result.verified:
                raise ValueError(f"Contract violation: {self.status} requires trusted=True and verified=True.")
            if self.grade_result.infrastructure_failure:
                raise ValueError("Evidence binding violation: GradeResult with infrastructure_failure=True cannot verify.")
            if self.grade_result.problem_id != self.problem_id:
                raise ValueError(
                    f"Evidence binding violation: GradeResult.problem_id ({self.grade_result.problem_id!r}) "
                    f"!= EpistemicDecision.problem_id ({self.problem_id!r})."
                )
            if not _is_valid_nonzero_sha256(self.expected_spec_sha256):
                raise ValueError("Evidence binding violation: PROVED/DISPROVED requires non-zero 64-hex expected_spec_sha256.")
            if not _is_valid_nonzero_sha256(self.expected_checker_binary_sha256):
                raise ValueError(
                    "Evidence binding violation: PROVED/DISPROVED requires non-zero 64-hex expected_checker_binary_sha256."
                )
            if self.grade_result.spec_sha256 != self.expected_spec_sha256:
                raise ValueError(
                    f"Evidence binding violation: GradeResult.spec_sha256 ({self.grade_result.spec_sha256!r}) "
                    f"!= expected_spec_sha256 ({self.expected_spec_sha256!r})."
                )
            if self.grade_result.checker_binary_sha256 != self.expected_checker_binary_sha256:
                raise ValueError(
                    f"Evidence binding violation: GradeResult.checker_binary_sha256 "
                    f"({self.grade_result.checker_binary_sha256!r}) != expected_checker_binary_sha256."
                )
            if not _is_valid_nonzero_sha256(self.grade_result.candidate_sha256):
                raise ValueError("Evidence binding violation: candidate_sha256 must be a valid non-zero 64-hex digest.")
            if self.usage.turns_used < 1 or self.usage.verifications_used < 1:
                raise ValueError("Evidence binding violation: PROVED/DISPROVED requires turns_used >= 1 and verifications_used >= 1.")
            if (
                self.usage.budget_overrun
                or self.usage.tokens_used > self.budget.max_tokens
                or self.usage.verifications_used > self.budget.max_verifications
                or self.usage.turns_used > self.budget.max_turns
                or self.usage.wall_clock_s > self.budget.max_wall_clock_s
            ):
                raise ValueError(
                    "Evidence binding violation: PROVED/DISPROVED cannot certify over-budget usage "
                    f"(overrun={self.usage.budget_overrun}, tokens={self.usage.tokens_used}/{self.budget.max_tokens}, "
                    f"verifications={self.usage.verifications_used}/{self.budget.max_verifications}, "
                    f"turns={self.usage.turns_used}/{self.budget.max_turns}, "
                    f"wall={self.usage.wall_clock_s:.3f}/{self.budget.max_wall_clock_s:.3f})."
                )

            if self.status == EpistemicStatus.PROVED:
                if self.termination_reason != TerminationReason.PROVED:
                    raise ValueError(f"Contract violation: PROVED requires termination_reason=PROVED, got {self.termination_reason}.")
                if self.grade_result.mode != ClaimMode.PROOF or self.grade_result.outcome != GradeOutcome.PROVED:
                    raise ValueError(
                        f"Contract violation: PROVED requires mode=PROOF & outcome=PROVED, "
                        f"got mode={self.grade_result.mode}, outcome={self.grade_result.outcome}."
                    )
            else:
                if self.termination_reason != TerminationReason.DISPROVED:
                    raise ValueError(f"Contract violation: DISPROVED requires termination_reason=DISPROVED, got {self.termination_reason}.")
                if self.grade_result.mode != ClaimMode.DISPROOF or self.grade_result.outcome != GradeOutcome.DISPROVED:
                    raise ValueError(
                        f"Contract violation: DISPROVED requires mode=DISPROOF & outcome=DISPROVED (¬P), "
                        f"got mode={self.grade_result.mode}, outcome={self.grade_result.outcome}."
                    )

        elif self.status == EpistemicStatus.UNRESOLVED_WITH_EVIDENCE:
            allowed_non_exhausted = self.termination_reason in (
                TerminationReason.PROMPT_EXCEEDS_BUDGET,
                TerminationReason.SPEC_ERROR,
                TerminationReason.INFRASTRUCTURE_FAILURE,
            )
            if not allowed_non_exhausted and not self.usage.is_exhausted(self.budget):
                raise ValueError(
                    "Contract violation: UNRESOLVED_WITH_EVIDENCE is permitted ONLY upon genuine "
                    "compute/token/verification/turn/wall-clock exhaustion (or prompt-exceeds-budget / infra fault)."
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
