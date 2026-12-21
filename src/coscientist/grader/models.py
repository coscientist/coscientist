from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ClaimMode(StrEnum):
    PROOF = "proof"
    DISPROOF = "disproof"
    WITNESS = "witness"


class GradeOutcome(StrEnum):
    PROVED = "PROVED"
    DISPROVED = "DISPROVED"
    WITNESS_VERIFIED = "WITNESS_VERIFIED"
    REJECTED = "REJECTED"
    TIMEOUT = "TIMEOUT"
    SANDBOX_ERROR = "SANDBOX_ERROR"
    SPEC_ERROR = "SPEC_ERROR"


class ProblemSpec(BaseModel):
    """Strictly immutable specification for a formal mathematical analysis problem."""

    model_config = ConfigDict(frozen=True)

    problem_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    imports: tuple[str, ...] = Field(
        default=("Mathlib",),
        description="Pinned trusted Lean imports for the specification module.",
    )
    prelude_code: str = Field(
        default="",
        description="Optional trusted helper definitions or `open` commands placed inside Spec before TargetStatement.",
    )
    target_statement: str = Field(
        ...,
        min_length=1,
        description="Closed Lean `Prop` expression P (universal closure). Negation is defined canonically as `¬ TargetStatement`.",
    )
    witness_statement: str | None = Field(
        default=None,
        description="Optional non-vacuity satisfiability witness `Prop` (e.g. `∃ x, Hyps x`) for synthetic/mutated statements.",
    )
    witness_binder_count: int | None = Field(
        default=None,
        ge=1,
        description="Exact number of universal/existential binders bound between TargetStatement and WitnessStatement.",
    )
    witness_hypothesis_count: int | None = Field(
        default=None,
        ge=1,
        description="Exact number of implication/conjunction hypotheses bound between TargetStatement and WitnessStatement.",
    )
    source: str = Field(default="unknown", description="Provenance identifier for the problem.")
    is_synthetic_or_mutated: bool = Field(
        default=False,
        description="If True, admission into training requires a kernel-verified witness_statement.",
    )
    spec_provenance_reviewed: bool = Field(
        default=False,
        description="Whether prelude_code and target_statement passed trusted provenance/review checks.",
    )

    @field_validator("imports", mode="before")
    @classmethod
    def _coerce_imports(cls, imports: list[str] | tuple[str, ...]) -> tuple[str, ...]:
        if isinstance(imports, list):
            return tuple(imports)
        return imports

    @field_validator("imports")
    @classmethod
    def _validate_imports(cls, imports: tuple[str, ...]) -> tuple[str, ...]:
        if not imports:
            raise ValueError("ProblemSpec.imports must contain at least one trusted import (e.g. 'Mathlib' or 'Init').")
        for imp in imports:
            if not imp or any(ch.isspace() for ch in imp):
                raise ValueError(f"Invalid import identifier: {imp!r}")
            root = imp.split(".", 1)[0]
            if root in {"Lean", "Lake"}:
                raise ValueError(f"Spec may not directly import compiler/metaprogramming root: {imp!r}")
        return imports


class JunkValueFinding(BaseModel):
    model_config = ConfigDict(frozen=True)

    rule_id: str
    severity: Literal["high", "medium", "low"]
    syntax_construct: str
    line: int
    snippet: str
    rationale: str
    required_guard: str


class JunkValueReport(BaseModel):
    """Advisory static triage report for Mathlib total-default ('junk value') traps."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    status: Literal["clean", "needs_semantic_review", "blocked_high_risk"]
    high_risk_count: int
    advisory_review_required: bool
    findings: tuple[JunkValueFinding, ...] = Field(default_factory=tuple)


class GradeResult(BaseModel):
    """Immutable, tamper-evident verdict from the isolated Trusted Grader."""

    model_config = ConfigDict(frozen=True)

    trusted: Literal[True] = True
    problem_id: str
    mode: ClaimMode
    outcome: GradeOutcome
    verified: bool
    infrastructure_failure: bool = False
    failure_phase: Literal["spec_compile", "spec_verify", "candidate_compile", "kernel_verify", "sandbox"] | None = None
    toolchain_version: str
    lean_binary_version: str = ""
    checker_binary_sha256: str = ""
    lake_manifest_sha256: str = ""
    sandbox_backend: str = "unknown"
    spec_cache_hit: bool = False
    spec_sha256: str
    spec_olean_sha256_before: str | None = None
    spec_olean_sha256_after: str | None = None
    candidate_sha256: str
    candidate_olean_sha256: str | None = None
    axioms: tuple[str, ...] = Field(default_factory=tuple)
    replayed_constants: int = 0
    candidate_imports: tuple[str, ...] = Field(default_factory=tuple)
    spec_duration_s: float = 0.0
    compile_duration_s: float = 0.0
    verify_duration_s: float = 0.0
    total_duration_s: float = 0.0
    error: str | None = None
    compiler_stderr: str | None = None
