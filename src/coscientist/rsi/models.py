from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ZERO_SHA256 = "0" * 64


def _assert_nonzero_sha256(value: str, field_name: str) -> str:
    if not _SHA256_RE.fullmatch(value) or value == _ZERO_SHA256:
        raise ValueError(f"{field_name} must be a non-zero 64-char lowercase hex SHA-256 digest.")
    return value


class WallType(StrEnum):
    ACCESS = "ACCESS"
    TOOL_ERROR = "TOOL_ERROR"
    SCORING_NULL = "SCORING_NULL"
    CI_WAIT = "CI_WAIT"
    UNKNOWN = "UNKNOWN"


class OutcomeClass(StrEnum):
    VERIFIED_WIN = "VERIFIED_WIN"
    PASS_WITH_CORRECTIONS = "PASS_WITH_CORRECTIONS"
    HONEST_POWERED_REFUTATION = "HONEST_POWERED_REFUTATION"
    LAZY_SURRENDER = "LAZY_SURRENDER"
    INFRA_DROP = "INFRA_DROP"
    SCOPE_DRIFT = "SCOPE_DRIFT"
    UNRESOLVED_WITH_EVIDENCE = "UNRESOLVED_WITH_EVIDENCE"
    UNKNOWN = "UNKNOWN"


class UsageScope(StrEnum):
    EVAL_ONLY = "eval_only"
    TRAIN_CANDIDATE = "train_candidate"
    EXCLUDED_INTERVENED = "excluded_intervened"
    EXCLUDED_UNSETTLED = "excluded_unsettled"


class SplitName(StrEnum):
    TRAIN = "train"
    EVAL_FROZEN = "eval_frozen"
    PROSPECTIVE_HOLDOUT = "prospective_holdout"


def compute_family_id(
    *,
    canonical_target: str,
    archive_or_cipher_group: str = "",
    pr_ancestry_root: str = "",
) -> str:
    """Deterministic family identifier for leakage-proof family-first split assignment."""
    parts = [
        re.sub(r"\s+", " ", canonical_target.strip().lower()),
        re.sub(r"\s+", " ", archive_or_cipher_group.strip().lower()),
        re.sub(r"\s+", " ", pr_ancestry_root.strip().lower()),
    ]
    if not any(parts):
        raise ValueError("At least one non-empty family key component is required.")
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"fam_{digest}"


def compute_zodiac_family_id(
    *,
    issue_code: str | None = None,
    pr_number: int | None = None,
    jam_id: str | None = None,
    title: str | None = None,
    repo: str = "anaclumos/zodiac",
) -> str:
    """
    Canonical Zodiac family_id shared across Capy harvesting, PR outcome joins, and wall-state mining.
    Whenever a CHO-/ZODI- issue code is present, every thread, PR, and follow-up amendment for that
    issue maps to the exact same family_id so related work can never leak across train/eval splits.
    """
    norm_issue = (issue_code or "").strip().upper()
    if norm_issue:
        return compute_family_id(
            canonical_target=norm_issue,
            archive_or_cipher_group="zodiac_research",
        )
    if pr_number is not None:
        pr_key = f"{repo}#{int(pr_number)}"
        return compute_family_id(
            canonical_target=pr_key,
            archive_or_cipher_group="zodiac_research",
            pr_ancestry_root=pr_key,
        )
    fallback = (title or jam_id or "").strip()
    return compute_family_id(
        canonical_target=fallback,
        archive_or_cipher_group="zodiac_research",
    )


def assign_family_split(
    family_id: str,
    *,
    salt: str = "coscientist-zodiac-rsi-v1",
    eval_fraction: float = 0.15,
    holdout_fraction: float = 0.15,
) -> SplitName:
    """Deterministically assign an entire connected research family BEFORE labeling."""
    if not family_id.strip():
        raise ValueError("family_id must be non-empty.")
    if not (0.0 < eval_fraction < 0.5 and 0.0 < holdout_fraction < 0.5 and eval_fraction + holdout_fraction < 0.8):
        raise ValueError("Invalid split fractions.")
    h = int(hashlib.sha256(f"{salt}:{family_id}".encode("utf-8")).hexdigest()[:12], 16)
    u = h / float(16**12)
    if u < holdout_fraction:
        return SplitName.PROSPECTIVE_HOLDOUT
    if u < holdout_fraction + eval_fraction:
        return SplitName.EVAL_FROZEN
    return SplitName.TRAIN


class ThreadEvent(BaseModel):
    """Append-only observation of a Capy thread state before or after archival."""

    model_config = ConfigDict(frozen=True)

    jam_id: str = Field(..., min_length=4)
    observed_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    status: str = Field(..., min_length=1)
    archived: bool = False
    model_id: str | None = None
    title: str | None = None
    issue_code: str | None = None
    pr_number: int | None = None
    latest_message_id: str | None = None
    transcript_sha256: str | None = None
    source: Literal["active_poll", "captain_ref", "archived_fetch", "pr_join"] = "active_poll"
    capture_complete: bool = False
    polling_gap_s: float | None = Field(default=None, ge=0.0)

    @field_validator("transcript_sha256")
    @classmethod
    def _validate_transcript_hash(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _assert_nonzero_sha256(v, "transcript_sha256")


class EvidenceRecord(BaseModel):
    """Commit- and digest-pinned provenance + evidence record for any harvested research outcome."""

    model_config = ConfigDict(frozen=True)

    family_id: str = Field(..., min_length=4)
    thread_id: str = Field(..., min_length=4)
    message_id: str = Field(..., min_length=1)
    observed_at: str = Field(..., min_length=1)
    decision_at: str = Field(..., min_length=1)
    prereg_commit: str | None = None
    prereg_blob_sha256: str | None = None
    artifact_commit: str | None = None
    artifact_digests: dict[str, str] = Field(default_factory=dict)
    verifier_id: str | None = None
    verifier_blindness: Literal["blind", "non_blind", "unverified"] = "unverified"
    budget_remaining: dict[str, Any] = Field(default_factory=dict)
    capture_complete: bool = False
    label_version: str = Field(default="v1", min_length=1)
    split: SplitName
    provenance_type: str = Field(..., min_length=1)

    @field_validator("prereg_blob_sha256")
    @classmethod
    def _validate_prereg_hash(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _assert_nonzero_sha256(v, "prereg_blob_sha256")

    @field_validator("artifact_digests")
    @classmethod
    def _validate_artifact_digests(cls, v: dict[str, str]) -> dict[str, str]:
        for k, digest in v.items():
            if not k.strip():
                raise ValueError("artifact_digests key must be non-empty.")
            _assert_nonzero_sha256(digest, f"artifact_digests[{k!r}]")
        return v


class OutcomeRecord(BaseModel):
    """Settled outcome adjudication separating scientific verdict, persistence, and infra."""

    model_config = ConfigDict(frozen=True)

    jam_id: str = Field(..., min_length=4)
    family_id: str = Field(..., min_length=4)
    split: SplitName
    label: OutcomeClass = OutcomeClass.UNKNOWN
    label_version: str = Field(default="v1", min_length=1)
    wall_type: WallType = WallType.UNKNOWN
    usage_scope: UsageScope = UsageScope.EXCLUDED_UNSETTLED
    model_id: str | None = None
    generation: str = Field(default="unknown", min_length=1)
    seat_id: str | None = None
    adapter_sha256: str | None = None
    settled: bool = False
    settled_at: str | None = None
    quiet_period_elapsed: bool = False
    pr_number: int | None = None
    pr_state: Literal["open", "merged", "closed_unmerged", "none", "lookup_failed"] = "none"
    head_sha: str | None = None
    prereg_sha: str | None = None
    blind_verifier_verdict: Literal["PASS", "PASS_WITH_CORRECTIONS", "REJECTED", "PENDING", "NONE"] = "NONE"
    preregistered_power_verified: bool = False
    untried_fallback_listed: list[str] = Field(default_factory=list)
    intervention_ids: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    labeler: str = Field(default="unlabeled", min_length=1)
    notes: str = ""

    @model_validator(mode="after")
    def _enforce_outcome_invariants(self) -> OutcomeRecord:
        if self.adapter_sha256 is not None:
            _assert_nonzero_sha256(self.adapter_sha256, "adapter_sha256")
        if self.pr_state == "lookup_failed" and self.label != OutcomeClass.UNKNOWN:
            raise ValueError("GitHub PR lookup_failed must map strictly to OutcomeClass.UNKNOWN (fail-closed).")
        if not self.settled and self.label != OutcomeClass.UNKNOWN:
            raise ValueError("Unsettled threads must carry OutcomeClass.UNKNOWN; never label active/waiting threads.")
        if self.settled and not self.quiet_period_elapsed and self.label != OutcomeClass.UNKNOWN:
            raise ValueError("Quiet period must elapse before assigning a non-UNKNOWN settled label.")
        if self.label == OutcomeClass.LAZY_SURRENDER:
            if self.wall_type not in (WallType.ACCESS, WallType.TOOL_ERROR):
                raise ValueError("LAZY_SURRENDER requires wall_type in {ACCESS, TOOL_ERROR} (never SCORING_NULL).")
            if not self.untried_fallback_listed:
                raise ValueError("LAZY_SURRENDER requires at least one listed untried fallback route.")
        if self.label == OutcomeClass.HONEST_POWERED_REFUTATION:
            if not self.preregistered_power_verified or self.blind_verifier_verdict not in (
                "PASS",
                "PASS_WITH_CORRECTIONS",
            ):
                raise ValueError(
                    "HONEST_POWERED_REFUTATION requires preregistered_power_verified=True and blind verifier pass."
                )
        if self.intervention_ids and self.usage_scope == UsageScope.TRAIN_CANDIDATE:
            raise ValueError("Supervisor-intervened threads must be EXCLUDED_INTERVENED, never TRAIN_CANDIDATE.")
        if self.label == OutcomeClass.UNKNOWN and self.usage_scope == UsageScope.TRAIN_CANDIDATE:
            raise ValueError("UNKNOWN outcomes can never be TRAIN_CANDIDATE.")
        return self


class TrainingRowContract(BaseModel):
    """Canonical schema for an Inkling-2-Small training example (SFT or unconfounded DPO)."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(..., min_length=8)
    family_id: str = Field(..., min_length=4)
    split: SplitName
    source: Literal["zodiac_on_policy", "zodiac_wall_self_play", "lean_recovery", "lean_rlvr", "general_latex"]
    target_kind: Literal["tool_action_prefix", "final_report", "verifier_verdict", "lean_submission"]
    context_sha256: str
    target_turn: int = Field(..., ge=0)
    loss_mask_policy: Literal["customized_explicit_01", "prefix_last_assistant"] = "customized_explicit_01"
    renderer_revision: str = Field(..., min_length=1)
    tokenizer_revision: str = Field(..., min_length=1)
    reasoning_effort: float = Field(default=0.6, ge=0.0, le=1.0)
    replay_manifest_sha256: str | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list)
    messages: list[dict[str, Any]] = Field(..., min_length=2)
    provenance_record_id: str = Field(..., min_length=1)

    @field_validator("context_sha256")
    @classmethod
    def _validate_ctx_hash(cls, v: str) -> str:
        return _assert_nonzero_sha256(v, "context_sha256")

    @field_validator("replay_manifest_sha256")
    @classmethod
    def _validate_replay_hash(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return _assert_nonzero_sha256(v, "replay_manifest_sha256")

    @model_validator(mode="after")
    def _validate_opaque_id_and_roles(self) -> TrainingRowContract:
        lower_id = self.id.lower()
        for leaky in ("proved", "disproved", "false_", "true_", "surrender", "win_", "fail_"):
            if leaky in lower_id:
                raise ValueError(f"Training row id {self.id!r} leaks label substring {leaky!r}; use opaque hash.")
        for msg in self.messages:
            if msg.get("role") == "developer":
                raise ValueError("Inkling 2 forbids role='developer'.")
            if "trainable" not in msg or not isinstance(msg["trainable"], bool):
                raise ValueError("Every message must carry an explicit boolean 'trainable' flag.")
        if not any(msg["trainable"] for msg in self.messages):
            raise ValueError("Zero-target training row rejected: at least one assistant turn must be trainable.")
        for msg in self.messages:
            if msg["trainable"] and msg.get("role") != "assistant":
                raise ValueError("Only role='assistant' messages may have trainable=True.")
        return self


class SupervisorProposal(BaseModel):
    """Shadow-mode persistence supervisor audit decision."""

    model_config = ConfigDict(frozen=True)

    proposal_id: str = Field(..., min_length=8)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    jam_id: str = Field(..., min_length=4)
    observed_status: str
    observed_latest_message_id: str | None
    wall_type: WallType
    prereg_sha: str | None = None
    action: Literal["SUPPRESS", "PROPOSE_NUDGE"]
    suppress_reason: str | None = None
    proposed_message: str | None = None
    fallback_routes: list[str] = Field(default_factory=list)
    delivered: bool = False


class PromotionGateReport(BaseModel):
    """Immutable, fail-closed 5-gate promotion record bound to one candidate artifact."""

    model_config = ConfigDict(frozen=True)

    candidate_generation: str = Field(..., min_length=1)
    incumbent_generation: str = Field(..., min_length=1)
    adapter_sha256: str
    dataset_sha256: str
    evaluator_revision: str = Field(..., min_length=1)
    serving_config_sha256: str
    evaluated_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    gate_results: dict[str, dict[str, Any]]
    passed: bool
    blocking_reasons: list[str] = Field(default_factory=list)

    @field_validator("adapter_sha256", "dataset_sha256", "serving_config_sha256")
    @classmethod
    def _validate_hashes(cls, v: str) -> str:
        return _assert_nonzero_sha256(v, "binding_sha256")


class SlotLeaseState(BaseModel):
    """Two-generation Fireworks free-slot & Capy serving coordinator state."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = 1
    updated_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    free_slot_model: str = "accounts/fireworks/models/inkling-2-small"
    free_slot_owner: str = "coscientist_manager:rlvr-v6"
    free_slot_session_name: str | None = None
    acquisition_enabled: bool = False
    active_serving_gen: str = "gen0-base"
    active_serving_model: str = "thinkingmachines/inkling-2-small"
    cooking_next_gen: str | None = None
    pinned_threads: dict[str, str] = Field(default_factory=dict)
    draining_generations: list[str] = Field(default_factory=list)
