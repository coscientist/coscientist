from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


INKLING_BASE_MODEL = "accounts/fireworks/models/inkling-2-small"
INKLING_TOKENIZER_MODEL = "thinkingmachines/Inkling-2-Small"
INKLING_RENDERER = "inkling2"
INKLING_SERVERLESS_MAX_CTX = 262_144
FREE_SERVERLESS_MODELS: frozenset[str] = frozenset(
    {
        "accounts/fireworks/models/inkling-2-small",
        "accounts/fireworks/models/glm-5p3-flash",
    }
)
MAX_SERVERLESS_CKPT_NAME_LEN = 17
# Strict lowercase DNS-label patterns matching Fireworks SDK validation (using fullmatch, no trailing \n!).
CHECKPOINT_NAME_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,15}[a-z0-9])?")
OUTPUT_MODEL_ID_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
SERVERLESS_RUN_ID_RE = re.compile(r"run-[0-9a-f]{32}")


class BillingGuardError(RuntimeError):
    """Fail-closed exception raised whenever an action would risk unintended paid Fireworks billing."""


class FireworksRunConfig(BaseModel):
    """
    Immutable, fail-closed configuration for Fireworks Serverless Training runs.
    Defaults strictly to `training_tier="free"` on `accounts/fireworks/models/inkling-2-small`.
    """

    model_config = ConfigDict(frozen=True)

    account_id: str = Field(..., min_length=1)
    base_model: str = Field(default=INKLING_BASE_MODEL)
    tokenizer_model: str = Field(default=INKLING_TOKENIZER_MODEL)
    renderer_name: str = Field(default=INKLING_RENDERER)
    training_tier: Literal["free", "paid"] = "free"
    lora_rank: int = Field(default=16, ge=4, le=64)
    lora_alpha: int = Field(default=32, ge=1)
    max_seq_len: int = Field(default=8192, ge=256, le=INKLING_SERVERLESS_MAX_CTX)
    emit_grad_norm_metrics: bool = True
    output_model_id: str | None = None
    allow_paid_override: bool = False
    paid_approval_receipt: str | None = None

    @field_validator("base_model")
    @classmethod
    def _validate_base_model(cls, v: str) -> str:
        if not v.startswith("accounts/fireworks/models/"):
            raise ValueError(
                f"Base model must be a full Fireworks path 'accounts/fireworks/models/<id>', got {v!r}"
            )
        return v

    @field_validator("output_model_id")
    @classmethod
    def _validate_output_model_id(cls, v: str | None) -> str | None:
        if v is not None and not OUTPUT_MODEL_ID_RE.fullmatch(v):
            raise ValueError(
                f"Invalid output_model_id {v!r}: must be a lowercase DNS label (1..63 chars, [a-z0-9-], no leading/trailing hyphen or newline)."
            )
        return v

    def assert_fail_closed_billing(self, *, require_free_only: bool = False) -> None:
        """
        Fail-closed check executed BEFORE creating OR resuming ANY Fireworks training session.
        Prevents silent fallback from `free` to `paid` (e.g. on restart or env drift).
        """
        if not self.emit_grad_norm_metrics:
            raise BillingGuardError("emit_grad_norm_metrics=True is mandatory for all Training API runs.")

        if self.base_model == INKLING_BASE_MODEL and self.tokenizer_model != INKLING_TOKENIZER_MODEL:
            raise BillingGuardError(
                f"Inkling 2 Small requires explicit tokenizer_model={INKLING_TOKENIZER_MODEL!r}."
            )

        if require_free_only and self.training_tier != "free":
            raise BillingGuardError(
                f"Refusing non-free configuration (training_tier={self.training_tier!r}) on a free-only entry point."
            )

        if self.training_tier == "free":
            if self.base_model not in FREE_SERVERLESS_MODELS:
                raise BillingGuardError(
                    f"Model {self.base_model!r} is NOT eligible for Fireworks Free Serverless Training. "
                    f"Eligible models: {sorted(FREE_SERVERLESS_MODELS)}."
                )
            env_tier = os.environ.get("FIREWORKS_TRAINING_TIER")
            if env_tier is not None and env_tier.strip().lower() != "free":
                raise BillingGuardError(
                    f"Environment FIREWORKS_TRAINING_TIER={env_tier!r} conflicts with fail-closed free tier."
                )
        else:
            receipt = (self.paid_approval_receipt or "").strip()
            if not (self.allow_paid_override and receipt):
                raise BillingGuardError(
                    "Refusing paid Fireworks training tier without explicit allow_paid_override=True "
                    "and a non-blank paid_approval_receipt."
                )


def validate_checkpoint_name(name: str) -> str:
    """
    Validate a serverless checkpoint logical name against Fireworks SDK DNS-label rules
    and the 17-character serverless promotion length ceiling.
    """
    if not CHECKPOINT_NAME_RE.fullmatch(name):
        raise BillingGuardError(
            f"Checkpoint name {name!r} invalid: must be a lowercase DNS label of 1..{MAX_SERVERLESS_CKPT_NAME_LEN} "
            "chars matching ^[a-z0-9](?:[a-z0-9-]{0,15}[a-z0-9])?$."
        )
    return name


@dataclass
class FreeSessionGuard:
    """
    Synchronized guard for active Free Serverless Training sessions.
    Enforces:
      - Independently verified non-null `training_session_name` and canonical `run_id` (`run-<32 hex>`).
        NEVER accepts `run-unknown` or derives `run_id` from a checkpoint string.
      - Exact `<account_id>/<run_id>/<logical_name>` binding on every registered checkpoint.
      - Distinct logical names within a session (serverless rejects same-name overwrites).
      - Live liveness reconciliation (`session_active_probe`) checked under a lock before EVERY
        sampling admission. Note: client-side checks still carry a narrow TOCTOU window versus
        server-side session expiry; pair with an account-level Fireworks spend cap as defense-in-depth.
    """

    config: FireworksRunConfig
    training_session_name: str
    run_id: str
    session_active_probe: Callable[[], bool]
    session_active: bool = True
    owned_sampler_checkpoints: set[str] = field(default_factory=set)
    owned_dcp_checkpoints: set[str] = field(default_factory=set)
    used_logical_names: set[str] = field(default_factory=set)
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.config.assert_fail_closed_billing(require_free_only=True)
        if not self.training_session_name or not self.training_session_name.startswith(
            f"accounts/{self.config.account_id}/trainingSessions/"
        ):
            raise BillingGuardError(f"Unexpected or empty training_session_name: {self.training_session_name!r}")
        if not self.run_id or not SERVERLESS_RUN_ID_RE.fullmatch(self.run_id):
            raise BillingGuardError(
                f"Invalid serverless run_id {self.run_id!r}: must be an independently established "
                "server run ID matching ^run-[0-9a-f]{32}$."
            )

    def _expected_path(self, logical_name: str) -> str:
        validate_checkpoint_name(logical_name)
        return f"{self.config.account_id}/{self.run_id}/{logical_name}"

    def register_sampler_checkpoint(self, logical_name: str, returned_path: str) -> str:
        with self._lock:
            expected = self._expected_path(logical_name)
            if logical_name in self.used_logical_names:
                raise BillingGuardError(f"Duplicate checkpoint logical name {logical_name!r} within run {self.run_id!r}.")
            if returned_path != expected:
                raise BillingGuardError(
                    f"Sampler checkpoint path mismatch: expected exact {expected!r}, got {returned_path!r}."
                )
            if returned_path in self.owned_dcp_checkpoints:
                raise BillingGuardError(f"Snapshot type confusion: {returned_path!r} is a DCP path.")
            self.used_logical_names.add(logical_name)
            self.owned_sampler_checkpoints.add(returned_path)
            return returned_path

    def register_dcp_checkpoint(self, logical_name: str, returned_path: str) -> str:
        with self._lock:
            expected = self._expected_path(logical_name)
            if logical_name in self.used_logical_names:
                raise BillingGuardError(f"Duplicate checkpoint logical name {logical_name!r} within run {self.run_id!r}.")
            if returned_path != expected:
                raise BillingGuardError(
                    f"DCP checkpoint path mismatch: expected exact {expected!r}, got {returned_path!r}."
                )
            if returned_path in self.owned_sampler_checkpoints:
                raise BillingGuardError(f"Snapshot type confusion: {returned_path!r} is a sampler path.")
            self.used_logical_names.add(logical_name)
            self.owned_dcp_checkpoints.add(returned_path)
            return returned_path

    def assert_free_sampling_allowed(self, model_path: str) -> None:
        """
        Synchronized fail-closed admission check before EVERY `create_sampling_client` and `.sample()` call.
        """
        with self._lock:
            self.config.assert_fail_closed_billing(require_free_only=True)
            if not self.session_active:
                raise BillingGuardError(
                    "BLOCKED: Free training session is closed locally. Sampling now would incur paid sampler rates."
                )
            try:
                is_live = bool(self.session_active_probe())
            except Exception as exc:
                raise BillingGuardError(
                    f"BLOCKED: Unable to reconcile active free training run status ({exc}); refusing sampling fail-closed."
                ) from exc
            if not is_live:
                self.session_active = False
                raise BillingGuardError(
                    "BLOCKED: Active free run liveness probe returned False; refusing sampling to prevent paid fallback."
                )
            if model_path.startswith("accounts/fireworks/models/"):
                raise BillingGuardError(
                    "BLOCKED: Direct base-model sampling incurs paid sampler rates. "
                    "Snapshot a step-0 adapter checkpoint (`b0`) inside the active free run instead."
                )
            if model_path in self.owned_dcp_checkpoints:
                raise BillingGuardError(
                    f"BLOCKED: {model_path!r} is a DCP resumable checkpoint, not a sampler snapshot."
                )
            if model_path not in self.owned_sampler_checkpoints:
                raise BillingGuardError(
                    f"BLOCKED: Checkpoint {model_path!r} is not an owned sampler checkpoint of active free run {self.run_id!r}."
                )

    def mark_session_closed(self) -> None:
        with self._lock:
            self.session_active = False
