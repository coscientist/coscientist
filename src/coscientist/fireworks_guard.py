from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator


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
OUTPUT_MODEL_ID_RE = re.compile(r"^[a-z0-9-]{1,63}$")


class BillingGuardError(RuntimeError):
    """Fail-closed exception raised whenever an action would risk unintended paid Fireworks billing."""


class FireworksRunConfig(BaseModel):
    """
    Fail-closed configuration for Fireworks Serverless Training runs.
    Defaults strictly to `training_tier="free"` on `accounts/fireworks/models/inkling-2-small`.
    """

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
        if v is not None and not OUTPUT_MODEL_ID_RE.match(v):
            raise ValueError(
                f"Invalid output_model_id {v!r}: must match ^[a-z0-9-]{{1,63}}$ (Fireworks hard cap)."
            )
        return v

    def assert_fail_closed_billing(self) -> None:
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
            if not (self.allow_paid_override and self.paid_approval_receipt):
                raise BillingGuardError(
                    "Refusing paid Fireworks training tier without explicit allow_paid_override=True "
                    "and a recorded paid_approval_receipt."
                )


def validate_checkpoint_name(name: str) -> str:
    """Serverless promotion fails if checkpoint name exceeds 17 characters."""
    if not name or len(name) > MAX_SERVERLESS_CKPT_NAME_LEN:
        raise BillingGuardError(
            f"Checkpoint name {name!r} invalid: must be 1..{MAX_SERVERLESS_CKPT_NAME_LEN} chars "
            "(longer names break serverless promotion)."
        )
    if not re.match(r"^[A-Za-z0-9_.-]+$", name):
        raise BillingGuardError(f"Checkpoint name {name!r} contains disallowed characters.")
    return name


@dataclass
class FreeSessionGuard:
    """
    Guards in-session rollout/evaluation sampling so every sampling call stays $0 on the
    active Free Serverless Training run (per Fireworks Free Training policy):
      - Only checkpoints written by THIS active free run while the session is open are $0.
      - Direct base-model sampling or sampling after session deletion/expiry incurs paid rates!
    """

    config: FireworksRunConfig
    training_session_name: str
    run_id: str
    session_active: bool = True
    owned_sampler_checkpoints: set[str] = field(default_factory=set)
    owned_dcp_checkpoints: set[str] = field(default_factory=set)
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def __post_init__(self) -> None:
        self.config.assert_fail_closed_billing()
        if not self.training_session_name.startswith(f"accounts/{self.config.account_id}/trainingSessions/"):
            raise BillingGuardError(f"Unexpected training_session_name: {self.training_session_name!r}")
        if not self.run_id.startswith("run-"):
            raise BillingGuardError(f"Unexpected serverless run_id: {self.run_id!r}")

    def register_sampler_checkpoint(self, logical_name: str, returned_path: str) -> str:
        validate_checkpoint_name(logical_name)
        expected_prefix = f"{self.config.account_id}/{self.run_id}/"
        if not returned_path.startswith(expected_prefix):
            raise BillingGuardError(
                f"Sampler checkpoint {returned_path!r} does not belong to active free run {expected_prefix!r}."
            )
        if returned_path in self.owned_dcp_checkpoints:
            raise BillingGuardError(f"Snapshot type confusion: {returned_path!r} is a DCP path, not a sampler path.")
        self.owned_sampler_checkpoints.add(returned_path)
        return returned_path

    def register_dcp_checkpoint(self, logical_name: str, returned_path: str) -> str:
        validate_checkpoint_name(logical_name)
        expected_prefix = f"{self.config.account_id}/{self.run_id}/"
        if not returned_path.startswith(expected_prefix):
            raise BillingGuardError(
                f"DCP checkpoint {returned_path!r} does not belong to active free run {expected_prefix!r}."
            )
        if returned_path in self.owned_sampler_checkpoints:
            raise BillingGuardError(f"Snapshot type confusion: {returned_path!r} is a sampler path, not a DCP path.")
        self.owned_dcp_checkpoints.add(returned_path)
        return returned_path

    def assert_free_sampling_allowed(self, model_path: str) -> None:
        """
        Fail-closed check before EVERY `create_sampling_client(model_path=...)` call.
        Blocks:
          - Sampling after session expired/deleted (would bill paid sampler rates!)
          - Direct base-model sampling without an active run checkpoint (would bill paid sampler rates!)
          - Sampling a checkpoint from another run or a DCP (non-sampler) path!
        """
        if self.config.training_tier != "free":
            self.config.assert_fail_closed_billing()
            return
        if not self.session_active:
            raise BillingGuardError(
                "BLOCKED: Free training session is closed/expired. Sampling now would incur paid sampler rates."
            )
        if model_path.startswith("accounts/fireworks/models/"):
            raise BillingGuardError(
                "BLOCKED: Direct base-model sampling incurs paid sampler rates. "
                "Snapshot a step-0 adapter checkpoint inside the active free run (`save_weights_for_sampler('b0')`) "
                "and sample that owned checkpoint instead."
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
        self.session_active = False
