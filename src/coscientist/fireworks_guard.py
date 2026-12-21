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
# Strict lowercase DNS-label patterns matching Fireworks SDK validation (fullmatch, no trailing \n).
CHECKPOINT_NAME_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,15}[a-z0-9])?")
OUTPUT_MODEL_ID_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
SERVERLESS_RUN_ID_RE = re.compile(r"run-[0-9a-f]{32}")
CLIENT_SESSION_ID_RE = re.compile(r"[0-9a-f]{8}")
TRAINING_SESSION_NAME_RE = re.compile(r"accounts/([a-z0-9-]+)/trainingSessions/(ts-[A-Za-z0-9_-]+)")


class BillingGuardError(RuntimeError):
    """Fail-closed exception raised whenever an action would risk unintended paid Fireworks billing."""


class FireworksRunConfig(BaseModel):
    """
    Immutable, fail-closed configuration for Fireworks Serverless Training runs.
    Defaults strictly to `training_tier="free"` on `accounts/fireworks/models/inkling-2-small`.
    """

    model_config = ConfigDict(frozen=True)

    account_id: str = Field(..., pattern=r"^[a-z0-9-]+$")
    base_model: str = Field(default=INKLING_BASE_MODEL)
    tokenizer_model: str = Field(default=INKLING_TOKENIZER_MODEL)
    renderer_name: str = Field(default=INKLING_RENDERER)
    training_tier: Literal["free", "paid"] = "free"
    lora_rank: int = Field(default=16, ge=4, le=64)
    lora_alpha: int = Field(default=32, ge=1)
    train_unembed: bool = False
    max_seq_len: int = Field(default=8192, ge=512, le=INKLING_SERVERLESS_MAX_CTX)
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


def validate_checkpoint_name(name: str, *, max_len: int = MAX_SERVERLESS_CKPT_NAME_LEN) -> str:
    """
    Validate a serverless checkpoint name against Fireworks SDK DNS-label rules
    and length cap (`<= 17` chars for promotable serverless checkpoints).
    """
    if not name or len(name) > max_len or not CHECKPOINT_NAME_RE.fullmatch(name):
        raise BillingGuardError(
            f"Checkpoint name {name!r} invalid: must be a lowercase DNS label of 1..{max_len} chars."
        )
    return name


def qualify_sampler_name(logical_name: str, client_session_id: str) -> str:
    """
    Match `fireworks.training.sdk.client.qualify_snapshot_name(session_id, name)`:
    appends `-{8-char hex client_session_id}` and enforces total length `<= 17` chars
    so the resulting sampler snapshot stays promotable on serverless!
    """
    if not CLIENT_SESSION_ID_RE.fullmatch(client_session_id):
        raise BillingGuardError(
            f"Invalid client_session_id {client_session_id!r}: expected 8 lowercase hex chars from tc.session_id."
        )
    validate_checkpoint_name(logical_name, max_len=MAX_SERVERLESS_CKPT_NAME_LEN - len(client_session_id) - 1)
    qualified = f"{logical_name}-{client_session_id}"
    validate_checkpoint_name(qualified, max_len=MAX_SERVERLESS_CKPT_NAME_LEN)
    return qualified


@dataclass
class FreeSessionGuard:
    """
    Synchronized, immutable-binding guard for active Free Serverless Training sessions.
    Enforces:
      - Complete validated `training_session_name` (`accounts/<acct>/trainingSessions/ts-...`),
        canonical `run_id` (`run-<32 hex>`), and independent 8-hex `client_session_id` (`tc.session_id`).
      - Private, empty-at-construction checkpoint registries (cannot be pre-populated externally — Astra M3).
      - Exact SDK-qualified `<acct>/<run_id>/<name>-<client_session_id>` binding for sampler
        checkpoints and unsuffixed `<acct>/<run_id>/<name>` for DCP checkpoints (Astra C3).
      - Mandatory live liveness probe reconciled under lock immediately before EVERY sampling call (Astra C1).
    """

    config: FireworksRunConfig
    training_session_name: str
    run_id: str
    client_session_id: str
    session_active_probe: Callable[[], bool]
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    _session_active: bool = field(default=True, init=False)
    _owned_sampler_checkpoints: set[str] = field(default_factory=set, init=False, repr=False)
    _owned_dcp_checkpoints: set[str] = field(default_factory=set, init=False, repr=False)
    _used_logical_names: set[str] = field(default_factory=set, init=False, repr=False)
    _sampler_qualified_by_logical: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.config.assert_fail_closed_billing(require_free_only=True)
        m = TRAINING_SESSION_NAME_RE.fullmatch(self.training_session_name or "")
        if m is None or m.group(1) != self.config.account_id:
            raise BillingGuardError(
                f"Invalid training_session_name {self.training_session_name!r}: expected "
                f"'accounts/{self.config.account_id}/trainingSessions/ts-<id>'."
            )
        if not self.run_id or not SERVERLESS_RUN_ID_RE.fullmatch(self.run_id):
            raise BillingGuardError(
                f"Invalid serverless run_id {self.run_id!r}: must match ^run-[0-9a-f]{{32}}$."
            )
        if not self.client_session_id or not CLIENT_SESSION_ID_RE.fullmatch(self.client_session_id):
            raise BillingGuardError(
                f"Invalid client_session_id {self.client_session_id!r}: must match ^[0-9a-f]{{8}}$."
            )
        if not callable(self.session_active_probe):
            raise BillingGuardError("session_active_probe must be a callable returning bool.")

    @property
    def session_active(self) -> bool:
        with self._lock:
            return self._session_active

    def qualified_sampler_name(self, logical_name: str) -> str:
        with self._lock:
            if logical_name not in self._sampler_qualified_by_logical:
                raise BillingGuardError(f"Sampler checkpoint {logical_name!r} has not been registered.")
            return self._sampler_qualified_by_logical[logical_name]

    def register_sampler_checkpoint(self, logical_name: str, returned_path: str) -> str:
        """
        Register a sampler snapshot returned by `tc.save_weights_for_sampler(logical_name)`.
        Matches the SDK's exact `qualify_snapshot_name(tc.session_id, logical_name)` path:
        `<account_id>/<run_id>/<logical_name>-<client_session_id>`.
        """
        with self._lock:
            qualified = qualify_sampler_name(logical_name, self.client_session_id)
            expected = f"{self.config.account_id}/{self.run_id}/{qualified}"
            if logical_name in self._used_logical_names:
                raise BillingGuardError(
                    f"Duplicate checkpoint logical name {logical_name!r} within run {self.run_id!r}."
                )
            if returned_path != expected:
                raise BillingGuardError(
                    f"Sampler checkpoint path mismatch: expected exact {expected!r}, got {returned_path!r}."
                )
            if returned_path in self._owned_dcp_checkpoints:
                raise BillingGuardError(f"Snapshot type confusion: {returned_path!r} is a DCP path.")
            self._used_logical_names.add(logical_name)
            self._owned_sampler_checkpoints.add(returned_path)
            self._sampler_qualified_by_logical[logical_name] = qualified
            return returned_path

    def register_dcp_checkpoint(self, logical_name: str, returned_path: str) -> str:
        """
        Register an unsuffixed resumable DCP checkpoint returned by `tc.save_state(logical_name)`:
        `<account_id>/<run_id>/<logical_name>`.
        """
        with self._lock:
            validate_checkpoint_name(logical_name)
            expected = f"{self.config.account_id}/{self.run_id}/{logical_name}"
            if logical_name in self._used_logical_names:
                raise BillingGuardError(
                    f"Duplicate checkpoint logical name {logical_name!r} within run {self.run_id!r}."
                )
            if returned_path != expected:
                raise BillingGuardError(
                    f"DCP checkpoint path mismatch: expected exact {expected!r}, got {returned_path!r}."
                )
            if returned_path in self._owned_sampler_checkpoints:
                raise BillingGuardError(f"Snapshot type confusion: {returned_path!r} is a sampler path.")
            self._used_logical_names.add(logical_name)
            self._owned_dcp_checkpoints.add(returned_path)
            return returned_path

    def assert_free_sampling_allowed(self, model_path: str) -> None:
        """
        Synchronized fail-closed admission check executed immediately before EVERY
        `create_sampling_client` AND EVERY `sampler.sample(...)` call.
        """
        with self._lock:
            self.config.assert_fail_closed_billing(require_free_only=True)
            if not self._session_active:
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
                self._session_active = False
                raise BillingGuardError(
                    "BLOCKED: Active free run liveness probe returned False; refusing sampling to prevent paid fallback."
                )
            if model_path.startswith("accounts/fireworks/models/"):
                raise BillingGuardError(
                    "BLOCKED: Direct base-model sampling incurs paid sampler rates. "
                    "Snapshot a step-0 adapter checkpoint (`b0`) inside the active free run instead."
                )
            expected_prefix = f"{self.config.account_id}/{self.run_id}/"
            if not model_path.startswith(expected_prefix):
                raise BillingGuardError(
                    f"BLOCKED: Checkpoint {model_path!r} does not belong to bound run prefix {expected_prefix!r}."
                )
            if model_path in self._owned_dcp_checkpoints:
                raise BillingGuardError(
                    f"BLOCKED: {model_path!r} is a DCP resumable checkpoint, not a sampler snapshot."
                )
            if model_path not in self._owned_sampler_checkpoints:
                raise BillingGuardError(
                    f"BLOCKED: Checkpoint {model_path!r} is not an owned sampler checkpoint of active free run {self.run_id!r}."
                )

    def mark_session_closed(self) -> None:
        with self._lock:
            self._session_active = False
