from __future__ import annotations

import fcntl
import hashlib
import json
import os
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


VALID_SURFACES: frozenset[str] = frozenset({"local", "fireworks_serverless", "dedicated_cloud"})

APACHE_CLEAN_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC0-1.0",
        "CC-BY-4.0",
        "ISC",
        "Unlicense",
        "Public-Domain",
    }
)

FORBIDDEN_APACHE_CLEAN_LICENSES: frozenset[str] = frozenset(
    {
        "CC-BY-SA-4.0",
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0",
        "GPL-2.0",
        "GPL-3.0",
        "AGPL-3.0",
        "LGPL-3.0",
        "Proprietary",
        "Unknown",
    }
)


class SourceKind(StrEnum):
    PERMISSIVE_LEAN_REPO = "permissive_lean_repo"
    OPEN_WEIGHT_TEACHER = "open_weight_teacher"
    SELF_PLAY_VERIFIED = "self_play_verified"
    HUMAN_CURATED = "human_curated"
    PROPRIETARY_API = "proprietary_api"


class ProvenancePolicyError(ValueError):
    """Raised when a training record violates license, teacher, payload, or data-residency hygiene."""


class ProvenanceRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    record_id: str = Field(..., min_length=1)
    problem_id: str = Field(..., min_length=1)
    source_kind: SourceKind
    source_uri: str = Field(..., min_length=1)
    source_commit_or_rev: str = Field(..., min_length=1)
    spdx_license: str = Field(..., min_length=1)
    teacher_model: str | None = None
    teacher_weights_license: str | None = None
    # Fail-closed default: caller must explicitly certify distillation permissions.
    api_distillation_terms_cleared: bool = False
    is_private_unpublished: bool = False
    residency_cleared_for_serverless: bool = False
    legal_override_id: str | None = None
    content_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    recorded_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @field_validator("record_id", "problem_id", "source_uri", "source_commit_or_rev", "spdx_license")
    @classmethod
    def _must_be_non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Provenance metadata field must not be blank or whitespace-only.")
        return v

    @field_validator("content_sha256")
    @classmethod
    def _reject_null_digest(cls, v: str) -> str:
        if v == "0" * 64:
            raise ValueError("All-zero placeholder content_sha256 digest is forbidden.")
        return v

    @staticmethod
    def hash_payload(payload: dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @classmethod
    def from_payload(cls, *, payload: dict, **kwargs) -> ProvenanceRecord:
        return cls(content_sha256=cls.hash_payload(payload), **kwargs)


def validate_record_for_training(
    record: ProvenanceRecord,
    *,
    require_apache_clean: bool = True,
    target_surface: Literal["local", "fireworks_serverless", "dedicated_cloud"] = "fireworks_serverless",
    authorized_overrides: frozenset[str] = frozenset(),
    payload: dict | None = None,
    require_payload_verification: bool = False,
) -> None:
    """
    Fail-closed enforcement of Section 6 provenance, license hygiene, teacher policy,
    runtime target_surface validation, payload integrity, and data residency rules (Astra H14).
    """
    if target_surface not in VALID_SURFACES:
        raise ProvenancePolicyError(
            f"Unknown target_surface {target_surface!r}; must be one of {sorted(VALID_SURFACES)}."
        )

    if require_payload_verification and payload is None:
        raise ProvenancePolicyError(
            f"Record {record.record_id}: payload is required for cryptographic content_sha256 verification at admission."
        )

    if payload is not None:
        expected_hash = ProvenanceRecord.hash_payload(payload)
        if record.content_sha256 != expected_hash:
            raise ProvenancePolicyError(
                f"Record {record.record_id}: content_sha256 mismatch "
                f"(recorded={record.content_sha256}, actual={expected_hash})."
            )

    override_clean = (record.legal_override_id or "").strip()
    has_valid_override = bool(override_clean and override_clean in authorized_overrides)
    if record.legal_override_id is not None and not has_valid_override:
        raise ProvenancePolicyError(
            f"Record {record.record_id}: legal_override_id {record.legal_override_id!r} is blank or not authorized."
        )

    if record.source_kind == SourceKind.PROPRIETARY_API and not has_valid_override:
        raise ProvenancePolicyError(
            f"Record {record.record_id}: proprietary frontier API outputs are excluded from training lineages."
        )

    if not record.api_distillation_terms_cleared and not has_valid_override:
        raise ProvenancePolicyError(
            f"Record {record.record_id}: api_distillation_terms_cleared must be explicitly True."
        )

    if record.is_private_unpublished and target_surface != "local":
        if not record.residency_cleared_for_serverless:
            raise ProvenancePolicyError(
                f"Record {record.record_id}: unpublished/private research data may not traverse "
                f"{target_surface!r} without explicit residency clearance."
            )

    if record.source_kind == SourceKind.OPEN_WEIGHT_TEACHER:
        if not (record.teacher_model and record.teacher_model.strip()):
            raise ProvenancePolicyError(
                f"Record {record.record_id}: OPEN_WEIGHT_TEACHER records require non-empty teacher_model."
            )
        if not (record.teacher_weights_license and record.teacher_weights_license.strip()):
            raise ProvenancePolicyError(
                f"Record {record.record_id}: OPEN_WEIGHT_TEACHER records require non-empty teacher_weights_license."
            )

    if require_apache_clean and not has_valid_override:
        if record.spdx_license in FORBIDDEN_APACHE_CLEAN_LICENSES or record.spdx_license not in APACHE_CLEAN_LICENSES:
            raise ProvenancePolicyError(
                f"Record {record.record_id}: license {record.spdx_license!r} is not permitted in an "
                "Apache-2.0-clean training lineage."
            )
        if record.teacher_model is not None:
            if not record.teacher_weights_license or record.teacher_weights_license not in APACHE_CLEAN_LICENSES:
                raise ProvenancePolicyError(
                    f"Record {record.record_id}: teacher {record.teacher_model!r} weights license "
                    f"{record.teacher_weights_license!r} is not Apache-2.0-clean."
                )


class ProvenanceLedger:
    """
    Append-only, file-locked JSONL provenance ledger requiring payload hash verification
    at admission, record_id uniqueness, fsync durability, and policy revalidation on load/export.
    """

    def __init__(
        self,
        path: Path,
        *,
        require_apache_clean: bool = True,
        authorized_overrides: frozenset[str] = frozenset(),
    ) -> None:
        self.path = path
        self.require_apache_clean = require_apache_clean
        self.authorized_overrides = authorized_overrides

    def append(
        self,
        record: ProvenanceRecord,
        *,
        payload: dict,
        target_surface: Literal["local", "fireworks_serverless", "dedicated_cloud"] = "fireworks_serverless",
    ) -> None:
        validate_record_for_training(
            record,
            require_apache_clean=self.require_apache_clean,
            target_surface=target_surface,
            authorized_overrides=self.authorized_overrides,
            payload=payload,
            require_payload_verification=True,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with lock_path.open("a+b") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                existing_ids: set[str] = set()
                if self.path.is_file():
                    for raw in self.path.read_text(encoding="utf-8").splitlines():
                        if not raw.strip():
                            continue
                        prev = ProvenanceRecord.model_validate_json(raw)
                        existing_ids.add(prev.record_id)
                if record.record_id in existing_ids:
                    raise ProvenancePolicyError(f"Duplicate provenance record_id {record.record_id!r}.")
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(record.model_dump_json() + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def load_all(
        self,
        *,
        revalidate_for_surface: Literal["local", "fireworks_serverless", "dedicated_cloud"] | None = "fireworks_serverless",
        payloads_by_record_id: dict[str, dict] | None = None,
    ) -> list[ProvenanceRecord]:
        if not self.path.is_file():
            return []
        records: list[ProvenanceRecord] = []
        seen_ids: set[str] = set()
        for line_no, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                rec = ProvenanceRecord.model_validate_json(raw)
            except Exception as exc:
                raise ProvenancePolicyError(f"Malformed provenance ledger line {line_no}: {exc}") from exc
            if rec.record_id in seen_ids:
                raise ProvenancePolicyError(f"Duplicate provenance record_id {rec.record_id!r} at line {line_no}.")
            seen_ids.add(rec.record_id)
            if revalidate_for_surface is not None:
                payload = payloads_by_record_id.get(rec.record_id) if payloads_by_record_id is not None else None
                validate_record_for_training(
                    rec,
                    require_apache_clean=self.require_apache_clean,
                    target_surface=revalidate_for_surface,
                    authorized_overrides=self.authorized_overrides,
                    payload=payload,
                    require_payload_verification=(payloads_by_record_id is not None),
                )
            records.append(rec)
        return records
