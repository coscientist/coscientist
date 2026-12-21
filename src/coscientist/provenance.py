from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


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
    """Raised when a training record violates license, teacher, or data-residency hygiene."""


class ProvenanceRecord(BaseModel):
    record_id: str = Field(..., min_length=1)
    problem_id: str = Field(..., min_length=1)
    source_kind: SourceKind
    source_uri: str = Field(..., min_length=1)
    source_commit_or_rev: str = Field(..., min_length=1)
    spdx_license: str = Field(..., min_length=1)
    teacher_model: str | None = None
    teacher_weights_license: str | None = None
    api_distillation_terms_cleared: bool = True
    is_private_unpublished: bool = False
    residency_cleared_for_serverless: bool = False
    legal_override_id: str | None = None
    content_sha256: str = Field(..., pattern=r"^[0-9a-f]{64}$")
    recorded_at_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @staticmethod
    def hash_payload(payload: dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def validate_record_for_training(
    record: ProvenanceRecord,
    *,
    require_apache_clean: bool = True,
    target_surface: Literal["local", "fireworks_serverless", "dedicated_cloud"] = "fireworks_serverless",
) -> None:
    """
    Enforce Section 6 provenance, license hygiene, teacher policy, and data residency rules.
    Raises ProvenancePolicyError on any violation (fail-closed).
    """
    if record.source_kind == SourceKind.PROPRIETARY_API and not record.legal_override_id:
        raise ProvenancePolicyError(
            f"Record {record.record_id}: proprietary frontier API outputs are excluded from training lineages."
        )

    if not record.api_distillation_terms_cleared and not record.legal_override_id:
        raise ProvenancePolicyError(
            f"Record {record.record_id}: third-party API distillation permissions are not cleared."
        )

    if record.is_private_unpublished and target_surface == "fireworks_serverless":
        if not record.residency_cleared_for_serverless:
            raise ProvenancePolicyError(
                f"Record {record.record_id}: unpublished/private research data may not traverse "
                "external serverless training without explicit residency clearance."
            )

    if require_apache_clean and not record.legal_override_id:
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
    """Append-only JSONL provenance ledger enforcing fail-closed admission."""

    def __init__(self, path: Path, *, require_apache_clean: bool = True) -> None:
        self.path = path
        self.require_apache_clean = require_apache_clean

    def append(
        self,
        record: ProvenanceRecord,
        *,
        target_surface: Literal["local", "fireworks_serverless", "dedicated_cloud"] = "fireworks_serverless",
    ) -> None:
        validate_record_for_training(
            record,
            require_apache_clean=self.require_apache_clean,
            target_surface=target_surface,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(record.model_dump_json() + "\n")

    def load_all(self) -> list[ProvenanceRecord]:
        if not self.path.is_file():
            return []
        records: list[ProvenanceRecord] = []
        for line_no, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                records.append(ProvenanceRecord.model_validate_json(raw))
            except Exception as exc:
                raise ProvenancePolicyError(f"Malformed provenance ledger line {line_no}: {exc}") from exc
        return records
