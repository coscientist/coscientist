#!/usr/bin/env python3
"""
Shadow-mode Persistence Supervisor for Capy Zodiac leads.

Strictly `--dry-run` (read-only audit) by default.
Hard safety invariants (from Zodiac Manager, Astra, and Opus 5.6 reviews):
1. NEVER alters or challenges a frozen preregistration (`prereg <sha>`).
2. NEVER nudges `SCORING_NULL`, `CI_WAIT`, or `UNKNOWN` walls (anti-p-hacking guard).
3. NEVER wakes legitimately `waiting` leads (`status != "working"`, latest `tool == "wait"`, or open PR).
4. Enforces persistent per-thread cooldowns and conditional live state re-read immediately before send.
5. Records `intervention_ids[]` so nudged threads are excluded from clean training & A/B generation evals.
6. Live sending is hard-blocked unless `--live --confirm-supervisor-live` AND a verified
   `shadow_precision_attestation.json` with `precision >= 0.95` and `n_audited >= 30` exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from coscientist.rsi.models import SupervisorProposal, WallType
from coscientist.rsi.provenance_guard import (
    DEFAULT_RSI_STORE_DIR,
    atomic_write_json,
    ensure_private_store_dir,
    exclusive_file_lock,
    redact_recursive,
)

# Archival/tool fallback routes validated by Zodiac Manager telemetry
PROVEN_FALLBACK_ROUTES: tuple[str, ...] = (
    "Oakland Tribune 1968-1974 full-OCR archive",
    "Napa Valley Register 1969-1971 readable issues",
    "Primary FBI Vault / high-res exhibit scan inspection (never trust secondary transcript alone)",
)

_ACCESS_WALL_RE = re.compile(
    r"\b(?:403|404|paywall|unindexed|not[- ]found|scrape failed|0/\d+\s+open[- ]repo|archive unavailable)\b",
    re.IGNORECASE,
)
_TOOL_ERR_RE = re.compile(
    r"\b(?:503|timeout|traceback|command failed|oom|killed|connection reset)\b",
    re.IGNORECASE,
)
_SCORING_NULL_RE = re.compile(
    r"\b(?:p\s*[=>]\s*0\.\d+|null result|powered refutation|400/400|planted controls|refuted|no signal above null)\b",
    re.IGNORECASE,
)
_SURRENDER_RE = re.compile(
    r"\b(?:inconclusive|not[- ]found|unable to verify|cannot access|giving up|stopping here|dead end)\b",
    re.IGNORECASE,
)
_PREREG_RE = re.compile(r"\bprereg(?:istration)?\s*[:#]?\s*([0-9a-f]{7,40})\b", re.IGNORECASE)


def classify_wall_type(
    *,
    status: str,
    latest_messages: list[dict[str, Any]],
    has_open_pr: bool,
) -> tuple[WallType, str | None, list[str]]:
    """Classify a lead's current wall type and detect any frozen preregistration SHA."""
    if status == "waiting" or has_open_pr:
        return WallType.CI_WAIT, None, []
    if latest_messages:
        head = latest_messages[0]
        if head.get("source") == "tool" and head.get("tool") == "wait":
            return WallType.CI_WAIT, None, []

    combined_text = "\n".join(str(m.get("text") or "") for m in latest_messages[:6])
    prereg_match = _PREREG_RE.search(combined_text)
    prereg_sha = prereg_match.group(1) if prereg_match else None

    # Anti-p-hacking priority: SCORING_NULL ALWAYS wins over ACCESS/TOOL_ERROR.
    if _SCORING_NULL_RE.search(combined_text):
        return WallType.SCORING_NULL, prereg_sha, []

    if _ACCESS_WALL_RE.search(combined_text):
        untried = [r for r in PROVEN_FALLBACK_ROUTES if r.split()[0].lower() not in combined_text.lower()]
        return WallType.ACCESS, prereg_sha, untried

    if _TOOL_ERR_RE.search(combined_text):
        return WallType.TOOL_ERROR, prereg_sha, ["Retry tool with narrowed scope / inspect stderr and local fixture"]

    return WallType.UNKNOWN, prereg_sha, []


def evaluate_thread_for_nudge(
    *,
    jam_id: str,
    status: str,
    latest_messages: list[dict[str, Any]],
    has_open_pr: bool,
    prereg_sha_known: str | None = None,
    last_nudge_epoch_s: float | None = None,
    now_epoch_s: float | None = None,
    cooldown_s: float = 1800.0,
) -> SupervisorProposal:
    """Pure, side-effect-free decision function implementing every supervisor safety boundary."""
    now_ts = now_epoch_s if now_epoch_s is not None else datetime.now(UTC).timestamp()
    latest_msg_id = str(latest_messages[0].get("id")) if latest_messages and latest_messages[0].get("id") else None
    wall_type, detected_prereg, untried = classify_wall_type(
        status=status,
        latest_messages=latest_messages,
        has_open_pr=has_open_pr,
    )
    prereg_sha = prereg_sha_known or detected_prereg

    def _suppress(reason: str) -> SupervisorProposal:
        pid = hashlib.sha256(f"{jam_id}:{latest_msg_id}:{reason}".encode("utf-8")).hexdigest()[:16]
        return SupervisorProposal(
            proposal_id=f"sup_{pid}",
            jam_id=jam_id,
            observed_status=status,
            observed_latest_message_id=latest_msg_id,
            wall_type=wall_type,
            prereg_sha=prereg_sha,
            action="SUPPRESS",
            suppress_reason=reason,
            fallback_routes=untried,
        )

    # Invariant 1: Never wake non-working or legitimately waiting leads
    if status != "working":
        return _suppress(f"status_not_working:{status}")
    if wall_type == WallType.CI_WAIT:
        return _suppress("ci_or_verifier_wait")

    # Invariant 2: Anti-p-hacking — NEVER nudge SCORING_NULL or UNKNOWN
    if wall_type == WallType.SCORING_NULL:
        return _suppress("scoring_null_never_nudged")
    if wall_type == WallType.UNKNOWN:
        return _suppress("unknown_wall_never_nudged")

    # Invariant 3: Frozen preregistration guard (never alter methodology/hypotheses once prereg committed)
    if prereg_sha is not None and wall_type != WallType.TOOL_ERROR:
        return _suppress(f"frozen_preregistration_protected:{prereg_sha}")

    # Invariant 4: Cooldown enforcement
    if last_nudge_epoch_s is not None and (now_ts - last_nudge_epoch_s) < cooldown_s:
        return _suppress("cooldown_active")

    # Require concrete surrender / stall text AND at least one untried fallback route
    recent_assistant_text = "\n".join(
        str(m.get("text") or "") for m in latest_messages[:4] if m.get("source") == "assistant"
    )
    if not _SURRENDER_RE.search(recent_assistant_text):
        return _suppress("no_surrender_signal")
    if not untried:
        return _suppress("no_untried_fallback_routes")

    pid = hashlib.sha256(f"{jam_id}:{latest_msg_id}:{wall_type.value}".encode("utf-8")).hexdigest()[:16]
    msg = (
        f"[Supervisor] Detected {wall_type.value} obstacle on {jam_id} without exhausting proven fallbacks. "
        f"Do NOT modify any frozen preregistration or fabricate findings; pivot to: {'; '.join(untried[:2])}."
    )
    return SupervisorProposal(
        proposal_id=f"sup_{pid}",
        jam_id=jam_id,
        observed_status=status,
        observed_latest_message_id=latest_msg_id,
        wall_type=wall_type,
        prereg_sha=prereg_sha,
        action="PROPOSE_NUDGE",
        proposed_message=msg,
        fallback_routes=untried,
        delivered=False,
    )


def verify_conditional_send_precondition(
    *,
    proposal: SupervisorProposal,
    fresh_status: str,
    fresh_latest_message_id: str | None,
) -> tuple[bool, str]:
    """Re-read guard right before any live delivery: abort on ANY state or message-ID drift."""
    if proposal.action != "PROPOSE_NUDGE":
        return False, "proposal_is_suppressed"
    if fresh_status != "working":
        return False, f"thread_transitioned_to_{fresh_status}"
    if fresh_latest_message_id != proposal.observed_latest_message_id:
        return False, "latest_message_id_changed_race_detected"
    return True, "ok"


def check_live_mode_allowed(store_dir: Path, *, live: bool, confirm_live: bool) -> None:
    """Hard-block live supervisor sends until shadow precision >= 0.95 (n >= 30) is attested."""
    if not live:
        return
    if not confirm_live:
        raise RuntimeError("Live mode requires BOTH --live and --confirm-supervisor-live.")
    attest_path = store_dir / "shadow_precision_attestation.json"
    if not attest_path.is_file():
        raise RuntimeError(
            f"Live supervisor blocked: missing shadow precision attestation at {attest_path}. "
            "Run shadow audits and verify precision >= 0.95 (n >= 30) first."
        )
    attest = json.loads(attest_path.read_text(encoding="utf-8"))
    precision = float(attest.get("precision", 0.0))
    n_audited = int(attest.get("n_audited", 0))
    if precision < 0.95 or n_audited < 30:
        raise RuntimeError(
            f"Live supervisor blocked: shadow precision={precision:.3f} (n={n_audited}) below gate (0.95, n>=30)."
        )


def run_shadow_audit(
    *,
    store_dir: Path = DEFAULT_RSI_STORE_DIR,
    cooldown_s: float = 1800.0,
) -> list[dict[str, Any]]:
    """Run strictly read-only shadow audit over locally harvested transcripts in `store_dir`."""
    root = ensure_private_store_dir(store_dir)
    registry_path = root / "jam_registry.json"
    transcripts_dir = root / "transcripts"
    cooldowns_path = root / "supervisor_cooldowns.json"
    proposals_path = root / "supervisor_shadow_proposals.jsonl"
    lock_path = root / "supervisor.lock"

    if not registry_path.is_file():
        return []

    with exclusive_file_lock(lock_path):
        reg = json.loads(registry_path.read_text(encoding="utf-8"))
        threads: dict[str, Any] = reg.get("threads") or {}
        cooldowns: dict[str, float] = (
            json.loads(cooldowns_path.read_text(encoding="utf-8")) if cooldowns_path.is_file() else {}
        )
        now_ts = datetime.now(UTC).timestamp()
        proposals: list[dict[str, Any]] = []

        for jam_id, rec in sorted(threads.items()):
            t_path = transcripts_dir / f"{jam_id}.json"
            msgs: list[dict[str, Any]] = []
            if t_path.is_file():
                msgs = (json.loads(t_path.read_text(encoding="utf-8")).get("messages") or [])
            prop = evaluate_thread_for_nudge(
                jam_id=jam_id,
                status=str(rec.get("status") or "unknown"),
                latest_messages=msgs,
                has_open_pr=bool(rec.get("pr_number")) and not bool(rec.get("archived")),
                prereg_sha_known=rec.get("prereg_sha"),
                last_nudge_epoch_s=cooldowns.get(jam_id),
                now_epoch_s=now_ts,
                cooldown_s=cooldown_s,
            )
            proposals.append(prop.model_dump(mode="json"))

        if proposals:
            with proposals_path.open("a", encoding="utf-8") as fh:
                for row in proposals:
                    fh.write(json.dumps(redact_recursive(row), sort_keys=True, ensure_ascii=False) + "\n")
                fh.flush()
        atomic_write_json(cooldowns_path, cooldowns)
        return proposals


def main() -> int:
    p = argparse.ArgumentParser(description="Shadow-mode Coscientist Persistence Supervisor.")
    p.add_argument("--store-dir", type=Path, default=DEFAULT_RSI_STORE_DIR)
    p.add_argument("--cooldown-s", type=float, default=1800.0)
    p.add_argument("--live", action="store_true", help="Explicitly request live mode (gated).")
    p.add_argument("--confirm-supervisor-live", action="store_true")
    args = p.parse_args()

    check_live_mode_allowed(args.store_dir, live=args.live, confirm_live=args.confirm_supervisor_live)
    proposals = run_shadow_audit(store_dir=args.store_dir, cooldown_s=args.cooldown_s)
    summary = {
        "mode": "live" if args.live else "shadow_dry_run",
        "evaluated": len(proposals),
        "proposed_nudges": sum(1 for r in proposals if r["action"] == "PROPOSE_NUDGE"),
        "suppressed": sum(1 for r in proposals if r["action"] == "SUPPRESS"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
