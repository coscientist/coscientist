#!/usr/bin/env python3
"""
Read-only, single-writer-locked Capy jam_id registry + event-sourced harvester + GitHub PR joiner.

Hard invariants:
- NEVER mutates `/Users/sc/Developer/zodiac` or `cheerup_ledger.json`.
- NEVER prints, logs, or persists the Capy token from `/Users/sc/Developer/zodiac/.capy`.
- NEVER mutates global `gh auth`; uses process-scoped `GH_TOKEN` (`gh auth token -u anaclumos`).
- NEVER stores raw transcripts inside the public `coscientist/coscientist` repo; writes to
  `~/.local/share/coscientist-rsi/` (0700) via atomic `.tmp -> os.replace` manifests.
- Defaults proprietary model outputs (Ember, Astra, etc.) strictly to `usage_scope="eval_only"`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from coscientist.rsi.models import (
    OutcomeClass,
    OutcomeRecord,
    ThreadEvent,
    UsageScope,
    WallType,
    assign_family_split,
    compute_zodiac_family_id,
)
from coscientist.rsi.provenance_guard import (
    DEFAULT_RSI_STORE_DIR,
    GitHubScopedAuthError,
    atomic_write_json,
    atomic_write_jsonl,
    classify_model_provenance,
    ensure_private_store_dir,
    exclusive_file_lock,
    gh_api_json,
    redact_recursive,
)
from coscientist.rsi.wall_taxonomy import adjudicate_settled_pr_outcome

CAPY_API_BASE = "https://api.capy.ai/api/v1"
DEFAULT_PROJECT_ID = "project_01M9AYN12FMARBW2P1PMMM7VPH"
DEFAULT_CAPTAIN_THREAD_ID = "jam_01MANQK4G6PK6BQ1S7Y3DKKQJP"
DEFAULT_TOKEN_CANDIDATES: tuple[Path, ...] = (
    Path.home() / ".config" / "capy" / "token",
    DEFAULT_RSI_STORE_DIR / ".capy",
    Path.home() / "Developer" / "zodiac" / ".capy",
    Path("/Users/sc/Developer/zodiac/.capy"),
)


def resolve_default_token_path() -> Path:
    """Resolve Capy token file across Linux (`~/.config/capy/token`) and macOS without logging contents."""
    env_override = os.environ.get("CAPY_TOKEN_PATH", "").strip()
    if env_override:
        return Path(env_override).expanduser()
    for candidate in DEFAULT_TOKEN_CANDIDATES:
        if candidate.is_file():
            return candidate
    return DEFAULT_TOKEN_CANDIDATES[0]


DEFAULT_TOKEN_PATH = resolve_default_token_path()
DEFAULT_GH_REPO = "anaclumos/zodiac"

_JAM_ID_RE = re.compile(r"\bjam_[0-9A-Z]{26}\b")
_CHO_RE = re.compile(r"\b(?:CHO|ZODI)-\d{3,5}\b")
_PR_RE = re.compile(r"(?:PR\s*#|#)(\d{2,5})\b")
_PREREG_RE = re.compile(r"\bprereg(?:istration)?\s*[:#]?\s*([0-9a-f]{7,40})\b", re.IGNORECASE)


def read_capy_token_in_memory(token_path: Path | None = None) -> str:
    """Read Capy API token strictly in memory; supports raw token or KEY=VALUE / JSON formats."""
    resolved = token_path if token_path is not None else resolve_default_token_path()
    raw = resolved.read_text(encoding="utf-8").strip()
    if not raw:
        raise RuntimeError("Capy token file is empty.")
    if raw.startswith("{"):
        parsed = json.loads(raw)
        for key in ("token", "api_key", "apiKey", "CAPY_API_KEY", "bearer"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        raise RuntimeError("Capy JSON token file did not contain a recognized token field.")
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            if "TOKEN" in k.upper() or "KEY" in k.upper() or "CAPY" in k.upper():
                return v.strip().strip('"').strip("'")
        else:
            return s.strip('"').strip("'")
    raise RuntimeError("Unable to parse Capy API token in memory.")


def capy_get_json(path: str, *, token: str, timeout_s: int = 25) -> Any:
    url = f"{CAPY_API_BASE}{path}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "coscientist-rsi-harvester/1.0",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_thread_messages(
    jam_id: str,
    *,
    token: str,
    max_pages: int = 3,
    page_limit: int = 30,
) -> list[dict[str, Any]]:
    """Paginate backward through a Capy thread's messages (works for active and archived threads)."""
    messages: list[dict[str, Any]] = []
    before = "01ZZZZZZZZZZZZZZZZZZZZZZZZ"
    for _ in range(max_pages):
        qs = urllib.parse.urlencode({"limit": str(page_limit), "before": before})
        data = capy_get_json(f"/threads/{jam_id}/messages?{qs}", token=token)
        items = data.get("items") or data.get("messages") or []
        if not items:
            break
        messages.extend(items)
        next_before = data.get("beforeCursor") or data.get("nextCursor")
        if not next_before or next_before == before:
            break
        before = str(next_before)
    return messages


def extract_issue_code(text: str) -> str | None:
    m = _CHO_RE.search(text or "")
    return m.group(0) if m else None


def extract_pr_number(text: str) -> int | None:
    m = _PR_RE.search(text or "")
    return int(m.group(1)) if m else None


def extract_prereg_sha(messages: list[dict[str, Any]]) -> str | None:
    for msg in messages:
        m = _PREREG_RE.search(str(msg.get("text") or ""))
        if m:
            return m.group(1)
    return None


def fetch_active_threads(
    project_id: str,
    *,
    token: str,
    max_pages: int = 5,
    page_limit: int = 100,
) -> list[dict[str, Any]]:
    """Paginate through all active threads in the Capy project via `cursor`."""
    all_items: list[dict[str, Any]] = []
    seen: set[str] = set()
    cursor: str | None = None
    for _ in range(max_pages):
        params: dict[str, str] = {"projectId": project_id, "limit": str(page_limit)}
        if cursor:
            params["cursor"] = cursor
        qs = urllib.parse.urlencode(params)
        resp = capy_get_json(f"/threads?{qs}", token=token)
        items = resp.get("items") or resp.get("threads") or []
        if not items:
            break
        for it in items:
            jid = str(it.get("id") or "").strip()
            if jid and jid not in seen:
                seen.add(jid)
                all_items.append(it)
        next_cursor = resp.get("nextCursor") or resp.get("cursor")
        if not next_cursor or str(next_cursor) == cursor:
            break
        cursor = str(next_cursor)
    return all_items


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _extract_linear_issue_code(meta: dict[str, Any]) -> str | None:
    li = meta.get("linearIssue")
    if isinstance(li, dict):
        ident = str(li.get("identifier") or li.get("key") or "")
        code = extract_issue_code(ident)
        if code:
            return code
    elif isinstance(li, str):
        code = extract_issue_code(li)
        if code:
            return code
    return None


def fetch_recent_prs_by_issue(
    *,
    repo: str = DEFAULT_GH_REPO,
    account: str = "anaclumos",
    per_page: int = 100,
    pages: int = 5,
) -> tuple[dict[str, dict[str, Any]], dict[int, dict[str, Any]], bool]:
    """Fetch paginated PR metadata using process-scoped GH_TOKEN; fail-closed on auth/API error."""
    pulls: list[dict[str, Any]] = []
    for page in range(1, pages + 1):
        try:
            batch = gh_api_json(
                f"repos/{repo}/pulls?state=all&sort=updated&direction=desc&per_page={per_page}&page={page}",
                account=account,
            )
        except GitHubScopedAuthError:
            if page == 1:
                return {}, {}, False
            break
        if not isinstance(batch, list) or not batch:
            break
        pulls.extend(batch)

    by_issue: dict[str, dict[str, Any]] = {}
    by_number: dict[int, dict[str, Any]] = {}
    for pr in pulls:
        num = pr.get("number")
        title = str(pr.get("title") or "")
        body = str(pr.get("body") or "")
        merged_at = pr.get("merged_at")
        raw_state = str(pr.get("state") or "")
        pr_state = "merged" if merged_at else ("open" if raw_state == "open" else "closed_unmerged")
        record = {
            "number": num,
            "title": title,
            "pr_state": pr_state,
            "merged_at": merged_at,
            "closed_at": pr.get("closed_at"),
            "updated_at": pr.get("updated_at"),
            "head_sha": (pr.get("head") or {}).get("sha"),
            "body_excerpt": body[:4000],
        }
        if isinstance(num, int):
            by_number[num] = record
        code = extract_issue_code(title) or extract_issue_code(body[:400])
        if code:
            code_u = code.upper()
            # Prefer merged PR if multiple PRs exist for an issue
            if code_u not in by_issue or (
                by_issue[code_u].get("pr_state") != "merged" and pr_state == "merged"
            ):
                by_issue[code_u] = record
    return by_issue, by_number, True


def harvest_once(
    *,
    store_dir: Path = DEFAULT_RSI_STORE_DIR,
    project_id: str = DEFAULT_PROJECT_ID,
    captain_thread_id: str = DEFAULT_CAPTAIN_THREAD_ID,
    token_path: Path | None = None,
    gh_repo: str = DEFAULT_GH_REPO,
    gh_account: str = "anaclumos",
    fetch_transcripts: bool = True,
    max_transcript_fetches: int = 20,
    quiet_period_s: int = 1800,
) -> dict[str, Any]:
    """Execute one atomic, file-locked harvest cycle and publish an immutable snapshot manifest."""
    root = ensure_private_store_dir(store_dir)
    lock_path = root / "harvester.lock"
    registry_path = root / "jam_registry.json"
    events_path = root / "thread_events.jsonl"
    outcomes_path = root / "outcomes_snapshot.jsonl"
    manifest_path = root / "latest_manifest.json"
    transcripts_dir = root / "transcripts"
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(UTC)
    now_iso = now.isoformat()
    token = read_capy_token_in_memory(token_path)

    with exclusive_file_lock(lock_path):
        prev_registry: dict[str, Any] = {}
        last_poll_ts: float | None = None
        if registry_path.is_file():
            loaded = json.loads(registry_path.read_text(encoding="utf-8"))
            prev_registry = dict(loaded.get("threads") or {})
            last_poll_ts = loaded.get("last_poll_epoch_s")

        now_epoch = now.timestamp()
        polling_gap_s = max(0.0, now_epoch - float(last_poll_ts)) if last_poll_ts is not None else 0.0

        # 1. Poll active threads (paginated via cursor before Captain archives them!)
        active_items = fetch_active_threads(project_id, token=token)
        active_ids: set[str] = set()

        new_events: list[dict[str, Any]] = []
        for item in active_items:
            jam_id = str(item.get("id") or "").strip()
            if not jam_id:
                continue
            active_ids.add(jam_id)
            title = str(item.get("title") or "")
            existing = dict(prev_registry.get(jam_id) or {})
            issue_code = (
                _extract_linear_issue_code(item)
                or extract_issue_code(title)
                or existing.get("issue_code")
            )
            if issue_code:
                issue_code = issue_code.upper()
            model_id = item.get("lastModelId") or item.get("model")
            status = str(item.get("status") or "unknown")
            archived = bool(item.get("archived", False))

            family_id = compute_zodiac_family_id(
                issue_code=issue_code,
                pr_number=existing.get("pr_number"),
                jam_id=jam_id,
                title=title or existing.get("title"),
                repo=gh_repo,
            )
            split = assign_family_split(family_id).value
            prev_registry[jam_id] = {
                **existing,
                "jam_id": jam_id,
                "title": title or existing.get("title"),
                "issue_code": issue_code,
                "family_id": family_id,
                "split": split,
                "status": status,
                "archived": archived,
                "model_id": model_id or existing.get("model_id"),
                "first_seen_at": existing.get("first_seen_at") or now_iso,
                "last_seen_at": now_iso,
                "updated_at": item.get("updatedAt") or existing.get("updated_at"),
                "last_activity_at": item.get("lastActivityAt") or existing.get("last_activity_at"),
            }
            ev = ThreadEvent(
                jam_id=jam_id,
                observed_at=now_iso,
                status=status,
                archived=archived,
                model_id=model_id,
                title=title or None,
                issue_code=issue_code,
                source="active_poll",
                capture_complete=True,
                polling_gap_s=polling_gap_s,
            )
            new_events.append(ev.model_dump(mode="json"))

        # 2. Mine Captain messages for any newly archived jam_ids we missed between polls
        captain_msgs = fetch_thread_messages(captain_thread_id, token=token, max_pages=5, page_limit=50)
        mined_ids: set[str] = set()
        for msg in captain_msgs:
            for found in _JAM_ID_RE.findall(str(msg.get("text") or "")):
                if found != captain_thread_id:
                    mined_ids.add(found)
        for jam_id in sorted(mined_ids):
            if jam_id not in prev_registry:
                family_id = compute_zodiac_family_id(jam_id=jam_id, repo=gh_repo)
                prev_registry[jam_id] = {
                    "jam_id": jam_id,
                    "family_id": family_id,
                    "split": assign_family_split(family_id).value,
                    "status": "unknown_mined",
                    "archived": True,
                    "archived_detected_at": now_iso,
                    "first_seen_at": now_iso,
                    "last_seen_at": now_iso,
                    "source": "captain_ref",
                }
                ev = ThreadEvent(
                    jam_id=jam_id,
                    observed_at=now_iso,
                    status="unknown_mined",
                    archived=True,
                    source="captain_ref",
                    capture_complete=False,
                    polling_gap_s=polling_gap_s,
                )
                new_events.append(ev.model_dump(mode="json"))

        # 3. Mark previously active threads that disappeared from active list as archived & refresh metadata
        disappeared_ids = {
            jid
            for jid, rec in prev_registry.items()
            if jid not in active_ids and jid != captain_thread_id and not rec.get("archived")
        }
        for jid in disappeared_ids:
            prev_registry[jid]["archived"] = True
            prev_registry[jid]["archived_detected_at"] = now_iso

        # 4. Fetch per-thread metadata + transcripts with coverage-first priority:
        #    (a) never-fetched threads first, (b) newly archived threads next, (c) stalest active threads last.
        fetched_count = 0
        if fetch_transcripts:
            candidate_ids = sorted(
                (
                    jid
                    for jid, rec in prev_registry.items()
                    if jid != captain_thread_id
                    and (not rec.get("transcript_sha256") or jid in disappeared_ids or jid in active_ids)
                ),
                key=lambda jid: (
                    bool(prev_registry[jid].get("transcript_sha256")),
                    jid not in disappeared_ids,
                    str(prev_registry[jid].get("last_transcript_fetch_at") or ""),
                    jid,
                ),
            )
            for jid in candidate_ids:
                if fetched_count >= max_transcript_fetches:
                    break
                try:
                    meta = capy_get_json(f"/threads/{jid}", token=token)
                    msgs = fetch_thread_messages(jid, token=token, max_pages=3, page_limit=30)
                except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
                    continue
                fetched_count += 1
                clean_msgs = redact_recursive(msgs)
                t_hash = hashlib.sha256(
                    json.dumps(clean_msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()
                atomic_write_json(
                    transcripts_dir / f"{jid}.json",
                    {"thread": redact_recursive(meta), "messages": clean_msgs, "fetched_at": now_iso},
                    redact=False,
                )
                rec = prev_registry[jid]
                title = str(meta.get("title") or rec.get("title") or "")
                issue_code = (
                    _extract_linear_issue_code(meta)
                    or extract_issue_code(title)
                    or rec.get("issue_code")
                )
                pr_num = rec.get("pr_number")
                for m in clean_msgs:
                    mtxt = str(m.get("text") or "")
                    if issue_code is None:
                        issue_code = extract_issue_code(mtxt)
                    if pr_num is None:
                        pr_num = extract_pr_number(mtxt)
                if issue_code:
                    issue_code = issue_code.upper()
                latest_msg_id = str(clean_msgs[0].get("id")) if clean_msgs and clean_msgs[0].get("id") else None
                archived_now = bool(meta.get("archived", rec.get("archived", False)))
                unified_fam = compute_zodiac_family_id(
                    issue_code=issue_code,
                    pr_number=pr_num,
                    jam_id=jid,
                    title=title or rec.get("title"),
                    repo=gh_repo,
                )
                rec.update(
                    {
                        "title": title or rec.get("title"),
                        "issue_code": issue_code,
                        "pr_number": pr_num,
                        "family_id": unified_fam,
                        "split": assign_family_split(unified_fam).value,
                        "status": str(meta.get("status") or rec.get("status") or "unknown"),
                        "archived": archived_now,
                        "archived_detected_at": rec.get("archived_detected_at") or (now_iso if archived_now else None),
                        "updated_at": meta.get("updatedAt") or rec.get("updated_at"),
                        "model_id": meta.get("lastModelId") or rec.get("model_id"),
                        "latest_message_id": latest_msg_id,
                        "transcript_sha256": t_hash,
                        "prereg_sha": extract_prereg_sha(clean_msgs) or rec.get("prereg_sha"),
                        "message_count_sampled": len(clean_msgs),
                        "last_transcript_fetch_at": now_iso,
                    }
                )
                ev = ThreadEvent(
                    jam_id=jid,
                    observed_at=now_iso,
                    status=rec["status"],
                    archived=bool(rec["archived"]),
                    model_id=rec.get("model_id"),
                    title=rec.get("title"),
                    issue_code=issue_code,
                    pr_number=pr_num,
                    latest_message_id=latest_msg_id,
                    transcript_sha256=t_hash,
                    source="archived_fetch" if rec["archived"] else "active_poll",
                    capture_complete=True,
                    polling_gap_s=polling_gap_s,
                )
                new_events.append(ev.model_dump(mode="json"))

        # 5. Join GitHub PRs via process-scoped GH_TOKEN (fail-closed!)
        prs_by_issue, prs_by_num, gh_ok = fetch_recent_prs_by_issue(
            repo=gh_repo, account=gh_account, per_page=100, pages=5
        )

        # 6. Build fail-closed OutcomeRecord snapshot (settled threads adjudicated via verifiable PR evidence)
        outcome_rows: list[dict[str, Any]] = []
        settled_adjudicated_count = 0
        for jid, rec in sorted(prev_registry.items()):
            if jid == captain_thread_id:
                continue
            # Ensure unified Zodiac family_id across all historical registry entries
            rec_issue = (rec.get("issue_code") or "").upper() or None
            unified_fam = compute_zodiac_family_id(
                issue_code=rec_issue,
                pr_number=rec.get("pr_number"),
                jam_id=jid,
                title=rec.get("title"),
                repo=gh_repo,
            )
            rec["family_id"] = unified_fam
            rec["split"] = assign_family_split(unified_fam).value

            model_id = rec.get("model_id")
            _, default_usage_scope, _ = classify_model_provenance(model_id)

            pr_info = None
            if rec.get("pr_number") in prs_by_num:
                pr_info = prs_by_num[rec["pr_number"]]
            elif rec_issue and rec_issue in prs_by_issue:
                pr_info = prs_by_issue[rec_issue]

            if not gh_ok:
                pr_state = "lookup_failed"
            elif pr_info is not None:
                pr_state = pr_info["pr_state"]
            else:
                pr_state = "none"

            archived = bool(rec.get("archived", False))
            settled = bool(archived and pr_state in ("merged", "closed_unmerged"))
            settled_at_str = None
            quiet_elapsed = False
            if settled:
                settled_at_str = (
                    (pr_info.get("merged_at") if pr_info else None)
                    or (pr_info.get("closed_at") if pr_info else None)
                    or rec.get("archived_detected_at")
                )
                dt = _parse_iso_utc(settled_at_str)
                if dt is not None:
                    quiet_elapsed = (now - dt).total_seconds() >= quiet_period_s

            intervention_ids = list(rec.get("intervention_ids") or [])
            if settled and quiet_elapsed and gh_ok and pr_info is not None:
                adj = adjudicate_settled_pr_outcome(
                    title=str(pr_info.get("title") or ""),
                    body=str(pr_info.get("body_excerpt") or ""),
                    pr_state=pr_state,
                )
                label = adj["label"]
                wall_type = adj["wall_type"]
                blind_verdict = adj["blind_verifier_verdict"]
                prereg_power_ok = bool(adj["preregistered_power_verified"])
                labeler = "phase2_pr_evidence_adjudicator"
                if label != OutcomeClass.UNKNOWN:
                    settled_adjudicated_count += 1
            else:
                label = OutcomeClass.UNKNOWN
                wall_type = WallType.CI_WAIT if rec.get("status") == "waiting" else WallType.UNKNOWN
                blind_verdict = "NONE"
                prereg_power_ok = False
                labeler = "phase2_unsettled_or_pending_quiet"

            if not settled or not quiet_elapsed:
                usage_scope = UsageScope.EXCLUDED_UNSETTLED
            elif intervention_ids:
                usage_scope = UsageScope.EXCLUDED_INTERVENED
            elif label == OutcomeClass.UNKNOWN and default_usage_scope == UsageScope.TRAIN_CANDIDATE:
                usage_scope = UsageScope.EVAL_ONLY
            else:
                usage_scope = default_usage_scope

            out_rec = OutcomeRecord(
                jam_id=jid,
                family_id=rec["family_id"],
                split=rec["split"],
                label=label,
                wall_type=wall_type,
                usage_scope=usage_scope,
                model_id=model_id,
                generation="gen0-base" if (model_id or "").startswith("thinkingmachines/inkling-2-small") else "incumbent",
                settled=settled,
                settled_at=settled_at_str if settled else None,
                quiet_period_elapsed=quiet_elapsed,
                pr_number=pr_info["number"] if pr_info else rec.get("pr_number"),
                pr_state=pr_state,
                head_sha=pr_info.get("head_sha") if pr_info else None,
                prereg_sha=rec.get("prereg_sha"),
                blind_verifier_verdict=blind_verdict,
                preregistered_power_verified=prereg_power_ok,
                intervention_ids=intervention_ids,
                evidence_refs=[f"capy:{jid}"] + ([f"gh:{gh_repo}#{pr_info['number']}"] if pr_info else []),
                labeler=labeler,
            )
            outcome_rows.append(out_rec.model_dump(mode="json"))

        # Append events durably and atomically publish registry + outcomes + manifest
        if new_events:
            with events_path.open("a", encoding="utf-8") as ef:
                for ev_row in new_events:
                    ef.write(json.dumps(redact_recursive(ev_row), sort_keys=True, ensure_ascii=False) + "\n")
                ef.flush()

        reg_sha = atomic_write_json(
            registry_path,
            {
                "schema_version": 1,
                "project_id": project_id,
                "captain_thread_id": captain_thread_id,
                "last_poll_utc": now_iso,
                "last_poll_epoch_s": now_epoch,
                "polling_gap_s": polling_gap_s,
                "github_join_ok": gh_ok,
                "thread_count": len(prev_registry),
                "active_count": len(active_ids),
                "threads": prev_registry,
            },
        )
        outcomes_sha = atomic_write_jsonl(outcomes_path, outcome_rows)
        manifest = {
            "schema_version": 1,
            "published_at_utc": now_iso,
            "store_dir": str(root),
            "registry_path": str(registry_path),
            "registry_sha256": reg_sha,
            "outcomes_path": str(outcomes_path),
            "outcomes_sha256": outcomes_sha,
            "events_path": str(events_path),
            "active_threads_seen": len(active_ids),
            "total_threads_registered": len(prev_registry),
            "transcripts_total_cached": sum(
                1 for jid, rec in prev_registry.items() if jid != captain_thread_id and rec.get("transcript_sha256")
            ),
            "transcripts_fetched_this_cycle": fetched_count,
            "settled_outcomes_adjudicated": settled_adjudicated_count,
            "github_join_ok": gh_ok,
            "polling_gap_s": round(polling_gap_s, 2),
        }
        atomic_write_json(manifest_path, manifest)
        return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-only Capy jam_id registry + event-sourced harvester.")
    p.add_argument("--store-dir", type=Path, default=DEFAULT_RSI_STORE_DIR)
    p.add_argument("--project-id", default=DEFAULT_PROJECT_ID)
    p.add_argument("--captain-thread-id", default=DEFAULT_CAPTAIN_THREAD_ID)
    p.add_argument("--token-path", type=Path, default=None)
    p.add_argument("--gh-repo", default=DEFAULT_GH_REPO)
    p.add_argument("--gh-account", default="anaclumos")
    p.add_argument("--max-transcript-fetches", type=int, default=20)
    p.add_argument("--no-transcripts", action="store_true")
    p.add_argument("--interval-s", type=int, default=0, help="0 = single cycle (--once); >0 = poll loop.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    while True:
        manifest = harvest_once(
            store_dir=args.store_dir,
            project_id=args.project_id,
            captain_thread_id=args.captain_thread_id,
            token_path=args.token_path,
            gh_repo=args.gh_repo,
            gh_account=args.gh_account,
            fetch_transcripts=not args.no_transcripts,
            max_transcript_fetches=args.max_transcript_fetches,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        if args.interval_s <= 0:
            return 0
        time.sleep(args.interval_s)


if __name__ == "__main__":
    raise SystemExit(main())
