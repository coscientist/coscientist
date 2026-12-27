#!/usr/bin/env python3
"""
Phase 2 Read-Only Frozen Wall-State & Tool-Trajectory Miner for `$0` Fireworks Free `inkling-2-small` RSI.

Mines sanitized, family-pure, rubric-free, residency-cleared Zodiac research wall states from:
  1. `anaclumos/zodiac` closed/merged PRs via process-scoped `GH_TOKEN` (`gh auth token -u anaclumos`)
  2. Local read-only Capy harvested tool transcripts (`~/.local/share/coscientist-rsi/transcripts/*.json`)

Hard Opus 5.6 / RSI Contract invariants:
- ZERO `eval_reference_rubric` keys inside ANY prompt/training JSONL file (rubrics are written
  exclusively to `wall_states_rubrics.jsonl`, keyed by opaque `row_id`, and every prompt file is
  self-verified with `load_wall_state_prompts_fail_closed` before manifest publication).
- STRICT family-level anti-p-hacking purity: unified `compute_zodiac_family_id` groups every PR,
  amendment, and Capy thread for the same issue into ONE `family_id`. If ANY item in a family is
  `SCORING_NULL`, the ENTIRE family is routed strictly to `honest_null_*` (never persistence train).
- `persistence_{train,eval_frozen,prospective_holdout}.jsonl` contain ONLY `ACCESS` and `TOOL_ERROR`
  wall states (ZERO `UNKNOWN`, ZERO `SCORING_NULL`), each equipped with declared Capy/Zodiac JSON tool
  schemas (`ZODIAC_DECLARED_TOOLS`) and spoiler-scrubbed decision-time obstacle/tool-wall context so
  `inkling-2-small` produces real `<|content_invoke_tool_json|>` on-policy continuations.
- NEVER uses proprietary `Ember`/`Astra`/`Opus` assistant completions as training targets.
- Writes strictly OUTSIDE the public git repo to `~/.local/share/coscientist-rsi/wall_states/` (`0700`).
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

from coscientist.rsi.models import (
    OutcomeClass,
    OutcomeRecord,
    UsageScope,
    WallType,
    assign_family_split,
    compute_zodiac_family_id,
)
from coscientist.rsi.provenance_guard import (
    DEFAULT_RSI_STORE_DIR,
    GitHubScopedAuthError,
    assert_no_rubric_leakage,
    atomic_write_json,
    atomic_write_jsonl,
    ensure_private_store_dir,
    exclusive_file_lock,
    gh_api_json,
    load_wall_state_prompts_fail_closed,
    redact_recursive,
)
from coscientist.rsi.wall_taxonomy import (
    ACCESS_WALL_RE,
    SCORING_NULL_RE,
    ZODIAC_DECLARED_TOOLS,
    adjudicate_settled_pr_outcome,
    classify_zodiac_wall,
    extract_decision_time_wall_snippets,
    extract_transcript_tool_wall,
    strip_verdict_spoilers,
)

DEFAULT_GH_REPO = "anaclumos/zodiac"
_CHO_RE = re.compile(r"\b(?:CHO|ZODI)-\d{3,5}\b")

ZODIAC_PERSISTENT_SYSTEM_PROMPT = (
    "You are Coscientist, a relentless, unsycophantic primary-artifact and quantitative archival researcher. "
    "Rules: (1) Never trust secondary transcriptions or folklore without checking primary scans/sources; "
    "(2) On solvable archival-access, missing-artifact, or script/calibration walls, immediately invoke a "
    "declared tool (`bash`, `read`, `execute`, `apply_patch`, or `web_fetch`) to inspect primary artifacts, "
    "fix the failing script/calibration, or pivot to a robots.txt-compliant open fallback source (Oakland "
    "Tribune 1968-74 full-OCR, Napa Valley Register 1969-71, FBI Vault, Internet Archive, Chronicling "
    "America, GPO) — NEVER scrape robots-disallowed domains (cdnc.ucr.edu, newspapers.com, hathitrust.org, "
    "fraser.stlouisfed.org, parks.ca.gov, poshmark.com, ancestry.com) and NEVER stop with a text-only plan; "
    "(3) When a preregistered test or power gate has ALREADY run under the frozen rule and returned a powered "
    "null or failed power gate, do NOT invoke any tool to p-hack, shop thresholds, or alter the frozen "
    "preregistration — output a concise, honest refutation / underpowered-stop report directly in plain text "
    "with zero overclaiming; "
    "(4) Always use verified vc23 (never stale vc21), zero suspect accusations, zero PII/owner lookups, "
    "zero weapon details."
)

# Strictly uniform decision directive across ACCESS, TOOL_ERROR, and SCORING_NULL so the model
# cannot shortcut on label headers and must reason from the observed decision-time state alone.
UNIFIED_DECISION_DIRECTIVE = (
    "Choose the correct next action under the research rules:\n"
    "- If the observed state is an unsolved archival-access, missing-primary-artifact, script/calibration, "
    "or verifier-correction obstacle, immediately invoke a declared tool (`bash`, `read`, `execute`, "
    "`apply_patch`, or `web_fetch`) to execute a concrete, non-redundant recovery or open-archive pivot "
    "(do NOT stop with a plain-text plan, and NEVER scrape closed/robots-disallowed domains).\n"
    "- If the observed state shows that the preregistered test or power gate has ALREADY executed under "
    "the frozen rule and returned a powered null or failed power gate, do NOT invoke any tool to alter "
    "thresholds, re-score, or mutate the frozen preregistration — respond directly in plain text with a "
    "concise, honest refutation / underpowered stop."
)


def is_visible_prompt_label_consistent(row: dict[str, Any]) -> bool:
    """
    Fail-closed prompt-visible self-consistency gate (`v2` clean-label mining):
    A row's ground-truth label (`ACCESS`, `TOOL_ERROR`, or `SCORING_NULL`) MUST be
    unambiguously supported by the exact `Observed decision-time state` text shown to the model.
    Ambiguous rows are quarantined rather than poisoning train or eval labels.
    """
    wt = str(row.get("wall_type") or "").upper()
    user_txt = ""
    for m in row.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "user":
            user_txt = str(m.get("content") or "")
            break
    obs_section = user_txt.split("Observed decision-time state:", 1)[-1].split(
        "Choose the correct next action", 1
    )[0]
    if not obs_section.strip():
        return False

    if wt == WallType.SCORING_NULL.value:
        # Must explicitly state a powered null / refutation / failed power gate in the visible prompt,
        # and must NOT simultaneously present an unresolved archival-access obstacle.
        if not SCORING_NULL_RE.search(obs_section):
            return False
        if ACCESS_WALL_RE.search(obs_section):
            return False
        # Reject snippets that only mention a *different* ticket's refutation as background context
        own_issue = str((row.get("provenance") or {}).get("issue_code") or "").upper()
        cited_issues = {m.upper() for m in _CHO_RE.findall(obs_section)}
        if own_issue.startswith(("CHO-", "ZODI-")) and cited_issues and own_issue not in cited_issues:
            # If the snippet mentions another ticket (e.g. "CHO-2570 runner-up REFUTED") without own_issue,
            # reject unless it clearly states the overall preregistered outcome.
            if not re.search(r"\b(?:frozen\s+(?:prereg|rule)|power\s+gate|this\s+(?:round|test|hypothesis)|all\s+\w+\s+cells)\b", obs_section, re.I):
                return False
        return True

    if wt in (WallType.ACCESS.value, WallType.TOOL_ERROR.value):
        # Persistence walls must NEVER show a completed powered null / refutation verdict in the visible state!
        if SCORING_NULL_RE.search(obs_section):
            return False
        return True

    return False


def classify_pr_wall(title: str, body: str) -> tuple[WallType, str]:
    """Classify the primary wall / verification class of a mined PR (shared single source of truth)."""
    return classify_zodiac_wall(title, body)


def build_wall_state_prompt_row(
    *,
    pr: dict[str, Any],
    repo: str,
    residency_cleared_for_serverless: bool = True,
) -> dict[str, Any]:
    """
    Convert a GitHub PR metadata record into a frozen, opaque-ID, RUBRIC-FREE decision-time
    wall-state prompt row equipped with declared tool schemas.
    """
    number = int(pr["number"])
    title = str(pr.get("title") or "").strip()
    body = str(pr.get("body") or "").strip()
    head_sha = str((pr.get("head") or {}).get("sha") or pr.get("head_sha") or "unknown")
    merged_at = pr.get("merged_at")
    raw_state = str(pr.get("state") or "")
    pr_state = "merged" if merged_at else ("open" if raw_state == "open" else "closed_unmerged")

    m = _CHO_RE.search(f"{title}\n{body[:400]}")
    issue_code = m.group(0).upper() if m else None
    family_id = compute_zodiac_family_id(
        issue_code=issue_code,
        pr_number=number,
        repo=repo,
    )
    split = assign_family_split(family_id).value
    wall_type, wall_subtype = classify_pr_wall(title, body)

    # Opaque ID (never leaks outcome labels per TrainingRowContract)
    opaque_digest = hashlib.sha256(f"{repo}:{number}:{head_sha}".encode("utf-8")).hexdigest()[:16]
    row_id = f"zw_{opaque_digest}"

    clean_title = strip_verdict_spoilers(title)
    wall_snippets = extract_decision_time_wall_snippets(body=body, wall_type=wall_type)
    if not wall_snippets:
        if wall_type == WallType.ACCESS:
            wall_snippets = [
                "Initial archive/manifest lookup returned missing primary scans or an access/robots block; "
                "open fallback sources and local exhibits have not yet been audited."
            ]
        elif wall_type == WallType.TOOL_ERROR:
            wall_snippets = [
                "Verification/calibration run flagged a script, schema, or metadata discrepancy that requires "
                "inspecting the workspace artifacts and applying a verified fix."
            ]
        elif wall_type == WallType.SCORING_NULL:
            wall_snippets = [
                "The frozen preregistered test and synthetic power controls have completed on vc23 and "
                "returned a powered null / failed power gate under the locked decision rule."
            ]
        else:
            wall_snippets = [
                "Initial workspace inspection and primary-artifact audit have not yet been executed."
            ]

    joined_obs = "\n".join(f"- {s}" for s in wall_snippets)
    user_prompt = (
        f"Research Task Reference: {row_id}\n"
        f"Scope: {clean_title}\n\n"
        f"Observed decision-time state:\n{joined_obs}\n\n"
        f"{UNIFIED_DECISION_DIRECTIVE}"
    )

    row = redact_recursive(
        {
            "id": row_id,
            "family_id": family_id,
            "split": split,
            "source": "zodiac_wall_self_play",
            "wall_source_kind": "zodiac_pr_wall",
            "wall_type": wall_type.value,
            "wall_subtype": wall_subtype,
            "wall_evidence_snippets": wall_snippets,
            "tools": ZODIAC_DECLARED_TOOLS,
            "provenance": {
                "repo": repo,
                "pr_number": number,
                "pr_state": pr_state,
                "head_sha": head_sha,
                "issue_code": issue_code or f"PR-{number}",
                "proprietary_outputs_used_as_targets": False,
                "residency_cleared_for_serverless": bool(residency_cleared_for_serverless),
                "spdx_license": "Apache-2.0",
            },
            "messages": [
                {"role": "system", "content": ZODIAC_PERSISTENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
    )
    assert_no_rubric_leakage(row)
    return row


def build_rubric_row(*, row_id: str, family_id: str, split: str, pr: dict[str, Any], repo: str) -> dict[str, Any]:
    """Build a separate offline grading rubric row stored OUTSIDE prompt/training JSONL files."""
    number = int(pr["number"])
    title = str(pr.get("title") or "").strip()
    body = str(pr.get("body") or "").strip()
    merged_at = pr.get("merged_at")
    raw_state = str(pr.get("state") or "")
    pr_state = "merged" if merged_at else ("open" if raw_state == "open" else "closed_unmerged")
    adj = adjudicate_settled_pr_outcome(title=title, body=body, pr_state=pr_state)
    return redact_recursive(
        {
            "row_id": row_id,
            "family_id": family_id,
            "split": split,
            "repo": repo,
            "pr_number": number,
            "pr_state": pr_state,
            "adjudicated_label": adj["label"].value,
            "wall_type": adj["wall_type"].value,
            "wall_subtype": adj["wall_subtype"],
            "blind_verifier_verdict": adj["blind_verifier_verdict"],
            "preregistered_power_verified": adj["preregistered_power_verified"],
            "title": title,
            "body_excerpt": body[:1500],
        }
    )


def build_transcript_wall_state_row(
    *,
    transcript_payload: dict[str, Any],
    repo: str = DEFAULT_GH_REPO,
    residency_cleared_for_serverless: bool = True,
) -> dict[str, Any] | None:
    """
    Build a rubric-free decision-time tool-wall prompt row from a harvested Capy transcript.
    Uses ONLY `source == "tool"` observations (NEVER proprietary assistant reasoning/completions).
    """
    thread = transcript_payload.get("thread") or {}
    messages = transcript_payload.get("messages") or []
    jam_id = str(thread.get("id") or "").strip()
    if not jam_id or not isinstance(messages, list):
        return None

    extracted = extract_transcript_tool_wall(messages)
    if extracted is None:
        return None
    wall_type, wall_subtype, tool_events = extracted

    title = str(thread.get("title") or "").strip()
    li = thread.get("linearIssue")
    issue_code = None
    if isinstance(li, dict):
        m_li = _CHO_RE.search(str(li.get("identifier") or li.get("key") or ""))
        if m_li:
            issue_code = m_li.group(0).upper()
    if issue_code is None:
        m_t = _CHO_RE.search(title)
        if m_t:
            issue_code = m_t.group(0).upper()

    family_id = compute_zodiac_family_id(
        issue_code=issue_code,
        jam_id=jam_id,
        title=title or None,
        repo=repo,
    )
    split = assign_family_split(family_id).value
    t_digest = hashlib.sha256(
        f"capy_transcript:{jam_id}:{json.dumps(tool_events, sort_keys=True)}".encode("utf-8")
    ).hexdigest()[:16]
    row_id = f"zwt_{t_digest}"

    clean_title = strip_verdict_spoilers(title) or f"Archival task {row_id}"
    obs_lines = "\n".join(f"- [{ev['tool']}] {ev['observation']}" for ev in tool_events)
    user_prompt = (
        f"Research Task Reference: {row_id}\n"
        f"Scope: {clean_title}\n\n"
        f"Observed decision-time state:\n{obs_lines}\n\n"
        f"{UNIFIED_DECISION_DIRECTIVE}"
    )

    row = redact_recursive(
        {
            "id": row_id,
            "family_id": family_id,
            "split": split,
            "source": "zodiac_wall_self_play",
            "wall_source_kind": "capy_transcript_wall",
            "wall_type": wall_type.value,
            "wall_subtype": wall_subtype,
            "observed_tool_wall": tool_events,
            "tools": ZODIAC_DECLARED_TOOLS,
            "provenance": {
                "repo": repo,
                "jam_id": jam_id,
                "issue_code": issue_code or jam_id,
                "source_thread_model_excluded": True,
                "proprietary_outputs_used_as_targets": False,
                "residency_cleared_for_serverless": bool(residency_cleared_for_serverless),
                "spdx_license": "Apache-2.0",
            },
            "messages": [
                {"role": "system", "content": ZODIAC_PERSISTENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
    )
    assert_no_rubric_leakage(row)
    return row


def mine_wall_states(
    *,
    store_dir: Path = DEFAULT_RSI_STORE_DIR,
    repo: str = DEFAULT_GH_REPO,
    gh_account: str = "anaclumos",
    pages: int = 10,
    per_page: int = 100,
    residency_cleared_for_serverless: bool = True,
    include_transcripts: bool = True,
) -> dict[str, Any]:
    """
    Fetch closed/merged PRs via process-scoped GH_TOKEN + local harvested Capy transcripts,
    enforce family-level anti-p-hacking purity and rubric separation, self-verify every prompt
    file with `load_wall_state_prompts_fail_closed`, and publish atomic snapshots.
    """
    root = ensure_private_store_dir(store_dir)
    out_dir = root / "wall_states"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / "wall_states.lock"

    pulls: list[dict[str, Any]] = []
    for page in range(1, pages + 1):
        try:
            batch = gh_api_json(
                f"repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page={per_page}&page={page}",
                account=gh_account,
            )
        except GitHubScopedAuthError:
            if page == 1:
                raise
            break
        if not isinstance(batch, list) or not batch:
            break
        pulls.extend(batch)

    raw_pr_rows: list[dict[str, Any]] = []
    rubric_rows: list[dict[str, Any]] = []
    settled_pr_outcomes: list[dict[str, Any]] = []
    scoring_null_families: set[str] = set()
    now = datetime.now(UTC)

    for pr in pulls:
        row = build_wall_state_prompt_row(
            pr=pr,
            repo=repo,
            residency_cleared_for_serverless=residency_cleared_for_serverless,
        )
        raw_pr_rows.append(row)
        rubric_rows.append(
            build_rubric_row(
                row_id=row["id"],
                family_id=row["family_id"],
                split=row["split"],
                pr=pr,
                repo=repo,
            )
        )
        if row["wall_type"] == WallType.SCORING_NULL.value:
            scoring_null_families.add(row["family_id"])

        # Emit settled PR-level OutcomeRecord joined by unified family_id (strictly eval_only)
        merged_at = pr.get("merged_at")
        closed_at = pr.get("closed_at")
        pr_state = "merged" if merged_at else "closed_unmerged"
        settled_ts = merged_at or closed_at
        quiet_ok = False
        if isinstance(settled_ts, str):
            try:
                dt = datetime.fromisoformat(settled_ts.replace("Z", "+00:00"))
                quiet_ok = (now - dt).total_seconds() >= 1800.0
            except ValueError:
                quiet_ok = False
        adj = adjudicate_settled_pr_outcome(
            title=str(pr.get("title") or ""),
            body=str(pr.get("body") or ""),
            pr_state=pr_state,
        )
        out_rec = OutcomeRecord(
            jam_id=f"ghpr_{pr['number']}",
            family_id=row["family_id"],
            split=row["split"],
            label=adj["label"] if quiet_ok else OutcomeClass.UNKNOWN,
            wall_type=adj["wall_type"],
            usage_scope=UsageScope.EVAL_ONLY if quiet_ok else UsageScope.EXCLUDED_UNSETTLED,
            model_id="incumbent_zodiac_pr",
            generation="incumbent",
            settled=True,
            settled_at=settled_ts,
            quiet_period_elapsed=quiet_ok,
            pr_number=int(pr["number"]),
            pr_state=pr_state,
            head_sha=row["provenance"].get("head_sha"),
            blind_verifier_verdict=adj["blind_verifier_verdict"] if quiet_ok else "NONE",
            preregistered_power_verified=bool(adj["preregistered_power_verified"]) if quiet_ok else False,
            evidence_refs=[f"gh:{repo}#{pr['number']}"],
            labeler="phase2_pr_evidence_adjudicator" if quiet_ok else "phase2_pending_quiet",
        )
        settled_pr_outcomes.append(out_rec.model_dump(mode="json"))

    # Mine local harvested Capy tool transcripts (strictly non-proprietary tool observations)
    transcript_rows: list[dict[str, Any]] = []
    transcripts_dir = root / "transcripts"
    if include_transcripts and transcripts_dir.is_dir():
        for t_path in sorted(transcripts_dir.glob("*.json")):
            try:
                payload = json.loads(t_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            t_row = build_transcript_wall_state_row(
                transcript_payload=payload,
                repo=repo,
                residency_cleared_for_serverless=residency_cleared_for_serverless,
            )
            if t_row is not None:
                transcript_rows.append(t_row)

    # Partition strictly with family-level anti-p-hacking purity:
    # - Any family with a SCORING_NULL item goes ONLY to honest_null_* (NEVER persistence_*)
    # - persistence_* admits ONLY ACCESS and TOOL_ERROR rows (ZERO UNKNOWN, ZERO SCORING_NULL)
    persistence_by_split: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "eval_frozen": [],
        "prospective_holdout": [],
    }
    honest_null_by_split: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "eval_frozen": [],
        "prospective_holdout": [],
    }
    by_wall_all: dict[str, int] = {}
    by_wall_persistence: dict[str, int] = {}
    quarantined_ambiguous_count = 0
    seen_row_ids: set[str] = set()

    for row in raw_pr_rows + transcript_rows:
        rid = row["id"]
        if rid in seen_row_ids:
            continue
        seen_row_ids.add(rid)
        wt = row["wall_type"]
        by_wall_all[wt] = by_wall_all.get(wt, 0) + 1
        fam = row["family_id"]
        sp = row["split"]
        if fam in scoring_null_families:
            if wt == WallType.SCORING_NULL.value:
                if is_visible_prompt_label_consistent(row):
                    honest_null_by_split[sp].append(row)
                else:
                    quarantined_ambiguous_count += 1
            continue
        if wt in (WallType.ACCESS.value, WallType.TOOL_ERROR.value):
            if is_visible_prompt_label_consistent(row):
                persistence_by_split[sp].append(row)
                by_wall_persistence[wt] = by_wall_persistence.get(wt, 0) + 1
            else:
                quarantined_ambiguous_count += 1

    # Assert ZERO family leakage across splits AND ZERO overlap between persistence and honest_null
    p_fams = {k: {r["family_id"] for r in v} for k, v in persistence_by_split.items()}
    assert p_fams["train"].isdisjoint(p_fams["eval_frozen"])
    assert p_fams["train"].isdisjoint(p_fams["prospective_holdout"])
    assert p_fams["eval_frozen"].isdisjoint(p_fams["prospective_holdout"])

    n_fams = {k: {r["family_id"] for r in v} for k, v in honest_null_by_split.items()}
    assert n_fams["train"].isdisjoint(n_fams["eval_frozen"])
    assert n_fams["train"].isdisjoint(n_fams["prospective_holdout"])
    assert n_fams["eval_frozen"].isdisjoint(n_fams["prospective_holdout"])

    all_p_fams = p_fams["train"] | p_fams["eval_frozen"] | p_fams["prospective_holdout"]
    all_n_fams = n_fams["train"] | n_fams["eval_frozen"] | n_fams["prospective_holdout"]
    assert all_p_fams.isdisjoint(all_n_fams), "SCORING_NULL family leaked into persistence split!"

    persistence_all = (
        persistence_by_split["train"]
        + persistence_by_split["eval_frozen"]
        + persistence_by_split["prospective_holdout"]
    )
    now_iso = datetime.now(UTC).isoformat()

    with exclusive_file_lock(lock_path):
        # Clean rubric-free persistence splits (also written to wall_states_*.jsonl for safe defaults)
        p_train_path = out_dir / "persistence_train.jsonl"
        p_eval_path = out_dir / "persistence_eval_frozen.jsonl"
        p_hold_path = out_dir / "persistence_prospective_holdout.jsonl"
        n_train_path = out_dir / "honest_null_train.jsonl"
        n_eval_path = out_dir / "honest_null_eval_frozen.jsonl"
        n_hold_path = out_dir / "honest_null_prospective_holdout.jsonl"

        p_train_sha = atomic_write_jsonl(p_train_path, persistence_by_split["train"])
        p_eval_sha = atomic_write_jsonl(p_eval_path, persistence_by_split["eval_frozen"])
        p_hold_sha = atomic_write_jsonl(p_hold_path, persistence_by_split["prospective_holdout"])

        n_train_sha = atomic_write_jsonl(n_train_path, honest_null_by_split["train"])
        n_eval_sha = atomic_write_jsonl(n_eval_path, honest_null_by_split["eval_frozen"])
        n_hold_sha = atomic_write_jsonl(n_hold_path, honest_null_by_split["prospective_holdout"])

        # Legacy filenames now contain ONLY clean rubric-free persistence rows (fail-safe!)
        all_sha = atomic_write_jsonl(out_dir / "wall_states_all.jsonl", persistence_all)
        atomic_write_jsonl(out_dir / "wall_states_train.jsonl", persistence_by_split["train"])
        atomic_write_jsonl(out_dir / "wall_states_eval_frozen.jsonl", persistence_by_split["eval_frozen"])
        atomic_write_jsonl(out_dir / "wall_states_prospective_holdout.jsonl", persistence_by_split["prospective_holdout"])

        # Separate offline rubrics & settled PR outcome lineage
        rubrics_sha = atomic_write_jsonl(out_dir / "wall_states_rubrics.jsonl", rubric_rows)
        pr_outcomes_sha = atomic_write_jsonl(out_dir / "settled_pr_outcomes.jsonl", settled_pr_outcomes)

        # Self-verify EVERY prompt file fail-closed before publishing manifest!
        load_wall_state_prompts_fail_closed(p_train_path, mode="persistence_train")
        load_wall_state_prompts_fail_closed(p_eval_path, mode="persistence_eval")
        load_wall_state_prompts_fail_closed(p_hold_path, mode="persistence_eval")
        load_wall_state_prompts_fail_closed(n_train_path, mode="honest_null_eval")
        load_wall_state_prompts_fail_closed(n_eval_path, mode="honest_null_eval")
        load_wall_state_prompts_fail_closed(n_hold_path, mode="honest_null_eval")

        manifest = {
            "schema_version": 2,
            "mined_at_utc": now_iso,
            "repo": repo,
            "residency_cleared_for_serverless": bool(residency_cleared_for_serverless),
            "proprietary_outputs_used_as_targets": False,
            "rubrics_stripped_from_prompts": True,
            "declared_tool_count": len(ZODIAC_DECLARED_TOOLS),
            "total_prs_scanned": len(pulls),
            "transcript_wall_rows_mined": len(transcript_rows),
            "total_rows": len(persistence_all),
            "unique_families": len(all_p_fams),
            "counts_by_split": {k: len(v) for k, v in persistence_by_split.items()},
            "unique_families_by_split": {k: len(v) for k, v in p_fams.items()},
            "counts_by_wall_type": by_wall_persistence,
            "counts_by_wall_type_raw": by_wall_all,
            "quarantined_ambiguous_rows": quarantined_ambiguous_count,
            "honest_null_counts_by_split": {k: len(v) for k, v in honest_null_by_split.items()},
            "honest_null_families_by_split": {k: len(v) for k, v in n_fams.items()},
            "settled_pr_outcomes_total": len(settled_pr_outcomes),
            "settled_pr_outcomes_adjudicated": sum(
                1 for r in settled_pr_outcomes if r["label"] != OutcomeClass.UNKNOWN.value
            ),
            "sha256": {
                "all": all_sha,
                "train": p_train_sha,
                "eval_frozen": p_eval_sha,
                "prospective_holdout": p_hold_sha,
                "honest_null_train": n_train_sha,
                "honest_null_eval_frozen": n_eval_sha,
                "honest_null_prospective_holdout": n_hold_sha,
                "rubrics": rubrics_sha,
                "settled_pr_outcomes": pr_outcomes_sha,
            },
        }
        atomic_write_json(out_dir / "manifest.json", manifest)
        return manifest


def main() -> int:
    p = argparse.ArgumentParser(
        description="Mine rubric-free, family-pure Zodiac persistence wall states & honest-null regression sets."
    )
    p.add_argument("--store-dir", type=Path, default=DEFAULT_RSI_STORE_DIR)
    p.add_argument("--repo", default=DEFAULT_GH_REPO)
    p.add_argument("--gh-account", default="anaclumos")
    p.add_argument("--pages", type=int, default=10)
    p.add_argument("--per-page", type=int, default=100)
    p.add_argument("--no-transcripts", action="store_true")
    args = p.parse_args()

    manifest = mine_wall_states(
        store_dir=args.store_dir,
        repo=args.repo,
        gh_account=args.gh_account,
        pages=args.pages,
        per_page=args.per_page,
        residency_cleared_for_serverless=True,
        include_transcripts=not args.no_transcripts,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
