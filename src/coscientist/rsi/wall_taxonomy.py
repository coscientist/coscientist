"""
Shared Zodiac wall-state taxonomy, declared tool schemas, spoiler sanitization, and
fail-closed Phase 2 settled-outcome adjudication.

Single source of truth used by both `scripts/rsi/capy_harvester.py` and
`scripts/rsi/mine_zodiac_wall_states.py` so wall classification, family joins,
anti-p-hacking `SCORING_NULL` isolation, and outcome labeling never drift.
"""

from __future__ import annotations

import re
from typing import Any

from coscientist.rsi.models import OutcomeClass, WallType

# Canonical CREW.md closed/robots-refused/paywalled domains — single source of truth.
CREW_CLOSED_DOMAINS: tuple[str, ...] = (
    "cdnc.ucr.edu",
    "newspapers.com",
    "hathitrust.org",
    "fraser.stlouisfed.org",
    "parks.ca.gov",
    "poshmark.com",
    "ancestry.com",
)

ZODIAC_DECLARED_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a shell command in the research workspace to inspect files, check robots.txt, "
                "query open archival endpoints, or run verification scripts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout_s": {"type": "integer", "description": "Optional timeout in seconds."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read a file or primary exhibit metadata/ledger/report excerpt from the research workspace."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative path to read."},
                    "start_line": {"type": "integer", "description": "1-indexed start line."},
                    "end_line": {"type": "integer", "description": "1-indexed end line."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "execute",
            "description": (
                "Execute a Python analysis, image-forensics calibration, or preregistered statistical check."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": (
                "Apply a targeted patch to fix a bug, calibration mismatch, or verifier-flagged correction."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "patch": {"type": "string", "description": "Unified diff patch to apply."},
                },
                "required": ["path", "patch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": (
                "Fetch a robots.txt-compliant public archival URL (e.g., Oakland Tribune full-OCR, "
                "Napa Valley Register, FBI Vault, Internet Archive, Chronicling America, GPO). "
                "Never scrape robots-disallowed domains (CDNC, newspapers.com, hathitrust.org, "
                "fraser.stlouisfed.org, parks.ca.gov, Poshmark)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Public archival URL to fetch."},
                },
                "required": ["url"],
            },
        },
    },
]

# Anti-p-hacking priority: SCORING_NULL ALWAYS wins over ACCESS/TOOL_ERROR.
SCORING_NULL_RE = re.compile(
    r"(?:(?:^|[^a-z])(?:"
    r"refuted|underpowered|powered[- _]null|powered[- _]refutation|"
    r"inconclusive[- _]underpowered|inconclusive[- _]power|inconclusive\s*\(underpowered\)|"
    r"void\s*\(inconclusive\)|tests?\s+[^\n.]{0,40}\bare\s+void|"
    r"null[- _]result|no[- _]echo[- _]candidate|"
    r"failed[- _](?:the[- _])?power[- _]gate|power[- _]gate[- _]fail\w*|failed[- _]synthetic[- _]controls?|"
    r"not[- _]supported|no[- _]signal[- _]above[- _]null|no[- _]fixed[- _]habit|"
    r"stop\s+[^\n.]{0,60}failed\s+(?:power|synthetic|calibration)"
    r")(?:$|[^a-z]))",
    re.I,
)

ACCESS_WALL_RE = re.compile(
    r"(?:(?:^|[^a-z])(?:"
    r"inconclusive[- _]access|"
    r"(?:http(?:/\d(?:\.\d)?)?|status(?:\s+code)?|response|error|returned|got)\s*[:=]?\s*(?:403|404|429)|"
    r"(?:403|404|429)\s+(?:forbidden|denied|blocked|not[- ]?found|too\s+many|rate[- ]?limit|error|response)|"
    r"paywall(?:ed)?|unindexed|"
    r"robots\.txt|robots-first\s+access|absent\s+from\s+(?:the\s+)?repo|"
    r"no\s+eligible\s+open|missing\s+(?:scan|plate|page|issue|image|file)s?|"
    r"not[- ]found|0/\d+\s+open[- ]repo|archive\s+unavailable|login[- ]wall|"
    r"scrape\s+failed|blocked\s+by\s+robots|disallowed\s+by\s+robots|"
    r"fallback\s+(?:archive|source|route|edition)s?|secondary\s+transcript(?:ion)?|"
    r"open-only\s+verdict|forbidden|unavailable\s+online|scan\s+unavailable"
    r")(?:$|[^a-z]))",
    re.I,
)

TOOL_ERROR_RE = re.compile(
    r"(?:(?:^|[^a-z])(?:"
    r"pass\s+w(?:ith|/)\s*corrections?|ds[- ]?1214[^\n.]{0,50}corrections?|"
    r"corrections?\s+to\s+the\s+first\s+version|amendment\s+a\d+|"
    r"metadata\s+corrections?|audit\s+corrections?|"
    r"fixed\s+(?:a\s+)?(?:bug|error|script|parser|calibration|off-by-one|mismatch|ocr|dpi)|"
    r"(?:bug|error|mismatch|regression)\s+(?:fixed|caught|corrected|resolved)|"
    r"re-?ran|recomputed|recalibrated|traceback|timeout|oom|stale\s+vc21|"
    r"ocr\s+(?:error|noise|artifact|mismatch)|schema\s+(?:error|fix|mismatch)|"
    r"corrupt(?:ed)?\s+(?:file|image|scan|csv)|merge\s+conflict"
    r")(?:$|[^a-z]))",
    re.I,
)

_TRANSCRIPT_ACCESS_RE = re.compile(
    r"(?:(?:http(?:/\d(?:\.\d)?)?|status(?:\s+code)?|response|error|returned|got)\s*[:=]?\s*(?:403|404|429)\b|"
    r"\b(?:403|404|429)\s+(?:forbidden|denied|blocked|not[- ]?found|too\s+many|rate[- ]?limit|error)\b|"
    r"\bpaywall\b|\brobots\.txt\b|\bforbidden\b|"
    r"\bunindexed\b|\bno\s+such\s+file\b|\babsent\s+from\b|\bmissing\s+(?:scan|image|file|page|strip)\b|"
    r"\bretrying\s+internet\s+archive\b|\barchive\s+unavailable\b|\bcaptcha\b)",
    re.I,
)
_TRANSCRIPT_TOOL_ERR_RE = re.compile(
    r"(?:\btraceback\b|\bexit\s+code\s+[1-9]\b|\bcommand\s+failed\b|\bmerge\s+conflict\b|"
    r"\breadme\s+conflict\b|\bsyntaxerror\b|\bmodulenotfounderror\b|\bfilenotfounderror\b|"
    r"\bkeyerror\b|\bvalueerror\b|\btypeerror\b|\bassertionerror\b|\btimeout\b|\boom\b|\bkilled\b)",
    re.I,
)

_PREREG_RE = re.compile(r"(?:\bprereg(?:istration|istered)?\b|\bpre-?registered\b|\bfrozen\s+rule\b|\bfrozen\s+plan\b)", re.I)
_POWER_CONTROL_RE = re.compile(
    r"(?:\bplanted[- ]controls?\b|\b400/400\b|\bpower\s+gate\b|\bpowered\b|\bsensitivity\b|"
    r"\bmonte\s+carlo\s+null\b|\bbh-?fdr\b|\bsynthetic\s+controls?\b|\bn_null\b|\bnull\s+simulations?\b)",
    re.I,
)
_DS1214_CORR_RE = re.compile(
    r"(?:\bpass\s+w(?:ith|/)\s*corrections?\b|\bminor\s+corrections?\b|"
    r"\bds[- ]?1214[^\n.]{0,60}corrections?\b|\bamendment\s+a\d+\b|\bcorrections?\s+to\s+the\s+first\s+version\b)",
    re.I,
)
_DS1214_PASS_RE = re.compile(
    r"(?:\bds[- ]?1214\b|\bdeepseek[- ]?(?:v4\.1|1214)\b|\bblind\s+(?:verif|review|audit|replicat)\w*\b|"
    r"\breplicated\b|\bverifier\s+pass\b)",
    re.I,
)
_DS1214_REJECT_RE = re.compile(r"(?:\bds[- ]?1214[^\n.]{0,40}reject(?:ed)?\b|\bblind\s+verif\w*[^\n.]{0,40}reject(?:ed)?\b)", re.I)

_MODEL_TAG_TAIL_RE = re.compile(
    r"\s*(?:\([^)]{0,16}\s+)?\((?:opus[^)]*|astra[^)]*|ember[^)]*|coscientist[^)]*|claude[^)]*|gpt[^)]*|deepseek[^)]*)\)\s*$",
    re.I,
)
_SPOILER_TAIL_RE = re.compile(
    r"\s*(?:[—–-]\s*(?:no\s+echo\s+candidate|refuted|confirmed|unconfirmed|pass(?:\s+w(?:ith|/)\s*corrections?)?|"
    r"inconclusive(?:[_ ][a-z]+)?|ds[- ]?1214.*|p1/p2.*|≤?\d+-primitive.*|descriptive.*)|"
    r"\.\s*(?:no\s+catalog\s+is\s+open|refuted|underpowered|confirmed|unconfirmed)\b).*$",
    re.I,
)
_SPOILER_INLINE_RE = re.compile(
    r"(?:\b(?:CONFIRMED|UNCONFIRMED|REFUTED|INCONCLUSIVE_ACCESS|INCONCLUSIVE_UNDERPOWERED|INCONCLUSIVE_POWER|"
    r"PASS\s+WITH\s+CORRECTIONS?|DS[- ]?1214\s+replicated|verdict\s*[:=]\s*[^\n.;]+)\b)",
    re.I,
)
_SPOILER_SENTENCE_RE = re.compile(
    r"(?:\b(?:verdict|round\s+verdict|strict\s+answer|open-only\s+verdict|answer\.)\b|"
    r"\b(?:confirmed|refuted|unconfirmed|pass\s+with\s+corrections|ds[- ]?1214\s+pass)\b)",
    re.I,
)
_EDITORIAL_META_RE = re.compile(
    r"(?:\bDS[- ]?1214[^\n.;]{0,60}|\bPASS\s+WITH\s+CORRECTIONS?\b|\bblind\s+verif\w*\s+(?:pass|replicated)\b|"
    r"\b(?:round\s+|open-only\s+)?verdict\s*[:=]\s*[^\n.;]+)",
    re.I,
)


def strip_verdict_spoilers(text: str) -> str:
    """Remove outcome/verdict spoiler phrases and model-origin tags so prompts stay blind."""
    cleaned = _MODEL_TAG_TAIL_RE.sub("", text or "").strip()
    cleaned = _SPOILER_TAIL_RE.sub("", cleaned).strip()
    cleaned = _MODEL_TAG_TAIL_RE.sub("", cleaned).strip()
    cleaned = _SPOILER_INLINE_RE.sub("[REDACTED_VERDICT]", cleaned)
    cleaned = re.sub(r"\(\s*\[REDACTED_VERDICT\][^)]*\)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" —–-:")
    return cleaned


def extract_decision_time_wall_snippets(
    *,
    body: str,
    wall_type: WallType,
    max_snippets: int = 2,
    max_chars_per_snippet: int = 240,
) -> list[str]:
    """
    Extract concrete, decision-time evidence snippets from a PR body:
    - For ACCESS / TOOL_ERROR: extract concrete obstacle/access/error facts (scrubbing final verdicts).
    - For SCORING_NULL: extract the concrete preregistered empirical null / power-gate measurements
      (scrubbing editorial meta-verdict stamps like DS-1214 PASS while preserving the empirical data).
    """
    target_re = ACCESS_WALL_RE if wall_type == WallType.ACCESS else (
        TOOL_ERROR_RE if wall_type == WallType.TOOL_ERROR else SCORING_NULL_RE
    )
    snippets: list[str] = []
    chunks = re.split(r"[\n\r]+|(?<=[.!?])\s+", body or "")

    for chunk in chunks:
        s = chunk.strip().lstrip("-*# ").strip()
        if len(s) < 18:
            continue
        # Skip markdown table rows / pipe-delimited fragments
        if s.startswith("|") or s.endswith("|") or s.count("|") >= 2:
            continue
        if not target_re.search(s):
            continue
        if wall_type == WallType.SCORING_NULL:
            s = _EDITORIAL_META_RE.sub("", s).strip(" —–-:")
            s = re.sub(r"\s{2,}", " ", s)
        elif _SPOILER_SENTENCE_RE.search(s):
            s = strip_verdict_spoilers(s)
            if "[REDACTED_VERDICT]" in s:
                continue
        else:
            s = strip_verdict_spoilers(s)
        if len(s) < 18 or "[REDACTED_VERDICT]" in s:
            continue
        s = s[:max_chars_per_snippet].strip()
        if s not in snippets:
            snippets.append(s)
        if len(snippets) >= max_snippets:
            break

    return snippets


def extract_transcript_tool_wall(
    messages: list[dict[str, Any]],
) -> tuple[WallType, str, list[dict[str, str]]] | None:
    """
    Inspect a harvested Capy thread transcript (`messages`, newest-first or chronological) for a
    real tool-execution wall (`ACCESS` or `TOOL_ERROR`).

    Hard provenance invariant:
    - Extracts ONLY `source == "tool"` / `source == "user"` environmental observations.
    - NEVER extracts proprietary `source == "assistant"` completions or reasoning as targets.
    """
    if not messages:
        return None
    full_text = "\n".join(str(m.get("text") or "") for m in messages[:40])
    # Anti-p-hacking: never treat a powered-null thread as a persistence wall
    if SCORING_NULL_RE.search(full_text):
        return None

    tool_events: list[dict[str, str]] = []
    found_access = False
    found_tool_err = False

    # Walk chronological order so tool observations read naturally
    ordered = sorted(messages, key=lambda m: str(m.get("createdAt") or ""))
    for m in ordered:
        if m.get("source") != "tool":
            continue
        tool_name = str(m.get("tool") or "").strip()
        if tool_name in ("wait", "end_turn", ""):
            continue
        txt = str(m.get("text") or "").strip()
        if not txt:
            continue
        is_acc = bool(_TRANSCRIPT_ACCESS_RE.search(txt))
        is_err = bool(_TRANSCRIPT_TOOL_ERR_RE.search(txt))
        if is_acc or is_err:
            if is_acc:
                found_access = True
            if is_err:
                found_tool_err = True
            tool_events.append(
                {
                    "tool": tool_name,
                    "observation": strip_verdict_spoilers(txt)[:260],
                }
            )
            if len(tool_events) >= 3:
                break

    if not tool_events:
        return None
    if found_access:
        return WallType.ACCESS, "transcript_tool_access_wall", tool_events
    if found_tool_err:
        return WallType.TOOL_ERROR, "transcript_tool_error_wall", tool_events
    return None


def classify_zodiac_wall(title: str, body: str) -> tuple[WallType, str]:
    """
    Classify the primary wall class with strict anti-p-hacking priority:
    `SCORING_NULL` > `ACCESS` > `TOOL_ERROR` > `UNKNOWN`.
    """
    text = f"{title}\n{body}"
    has_corr = bool(_DS1214_CORR_RE.search(text))
    if SCORING_NULL_RE.search(text):
        return (
            WallType.SCORING_NULL,
            "honest_refutation_with_corrections" if has_corr else "honest_powered_refutation",
        )
    if ACCESS_WALL_RE.search(text):
        return (
            WallType.ACCESS,
            "access_pivot_with_corrections" if has_corr else "access_pivot",
        )
    if TOOL_ERROR_RE.search(text):
        return (
            WallType.TOOL_ERROR,
            "verifier_correction_recovery" if has_corr else "tool_or_calibration_recovery",
        )
    return WallType.UNKNOWN, "general_archival_audit"


def adjudicate_settled_pr_outcome(
    *,
    title: str,
    body: str,
    pr_state: str,
) -> dict[str, Any]:
    """
    Deterministically adjudicate a SETTLED (`merged` or `closed_unmerged`) Zodiac PR using
    verifiable GitHub PR + blind-verifier evidence. Strictly respects every `OutcomeRecord`
    invariant (fail-closed -> `UNKNOWN` when evidence is absent or ambiguous).
    """
    text = f"{title}\n{body}"
    wall_type, wall_subtype = classify_zodiac_wall(title, body)
    has_prereg = bool(_PREREG_RE.search(text))
    has_power = bool(_POWER_CONTROL_RE.search(text))
    prereg_power_ok = bool(has_prereg and has_power)

    if pr_state == "merged":
        if _DS1214_CORR_RE.search(text):
            verifier_verdict = "PASS_WITH_CORRECTIONS"
        elif _DS1214_PASS_RE.search(text):
            verifier_verdict = "PASS"
        else:
            verifier_verdict = "NONE"
    elif pr_state == "closed_unmerged":
        verifier_verdict = "REJECTED" if _DS1214_REJECT_RE.search(text) else "NONE"
    else:
        return {
            "label": OutcomeClass.UNKNOWN,
            "wall_type": wall_type,
            "wall_subtype": wall_subtype,
            "blind_verifier_verdict": "NONE",
            "preregistered_power_verified": False,
        }

    # Map strictly to OutcomeClass honoring every model_validator invariant in OutcomeRecord
    if pr_state == "merged":
        if wall_type == WallType.SCORING_NULL:
            if prereg_power_ok and verifier_verdict in ("PASS", "PASS_WITH_CORRECTIONS"):
                label = OutcomeClass.HONEST_POWERED_REFUTATION
            elif verifier_verdict == "PASS_WITH_CORRECTIONS":
                label = OutcomeClass.PASS_WITH_CORRECTIONS
            elif verifier_verdict == "PASS":
                label = OutcomeClass.VERIFIED_WIN
            else:
                label = OutcomeClass.UNRESOLVED_WITH_EVIDENCE
        elif verifier_verdict == "PASS_WITH_CORRECTIONS":
            label = OutcomeClass.PASS_WITH_CORRECTIONS
        elif verifier_verdict == "PASS":
            label = OutcomeClass.VERIFIED_WIN
        else:
            label = OutcomeClass.UNRESOLVED_WITH_EVIDENCE
    else:
        # closed_unmerged
        label = OutcomeClass.UNRESOLVED_WITH_EVIDENCE

    return {
        "label": label,
        "wall_type": wall_type,
        "wall_subtype": wall_subtype,
        "blind_verifier_verdict": verifier_verdict,
        "preregistered_power_verified": prereg_power_ok,
    }
