from __future__ import annotations

import fcntl
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence

from coscientist.fireworks_guard import redact_secrets
from coscientist.provenance import (
    ProvenancePolicyError,
    ProvenanceRecord,
    SourceKind,
    validate_record_for_training,
)
from coscientist.rsi.models import UsageScope, WallType


DEFAULT_RSI_STORE_DIR = Path.home() / ".local" / "share" / "coscientist-rsi"

FORBIDDEN_PROMPT_KEYS: frozenset[str] = frozenset(
    {
        "eval_reference_rubric",
        "rubric",
        "expected_verdict",
        "ground_truth",
        "spoiler_title",
        "body_excerpt",
    }
)

# Proprietary models default strictly to eval_only unless explicitly overridden.
PROPRIETARY_MODEL_PREFIXES: tuple[str, ...] = (
    "meta/muse-ember",
    "openai/",
    "anthropic/",
    "google/",
    "xai/",
)

OPEN_APACHE_MODEL_PREFIXES: tuple[str, ...] = (
    "thinkingmachines/inkling-2-small",
    "accounts/fireworks/models/inkling-2-small",
    "accounts/sunghyuncho/models/cosci-i2s-",
    "accounts/sunghyuncho/models/zodiac-i2s-",
)


class GitHubScopedAuthError(RuntimeError):
    """Raised when process-scoped GitHub authentication or PR resolution fails (fail-closed)."""


def ensure_private_store_dir(path: Path = DEFAULT_RSI_STORE_DIR) -> Path:
    """Create raw RSI storage outside the public git repository with strict 0700 permissions."""
    resolved = path.expanduser().resolve()
    repo_root = Path(__file__).resolve().parents[3]
    try:
        resolved.relative_to(repo_root)
    except ValueError:
        pass
    else:
        raise ProvenancePolicyError(
            f"Refusing to store raw harvested transcripts inside public git repo {repo_root}: {resolved}"
        )
    resolved.mkdir(parents=True, exist_ok=True)
    os.chmod(resolved, 0o700)
    return resolved


def redact_recursive(obj: Any) -> Any:
    """Recursively redact secrets/tokens/private keys from strings before writing to disk."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, dict):
        return {str(k): redact_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_recursive(item) for item in obj]
    if isinstance(obj, tuple):
        return [redact_recursive(item) for item in obj]
    return obj


@contextmanager
def exclusive_file_lock(lock_path: Path) -> Iterator[None]:
    """Single-writer exclusive flock for harvester, registry, supervisor, and slot state."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def atomic_write_json(path: Path, payload: Any, *, redact: bool = True) -> str:
    """Atomically write JSON with fsync + os.replace and 0600 permissions; returns SHA-256."""
    data = redact_recursive(payload) if redact else payload
    raw = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    encoded = raw.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return ProvenanceRecord.hash_payload(data) if isinstance(data, dict) else _sha256_bytes(encoded)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]], *, redact: bool = True) -> str:
    """Atomically write immutable JSONL snapshot with redaction + fsync + 0600 perms."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for row in rows:
        clean = redact_recursive(row) if redact else row
        lines.append(json.dumps(clean, sort_keys=True, ensure_ascii=False))
    encoded = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return _sha256_bytes(encoded)


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def classify_model_provenance(model_id: str | None) -> tuple[SourceKind, UsageScope, str]:
    """Fail-closed classification of Capy lead model outputs for training admissibility."""
    if not model_id or not model_id.strip():
        return SourceKind.PROPRIETARY_API, UsageScope.EVAL_ONLY, "Unknown"
    norm = model_id.strip().lower()
    for prefix in OPEN_APACHE_MODEL_PREFIXES:
        if norm.startswith(prefix):
            return SourceKind.SELF_PLAY_VERIFIED, UsageScope.TRAIN_CANDIDATE, "Apache-2.0"
    for prefix in PROPRIETARY_MODEL_PREFIXES:
        if norm.startswith(prefix):
            return SourceKind.PROPRIETARY_API, UsageScope.EVAL_ONLY, "Proprietary"
    # Unknown third-party model defaults strictly to eval_only.
    return SourceKind.PROPRIETARY_API, UsageScope.EVAL_ONLY, "Unknown"


def build_and_validate_rsi_provenance(
    *,
    record_id: str,
    problem_id: str,
    model_id: str | None,
    source_uri: str,
    source_commit_or_rev: str,
    payload: dict[str, Any],
    is_private_unpublished: bool = True,
    residency_cleared_for_serverless: bool = False,
    api_distillation_terms_cleared: bool = False,
    target_surface: Literal["local", "fireworks_serverless", "dedicated_cloud"] = "fireworks_serverless",
    legal_override_id: str | None = None,
    authorized_overrides: frozenset[str] = frozenset(),
) -> ProvenanceRecord:
    """Create and fail-closed validate a ProvenanceRecord with payload SHA-256 verification."""
    source_kind, _, spdx_license = classify_model_provenance(model_id)
    record = ProvenanceRecord.from_payload(
        payload=payload,
        record_id=record_id,
        problem_id=problem_id,
        source_kind=source_kind,
        source_uri=source_uri,
        source_commit_or_rev=source_commit_or_rev,
        spdx_license=spdx_license,
        teacher_model=model_id if source_kind == SourceKind.OPEN_WEIGHT_TEACHER else None,
        teacher_weights_license="Apache-2.0" if source_kind == SourceKind.OPEN_WEIGHT_TEACHER else None,
        api_distillation_terms_cleared=api_distillation_terms_cleared,
        is_private_unpublished=is_private_unpublished,
        residency_cleared_for_serverless=residency_cleared_for_serverless,
        legal_override_id=legal_override_id,
    )
    validate_record_for_training(
        record,
        require_apache_clean=True,
        target_surface=target_surface,
        authorized_overrides=authorized_overrides,
        payload=payload,
        require_payload_verification=True,
    )
    return record


def get_scoped_github_token(account: str = "anaclumos") -> str:
    """Fetch a GitHub token for `account` in-process without mutating global `gh auth` state."""
    proc = subprocess.run(
        ["gh", "auth", "token", "-u", account],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    token = (proc.stdout or "").strip()
    if proc.returncode != 0 or not token:
        raise GitHubScopedAuthError(
            f"Unable to obtain process-scoped GitHub token for account {account!r}; "
            "aborting PR lookup rather than mislabeling threads as missing PRs."
        )
    return token


def gh_api_json(endpoint: str, *, account: str = "anaclumos", timeout_s: int = 20) -> Any:
    """Execute read-only `gh api` using a process-scoped GH_TOKEN (never switches active gh user)."""
    token = get_scoped_github_token(account=account)
    env = dict(os.environ)
    env["GH_TOKEN"] = token
    proc = subprocess.run(
        ["gh", "api", endpoint],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        err = redact_secrets((proc.stderr or proc.stdout or "").strip()[:300])
        raise GitHubScopedAuthError(f"gh api {endpoint!r} failed (rc={proc.returncode}): {err}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise GitHubScopedAuthError(f"gh api {endpoint!r} returned non-JSON payload: {exc}") from exc


def _walk_forbidden_keys(obj: Any, path_prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            cur = f"{path_prefix}.{ks}" if path_prefix else ks
            if ks in FORBIDDEN_PROMPT_KEYS:
                hits.append(cur)
            hits.extend(_walk_forbidden_keys(v, cur))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_walk_forbidden_keys(item, f"{path_prefix}[{idx}]"))
    return hits


def assert_no_rubric_leakage(
    row: dict[str, Any],
    *,
    forbidden_substrings: Sequence[str] = (),
) -> None:
    """Fail-closed guard: reject any prompt/training row containing rubric keys or leaked rubric text."""
    key_hits = _walk_forbidden_keys(row)
    if key_hits:
        raise ProvenancePolicyError(
            f"Rubric/spoiler leakage detected in prompt/training row {row.get('id')!r}: "
            f"forbidden keys present: {key_hits}"
        )
    messages = row.get("messages")
    if isinstance(messages, list):
        for idx, msg in enumerate(messages):
            content = str((msg or {}).get("content") or "")
            if "eval_reference_rubric" in content:
                raise ProvenancePolicyError(
                    f"Literal 'eval_reference_rubric' leaked into messages[{idx}] of row {row.get('id')!r}."
                )
            lower_content = content.lower()
            for sub in forbidden_substrings:
                s = sub.strip().lower()
                if len(s) >= 12 and s in lower_content:
                    raise ProvenancePolicyError(
                        f"Rubric substring leaked into messages[{idx}] of row {row.get('id')!r}: {sub[:40]!r}"
                    )


def strip_rubric_for_prompt_or_raise(row: dict[str, Any]) -> dict[str, Any]:
    """
    Strip top-level `eval_reference_rubric` from a legacy wall-state row and fail-closed if
    any rubric key or rubric excerpt still leaks inside `messages` or nested fields.
    """
    cleaned = dict(row)
    rubric = cleaned.pop("eval_reference_rubric", None)
    forbidden_subs: list[str] = []
    if isinstance(rubric, dict):
        excerpt = str(rubric.get("body_excerpt") or "").strip()
        if len(excerpt) >= 40:
            forbidden_subs.append(excerpt[:80])
    assert_no_rubric_leakage(cleaned, forbidden_substrings=forbidden_subs)
    return cleaned


def load_wall_state_prompts_fail_closed(
    path: Path,
    *,
    mode: Literal["persistence_train", "persistence_eval", "honest_null_eval"],
    require_tools: bool = True,
    require_residency_clearance: bool = True,
    allow_legacy_strip: bool = False,
) -> list[dict[str, Any]]:
    """
    Fail-closed loader for Zodiac wall-state prompt JSONL files.

    Hard invariants:
    - Refuses any row carrying `eval_reference_rubric` (unless `allow_legacy_strip=True`, which
      strips top-level rubric and still fails if rubric text leaked into `messages`).
    - For `persistence_train` / `persistence_eval`, strictly admits ONLY `ACCESS` and `TOOL_ERROR`
      walls (rejecting `UNKNOWN`, `SCORING_NULL`, `CI_WAIT`).
    - For `honest_null_eval`, strictly admits ONLY `SCORING_NULL` walls.
    - Enforces `proprietary_outputs_used_as_targets is False` and serverless residency clearance.
    - Requires non-empty declared tool schemas when `require_tools=True`.
    """
    allowed_walls = (
        {WallType.ACCESS.value, WallType.TOOL_ERROR.value}
        if mode in ("persistence_train", "persistence_eval")
        else {WallType.SCORING_NULL.value}
    )
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ProvenancePolicyError(f"{path}:{line_no}: expected JSON object row.")
        if allow_legacy_strip:
            row = strip_rubric_for_prompt_or_raise(row)
        else:
            assert_no_rubric_leakage(row)

        wt = str(row.get("wall_type") or "")
        if wt not in allowed_walls:
            raise ProvenancePolicyError(
                f"{path}:{line_no} (id={row.get('id')!r}): wall_type={wt!r} is forbidden for mode={mode!r} "
                f"(allowed={sorted(allowed_walls)})."
            )
        prov = row.get("provenance")
        if not isinstance(prov, dict):
            raise ProvenancePolicyError(f"{path}:{line_no}: missing provenance object.")
        if prov.get("proprietary_outputs_used_as_targets") is not False:
            raise ProvenancePolicyError(
                f"{path}:{line_no}: proprietary_outputs_used_as_targets must be explicitly False."
            )
        if require_residency_clearance and prov.get("residency_cleared_for_serverless") is not True:
            raise ProvenancePolicyError(
                f"{path}:{line_no}: residency_cleared_for_serverless must be True before serverless use."
            )
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            raise ProvenancePolicyError(f"{path}:{line_no}: messages must have at least system + user turns.")
        if require_tools:
            tools = row.get("tools")
            if not isinstance(tools, list) or not tools:
                raise ProvenancePolicyError(
                    f"{path}:{line_no}: missing declared tool schemas (`tools`) required for on-policy tool rollouts."
                )
        rows.append(row)
    return rows
