from __future__ import annotations

import errno
import fcntl
import hashlib
import hmac
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from coscientist.grader.models import ClaimMode, GradeOutcome, GradeResult, ProblemSpec
from coscientist.grader.sandbox import (
    SandboxUnavailableError,
    run_sandboxed_checker,
    run_sandboxed_lean_compile,
    run_sandboxed_spec_audit,
)
from coscientist.grader.semantic_screen import strip_lean_comments_and_strings


_POLICY_VERSION = "v8_hmac_bound_cache"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_SORRY_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_.'])(?:_root_\.)?(?:sorry|admit)"
    r"|(?<![A-Za-z0-9_'])(?:sorryAx|ofReduceBool|trustCompiler)"
    r")(?![A-Za-z0-9_'])"
)
# Raw unmasked check (completely immune to ANY string/interpolation lexical edge case — Astra Pass 7 H2!):
# No legitimate Lean mathematical proof or Spec ever needs `warn.sorry`, `debug.skipKernelTC`, `sorryAx`,
# `Lean.ofReduceBool`, or `Lean.trustCompiler` anywhere in source text.
_RAW_FORBIDDEN_RE = re.compile(
    r"(?<![A-Za-z0-9_'])(?:warn\.sorry|debug\.skipKernelTC|sorryAx|ofReduceBool|trustCompiler)(?![A-Za-z0-9_'])"
)
_WARN_SORRY_DISABLE_RE = re.compile(r"\bset_option\s+(?:warn\.sorry|debug\.skipKernelTC)\b")
_SPEC_META_CMD_RE = re.compile(
    r"(?<![A-Za-z0-9_.'])(?:run_cmd|#eval|#reduce|elab|elab_rules|debug\.skipKernelTC|axiom|unsafe|partial|native_decide)(?![A-Za-z0-9_'])"
)
_RESERVED_SPEC_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_'])(?:TargetStatement|NegatedTargetStatement|WitnessStatement|WitnessBinderCount|WitnessHypothesisCount)(?![A-Za-z0-9_'])"
)
_COMPILER_SORRY_WARN_RE = re.compile(r"declaration uses [`']sorry[`']")
_ALLOWED_SPEC_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
_VALID_LEAN_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_']*(?:\.[A-Za-z_][A-Za-z0-9_']*)*$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _parse_toolchain_version(lean_dir: Path) -> str:
    tc_file = lean_dir / "lean-toolchain"
    if not tc_file.is_file():
        raise FileNotFoundError(f"Missing lean-toolchain at {tc_file}")
    return tc_file.read_text(encoding="utf-8").strip()


def _check_soundness_patched_toolchain(version_text: str) -> None:
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", version_text)
    if not m:
        raise ValueError(f"Unrecognized Lean version string: {version_text!r}")
    ver = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if ver < (4, 34, 1):
        raise ValueError(
            f"Refusing unpatched/legacy Lean version {version_text!r}; minimum soundness-patched version is v4.34.1."
        )


def _has_balanced_expression_delimiters(expr: str) -> bool:
    """
    Ensure `target_statement` / `witness_statement` cannot break out of the surrounding
    `def TargetStatement : Prop := ( ... )` expression boundary via unbalanced closing delimiters
    (defense-in-depth for Astra C4).
    """
    cleaned = strip_lean_comments_and_strings(expr)
    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closing = set(pairs.values())
    stack: list[str] = []
    for ch in cleaned:
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                return False
            stack.pop()
    return len(stack) == 0


def _check_source_sorry_hygiene(source: str, *, label: str, is_spec: bool = False) -> str | None:
    """
    Two-layer source hygiene gate complementing kernel replay (closes Astra H6, C4 & Pass 7 H2):
    1. Raw-source check forbids `warn.sorry`, `debug.skipKernelTC`, `sorryAx`, `ofReduceBool`,
       `trustCompiler` regardless of any string/interpolation syntax (so `warn.sorry` can NEVER
       be silenced and Lean itself always flags anonymous `sorry`/`admit` examples!).
    2. Lexical-masked check strips comments/strings/interpolations/raw-strings/guillemets and
       rejects `sorry`, `admit`, `warn.sorry`, `debug.skipKernelTC`, and Spec meta/axiom commands.
    """
    if _RAW_FORBIDDEN_RE.search(source):
        return (
            f"{label} source hygiene violation: forbidden raw token "
            "(`warn.sorry`/`debug.skipKernelTC`/`sorryAx`/`ofReduceBool`/`trustCompiler`) detected."
        )
    cleaned = strip_lean_comments_and_strings(source)
    if _WARN_SORRY_DISABLE_RE.search(cleaned):
        return f"{label} source hygiene violation: modifying `warn.sorry` or `debug.skipKernelTC` is disallowed."
    if _SOURCE_SORRY_RE.search(cleaned):
        return f"{label} source hygiene violation: forbidden `sorry`/`admit`/`sorryAx`/compiler-trust token detected."
    if is_spec and _SPEC_META_CMD_RE.search(cleaned):
        return f"{label} integrity violation: forbidden Spec construct (`run_cmd`/`#eval`/`elab`/`axiom`/`unsafe`/`partial`/`native_decide`) detected."
    return None


def _compiler_reported_sorry(stdout: str, stderr: str) -> bool:
    combined = (stdout or "") + "\n" + (stderr or "")
    return bool(_COMPILER_SORRY_WARN_RE.search(combined))


def _is_sandbox_startup_error(returncode: int, stderr: str, sandbox_backend: str) -> bool:
    """Detect OS sandbox launcher startup errors (e.g. bwrap/sandbox-exec failures — Astra H5)."""
    if returncode < 0 or returncode in (126, 127):
        return True
    err_l = (stderr or "").lower()
    if sandbox_backend == "linux-bwrap" and ("bwrap:" in err_l or "setting up uid map" in err_l):
        return True
    if sandbox_backend == "macos-seatbelt" and "sandbox-exec:" in err_l:
        return True
    return False


def render_locked_spec_lean(spec: ProblemSpec, *, spec_module: str = "Spec") -> str:
    """
    Generate the locked `Spec.lean` source with explicit parenthesized expression boundaries
    on `TargetStatement` and `WitnessStatement`, and `_root_.Not TargetStatement` for canonical negation.
    """
    lines: list[str] = [f"import {imp}" for imp in spec.imports]
    lines.append("")
    lines.append(f"namespace {spec_module}")
    if spec.prelude_code.strip():
        lines.append(spec.prelude_code.rstrip())
        lines.append("")
    lines.append("def TargetStatement : Prop := (")
    for stmt_line in spec.target_statement.splitlines():
        lines.append(f"  {stmt_line}")
    lines.append(")")
    lines.append("")
    lines.append("def NegatedTargetStatement : Prop := _root_.Not TargetStatement")
    if spec.witness_statement is not None:
        lines.append("")
        lines.append("def WitnessStatement : Prop := (")
        for w_line in spec.witness_statement.splitlines():
            lines.append(f"  {w_line}")
        lines.append(")")
        if spec.witness_binder_count is not None:
            lines.append("")
            lines.append(f"def WitnessBinderCount : Nat := {int(spec.witness_binder_count)}")
        if spec.witness_hypothesis_count is not None:
            lines.append("")
            lines.append(f"def WitnessHypothesisCount : Nat := {int(spec.witness_hypothesis_count)}")
    lines.append("")
    lines.append(f"end {spec_module}")
    lines.append("")
    return "\n".join(lines)


def _acquire_lock_with_deadline(fd: int, deadline: float) -> bool:
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            time.sleep(min(0.01, rem))


@dataclass(frozen=True)
class PreparedSpec:
    spec_dir: Path
    spec_olean: Path
    spec_sha256: str
    spec_olean_sha256: str
    cache_hit: bool
    duration_s: float
    sandbox_backend: str = "unknown"
    error: str | None = None
    timed_out: bool = False
    infrastructure_failure: bool = False
    failure_phase: str = "spec_compile"
    target_expr_sha256: str = ""


class TrustedGrader:
    """
    Isolated, double-kernel-replaying Lean 4 Trusted Grader (Gate 1).
    Replays BOTH `Spec.olean` AND `Candidate.olean` from a clean trusted Mathlib/Init base
    environment inside an OS-sandboxed `coscientist-checker` binary (closes Astra C4 completely).
    """

    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        compile_timeout_s: float = 60.0,
        verify_timeout_s: float = 60.0,
        spec_timeout_s: float = 90.0,
        max_heartbeats: int = 400_000,
        spec_cache_dir: Path | None = None,
        require_os_sandbox: bool = True,
        require_reviewed_prelude: bool = False,
        cache_hmac_key: bytes | None = None,
    ) -> None:
        self.repo_root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
        self.lean_dir = self.repo_root / "lean"
        self.toolchain = _parse_toolchain_version(self.lean_dir)
        _check_soundness_patched_toolchain(self.toolchain)
        if cache_hmac_key is not None and (not isinstance(cache_hmac_key, bytes) or len(cache_hmac_key) < 16):
            raise ValueError("cache_hmac_key must be bytes of length >= 16.")
        self._cache_hmac_key: bytes = cache_hmac_key if cache_hmac_key is not None else secrets.token_bytes(32)

        self.compile_timeout_s = compile_timeout_s
        self.verify_timeout_s = verify_timeout_s
        self.spec_timeout_s = spec_timeout_s
        self.max_heartbeats = max_heartbeats
        self.require_os_sandbox = require_os_sandbox
        self.require_reviewed_prelude = require_reviewed_prelude

        self.checker_bin = self.lean_dir / ".lake" / "build" / "bin" / "coscientist-checker"
        if not self.checker_bin.is_file():
            raise FileNotFoundError(
                f"Trusted checker binary not built at {self.checker_bin}. Run `cd lean && lake build coscientist-checker`."
            )
        self._manifest_path = self.lean_dir / "lake-manifest.json"
        self._checker_stat: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.checker_binary_sha256 = ""
        self.lake_manifest_sha256 = ""
        self.checker_binary_sha256, self.lake_manifest_sha256 = self._current_artifact_digests()

        self._base_lean_path, self._lean_bin, self._lean_binary_version, self._elan_dir = self._resolve_lake_env()
        _check_soundness_patched_toolchain(self._lean_binary_version)
        self._default_sandbox_backend = self._detect_sandbox_backend()

        default_cache = Path(tempfile.gettempdir()) / "coscientist_spec_cache_v8"
        self.spec_cache_dir = (spec_cache_dir or default_cache).resolve()
        self.spec_cache_dir.mkdir(parents=True, exist_ok=True)

    def _compute_cache_hmac(
        self,
        *,
        spec_module: str,
        spec_sha: str,
        olean_sha: str,
        target_canonical_expr: str,
        target_expr_sha: str,
        manifest_sha: str,
        checker_sha: str,
    ) -> str:
        """
        Cryptographically bind rendered Spec source (`spec_sha`) to its compiled `Spec.olean`,
        kernel canonical target expression, toolchain, manifest, and checker binary using an
        in-memory CSPRNG HMAC key so no stale, swapped, or tampered disk cache entry can certify
        a mismatched specification (closes Astra Pass 12 CRITICAL C12.1).
        """
        binding_bytes = json.dumps(
            {
                "policy_version": _POLICY_VERSION,
                "spec_module": spec_module,
                "spec_sha256": spec_sha,
                "spec_olean_sha256": olean_sha,
                "target_canonical_expr": target_canonical_expr,
                "target_expr_sha256": target_expr_sha,
                "toolchain": self.toolchain,
                "lean_binary_version": self._lean_binary_version,
                "lake_manifest_sha256": manifest_sha,
                "checker_binary_sha256": checker_sha,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(self._cache_hmac_key, binding_bytes, hashlib.sha256).hexdigest()

    def _detect_sandbox_backend(self) -> str:
        sys_name = platform.system()
        if sys_name == "Darwin":
            return "macos-seatbelt" if shutil.which("sandbox-exec") else ("unavailable" if self.require_os_sandbox else "rlimit-only")
        if sys_name == "Linux":
            return "linux-bwrap" if shutil.which("bwrap") else ("unavailable" if self.require_os_sandbox else "rlimit-only")
        return "unavailable" if self.require_os_sandbox else "rlimit-only"

    def _current_artifact_digests(self) -> tuple[str, str]:
        """
        Detect checker drift via `(mtime_ns, ctime_ns, ino, size)` (catches equal-size + preserved-mtime
        replacements — Astra M4) and always hash the tiny `lake-manifest.json` directly.
        """
        cst = self.checker_bin.stat()
        c_key = (cst.st_mtime_ns, cst.st_ctime_ns, cst.st_ino, cst.st_size)
        if c_key != self._checker_stat or not self.checker_binary_sha256:
            self.checker_binary_sha256 = _sha256_file(self.checker_bin)
            self._checker_stat = c_key

        self.lake_manifest_sha256 = _sha256_file(self._manifest_path) if self._manifest_path.is_file() else ""
        return self.checker_binary_sha256, self.lake_manifest_sha256

    def _resolve_lake_env(self) -> tuple[str, Path, str, Path]:
        proc = subprocess.run(
            ["lake", "env", "sh", "-c", 'printf "%s\\n%s\\n%s\\n" "$LEAN_PATH" "$(which lean)" "$(lean --version)"'],
            cwd=str(self.lean_dir),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if len(lines) < 3:
            raise RuntimeError(f"Failed to resolve Lake environment: {proc.stdout!r} {proc.stderr!r}")
        lean_path = lines[0]
        lean_bin = Path(lines[1]).resolve()
        lean_version = lines[2]
        elan_dir = (Path.home() / ".elan").resolve()
        return lean_path, lean_bin, lean_version, elan_dir

    @staticmethod
    def _expected_submission_and_kind(
        mode: ClaimMode, spec_module: str = "Spec"
    ) -> tuple[str, str, str]:
        if mode == ClaimMode.PROOF:
            return f"{spec_module}.TargetStatement", "Submission.proof", "direct"
        if mode == ClaimMode.DISPROOF:
            return f"{spec_module}.TargetStatement", "Submission.disproof", "canonical_negation"
        if mode == ClaimMode.WITNESS:
            return f"{spec_module}.WitnessStatement", "Submission.witness", "direct"
        raise ValueError(f"Unsupported mode: {mode}")

    def _audit_spec_olean(
        self,
        *,
        spec_module: str,
        spec_olean: Path,
        spec_dir: Path,
        timeout_s: float,
    ) -> tuple[str | None, str | None, bool, bool, str]:
        """
        Run `coscientist-checker --spec-only` against `spec_olean` inside the OS sandbox and
        validate BOTH positive and negative checker JSON schemas strictly (closes Astra Pass 7 H5,
        Pass 11 M11.1, and Pass 11 M11.2).
        Returns: `(target_canonical_expr, error, timed_out, infrastructure_failure, sandbox_backend)`.
        """
        try:
            audit_sb = run_sandboxed_spec_audit(
                checker_bin=self.checker_bin,
                lean_bin=self._lean_bin,
                spec_module=spec_module,
                spec_olean=spec_olean,
                expected_const=f"{spec_module}.TargetStatement",
                trusted_lean_path=self._base_lean_path,
                spec_dir=spec_dir,
                repo_root=self.repo_root,
                elan_dir=self._elan_dir,
                timeout_s=timeout_s,
                require_os_sandbox=self.require_os_sandbox,
            )
        except SandboxUnavailableError as exc:
            return None, str(exc), False, True, "unavailable"

        if audit_sb.timed_out:
            return (
                None,
                f"Locked Spec kernel audit timed out after {timeout_s:.3f}s.",
                True,
                True,
                audit_sb.sandbox_backend,
            )

        audit_payload: dict | None = None
        if audit_sb.stdout.strip():
            try:
                parsed_audit = json.loads(audit_sb.stdout.strip())
                if isinstance(parsed_audit, dict) and type(parsed_audit.get("ok")) is bool:
                    audit_payload = parsed_audit
            except (json.JSONDecodeError, ValueError, RecursionError):
                audit_payload = None

        if (
            _is_sandbox_startup_error(audit_sb.returncode, audit_sb.stderr, audit_sb.sandbox_backend)
            or audit_payload is None
        ):
            return (
                None,
                (
                    f"Locked Spec kernel audit infrastructure failure (rc={audit_sb.returncode}): "
                    f"{(audit_sb.stderr or audit_sb.stdout).strip()[:1000]}"
                ),
                False,
                True,
                audit_sb.sandbox_backend,
            )

        ok_flag = audit_payload["ok"]
        rc_consistent = (audit_sb.returncode == 0 and ok_flag is True) or (
            audit_sb.returncode != 0 and ok_flag is False
        )
        if not rc_consistent:
            return (
                None,
                (
                    f"Locked Spec kernel audit protocol violation: return code {audit_sb.returncode} "
                    f"contradicts ok={ok_flag!r}."
                ),
                False,
                True,
                audit_sb.sandbox_backend,
            )

        expected_target_const = f"{spec_module}.TargetStatement"
        raw_axioms = audit_payload.get("axioms")
        if ok_flag is True:
            axioms_valid = isinstance(raw_axioms, list) and all(
                isinstance(ax, str) and ax in _ALLOWED_SPEC_AXIOMS for ax in raw_axioms
            )
            raw_canon_expr = audit_payload.get("target_canonical_expr")
            canon_expr_valid = isinstance(raw_canon_expr, str) and bool(raw_canon_expr.strip())
            if (
                audit_payload.get("error") is None
                and audit_payload.get("expected_const") == expected_target_const
                and audit_payload.get("submission_const") == expected_target_const
                and type(audit_payload.get("spec_replayed_constants")) is int
                and audit_payload["spec_replayed_constants"] >= 1
                and axioms_valid
                and canon_expr_valid
            ):
                return str(raw_canon_expr), None, False, False, audit_sb.sandbox_backend
            return (
                None,
                (
                    "Locked Spec kernel audit protocol violation: mismatched expected_const, "
                    "submission_const, replay count, target_canonical_expr, or disallowed/malformed axioms."
                ),
                False,
                True,
                audit_sb.sandbox_backend,
            )

        # Negative audit verdict (rc != 0 and ok is False): validate every optional field strictly.
        raw_audit_err = audit_payload.get("error")
        err_valid = raw_audit_err is None or isinstance(raw_audit_err, str)
        neg_axioms_valid = "axioms" not in audit_payload or (
            isinstance(raw_axioms, list) and all(isinstance(ax, str) for ax in raw_axioms)
        )
        raw_spec_rc = audit_payload.get("spec_replayed_constants")
        neg_rc_valid = "spec_replayed_constants" not in audit_payload or (
            type(raw_spec_rc) is int and raw_spec_rc >= 0
        )
        if not (err_valid and neg_axioms_valid and neg_rc_valid):
            return (
                None,
                "Locked Spec kernel audit protocol violation: malformed negative verdict fields.",
                False,
                True,
                audit_sb.sandbox_backend,
            )
        return (
            None,
            raw_audit_err or "Locked Spec failed kernel replay / axiom audit.",
            False,
            False,
            audit_sb.sandbox_backend,
        )

    def prepare_locked_spec(
        self,
        spec: ProblemSpec,
        *,
        spec_module: str = "Spec",
        timeout_s: float | None = None,
        verify_cached_audit: bool = True,
    ) -> PreparedSpec:
        t0 = time.monotonic()
        effective_timeout = self.spec_timeout_s if timeout_s is None else max(0.001, timeout_s)
        lock_deadline = t0 + effective_timeout

        spec_src = render_locked_spec_lean(spec, spec_module=spec_module)
        spec_sha = _sha256_bytes(spec_src.encode("utf-8"))

        if self.require_reviewed_prelude and spec.prelude_code.strip() and not spec.spec_provenance_reviewed:
            return PreparedSpec(
                spec_dir=self.spec_cache_dir,
                spec_olean=self.spec_cache_dir / "missing.olean",
                spec_sha256=spec_sha,
                spec_olean_sha256="",
                cache_hit=False,
                duration_s=time.monotonic() - t0,
                sandbox_backend=self._default_sandbox_backend,
                error="Unreviewed Spec.prelude_code rejected under require_reviewed_prelude=True.",
            )

        # Reject reserved Spec symbol references in prelude/target/witness so WitnessStatement and
        # TargetStatement are provably elaborated in identical name-resolution scopes (closes Astra Pass 7 H1!).
        for field_label, field_val in (
            ("prelude_code", spec.prelude_code),
            ("target_statement", spec.target_statement),
            ("witness_statement", spec.witness_statement or ""),
        ):
            if field_val and _RESERVED_SPEC_IDENT_RE.search(strip_lean_comments_and_strings(field_val)):
                return PreparedSpec(
                    spec_dir=self.spec_cache_dir,
                    spec_olean=self.spec_cache_dir / "missing.olean",
                    spec_sha256=spec_sha,
                    spec_olean_sha256="",
                    cache_hit=False,
                    duration_s=time.monotonic() - t0,
                    sandbox_backend=self._default_sandbox_backend,
                    error=(
                        f"Spec integrity violation: {field_label} may not declare or reference reserved "
                        "Spec symbols (`TargetStatement`, `NegatedTargetStatement`, `WitnessStatement`)."
                    ),
                )

        if not _has_balanced_expression_delimiters(spec.target_statement):
            return PreparedSpec(
                spec_dir=self.spec_cache_dir,
                spec_olean=self.spec_cache_dir / "missing.olean",
                spec_sha256=spec_sha,
                spec_olean_sha256="",
                cache_hit=False,
                duration_s=time.monotonic() - t0,
                sandbox_backend=self._default_sandbox_backend,
                error="Spec integrity violation: unbalanced delimiters in target_statement.",
            )

        if spec.witness_statement is not None and not _has_balanced_expression_delimiters(spec.witness_statement):
            return PreparedSpec(
                spec_dir=self.spec_cache_dir,
                spec_olean=self.spec_cache_dir / "missing.olean",
                spec_sha256=spec_sha,
                spec_olean_sha256="",
                cache_hit=False,
                duration_s=time.monotonic() - t0,
                sandbox_backend=self._default_sandbox_backend,
                error="Spec integrity violation: unbalanced delimiters in witness_statement.",
            )

        if spec.witness_statement is not None and (
            spec.witness_binder_count is None
            or spec.witness_hypothesis_count is None
            or spec.witness_binder_count < 1
            or spec.witness_hypothesis_count < 1
        ):
            return PreparedSpec(
                spec_dir=self.spec_cache_dir,
                spec_olean=self.spec_cache_dir / "missing.olean",
                spec_sha256=spec_sha,
                spec_olean_sha256="",
                cache_hit=False,
                duration_s=time.monotonic() - t0,
                sandbox_backend=self._default_sandbox_backend,
                error=(
                    "Spec integrity violation: WitnessStatement requires explicit witness_binder_count >= 1 "
                    "and witness_hypothesis_count >= 1 from StructuredAnalysisProblem."
                ),
                failure_phase="spec_verify",
            )

        hygiene_err = _check_source_sorry_hygiene(spec_src, label="Locked Spec", is_spec=True)
        if hygiene_err is not None:
            return PreparedSpec(
                spec_dir=self.spec_cache_dir,
                spec_olean=self.spec_cache_dir / "missing.olean",
                spec_sha256=spec_sha,
                spec_olean_sha256="",
                cache_hit=False,
                duration_s=time.monotonic() - t0,
                sandbox_backend=self._default_sandbox_backend,
                error=hygiene_err,
            )

        checker_sha, manifest_sha = self._current_artifact_digests()
        cache_key = _sha256_bytes(
            json.dumps(
                {
                    "policy_version": _POLICY_VERSION,
                    "spec_sha256": spec_sha,
                    "toolchain": self.toolchain,
                    "lean_binary_version": self._lean_binary_version,
                    "lake_manifest_sha256": manifest_sha,
                    "checker_binary_sha256": checker_sha,
                    "spec_module": spec_module,
                },
                sort_keys=True,
            ).encode("utf-8")
        )[:32]

        entry_dir = self.spec_cache_dir / cache_key
        spec_lean = entry_dir / f"{spec_module}.lean"
        spec_olean = entry_dir / f"{spec_module}.olean"
        meta_file = entry_dir / "meta.json"
        lock_file = self.spec_cache_dir / f"{cache_key}.lock"

        def _try_load_cache() -> PreparedSpec | None:
            if not (spec_lean.is_file() and spec_olean.is_file() and meta_file.is_file()):
                return None
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    return None
                actual_lean_sha = _sha256_file(spec_lean)
                actual_sha = _sha256_file(spec_olean)
                cached_expr_sha = meta.get("target_expr_sha256")
                cached_canon_expr = meta.get("target_canonical_expr")
                cached_hmac = meta.get("cache_hmac")
                if not (
                    meta.get("policy_version") == _POLICY_VERSION
                    and actual_lean_sha == spec_sha
                    and meta.get("spec_sha256") == spec_sha
                    and meta.get("spec_olean_sha256") == actual_sha
                    and meta.get("toolchain") == self.toolchain
                    and meta.get("lean_binary_version") == self._lean_binary_version
                    and meta.get("lake_manifest_sha256") == manifest_sha
                    and meta.get("checker_binary_sha256") == checker_sha
                    and isinstance(cached_expr_sha, str)
                    and bool(_HEX64_RE.fullmatch(cached_expr_sha))
                    and isinstance(cached_canon_expr, str)
                    and bool(cached_canon_expr.strip())
                    and _sha256_bytes(cached_canon_expr.encode("utf-8")) == cached_expr_sha
                    and isinstance(cached_hmac, str)
                    and bool(_HEX64_RE.fullmatch(cached_hmac))
                ):
                    return None
                expected_hmac = self._compute_cache_hmac(
                    spec_module=spec_module,
                    spec_sha=spec_sha,
                    olean_sha=actual_sha,
                    target_canonical_expr=cached_canon_expr,
                    target_expr_sha=cached_expr_sha,
                    manifest_sha=manifest_sha,
                    checker_sha=checker_sha,
                )
                if not hmac.compare_digest(cached_hmac, expected_hmac):
                    return None
            except (OSError, json.JSONDecodeError, TypeError, ValueError, RecursionError):
                return None

            if verify_cached_audit:
                # Re-derive target_canonical_expr directly from Spec.olean via coscientist-checker
                # so even consistent tampering of BOTH meta.json fields is caught (Astra Pass 11 M11.1!).
                rem_verify_s = lock_deadline - time.monotonic()
                if rem_verify_s <= 0:
                    return PreparedSpec(
                        spec_dir=entry_dir,
                        spec_olean=spec_olean,
                        spec_sha256=spec_sha,
                        spec_olean_sha256="",
                        cache_hit=False,
                        duration_s=time.monotonic() - t0,
                        sandbox_backend=str(meta.get("sandbox_backend", self._default_sandbox_backend)),
                        error=f"Spec deadline ({effective_timeout:.3f}s) exhausted before cached Spec kernel audit.",
                        timed_out=True,
                        infrastructure_failure=True,
                        failure_phase="spec_verify",
                    )
                live_canon, audit_err, audit_to, audit_infra, audit_sb_backend = self._audit_spec_olean(
                    spec_module=spec_module,
                    spec_olean=spec_olean,
                    spec_dir=entry_dir,
                    timeout_s=rem_verify_s,
                )
                if audit_to or audit_infra:
                    return PreparedSpec(
                        spec_dir=entry_dir,
                        spec_olean=spec_olean,
                        spec_sha256=spec_sha,
                        spec_olean_sha256="",
                        cache_hit=False,
                        duration_s=time.monotonic() - t0,
                        sandbox_backend=audit_sb_backend,
                        error=audit_err,
                        timed_out=audit_to,
                        infrastructure_failure=audit_infra,
                        failure_phase="spec_verify",
                    )
                if audit_err is not None or live_canon is None:
                    return None
                live_expr_sha = _sha256_bytes(live_canon.encode("utf-8"))
                if live_expr_sha != cached_expr_sha or live_canon != cached_canon_expr:
                    return None

            return PreparedSpec(
                spec_dir=entry_dir,
                spec_olean=spec_olean,
                spec_sha256=spec_sha,
                spec_olean_sha256=actual_sha,
                cache_hit=True,
                duration_s=time.monotonic() - t0,
                sandbox_backend=str(meta.get("sandbox_backend", self._default_sandbox_backend)),
                target_expr_sha256=cached_expr_sha,
            )

        cached = _try_load_cache()
        if cached is not None:
            return cached

        with lock_file.open("a+b") as lf:
            if not _acquire_lock_with_deadline(lf.fileno(), lock_deadline):
                return PreparedSpec(
                    spec_dir=entry_dir,
                    spec_olean=spec_olean,
                    spec_sha256=spec_sha,
                    spec_olean_sha256="",
                    cache_hit=False,
                    duration_s=time.monotonic() - t0,
                    sandbox_backend=self._default_sandbox_backend,
                    error=f"Timed out waiting for Spec cache lock after {effective_timeout:.3f}s.",
                    timed_out=True,
                    infrastructure_failure=True,
                )
            try:
                cached_locked = _try_load_cache()
                if cached_locked is not None:
                    return cached_locked

                rem_compile_s = lock_deadline - time.monotonic()
                if rem_compile_s <= 0:
                    return PreparedSpec(
                        spec_dir=entry_dir,
                        spec_olean=spec_olean,
                        spec_sha256=spec_sha,
                        spec_olean_sha256="",
                        cache_hit=False,
                        duration_s=time.monotonic() - t0,
                        sandbox_backend=self._default_sandbox_backend,
                        error=f"Spec deadline ({effective_timeout:.3f}s) exhausted while acquiring cache lock.",
                        timed_out=True,
                        infrastructure_failure=True,
                    )

                with tempfile.TemporaryDirectory(
                    prefix=f"build_{cache_key}_", dir=str(self.spec_cache_dir)
                ) as build_tmp_str:
                    build_dir = Path(build_tmp_str).resolve()
                    tmp_lean = build_dir / f"{spec_module}.lean"
                    tmp_olean = build_dir / f"{spec_module}.olean"
                    tmp_lean.write_text(spec_src, encoding="utf-8")

                    try:
                        sb = run_sandboxed_lean_compile(
                            lean_bin=self._lean_bin,
                            candidate_file=tmp_lean,
                            output_olean=tmp_olean,
                            lean_path=f"{build_dir}{os.pathsep}{self._base_lean_path}",
                            writable_dir=build_dir,
                            spec_dir=build_dir,
                            repo_root=self.repo_root,
                            elan_dir=self._elan_dir,
                            timeout_s=rem_compile_s,
                            max_heartbeats=self.max_heartbeats,
                            require_os_sandbox=self.require_os_sandbox,
                        )
                    except SandboxUnavailableError as exc:
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            sandbox_backend="unavailable",
                            error=str(exc),
                            infrastructure_failure=True,
                        )

                    if sb.timed_out:
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            sandbox_backend=sb.sandbox_backend,
                            error=f"Locked Spec.lean compilation timed out after {rem_compile_s:.3f}s.",
                            timed_out=True,
                            infrastructure_failure=True,
                        )
                    if _is_sandbox_startup_error(sb.returncode, sb.stderr, sb.sandbox_backend):
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            sandbox_backend=sb.sandbox_backend,
                            error=f"Spec compiler infrastructure/sandbox failure (rc={sb.returncode}): {(sb.stderr or sb.stdout).strip()[:1000]}",
                            infrastructure_failure=True,
                        )
                    if sb.returncode != 0 or not tmp_olean.is_file():
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            sandbox_backend=sb.sandbox_backend,
                            error=f"Locked Spec.lean failed to compile (rc={sb.returncode}): {(sb.stderr or sb.stdout).strip()[:1000]}",
                        )
                    if _compiler_reported_sorry(sb.stdout, sb.stderr):
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            sandbox_backend=sb.sandbox_backend,
                            error="Locked Spec.lean emitted `declaration uses 'sorry'` warning.",
                        )

                    # Kernel-replay and axiom-audit Spec.olean ONCE before caching (closes Astra Pass 7 H5)!
                    rem_audit_s = lock_deadline - time.monotonic()
                    if rem_audit_s <= 0:
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            sandbox_backend=sb.sandbox_backend,
                            error=f"Spec deadline ({effective_timeout:.3f}s) exhausted before Spec kernel audit.",
                            timed_out=True,
                            infrastructure_failure=True,
                            failure_phase="spec_verify",
                        )
                    raw_canon_expr, audit_err, audit_to, audit_infra, audit_sb_backend = self._audit_spec_olean(
                        spec_module=spec_module,
                        spec_olean=tmp_olean,
                        spec_dir=build_dir,
                        timeout_s=rem_audit_s,
                    )
                    if audit_err is not None or raw_canon_expr is None:
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            sandbox_backend=audit_sb_backend,
                            error=audit_err or "Locked Spec failed kernel replay / axiom audit.",
                            timed_out=audit_to,
                            infrastructure_failure=audit_infra,
                            failure_phase="spec_verify",
                        )

                    target_expr_sha = _sha256_bytes(raw_canon_expr.encode("utf-8"))
                    olean_sha = _sha256_file(tmp_olean)
                    if entry_dir.exists():
                        try:
                            os.chmod(entry_dir, 0o700)
                        except OSError:
                            pass
                    entry_dir.mkdir(parents=True, exist_ok=True)
                    final_lean = entry_dir / f"{spec_module}.lean"
                    final_olean = entry_dir / f"{spec_module}.olean"
                    for p in (final_lean, final_olean, meta_file):
                        if p.exists():
                            os.chmod(p, 0o600)
                    os.replace(tmp_lean, final_lean)
                    os.replace(tmp_olean, final_olean)
                    cache_hmac = self._compute_cache_hmac(
                        spec_module=spec_module,
                        spec_sha=spec_sha,
                        olean_sha=olean_sha,
                        target_canonical_expr=raw_canon_expr,
                        target_expr_sha=target_expr_sha,
                        manifest_sha=manifest_sha,
                        checker_sha=checker_sha,
                    )
                    meta_tmp = entry_dir / "meta.json.tmp"
                    meta_tmp.write_text(
                        json.dumps(
                            {
                                "policy_version": _POLICY_VERSION,
                                "spec_sha256": spec_sha,
                                "spec_olean_sha256": olean_sha,
                                "target_canonical_expr": raw_canon_expr,
                                "target_expr_sha256": target_expr_sha,
                                "toolchain": self.toolchain,
                                "lean_binary_version": self._lean_binary_version,
                                "lake_manifest_sha256": manifest_sha,
                                "checker_binary_sha256": checker_sha,
                                "cache_hmac": cache_hmac,
                                "sandbox_backend": sb.sandbox_backend,
                            },
                            sort_keys=True,
                        ),
                        encoding="utf-8",
                    )
                    os.replace(meta_tmp, meta_file)
                    os.chmod(final_lean, 0o444)
                    os.chmod(final_olean, 0o444)
                    os.chmod(meta_file, 0o444)
                    os.chmod(entry_dir, 0o555)

                    return PreparedSpec(
                        spec_dir=entry_dir,
                        spec_olean=final_olean,
                        spec_sha256=spec_sha,
                        spec_olean_sha256=olean_sha,
                        cache_hit=False,
                        duration_s=time.monotonic() - t0,
                        sandbox_backend=sb.sandbox_backend,
                        target_expr_sha256=target_expr_sha,
                    )
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def grade(
        self,
        *,
        spec: ProblemSpec,
        candidate_code: str,
        mode: ClaimMode = ClaimMode.PROOF,
        deadline_s: float | None = None,
    ) -> GradeResult:
        t_total = time.monotonic()
        spec_module = "Spec"
        expected_const, submission_const, claim_kind = self._expected_submission_and_kind(mode, spec_module)
        spec_src = render_locked_spec_lean(spec, spec_module=spec_module)
        spec_sha = _sha256_bytes(spec_src.encode("utf-8"))
        cand_sha = _sha256_bytes(candidate_code.encode("utf-8"))
        checker_sha, manifest_sha = self._current_artifact_digests()

        base_fields = dict(
            problem_id=spec.problem_id,
            mode=mode,
            toolchain_version=self.toolchain,
            lean_binary_version=self._lean_binary_version,
            checker_binary_sha256=checker_sha,
            lake_manifest_sha256=manifest_sha,
            spec_sha256=spec_sha,
            candidate_sha256=cand_sha,
        )

        if mode == ClaimMode.WITNESS and not spec.witness_statement:
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.SPEC_ERROR,
                verified=False,
                failure_phase="spec_compile",
                sandbox_backend=self._default_sandbox_backend,
                total_duration_s=time.monotonic() - t_total,
                error="ProblemSpec has no witness_statement defined for WITNESS mode.",
            )

        cand_hygiene_err = _check_source_sorry_hygiene(candidate_code, label="Candidate", is_spec=False)
        if cand_hygiene_err is not None:
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.REJECTED,
                verified=False,
                failure_phase="candidate_compile",
                sandbox_backend=self._default_sandbox_backend,
                total_duration_s=time.monotonic() - t_total,
                error=cand_hygiene_err,
            )

        def _remaining(default_timeout: float) -> float:
            if deadline_s is None:
                return default_timeout
            return min(default_timeout, max(0.001, deadline_s - time.monotonic()))

        if deadline_s is not None and time.monotonic() >= deadline_s:
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.TIMEOUT,
                verified=False,
                infrastructure_failure=True,
                failure_phase="spec_compile",
                sandbox_backend=self._default_sandbox_backend,
                total_duration_s=time.monotonic() - t_total,
                error="Wall-clock deadline already expired before spec preparation.",
            )

        # 1. Prepare or fetch locked Spec.olean from immutable process-safe cache.
        # (`grade()` replays Spec.olean directly via coscientist-checker in Step 3 and never relies
        # on cached `target_expr_sha256`, so `verify_cached_audit=False` avoids redundant subprocesses.)
        prepared = self.prepare_locked_spec(
            spec,
            spec_module=spec_module,
            timeout_s=_remaining(self.spec_timeout_s),
            verify_cached_audit=False,
        )
        if prepared.timed_out:
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.TIMEOUT,
                verified=False,
                infrastructure_failure=True,
                failure_phase=prepared.failure_phase,  # type: ignore[arg-type]
                sandbox_backend=prepared.sandbox_backend,
                spec_cache_hit=prepared.cache_hit,
                spec_duration_s=prepared.duration_s,
                total_duration_s=time.monotonic() - t_total,
                error=prepared.error,
            )
        if prepared.error is not None:
            outcome = GradeOutcome.SANDBOX_ERROR if prepared.infrastructure_failure else GradeOutcome.SPEC_ERROR
            # Preserve `spec_verify` phase even for checker-protocol infrastructure failures (closes Astra Pass 9 L9.1)!
            eff_phase = (
                prepared.failure_phase
                if prepared.failure_phase == "spec_verify"
                else ("sandbox" if prepared.infrastructure_failure else prepared.failure_phase)
            )
            return GradeResult(
                **base_fields,
                outcome=outcome,
                verified=False,
                infrastructure_failure=prepared.infrastructure_failure,
                failure_phase=eff_phase,  # type: ignore[arg-type]
                sandbox_backend=prepared.sandbox_backend,
                spec_cache_hit=prepared.cache_hit,
                spec_duration_s=prepared.duration_s,
                total_duration_s=time.monotonic() - t_total,
                error=prepared.error,
            )

        spec_dir = prepared.spec_dir
        spec_olean = prepared.spec_olean
        spec_olean_sha_before = prepared.spec_olean_sha256
        trusted_lean_path = f"{spec_dir}{os.pathsep}{self._base_lean_path}"

        with tempfile.TemporaryDirectory(prefix="coscientist_cand_") as cand_tmp_str:
            cand_dir = Path(cand_tmp_str).resolve()
            cand_file = cand_dir / "Candidate.lean"
            cand_olean = cand_dir / "Candidate.olean"
            cand_file.write_text(candidate_code, encoding="utf-8")

            if deadline_s is not None and time.monotonic() >= deadline_s:
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.TIMEOUT,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="candidate_compile",
                    sandbox_backend=prepared.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_duration_s=prepared.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error="Wall-clock deadline expired before candidate compilation.",
                )

            # 2. Compile untrusted Candidate.lean inside OS sandbox.
            compile_timeout = _remaining(self.compile_timeout_s)
            try:
                sb = run_sandboxed_lean_compile(
                    lean_bin=self._lean_bin,
                    candidate_file=cand_file,
                    output_olean=cand_olean,
                    lean_path=trusted_lean_path,
                    writable_dir=cand_dir,
                    spec_dir=spec_dir,
                    repo_root=self.repo_root,
                    elan_dir=self._elan_dir,
                    timeout_s=compile_timeout,
                    max_heartbeats=self.max_heartbeats,
                    require_os_sandbox=self.require_os_sandbox,
                )
            except SandboxUnavailableError as exc:
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.SANDBOX_ERROR,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="sandbox",
                    sandbox_backend="unavailable",
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_duration_s=prepared.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error=str(exc),
                )

            spec_olean_sha_after = _sha256_file(spec_olean)
            if spec_olean_sha_after != spec_olean_sha_before:
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.SANDBOX_ERROR,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="sandbox",
                    sandbox_backend=sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error="SECURITY VIOLATION: Spec.olean hash changed during candidate compilation.",
                )

            if sb.timed_out:
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.TIMEOUT,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="candidate_compile",
                    sandbox_backend=sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error=f"Candidate compilation timed out after {compile_timeout:.3f}s.",
                    compiler_stderr=sb.stderr[-4000:] if sb.stderr else None,
                )

            if _is_sandbox_startup_error(sb.returncode, sb.stderr, sb.sandbox_backend):
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.SANDBOX_ERROR,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="sandbox" if sb.returncode > 0 else "candidate_compile",
                    sandbox_backend=sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error=f"Candidate compile infrastructure/sandbox failure (rc={sb.returncode}).",
                    compiler_stderr=(sb.stderr or sb.stdout)[-4000:],
                )

            if sb.returncode != 0 or not cand_olean.is_file():
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.REJECTED,
                    verified=False,
                    failure_phase="candidate_compile",
                    sandbox_backend=sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error=f"Candidate failed Lean compilation (rc={sb.returncode}).",
                    compiler_stderr=(sb.stderr or sb.stdout)[-4000:],
                )

            if _compiler_reported_sorry(sb.stdout, sb.stderr):
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.REJECTED,
                    verified=False,
                    failure_phase="candidate_compile",
                    sandbox_backend=sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error="Candidate emitted `declaration uses 'sorry'` compiler warning.",
                    compiler_stderr=(sb.stderr or sb.stdout)[-4000:],
                )

            cand_olean_sha = _sha256_file(cand_olean)

            if deadline_s is not None and time.monotonic() >= deadline_s:
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.TIMEOUT,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="kernel_verify",
                    sandbox_backend=sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    candidate_olean_sha256=cand_olean_sha,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error="Wall-clock deadline expired before kernel verification.",
                )

            # 3. Run `coscientist-checker` (replays BOTH Spec.olean AND Candidate.olean!) inside read-only OS sandbox.
            # Notice LEAN_PATH passes ONLY `_base_lean_path` (immutable Mathlib/Init), NOT spec_dir or cand_dir!
            verify_timeout = _remaining(self.verify_timeout_s)
            try:
                ver_sb = run_sandboxed_checker(
                    checker_bin=self.checker_bin,
                    lean_bin=self._lean_bin,
                    spec_module=spec_module,
                    spec_olean=spec_olean,
                    candidate_olean=cand_olean,
                    submission_const=submission_const,
                    expected_const=expected_const,
                    claim_kind=claim_kind,
                    trusted_lean_path=self._base_lean_path,
                    spec_dir=spec_dir,
                    candidate_dir=cand_dir,
                    repo_root=self.repo_root,
                    elan_dir=self._elan_dir,
                    timeout_s=verify_timeout,
                    require_os_sandbox=self.require_os_sandbox,
                )
            except SandboxUnavailableError as exc:
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.SANDBOX_ERROR,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="sandbox",
                    sandbox_backend="unavailable",
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    candidate_olean_sha256=cand_olean_sha,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error=str(exc),
                )

            if ver_sb.timed_out:
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.TIMEOUT,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="kernel_verify",
                    sandbox_backend=ver_sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    candidate_olean_sha256=cand_olean_sha,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    verify_duration_s=ver_sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error=f"Trusted kernel verification timed out after {verify_timeout:.3f}s.",
                    compiler_stderr=ver_sb.stderr[-2000:] if ver_sb.stderr else None,
                )

            raw_out = ver_sb.stdout.strip()
            payload: dict | None = None
            if raw_out:
                try:
                    parsed = json.loads(raw_out)
                    if isinstance(parsed, dict) and type(parsed.get("ok")) is bool:
                        payload = parsed
                except (json.JSONDecodeError, ValueError, RecursionError):
                    payload = None

            # Strict schema & return-code consistency validation for BOTH positive AND negative checker
            # verdicts (closes Astra H5, Pass 5 L1, Pass 9 M9.1, Pass 10 M10.2 & Pass 11 M11.2):
            # - `rc == 0` MUST pair with `ok is True`; `rc != 0` MUST pair with `ok is False`.
            # - Positive verdict requires exact constants, strict positive int replay counts, allowlisted
            #   axioms, and valid unpadded imports containing Spec without Lean/Lake/Elan roots.
            # - Negative verdict requires `error` in `None|str`, `axioms` (if present) `list[str]`,
            #   `candidate_imports` (if present) `list[str]`, and replay counts (if present) strict `int >= 0`.
            rc_consistent = payload is not None and (
                (ver_sb.returncode == 0 and payload["ok"] is True)
                or (ver_sb.returncode != 0 and payload["ok"] is False)
            )
            raw_axioms = payload.get("axioms") if payload is not None else None
            raw_imports = payload.get("candidate_imports") if payload is not None else None
            axioms_ok = isinstance(raw_axioms, list) and all(
                isinstance(ax, str) and ax in _ALLOWED_SPEC_AXIOMS for ax in raw_axioms
            )
            imports_ok = (
                isinstance(raw_imports, list)
                and all(
                    isinstance(imp, str)
                    and imp == imp.strip()
                    and bool(_VALID_LEAN_MODULE_RE.fullmatch(imp))
                    for imp in raw_imports
                )
                and spec_module in raw_imports
                and not any(imp.split(".", 1)[0] in ("Lean", "Lake", "Elan") for imp in raw_imports)
            )
            positive_schema_valid = (
                rc_consistent
                and payload is not None
                and payload["ok"] is True
                and payload.get("error") is None
                and payload.get("submission_const") == submission_const
                and payload.get("expected_const") == expected_const
                and type(payload.get("replayed_constants")) is int
                and payload["replayed_constants"] >= 1
                and type(payload.get("spec_replayed_constants")) is int
                and payload["spec_replayed_constants"] >= 1
                and axioms_ok
                and imports_ok
            )
            negative_schema_valid = (
                rc_consistent
                and payload is not None
                and payload["ok"] is False
                and (payload.get("error") is None or isinstance(payload.get("error"), str))
                and (
                    "axioms" not in payload
                    or (isinstance(raw_axioms, list) and all(isinstance(ax, str) for ax in raw_axioms))
                )
                and (
                    "candidate_imports" not in payload
                    or (isinstance(raw_imports, list) and all(isinstance(imp, str) for imp in raw_imports))
                )
                and (
                    "replayed_constants" not in payload
                    or (type(payload.get("replayed_constants")) is int and payload["replayed_constants"] >= 0)
                )
                and (
                    "spec_replayed_constants" not in payload
                    or (type(payload.get("spec_replayed_constants")) is int and payload["spec_replayed_constants"] >= 0)
                )
            )

            if (
                _is_sandbox_startup_error(ver_sb.returncode, ver_sb.stderr, ver_sb.sandbox_backend)
                or payload is None
                or not rc_consistent
                or (payload["ok"] is True and not positive_schema_valid)
                or (payload["ok"] is False and not negative_schema_valid)
            ):
                return GradeResult(
                    **base_fields,
                    outcome=GradeOutcome.SANDBOX_ERROR,
                    verified=False,
                    infrastructure_failure=True,
                    failure_phase="kernel_verify",
                    sandbox_backend=ver_sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    candidate_olean_sha256=cand_olean_sha,
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    verify_duration_s=ver_sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error=(
                        f"Trusted checker infrastructure/protocol failure (rc={ver_sb.returncode}, "
                        f"valid_json={payload is not None}): {(ver_sb.stderr or ver_sb.stdout).strip()[:1000]}"
                    ),
                    compiler_stderr=ver_sb.stderr[-2000:] if ver_sb.stderr else None,
                )

            if positive_schema_valid:
                assert payload is not None
                if mode == ClaimMode.PROOF:
                    ok_outcome = GradeOutcome.PROVED
                elif mode == ClaimMode.DISPROOF:
                    ok_outcome = GradeOutcome.DISPROVED
                else:
                    ok_outcome = GradeOutcome.WITNESS_VERIFIED
                return GradeResult(
                    **base_fields,
                    outcome=ok_outcome,
                    verified=True,
                    sandbox_backend=ver_sb.sandbox_backend,
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    candidate_olean_sha256=cand_olean_sha,
                    axioms=tuple(payload["axioms"]),
                    replayed_constants=int(payload["replayed_constants"]),
                    candidate_imports=tuple(payload["candidate_imports"]),
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    verify_duration_s=ver_sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                )

            assert payload is not None
            err_msg = payload.get("error") or f"coscientist-checker rejected candidate (rc={ver_sb.returncode})."
            is_spec_phase_rejection = (
                err_msg.startswith("Locked Spec")
                or err_msg.startswith("Spec integrity violation")
                or err_msg.startswith("Locked expected statement")
                or "in Locked Spec:" in err_msg
            )
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.SPEC_ERROR if is_spec_phase_rejection else GradeOutcome.REJECTED,
                verified=False,
                failure_phase="spec_verify" if is_spec_phase_rejection else "kernel_verify",
                sandbox_backend=ver_sb.sandbox_backend,
                spec_cache_hit=prepared.cache_hit,
                spec_olean_sha256_before=spec_olean_sha_before,
                spec_olean_sha256_after=spec_olean_sha_after,
                candidate_olean_sha256=cand_olean_sha,
                axioms=tuple(payload.get("axioms", ())),
                replayed_constants=int(payload.get("replayed_constants", 0)),
                candidate_imports=tuple(payload.get("candidate_imports", ())),
                spec_duration_s=prepared.duration_s,
                compile_duration_s=sb.duration_s,
                verify_duration_s=ver_sb.duration_s,
                total_duration_s=time.monotonic() - t_total,
                error=err_msg,
                compiler_stderr=sb.stderr[-2000:] if sb.stderr else None,
            )
