from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from coscientist.grader.models import ClaimMode, GradeOutcome, GradeResult, ProblemSpec
from coscientist.grader.sandbox import run_sandboxed_checker, run_sandboxed_lean_compile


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
    """
    Enforce Section 5.1: refuse unpatched Lean 4.34.0 or earlier toolchains/binaries.
    Accepts Lean v4.34.1+ (e.g. v4.36.0, v4.37.1).
    """
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", version_text)
    if not m:
        raise ValueError(f"Unrecognized Lean version string: {version_text!r}")
    ver = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if ver < (4, 34, 1):
        raise ValueError(
            f"Refusing unpatched/legacy Lean version {version_text!r}; minimum soundness-patched version is v4.34.1."
        )


def render_locked_spec_lean(spec: ProblemSpec, *, spec_module: str = "Spec") -> str:
    """
    Generate the locked `Spec.lean` source compiled in an immutable read-only directory.
    - `Spec.TargetStatement : Prop` is the exact closed proposition P.
    - `Spec.NegatedTargetStatement : Prop := ¬ Spec.TargetStatement` is the canonical universal-closure negation ¬P.
    - `Spec.WitnessStatement : Prop` (optional) is the non-vacuity satisfiability obligation.
    """
    lines: list[str] = [f"import {imp}" for imp in spec.imports]
    lines.append("")
    lines.append(f"namespace {spec_module}")
    if spec.prelude_code.strip():
        lines.append(spec.prelude_code.rstrip())
        lines.append("")
    lines.append("def TargetStatement : Prop :=")
    for stmt_line in spec.target_statement.splitlines():
        lines.append(f"  {stmt_line}")
    lines.append("")
    lines.append("def NegatedTargetStatement : Prop := ¬ TargetStatement")
    if spec.witness_statement is not None:
        lines.append("")
        lines.append("def WitnessStatement : Prop :=")
        for w_line in spec.witness_statement.splitlines():
            lines.append(f"  {w_line}")
    lines.append("")
    lines.append(f"end {spec_module}")
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class PreparedSpec:
    spec_dir: Path
    spec_olean: Path
    spec_sha256: str
    spec_olean_sha256: str
    cache_hit: bool
    duration_s: float
    error: str | None = None
    timed_out: bool = False


class TrustedGrader:
    """
    Isolated, kernel-replaying Lean 4 Trusted Grader (Gate 1).

    Security & reliability architecture:
    1. Enforces soundness-patched Lean version (>= v4.34.1) on BOTH `lean-toolchain`
       and the actual resolved `lean --version` binary, pinning `coscientist-checker`
       and `lake-manifest.json` SHA-256 digests on every GradeResult.
    2. Compiles locked `Spec.lean` into a process-safe, content-addressed read-only cache
       (atomic publication under `fcntl.flock`), eliminating redundant full-Mathlib recompiles
       while hashing `Spec.olean` before and after candidate compilation.
    3. Compiles untrusted `Candidate.lean` inside a thread-safe OS sandbox (no `preexec_fn`,
       Seatbelt network/write/secret-read isolation, bounded output capture, hard process-group kill).
    4. Runs `coscientist-checker` itself inside a read-only, no-network OS sandbox, never calling
       `importModules` on candidate `.olean`, replaying every constant through the Lean 4.36.0 kernel,
       and auditing both the target theorem AND every other candidate declaration to strictly
       `{propext, Classical.choice, Quot.sound}`.
    5. Converts all timeout paths (`spec_compile`, `candidate_compile`, `kernel_verify`) into
       structured `GradeResult` verdicts tagged `infrastructure_failure=True` (never uncaught exceptions).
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
    ) -> None:
        self.repo_root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
        self.lean_dir = self.repo_root / "lean"
        self.toolchain = _parse_toolchain_version(self.lean_dir)
        _check_soundness_patched_toolchain(self.toolchain)

        self.compile_timeout_s = compile_timeout_s
        self.verify_timeout_s = verify_timeout_s
        self.spec_timeout_s = spec_timeout_s
        self.max_heartbeats = max_heartbeats
        self.require_os_sandbox = require_os_sandbox

        self.checker_bin = self.lean_dir / ".lake" / "build" / "bin" / "coscientist-checker"
        if not self.checker_bin.is_file():
            raise FileNotFoundError(
                f"Trusted checker binary not built at {self.checker_bin}. Run `cd lean && lake build coscientist-checker`."
            )
        self.checker_binary_sha256 = _sha256_file(self.checker_bin)
        manifest_path = self.lean_dir / "lake-manifest.json"
        self.lake_manifest_sha256 = _sha256_file(manifest_path) if manifest_path.is_file() else ""

        self._base_lean_path, self._lean_bin, self._lean_binary_version, self._elan_dir = self._resolve_lake_env()
        _check_soundness_patched_toolchain(self._lean_binary_version)

        default_cache = Path(tempfile.gettempdir()) / "coscientist_spec_cache_v1"
        self.spec_cache_dir = (spec_cache_dir or default_cache).resolve()
        self.spec_cache_dir.mkdir(parents=True, exist_ok=True)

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
    def _expected_and_submission_names(mode: ClaimMode, spec_module: str = "Spec") -> tuple[str, str]:
        if mode == ClaimMode.PROOF:
            return f"{spec_module}.TargetStatement", "Submission.proof"
        if mode == ClaimMode.DISPROOF:
            return f"{spec_module}.NegatedTargetStatement", "Submission.disproof"
        if mode == ClaimMode.WITNESS:
            return f"{spec_module}.WitnessStatement", "Submission.witness"
        raise ValueError(f"Unsupported mode: {mode}")

    def prepare_locked_spec(
        self,
        spec: ProblemSpec,
        *,
        spec_module: str = "Spec",
        timeout_s: float | None = None,
    ) -> PreparedSpec:
        """
        Compile (or retrieve from immutable process-safe cache) the locked `Spec.olean`.
        Never raises `TimeoutExpired` — returns a structured `PreparedSpec` with `timed_out=True`.
        """
        t0 = time.monotonic()
        spec_src = render_locked_spec_lean(spec, spec_module=spec_module)
        spec_sha = _sha256_bytes(spec_src.encode("utf-8"))
        cache_key = _sha256_bytes(
            json.dumps(
                {
                    "spec_sha256": spec_sha,
                    "toolchain": self.toolchain,
                    "lean_binary_version": self._lean_binary_version,
                    "lake_manifest_sha256": self.lake_manifest_sha256,
                    "spec_module": spec_module,
                },
                sort_keys=True,
            ).encode("utf-8")
        )[:32]

        entry_dir = self.spec_cache_dir / cache_key
        spec_olean = entry_dir / f"{spec_module}.olean"
        meta_file = entry_dir / "meta.json"
        lock_file = self.spec_cache_dir / f"{cache_key}.lock"

        # Fast-path read-only cache check.
        if spec_olean.is_file() and meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                actual_sha = _sha256_file(spec_olean)
                if meta.get("spec_sha256") == spec_sha and meta.get("spec_olean_sha256") == actual_sha:
                    return PreparedSpec(
                        spec_dir=entry_dir,
                        spec_olean=spec_olean,
                        spec_sha256=spec_sha,
                        spec_olean_sha256=actual_sha,
                        cache_hit=True,
                        duration_s=time.monotonic() - t0,
                    )
            except (OSError, json.JSONDecodeError):
                pass

        effective_timeout = self.spec_timeout_s if timeout_s is None else max(0.001, timeout_s)
        with lock_file.open("a+b") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                # Re-check inside lock (single-producer build).
                if spec_olean.is_file() and meta_file.is_file():
                    try:
                        meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        actual_sha = _sha256_file(spec_olean)
                        if meta.get("spec_sha256") == spec_sha and meta.get("spec_olean_sha256") == actual_sha:
                            return PreparedSpec(
                                spec_dir=entry_dir,
                                spec_olean=spec_olean,
                                spec_sha256=spec_sha,
                                spec_olean_sha256=actual_sha,
                                cache_hit=True,
                                duration_s=time.monotonic() - t0,
                            )
                    except (OSError, json.JSONDecodeError):
                        pass

                with tempfile.TemporaryDirectory(
                    prefix=f"build_{cache_key}_", dir=str(self.spec_cache_dir)
                ) as build_tmp_str:
                    build_dir = Path(build_tmp_str).resolve()
                    tmp_lean = build_dir / f"{spec_module}.lean"
                    tmp_olean = build_dir / f"{spec_module}.olean"
                    tmp_lean.write_text(spec_src, encoding="utf-8")

                    # Compile Spec.lean inside the OS sandbox (with write restricted to build_dir)
                    # so even untrusted prelude/statement code cannot touch host or network.
                    sb = run_sandboxed_lean_compile(
                        lean_bin=self._lean_bin,
                        candidate_file=tmp_lean,
                        output_olean=tmp_olean,
                        lean_path=f"{build_dir}{os.pathsep}{self._base_lean_path}",
                        writable_dir=build_dir,
                        spec_dir=build_dir,
                        repo_root=self.repo_root,
                        elan_dir=self._elan_dir,
                        timeout_s=effective_timeout,
                        max_heartbeats=self.max_heartbeats,
                        require_os_sandbox=self.require_os_sandbox,
                    )
                    if sb.timed_out:
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            error=f"Locked Spec.lean compilation timed out after {effective_timeout}s.",
                            timed_out=True,
                        )
                    if sb.returncode != 0 or not tmp_olean.is_file():
                        return PreparedSpec(
                            spec_dir=entry_dir,
                            spec_olean=spec_olean,
                            spec_sha256=spec_sha,
                            spec_olean_sha256="",
                            cache_hit=False,
                            duration_s=time.monotonic() - t0,
                            error=f"Locked Spec.lean failed to compile (rc={sb.returncode}): {(sb.stderr or sb.stdout).strip()[:1000]}",
                        )

                    olean_sha = _sha256_file(tmp_olean)
                    # Atomically publish into entry_dir.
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
                    meta_tmp = entry_dir / "meta.json.tmp"
                    meta_tmp.write_text(
                        json.dumps(
                            {
                                "spec_sha256": spec_sha,
                                "spec_olean_sha256": olean_sha,
                                "toolchain": self.toolchain,
                                "lean_binary_version": self._lean_binary_version,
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
        expected_const, submission_const = self._expected_and_submission_names(mode, spec_module)
        spec_src = render_locked_spec_lean(spec, spec_module=spec_module)
        spec_sha = _sha256_bytes(spec_src.encode("utf-8"))
        cand_sha = _sha256_bytes(candidate_code.encode("utf-8"))

        base_fields = dict(
            problem_id=spec.problem_id,
            mode=mode,
            toolchain_version=self.toolchain,
            lean_binary_version=self._lean_binary_version,
            checker_binary_sha256=self.checker_binary_sha256,
            lake_manifest_sha256=self.lake_manifest_sha256,
            spec_sha256=spec_sha,
            candidate_sha256=cand_sha,
        )

        if mode == ClaimMode.WITNESS and not spec.witness_statement:
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.SPEC_ERROR,
                verified=False,
                failure_phase="spec_compile",
                total_duration_s=time.monotonic() - t_total,
                error="ProblemSpec has no witness_statement defined for WITNESS mode.",
            )

        def _remaining(default_timeout: float) -> float:
            if deadline_s is None:
                return default_timeout
            return min(default_timeout, max(0.001, deadline_s - time.monotonic()))

        # 1. Prepare or fetch locked Spec.olean from immutable process-safe cache.
        if deadline_s is not None and time.monotonic() >= deadline_s:
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.TIMEOUT,
                verified=False,
                infrastructure_failure=True,
                failure_phase="spec_compile",
                total_duration_s=time.monotonic() - t_total,
                error="Wall-clock deadline already expired before spec preparation.",
            )

        prepared = self.prepare_locked_spec(
            spec,
            spec_module=spec_module,
            timeout_s=_remaining(self.spec_timeout_s),
        )
        if prepared.timed_out:
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.TIMEOUT,
                verified=False,
                infrastructure_failure=True,
                failure_phase="spec_compile",
                spec_cache_hit=prepared.cache_hit,
                spec_duration_s=prepared.duration_s,
                total_duration_s=time.monotonic() - t_total,
                error=prepared.error,
            )
        if prepared.error is not None:
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.SPEC_ERROR,
                verified=False,
                failure_phase="spec_compile",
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
                    spec_cache_hit=prepared.cache_hit,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_duration_s=prepared.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                    error="Wall-clock deadline expired before candidate compilation.",
                )

            # 2. Compile untrusted Candidate.lean inside OS sandbox.
            compile_timeout = _remaining(self.compile_timeout_s)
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

            # 3. Run `coscientist-checker` itself inside a read-only, no-network OS sandbox.
            verify_timeout = _remaining(self.verify_timeout_s)
            ver_sb = run_sandboxed_checker(
                checker_bin=self.checker_bin,
                lean_bin=self._lean_bin,
                spec_module=spec_module,
                candidate_olean=cand_olean,
                submission_const=submission_const,
                expected_const=expected_const,
                trusted_lean_path=trusted_lean_path,
                spec_dir=spec_dir,
                candidate_dir=cand_dir,
                repo_root=self.repo_root,
                elan_dir=self._elan_dir,
                timeout_s=verify_timeout,
                require_os_sandbox=self.require_os_sandbox,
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
            try:
                # Strict single-JSON-object check: reject any unexpected extraneous stdout lines.
                payload = json.loads(raw_out) if raw_out else {}
                if not isinstance(payload, dict):
                    payload = {}
            except json.JSONDecodeError:
                payload = {}

            if ver_sb.returncode == 0 and payload.get("ok") is True:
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
                    axioms=tuple(payload.get("axioms", [])),
                    replayed_constants=int(payload.get("replayed_constants", 0)),
                    candidate_imports=tuple(payload.get("candidate_imports", [])),
                    spec_duration_s=prepared.duration_s,
                    compile_duration_s=sb.duration_s,
                    verify_duration_s=ver_sb.duration_s,
                    total_duration_s=time.monotonic() - t_total,
                )

            err_msg = payload.get("error") or (
                f"coscientist-checker rejected candidate (rc={ver_sb.returncode}): "
                f"{(ver_sb.stderr or ver_sb.stdout).strip()[:1000]}"
            )
            return GradeResult(
                **base_fields,
                outcome=GradeOutcome.REJECTED,
                verified=False,
                failure_phase="kernel_verify",
                sandbox_backend=ver_sb.sandbox_backend,
                spec_cache_hit=prepared.cache_hit,
                spec_olean_sha256_before=spec_olean_sha_before,
                spec_olean_sha256_after=spec_olean_sha_after,
                candidate_olean_sha256=cand_olean_sha,
                axioms=tuple(payload.get("axioms", [])),
                replayed_constants=int(payload.get("replayed_constants", 0)),
                candidate_imports=tuple(payload.get("candidate_imports", [])),
                spec_duration_s=prepared.duration_s,
                compile_duration_s=sb.duration_s,
                verify_duration_s=ver_sb.duration_s,
                total_duration_s=time.monotonic() - t_total,
                error=err_msg,
                compiler_stderr=sb.stderr[-2000:] if sb.stderr else None,
            )
