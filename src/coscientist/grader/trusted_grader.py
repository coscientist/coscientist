from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from coscientist.grader.models import ClaimMode, GradeOutcome, GradeResult, ProblemSpec
from coscientist.grader.sandbox import run_sandboxed_lean_compile


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _parse_toolchain_version(lean_dir: Path) -> str:
    tc_file = lean_dir / "lean-toolchain"
    if not tc_file.is_file():
        raise FileNotFoundError(f"Missing lean-toolchain at {tc_file}")
    return tc_file.read_text(encoding="utf-8").strip()


def _check_soundness_patched_toolchain(toolchain: str) -> None:
    """
    Enforce Section 5.1: refuse unpatched Lean 4.34.0 or earlier toolchains.
    Accepts `leanprover/lean4:v4.34.1+` (e.g. v4.36.0, v4.37.1).
    """
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", toolchain)
    if not m:
        raise ValueError(f"Unrecognized Lean toolchain version string: {toolchain!r}")
    ver = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if ver < (4, 34, 1):
        raise ValueError(
            f"Refusing unpatched/legacy Lean toolchain {toolchain!r}; minimum soundness-patched version is v4.34.1."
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
    lines.append(f"def TargetStatement : Prop :=")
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


class TrustedGrader:
    """
    Isolated, kernel-replaying Lean 4 Trusted Grader (Gate 1).

    Security architecture:
    1. Enforces soundness-patched Lean toolchain (>= v4.34.1).
    2. Compiles locked `Spec.lean` in a read-only directory and hashes `Spec.olean`.
    3. Compiles untrusted `Candidate.lean` in a separate OS-sandboxed subprocess
       (no network, scrubbed env, write-jailed to scratch dir, secret reads denied, CPU/wall limits).
    4. Verifies `Spec.olean` hash remained untouched after untrusted compilation.
    5. Invokes the prebuilt trusted binary `coscientist-checker`, which NEVER calls
       `importModules` on the candidate `.olean`; it reads raw `ModuleData`, validates
       imports & absence of shadowing/axioms/unsafe/partial declarations, replays EVERY
       candidate constant through the Lean 4 kernel (`Kernel.Environment.replay`),
       typechecks `_coscientist_kernel_verified_target : Spec.<Expected> := Submission.<Mode>`,
       and performs an exhaustive transitive axiom audit allowing ONLY
       `{propext, Classical.choice, Quot.sound}`.
    """

    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        compile_timeout_s: float = 60.0,
        verify_timeout_s: float = 60.0,
        max_heartbeats: int = 400_000,
    ) -> None:
        self.repo_root = (repo_root or Path(__file__).resolve().parents[3]).resolve()
        self.lean_dir = self.repo_root / "lean"
        self.toolchain = _parse_toolchain_version(self.lean_dir)
        _check_soundness_patched_toolchain(self.toolchain)

        self.compile_timeout_s = compile_timeout_s
        self.verify_timeout_s = verify_timeout_s
        self.max_heartbeats = max_heartbeats

        self.checker_bin = self.lean_dir / ".lake" / "build" / "bin" / "coscientist-checker"
        if not self.checker_bin.is_file():
            raise FileNotFoundError(
                f"Trusted checker binary not built at {self.checker_bin}. Run `cd lean && lake build coscientist-checker`."
            )

        self._base_lean_path, self._lean_bin, self._elan_dir = self._resolve_lake_env()

    def _resolve_lake_env(self) -> tuple[str, Path, Path]:
        proc = subprocess.run(
            ["lake", "env", "sh", "-c", 'printf "%s\\n%s\\n" "$LEAN_PATH" "$(which lean)"'],
            cwd=str(self.lean_dir),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            raise RuntimeError(f"Failed to resolve Lake environment: {proc.stdout!r} {proc.stderr!r}")
        lean_path = lines[0]
        lean_bin = Path(lines[1]).resolve()
        elan_dir = (Path.home() / ".elan").resolve()
        return lean_path, lean_bin, elan_dir

    @staticmethod
    def _expected_and_submission_names(mode: ClaimMode, spec_module: str = "Spec") -> tuple[str, str]:
        if mode == ClaimMode.PROOF:
            return f"{spec_module}.TargetStatement", "Submission.proof"
        if mode == ClaimMode.DISPROOF:
            return f"{spec_module}.NegatedTargetStatement", "Submission.disproof"
        if mode == ClaimMode.WITNESS:
            return f"{spec_module}.WitnessStatement", "Submission.witness"
        raise ValueError(f"Unsupported mode: {mode}")

    def grade(
        self,
        *,
        spec: ProblemSpec,
        candidate_code: str,
        mode: ClaimMode = ClaimMode.PROOF,
    ) -> GradeResult:
        spec_module = "Spec"
        expected_const, submission_const = self._expected_and_submission_names(mode, spec_module)
        spec_src = render_locked_spec_lean(spec, spec_module=spec_module)
        spec_sha = _sha256_bytes(spec_src.encode("utf-8"))
        cand_sha = _sha256_bytes(candidate_code.encode("utf-8"))

        if mode == ClaimMode.WITNESS and not spec.witness_statement:
            return GradeResult(
                problem_id=spec.problem_id,
                mode=mode,
                outcome=GradeOutcome.SPEC_ERROR,
                verified=False,
                toolchain_version=self.toolchain,
                spec_sha256=spec_sha,
                candidate_sha256=cand_sha,
                error="ProblemSpec has no witness_statement defined for WITNESS mode.",
            )

        with tempfile.TemporaryDirectory(prefix="coscientist_spec_") as spec_tmp_str, tempfile.TemporaryDirectory(
            prefix="coscientist_cand_"
        ) as cand_tmp_str:
            spec_dir = Path(spec_tmp_str).resolve()
            cand_dir = Path(cand_tmp_str).resolve()

            spec_file = spec_dir / f"{spec_module}.lean"
            spec_olean = spec_dir / f"{spec_module}.olean"
            spec_file.write_text(spec_src, encoding="utf-8")

            # 1. Compile locked Spec.lean with trusted environment.
            trusted_lean_path = f"{spec_dir}{os.pathsep}{self._base_lean_path}"
            spec_env = {
                "PATH": f"{self._lean_bin.parent}:/usr/bin:/bin",
                "LEAN_PATH": trusted_lean_path,
                "TMPDIR": str(spec_dir),
                "HOME": str(spec_dir),
            }
            spec_proc = subprocess.run(
                [str(self._lean_bin), "-o", str(spec_olean), str(spec_file)],
                cwd=str(spec_dir),
                env=spec_env,
                capture_output=True,
                text=True,
                timeout=self.compile_timeout_s,
            )
            if spec_proc.returncode != 0 or not spec_olean.is_file():
                return GradeResult(
                    problem_id=spec.problem_id,
                    mode=mode,
                    outcome=GradeOutcome.SPEC_ERROR,
                    verified=False,
                    toolchain_version=self.toolchain,
                    spec_sha256=spec_sha,
                    candidate_sha256=cand_sha,
                    error=f"Locked Spec.lean failed to compile (rc={spec_proc.returncode}): {spec_proc.stderr.strip()}",
                )

            spec_olean_sha_before = _sha256_file(spec_olean)
            # Lock down Spec directory permissions to read-only before running untrusted code.
            os.chmod(spec_file, 0o444)
            os.chmod(spec_olean, 0o444)
            os.chmod(spec_dir, 0o555)

            try:
                # 2. Compile untrusted Candidate.lean inside OS sandbox.
                cand_file = cand_dir / "Candidate.lean"
                cand_olean = cand_dir / "Candidate.olean"
                cand_file.write_text(candidate_code, encoding="utf-8")

                # Candidate may read Spec.olean + Mathlib, NEVER write outside cand_dir.
                cand_lean_path = f"{spec_dir}{os.pathsep}{self._base_lean_path}"
                sb = run_sandboxed_lean_compile(
                    lean_bin=self._lean_bin,
                    candidate_file=cand_file,
                    output_olean=cand_olean,
                    lean_path=cand_lean_path,
                    writable_dir=cand_dir,
                    spec_dir=spec_dir,
                    repo_root=self.repo_root,
                    elan_dir=self._elan_dir,
                    timeout_s=self.compile_timeout_s,
                    max_heartbeats=self.max_heartbeats,
                )

                # Verify Spec.olean was NOT tampered with.
                spec_olean_sha_after = _sha256_file(spec_olean)
                if spec_olean_sha_after != spec_olean_sha_before:
                    return GradeResult(
                        problem_id=spec.problem_id,
                        mode=mode,
                        outcome=GradeOutcome.SANDBOX_ERROR,
                        verified=False,
                        toolchain_version=self.toolchain,
                        spec_sha256=spec_sha,
                        spec_olean_sha256_before=spec_olean_sha_before,
                        spec_olean_sha256_after=spec_olean_sha_after,
                        candidate_sha256=cand_sha,
                        compile_duration_s=sb.duration_s,
                        error="SECURITY VIOLATION: Spec.olean hash changed during candidate compilation.",
                    )

                if sb.timed_out:
                    return GradeResult(
                        problem_id=spec.problem_id,
                        mode=mode,
                        outcome=GradeOutcome.TIMEOUT,
                        verified=False,
                        toolchain_version=self.toolchain,
                        spec_sha256=spec_sha,
                        spec_olean_sha256_before=spec_olean_sha_before,
                        spec_olean_sha256_after=spec_olean_sha_after,
                        candidate_sha256=cand_sha,
                        compile_duration_s=sb.duration_s,
                        error=f"Candidate compilation timed out after {self.compile_timeout_s}s.",
                        compiler_stderr=sb.stderr[-4000:] if sb.stderr else None,
                    )

                if sb.returncode != 0 or not cand_olean.is_file():
                    return GradeResult(
                        problem_id=spec.problem_id,
                        mode=mode,
                        outcome=GradeOutcome.REJECTED,
                        verified=False,
                        toolchain_version=self.toolchain,
                        spec_sha256=spec_sha,
                        spec_olean_sha256_before=spec_olean_sha_before,
                        spec_olean_sha256_after=spec_olean_sha_after,
                        candidate_sha256=cand_sha,
                        compile_duration_s=sb.duration_s,
                        error=f"Candidate failed Lean compilation (rc={sb.returncode}).",
                        compiler_stderr=(sb.stderr or sb.stdout)[-4000:],
                    )

                cand_olean_sha = _sha256_file(cand_olean)

                # 3. Run independent kernel replay & axiom verification via `coscientist-checker`.
                # Note: LEAN_PATH intentionally excludes `cand_dir` so the checker CANNOT import untrusted modules.
                t_ver = time.monotonic()
                checker_env = {
                    "PATH": f"{self._lean_bin.parent}:/usr/bin:/bin",
                    "LEAN_PATH": trusted_lean_path,
                    "TMPDIR": str(cand_dir),
                }
                ver_proc = subprocess.run(
                    [
                        str(self.checker_bin),
                        "--spec-module",
                        spec_module,
                        "--candidate-olean",
                        str(cand_olean),
                        "--submission-const",
                        submission_const,
                        "--expected-const",
                        expected_const,
                    ],
                    cwd=str(self.lean_dir),
                    env=checker_env,
                    capture_output=True,
                    text=True,
                    timeout=self.verify_timeout_s,
                )
                ver_dur = time.monotonic() - t_ver

                raw_out = ver_proc.stdout.strip()
                try:
                    payload = json.loads(raw_out.splitlines()[-1]) if raw_out else {}
                except json.JSONDecodeError:
                    payload = {}

                if ver_proc.returncode == 0 and payload.get("ok") is True:
                    if mode == ClaimMode.PROOF:
                        ok_outcome = GradeOutcome.PROVED
                    elif mode == ClaimMode.DISPROOF:
                        ok_outcome = GradeOutcome.DISPROVED
                    else:
                        ok_outcome = GradeOutcome.WITNESS_VERIFIED
                    return GradeResult(
                        problem_id=spec.problem_id,
                        mode=mode,
                        outcome=ok_outcome,
                        verified=True,
                        toolchain_version=self.toolchain,
                        spec_sha256=spec_sha,
                        spec_olean_sha256_before=spec_olean_sha_before,
                        spec_olean_sha256_after=spec_olean_sha_after,
                        candidate_sha256=cand_sha,
                        candidate_olean_sha256=cand_olean_sha,
                        axioms=payload.get("axioms", []),
                        replayed_constants=int(payload.get("replayed_constants", 0)),
                        candidate_imports=payload.get("candidate_imports", []),
                        compile_duration_s=sb.duration_s,
                        verify_duration_s=ver_dur,
                    )

                err_msg = payload.get("error") or (
                    f"coscientist-checker rejected candidate (rc={ver_proc.returncode}): "
                    f"{(ver_proc.stderr or ver_proc.stdout).strip()}"
                )
                return GradeResult(
                    problem_id=spec.problem_id,
                    mode=mode,
                    outcome=GradeOutcome.REJECTED,
                    verified=False,
                    toolchain_version=self.toolchain,
                    spec_sha256=spec_sha,
                    spec_olean_sha256_before=spec_olean_sha_before,
                    spec_olean_sha256_after=spec_olean_sha_after,
                    candidate_sha256=cand_sha,
                    candidate_olean_sha256=cand_olean_sha,
                    axioms=payload.get("axioms", []),
                    replayed_constants=int(payload.get("replayed_constants", 0)),
                    candidate_imports=payload.get("candidate_imports", []),
                    compile_duration_s=sb.duration_s,
                    verify_duration_s=ver_dur,
                    error=err_msg,
                    compiler_stderr=sb.stderr[-2000:] if sb.stderr else None,
                )
            finally:
                # Restore write permission on temp spec_dir so TemporaryDirectory cleanup succeeds.
                try:
                    os.chmod(spec_dir, 0o700)
                    os.chmod(spec_file, 0o600)
                    os.chmod(spec_olean, 0o600)
                except OSError:
                    pass
