from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


MAX_CAPTURED_OUTPUT_BYTES = 256 * 1024


class SandboxUnavailableError(RuntimeError):
    """Raised when require_os_sandbox=True and no real OS isolation backend is available."""


@dataclass(frozen=True)
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    sandbox_backend: str


def _escape_sbpl(path: str) -> str:
    return path.replace("\\", "\\\\").replace('"', '\\"')


def build_macos_sandbox_profile(
    *,
    writable_dir: Path | None,
    read_deny_paths: list[Path],
    read_allow_override_paths: list[Path],
) -> str:
    """
    Build a macOS Seatbelt (`sandbox-exec`) profile:
    - Denies all network access.
    - Denies all file writes except inside `writable_dir` (if provided) and `/dev/null`.
    - Uses a targeted read denylist for `$HOME` and `repo_root` with explicit read-allow
      overrides for the Lean toolchain, Mathlib `.lake`, `Spec`, and `writable_dir` (plus
      `file-read-metadata` on exact ancestor directory literals so `realpath()` succeeds).
    """
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null"))',
    ]
    if writable_dir is not None:
        lines.append(f'(allow file-write* (subpath "{_escape_sbpl(str(writable_dir.resolve()))}"))')

    # In SBPL, later matching rules take precedence over earlier rules.
    for deny_p in read_deny_paths:
        resolved = str(deny_p.resolve())
        lines.append(f'(deny file-read* (subpath "{_escape_sbpl(resolved)}"))')

    all_allowed = list(read_allow_override_paths)
    if writable_dir is not None:
        all_allowed.append(writable_dir)

    ancestor_literals: set[str] = set()
    for allow_p in all_allowed:
        cur = allow_p.resolve()
        while True:
            ancestor_literals.add(str(cur))
            if cur == cur.parent:
                break
            cur = cur.parent
    for anc in sorted(ancestor_literals):
        lines.append(f'(allow file-read-metadata (literal "{_escape_sbpl(anc)}"))')

    for allow_p in all_allowed:
        resolved = str(allow_p.resolve())
        lines.append(f'(allow file-read* (subpath "{_escape_sbpl(resolved)}"))')

    return "\n".join(lines) + "\n"


def build_linux_bwrap_cmd(
    *,
    inner_cmd: list[str],
    writable_dir: Path | None,
    read_allow_paths: list[Path],
    cwd: Path,
    bwrap_bin: str = "bwrap",
) -> list[str]:
    """Build a real Linux bubblewrap (`bwrap`) isolation wrapper with `--unshare-net` and minimal mounts."""
    bwrap: list[str] = [
        bwrap_bin,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/bin",
        "/bin",
    ]
    for sys_dir in ("/lib", "/lib64", "/etc/alternatives"):
        if Path(sys_dir).exists():
            bwrap.extend(["--ro-bind", sys_dir, sys_dir])
    seen: set[str] = set()
    for ro_p in read_allow_paths:
        res = str(ro_p.resolve())
        if res not in seen and Path(res).exists():
            bwrap.extend(["--ro-bind", res, res])
            seen.add(res)
    if writable_dir is not None:
        wres = str(writable_dir.resolve())
        bwrap.extend(["--bind", wres, wres])
        seen.add(wres)
    bwrap.extend(["--chdir", str(cwd.resolve()), "--", *inner_cmd])
    return bwrap


def _read_bounded_file(path: Path, max_bytes: int = MAX_CAPTURED_OUTPUT_BYTES) -> str:
    try:
        with path.open("rb") as f:
            data = f.read(max_bytes)
        return data.decode("utf-8", errors="replace")
    except OSError:
        return ""


def _run_isolated_process(
    *,
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_s: float,
    cpu_limit_s: int,
    max_fsize_bytes: int,
    writable_dir: Path | None,
    read_allow_paths: list[Path],
    repo_root: Path,
    require_os_sandbox: bool,
) -> SandboxResult:
    """
    Thread-safe isolated process launcher:
    - NEVER uses `preexec_fn` (safe under multi-threaded Python 3.12 concurrency).
    - Uses `start_new_session=True` + POSIX `ulimit` inside `/bin/sh -c 'ulimit ... && exec "$@"'`.
    - Enforces real OS sandboxing (`macos-seatbelt` on Darwin, real `bwrap` on Linux) when
      `require_os_sandbox=True`, failing closed BEFORE launching any process if unavailable.
    - Captures stdout/stderr to bounded temporary files (256 KiB read cap per stream).
    - Enforces hard monotonic timeout with process-group SIGKILL and bounded reap deadline.
    """
    fsize_blocks_512 = max(1, max_fsize_bytes // 512)
    ulimit_cmd = [
        "/bin/sh",
        "-c",
        f'ulimit -t {int(cpu_limit_s)} && ulimit -f {int(fsize_blocks_512)} && exec "$@"',
        "coscientist_sandbox",
        *cmd,
    ]

    sys_name = platform.system()
    sandbox_backend = "rlimit-only"
    final_cmd = ulimit_cmd

    if sys_name == "Darwin":
        if shutil.which("sandbox-exec"):
            home_dir = Path.home().resolve()
            profile = build_macos_sandbox_profile(
                writable_dir=writable_dir,
                read_deny_paths=[home_dir, repo_root.resolve()],
                read_allow_override_paths=read_allow_paths,
            )
            final_cmd = ["sandbox-exec", "-p", profile, *ulimit_cmd]
            sandbox_backend = "macos-seatbelt"
        elif require_os_sandbox:
            raise SandboxUnavailableError("macOS sandbox-exec is unavailable and require_os_sandbox=True.")
    elif sys_name == "Linux":
        bwrap_bin = shutil.which("bwrap")
        if bwrap_bin:
            final_cmd = build_linux_bwrap_cmd(
                inner_cmd=ulimit_cmd,
                writable_dir=writable_dir,
                read_allow_paths=read_allow_paths,
                cwd=cwd,
                bwrap_bin=bwrap_bin,
            )
            sandbox_backend = "linux-bwrap"
        elif require_os_sandbox:
            raise SandboxUnavailableError("Linux bubblewrap (`bwrap`) is unavailable and require_os_sandbox=True.")
    elif require_os_sandbox:
        raise SandboxUnavailableError(
            f"No supported OS sandbox backend available on {sys_name!r} and require_os_sandbox=True."
        )

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="coscientist_io_") as io_tmp:
        stdout_file = Path(io_tmp) / "stdout.log"
        stderr_file = Path(io_tmp) / "stderr.log"
        with stdout_file.open("wb") as out_f, stderr_file.open("wb") as err_f:
            proc = subprocess.Popen(
                final_cmd,
                cwd=str(cwd),
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            timed_out = False
            try:
                proc.wait(timeout=max(0.001, timeout_s))
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                returncode = -9

        stdout = _read_bounded_file(stdout_file)
        stderr = _read_bounded_file(stderr_file)

    return SandboxResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        duration_s=time.monotonic() - t0,
        sandbox_backend=sandbox_backend,
    )


def run_sandboxed_lean_compile(
    *,
    lean_bin: Path,
    candidate_file: Path,
    output_olean: Path,
    lean_path: str,
    writable_dir: Path,
    spec_dir: Path,
    repo_root: Path,
    elan_dir: Path,
    timeout_s: float = 60.0,
    cpu_limit_s: int = 90,
    max_fsize_bytes: int = 256 * 1024 * 1024,
    max_heartbeats: int = 400_000,
    max_rec_depth: int = 2000,
    require_os_sandbox: bool = True,
) -> SandboxResult:
    """Compile an untrusted Candidate.lean inside a strict OS-sandboxed process."""
    lean_cmd = [
        str(lean_bin),
        f"-DmaxHeartbeats={max_heartbeats}",
        f"-DmaxRecDepth={max_rec_depth}",
        "-o",
        str(output_olean),
        str(candidate_file),
    ]
    clean_env = {
        "PATH": f"{lean_bin.parent}:/usr/bin:/bin",
        "LEAN_PATH": lean_path,
        "TMPDIR": str(writable_dir),
        "HOME": str(writable_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    lean_project_lake = (repo_root / "lean" / ".lake").resolve()
    lean_toolchain_root = lean_bin.resolve().parent.parent
    read_allow = [
        elan_dir.resolve(),
        lean_toolchain_root,
        lean_project_lake,
        spec_dir.resolve(),
    ]
    return _run_isolated_process(
        cmd=lean_cmd,
        cwd=writable_dir,
        env=clean_env,
        timeout_s=timeout_s,
        cpu_limit_s=cpu_limit_s,
        max_fsize_bytes=max_fsize_bytes,
        writable_dir=writable_dir,
        read_allow_paths=read_allow,
        repo_root=repo_root,
        require_os_sandbox=require_os_sandbox,
    )


def run_sandboxed_checker(
    *,
    checker_bin: Path,
    lean_bin: Path,
    spec_module: str,
    spec_olean: Path,
    candidate_olean: Path,
    submission_const: str,
    expected_const: str,
    claim_kind: str,
    trusted_lean_path: str,
    spec_dir: Path,
    candidate_dir: Path,
    repo_root: Path,
    elan_dir: Path,
    timeout_s: float = 60.0,
    require_os_sandbox: bool = True,
) -> SandboxResult:
    """
    Run `coscientist-checker` itself inside a read-only, no-network OS sandbox
    (defense-in-depth around `Lean.readModuleData` / `CompactedRegion.read`).
    """
    cmd = [
        str(checker_bin),
        "--spec-module",
        spec_module,
        "--spec-olean",
        str(spec_olean),
        "--candidate-olean",
        str(candidate_olean),
        "--submission-const",
        submission_const,
        "--expected-const",
        expected_const,
        "--claim-kind",
        claim_kind,
    ]
    clean_env = {
        "PATH": f"{lean_bin.parent}:/usr/bin:/bin",
        "LEAN_PATH": trusted_lean_path,
        "TMPDIR": str(candidate_dir),
        "HOME": str(candidate_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    lean_project_lake = (repo_root / "lean" / ".lake").resolve()
    lean_toolchain_root = lean_bin.resolve().parent.parent
    read_allow = [
        elan_dir.resolve(),
        lean_toolchain_root,
        lean_project_lake,
        spec_dir.resolve(),
        candidate_dir.resolve(),
    ]
    return _run_isolated_process(
        cmd=cmd,
        cwd=spec_dir,
        env=clean_env,
        timeout_s=timeout_s,
        cpu_limit_s=max(10, int(timeout_s) + 15),
        max_fsize_bytes=64 * 1024 * 1024,
        writable_dir=None,  # Read-only! Checker never needs to write any files.
        read_allow_paths=read_allow,
        repo_root=repo_root,
        require_os_sandbox=require_os_sandbox,
    )


def run_sandboxed_spec_audit(
    *,
    checker_bin: Path,
    lean_bin: Path,
    spec_module: str,
    spec_olean: Path,
    expected_const: str,
    trusted_lean_path: str,
    spec_dir: Path,
    repo_root: Path,
    elan_dir: Path,
    timeout_s: float = 60.0,
    require_os_sandbox: bool = True,
) -> SandboxResult:
    """
    Run `coscientist-checker --spec-only` inside a read-only OS sandbox to kernel-replay
    and axiom-audit `Spec.olean` during `prepare_locked_spec` preflight (closes Astra Pass 7 H5).
    """
    cmd = [
        str(checker_bin),
        "--spec-only",
        "--spec-module",
        spec_module,
        "--spec-olean",
        str(spec_olean),
        "--expected-const",
        expected_const,
    ]
    clean_env = {
        "PATH": f"{lean_bin.parent}:/usr/bin:/bin",
        "LEAN_PATH": trusted_lean_path,
        "TMPDIR": str(spec_dir),
        "HOME": str(spec_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    lean_project_lake = (repo_root / "lean" / ".lake").resolve()
    lean_toolchain_root = lean_bin.resolve().parent.parent
    read_allow = [
        elan_dir.resolve(),
        lean_toolchain_root,
        lean_project_lake,
        spec_dir.resolve(),
    ]
    return _run_isolated_process(
        cmd=cmd,
        cwd=spec_dir,
        env=clean_env,
        timeout_s=timeout_s,
        cpu_limit_s=max(10, int(timeout_s) + 15),
        max_fsize_bytes=64 * 1024 * 1024,
        writable_dir=None,
        read_allow_paths=read_allow,
        repo_root=repo_root,
        require_os_sandbox=require_os_sandbox,
    )
