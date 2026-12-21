from __future__ import annotations

import os
import platform
import resource
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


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
    writable_dir: Path,
    read_deny_paths: list[Path],
    read_allow_override_paths: list[Path],
) -> str:
    """
    Build a macOS Seatbelt (sandbox-exec) profile for untrusted Lean elaboration:
    - Denies all network access (outbound, inbound, unix sockets except system lookup if needed).
    - Denies all file writes except inside `writable_dir` and `/dev/null`.
    - Denies reading sensitive directories (`$HOME`, repo root, `.env`, etc.), while explicitly
      re-allowing toolchain (`~/.elan`), trusted Mathlib `.lake`, and the read-only `Spec` dir.
    """
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        f'(allow file-write* (subpath "{_escape_sbpl(str(writable_dir.resolve()))}"))',
        '(allow file-write* (literal "/dev/null"))',
    ]
    # Note: In SBPL, later matching rules take precedence over earlier rules.
    for deny_p in read_deny_paths:
        resolved = str(deny_p.resolve())
        lines.append(f'(deny file-read* (subpath "{_escape_sbpl(resolved)}"))')

    # Allow stat/lstat metadata traversal ONLY on exact ancestor directories of allowed subpaths
    # so `realpath()` inside `lean` succeeds without exposing directory contents or files.
    ancestor_literals: set[str] = set()
    for allow_p in [*read_allow_override_paths, writable_dir]:
        cur = allow_p.resolve()
        while True:
            ancestor_literals.add(str(cur))
            if cur == cur.parent:
                break
            cur = cur.parent
    for anc in sorted(ancestor_literals):
        lines.append(f'(allow file-read-metadata (literal "{_escape_sbpl(anc)}"))')

    for allow_p in read_allow_override_paths:
        resolved = str(allow_p.resolve())
        lines.append(f'(allow file-read* (subpath "{_escape_sbpl(resolved)}"))')
    # Always allow reading writable_dir itself.
    lines.append(f'(allow file-read* (subpath "{_escape_sbpl(str(writable_dir.resolve()))}"))')
    return "\n".join(lines) + "\n"


def _make_preexec(cpu_limit_s: int, max_fsize_bytes: int):
    def _apply() -> None:
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s + 5))
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_fsize_bytes, max_fsize_bytes))

    return _apply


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
) -> SandboxResult:
    """
    Compile an untrusted Candidate.lean inside an isolated subprocess with:
    - Scrubbed environment (no API keys, no user HOME credentials)
    - OS-level network & filesystem write/secret-read sandbox (Seatbelt on macOS)
    - Dedicated process group with hard wall-clock kill, CPU limit, and output-size limit
    """
    lean_cmd = [
        str(lean_bin),
        f"-DmaxHeartbeats={max_heartbeats}",
        f"-DmaxRecDepth={max_rec_depth}",
        "-o",
        str(output_olean),
        str(candidate_file),
    ]

    # Scrubbed environment: NEVER forward FIREWORKS_API_KEY, AWS creds, SSH agent, etc.
    clean_env = {
        "PATH": f"{lean_bin.parent}:/usr/bin:/bin",
        "LEAN_PATH": lean_path,
        "TMPDIR": str(writable_dir),
        "HOME": str(writable_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }

    sandbox_backend = "rlimit-only"
    final_cmd = lean_cmd

    if platform.system() == "Darwin" and shutil.which("sandbox-exec"):
        home_dir = Path.home().resolve()
        read_deny_paths = [
            home_dir,
            repo_root.resolve(),
        ]
        lean_project_lake = (repo_root / "lean" / ".lake").resolve()
        lean_toolchain_root = lean_bin.resolve().parent.parent
        read_allow_override_paths = [
            elan_dir.resolve(),
            lean_toolchain_root,
            lean_project_lake,
            spec_dir.resolve(),
            writable_dir.resolve(),
        ]
        profile = build_macos_sandbox_profile(
            writable_dir=writable_dir,
            read_deny_paths=read_deny_paths,
            read_allow_override_paths=read_allow_override_paths,
        )
        final_cmd = ["sandbox-exec", "-p", profile, *lean_cmd]
        sandbox_backend = "macos-seatbelt"

    t0 = time.monotonic()
    proc = subprocess.Popen(
        final_cmd,
        cwd=str(writable_dir),
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_make_preexec(cpu_limit_s=cpu_limit_s, max_fsize_bytes=max_fsize_bytes),
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        returncode = -9

    return SandboxResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        duration_s=time.monotonic() - t0,
        sandbox_backend=sandbox_backend,
    )
