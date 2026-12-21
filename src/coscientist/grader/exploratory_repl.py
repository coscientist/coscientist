from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from coscientist.grader.models import ProblemSpec
from coscientist.grader.sandbox import run_sandboxed_lean_compile
from coscientist.grader.trusted_grader import TrustedGrader, render_locked_spec_lean


class ExploratoryResult(BaseModel):
    """
    Untrusted diagnostic feedback from the decoupled Exploratory REPL.
    By construction, `trusted` is always False and `verdict` is always EXPLORATORY_ONLY;
    this surface can NEVER award PROVED or DISPROVED.
    """

    trusted: Literal[False] = False
    verdict: Literal["EXPLORATORY_ONLY"] = "EXPLORATORY_ONLY"
    problem_id: str
    compiled: bool
    timed_out: bool
    duration_s: float
    diagnostics: str


class ExploratoryRepl:
    """
    Strictly decoupled exploratory tactic feedback runner (Section 5.1 / Gate 1).
    Runs sandboxed Lean elaboration for fast interactive error/goal diagnostics without
    ever acting as the grading oracle.
    """

    def __init__(self, grader: TrustedGrader, *, timeout_s: float = 20.0) -> None:
        self._repo_root = grader.repo_root
        self._lean_bin = grader._lean_bin
        self._base_lean_path = grader._base_lean_path
        self._elan_dir = grader._elan_dir
        self._timeout_s = timeout_s

    def check_scratch(self, spec: ProblemSpec, scratch_code: str) -> ExploratoryResult:
        spec_src = render_locked_spec_lean(spec, spec_module="Spec")
        with tempfile.TemporaryDirectory(prefix="coscientist_repl_spec_") as spec_tmp, tempfile.TemporaryDirectory(
            prefix="coscientist_repl_scratch_"
        ) as scratch_tmp:
            spec_dir = Path(spec_tmp).resolve()
            scratch_dir = Path(scratch_tmp).resolve()

            spec_file = spec_dir / "Spec.lean"
            spec_olean = spec_dir / "Spec.olean"
            spec_file.write_text(spec_src, encoding="utf-8")

            lean_path = f"{spec_dir}{os.pathsep}{self._base_lean_path}"
            spec_env = {
                "PATH": f"{self._lean_bin.parent}:/usr/bin:/bin",
                "LEAN_PATH": lean_path,
                "TMPDIR": str(spec_dir),
                "HOME": str(spec_dir),
            }
            sp = subprocess.run(
                [str(self._lean_bin), "-o", str(spec_olean), str(spec_file)],
                cwd=str(spec_dir),
                env=spec_env,
                capture_output=True,
                text=True,
                timeout=self._timeout_s,
            )
            if sp.returncode != 0:
                return ExploratoryResult(
                    problem_id=spec.problem_id,
                    compiled=False,
                    timed_out=False,
                    duration_s=0.0,
                    diagnostics=f"Spec error: {sp.stderr.strip()}",
                )

            scratch_file = scratch_dir / "Scratch.lean"
            scratch_olean = scratch_dir / "Scratch.olean"
            scratch_file.write_text(scratch_code, encoding="utf-8")

            t0 = time.monotonic()
            sb = run_sandboxed_lean_compile(
                lean_bin=self._lean_bin,
                candidate_file=scratch_file,
                output_olean=scratch_olean,
                lean_path=lean_path,
                writable_dir=scratch_dir,
                spec_dir=spec_dir,
                repo_root=self._repo_root,
                elan_dir=self._elan_dir,
                timeout_s=self._timeout_s,
            )
            return ExploratoryResult(
                problem_id=spec.problem_id,
                compiled=(sb.returncode == 0 and not sb.timed_out),
                timed_out=sb.timed_out,
                duration_s=time.monotonic() - t0,
                diagnostics=(sb.stderr or sb.stdout or "OK")[-4000:],
            )
