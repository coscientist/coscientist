from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from coscientist.grader.models import ProblemSpec
from coscientist.grader.sandbox import run_sandboxed_lean_compile
from coscientist.grader.trusted_grader import TrustedGrader


class ExploratoryResult(BaseModel):
    """
    Untrusted diagnostic feedback from the decoupled Exploratory REPL.
    By construction, `trusted` is always False and `verdict` is always EXPLORATORY_ONLY;
    this surface can NEVER award PROVED or DISPROVED.
    """

    model_config = ConfigDict(frozen=True)

    trusted: Literal[False] = False
    verdict: Literal["EXPLORATORY_ONLY"] = "EXPLORATORY_ONLY"
    problem_id: str
    compiled: bool
    timed_out: bool
    infrastructure_failure: bool = False
    failure_phase: Literal["spec_compile", "scratch_compile"] | None = None
    spec_cache_hit: bool = False
    duration_s: float
    diagnostics: str


class ExploratoryRepl:
    """
    Strictly decoupled exploratory tactic feedback runner (Section 5.1 / Gate 1).
    Reuses TrustedGrader's process-safe immutable Spec cache and OS sandbox, and catches
    all timeout paths cleanly without ever acting as a grading oracle.
    """

    def __init__(self, grader: TrustedGrader, *, timeout_s: float = 20.0) -> None:
        self._grader = grader
        self._timeout_s = timeout_s

    def check_scratch(self, spec: ProblemSpec, scratch_code: str) -> ExploratoryResult:
        t0 = time.monotonic()
        prepared = self._grader.prepare_locked_spec(
            spec, spec_module="Spec", timeout_s=self._timeout_s, verify_cached_audit=False
        )
        if prepared.timed_out:
            return ExploratoryResult(
                problem_id=spec.problem_id,
                compiled=False,
                timed_out=True,
                infrastructure_failure=True,
                failure_phase="spec_compile",
                spec_cache_hit=prepared.cache_hit,
                duration_s=time.monotonic() - t0,
                diagnostics=prepared.error or "Spec compilation timed out.",
            )
        if prepared.error is not None:
            return ExploratoryResult(
                problem_id=spec.problem_id,
                compiled=False,
                timed_out=False,
                failure_phase="spec_compile",
                spec_cache_hit=prepared.cache_hit,
                duration_s=time.monotonic() - t0,
                diagnostics=prepared.error,
            )

        remaining = max(0.001, self._timeout_s - (time.monotonic() - t0))
        with tempfile.TemporaryDirectory(prefix="coscientist_repl_scratch_") as scratch_tmp:
            scratch_dir = Path(scratch_tmp).resolve()
            scratch_file = scratch_dir / "Scratch.lean"
            scratch_olean = scratch_dir / "Scratch.olean"
            scratch_file.write_text(scratch_code, encoding="utf-8")

            lean_path = f"{prepared.spec_dir}{os.pathsep}{self._grader._base_lean_path}"
            sb = run_sandboxed_lean_compile(
                lean_bin=self._grader._lean_bin,
                candidate_file=scratch_file,
                output_olean=scratch_olean,
                lean_path=lean_path,
                writable_dir=scratch_dir,
                spec_dir=prepared.spec_dir,
                repo_root=self._grader.repo_root,
                elan_dir=self._grader._elan_dir,
                timeout_s=remaining,
                require_os_sandbox=self._grader.require_os_sandbox,
            )
            return ExploratoryResult(
                problem_id=spec.problem_id,
                compiled=(sb.returncode == 0 and not sb.timed_out),
                timed_out=sb.timed_out,
                infrastructure_failure=sb.timed_out,
                failure_phase="scratch_compile" if (sb.timed_out or sb.returncode != 0) else None,
                spec_cache_hit=prepared.cache_hit,
                duration_s=time.monotonic() - t0,
                diagnostics=(sb.stderr or sb.stdout or "OK")[-4000:],
            )
