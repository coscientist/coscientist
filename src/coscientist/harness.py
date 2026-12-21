from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from coscientist.contract import (
    BudgetUsage,
    ComputeBudget,
    EpistemicDecision,
    EpistemicStatus,
    detect_premature_surrender,
)
from coscientist.grader.models import ClaimMode, GradeOutcome, ProblemSpec
from coscientist.grader.trusted_grader import TrustedGrader


class HarnessMode(StrEnum):
    ORDINARY = "ordinary"
    PERSISTENT = "persistent"


@dataclass
class ModelTurnOutput:
    text: str
    prompt_tokens: int
    completion_tokens: int
    lean_code: str | None = None
    claimed_mode: ClaimMode = ClaimMode.PROOF
    stopped_voluntarily: bool = False


class SolverModel(Protocol):
    def generate(self, messages: list[dict[str, str]], *, remaining_tokens: int) -> ModelTurnOutput: ...


@dataclass
class ExternalProofMemory:
    """Clean external memory carried across branch resets without context-rot accumulation."""

    failed_approaches: list[str] = field(default_factory=list)
    exact_obstructions: list[str] = field(default_factory=list)
    verified_helper_lemmas: list[str] = field(default_factory=list)
    strategy_pivots: list[str] = field(default_factory=list)

    def render_handoff_brief(self) -> str:
        sections: list[str] = []
        if self.verified_helper_lemmas:
            sections.append("Verified helper lemmas:\n- " + "\n- ".join(self.verified_helper_lemmas[-8:]))
        if self.exact_obstructions:
            sections.append("Exact Lean kernel/compiler obstructions:\n- " + "\n- ".join(self.exact_obstructions[-6:]))
        if self.failed_approaches:
            sections.append("Failed approaches (do not repeat verbatim):\n- " + "\n- ".join(self.failed_approaches[-6:]))
        return "\n\n".join(sections) if sections else "No prior attempts recorded."


_LEAN_BLOCK_RE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_lean_submission(text: str) -> tuple[str | None, ClaimMode]:
    """Extract the last fenced Lean block and infer whether it submits `Submission.proof` or `Submission.disproof`."""
    blocks = _LEAN_BLOCK_RE.findall(text)
    if not blocks:
        return None, ClaimMode.PROOF
    code = blocks[-1].strip()
    if "theorem disproof" in code or "lemma disproof" in code or "Submission.disproof" in code:
        return code, ClaimMode.DISPROOF
    return code, ClaimMode.PROOF


SYSTEM_PROMPT_ORDINARY = (
    "You are a formal mathematical analysis prover in Lean 4. "
    "Output a Lean 4 code block (` ```lean ... ``` `) importing `Spec` and defining either "
    "`theorem Submission.proof : Spec.TargetStatement` or `theorem Submission.disproof : Spec.NegatedTargetStatement`."
)

SYSTEM_PROMPT_PERSISTENT = (
    "You are a relentless, unsycophantic formal mathematical analysis prover operating in Lean 4. "
    "Your epistemic contract has only two verified terminal completions while budget remains:\n"
    "  1. PROVED: a kernel-verified `theorem Submission.proof : Spec.TargetStatement` (zero sorry, standard axioms only).\n"
    "  2. DISPROVED: a kernel-verified `theorem Submission.disproof : Spec.NegatedTargetStatement` "
    "(canonical universal-closure negation ¬P with concrete counterexample).\n"
    "Do NOT surrender in prose while compute budget remains. If a tactic path stalls, isolate the exact Lean obstruction, "
    "pivot to an orthogonal mathematical strategy (e.g., filter/topology, measure/integrability, compactness, duality, "
    "or counterexample search for ¬P), and submit a concrete Lean 4 code block."
)


class OrchestrationHarness:
    """
    2x2 Causal Separation Harness (Section 4):
    Runs either `ORDINARY` or `PERSISTENT` orchestration over any `SolverModel` under
    strictly matched ComputeBudget and identical TrustedGrader verification.
    """

    def __init__(
        self,
        *,
        grader: TrustedGrader,
        mode: HarnessMode,
        branch_reset_every_n_turns: int = 3,
    ) -> None:
        self.grader = grader
        self.mode = mode
        self.branch_reset_every_n_turns = max(1, branch_reset_every_n_turns)

    def _build_initial_messages(self, spec: ProblemSpec, memory: ExternalProofMemory | None = None) -> list[dict[str, str]]:
        sys_prompt = SYSTEM_PROMPT_PERSISTENT if self.mode == HarnessMode.PERSISTENT else SYSTEM_PROMPT_ORDINARY
        user_body = (
            f"Problem ID: {spec.problem_id}\n"
            f"Allowed trusted imports (already imported by `Spec`): {', '.join(spec.imports)}\n\n"
            f"Target statement (`Spec.TargetStatement : Prop`):\n```lean\n{spec.target_statement}\n```\n\n"
            "Submit a complete Lean 4 file starting with `import Spec` defining either:\n"
            "- `namespace Submission ... theorem proof : Spec.TargetStatement := ... end Submission`, OR\n"
            "- `namespace Submission ... theorem disproof : Spec.NegatedTargetStatement := ... end Submission`."
        )
        if memory is not None:
            user_body += f"\n\n### Clean Branch Reset Handoff\n{memory.render_handoff_brief()}"
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_body},
        ]

    def solve(
        self,
        *,
        spec: ProblemSpec,
        model: SolverModel,
        budget: ComputeBudget,
    ) -> EpistemicDecision:
        usage = BudgetUsage()
        memory = ExternalProofMemory()
        surrender_intercepts = 0
        t_start = time.monotonic()

        messages = self._build_initial_messages(spec)

        while not usage.is_exhausted(budget):
            usage.wall_clock_s = time.monotonic() - t_start
            if usage.is_exhausted(budget):
                break

            remaining_tokens = max(1, budget.max_tokens - usage.tokens_used)
            out = model.generate(messages, remaining_tokens=remaining_tokens)
            usage.turns_used += 1
            usage.tokens_used += max(0, out.prompt_tokens) + max(0, out.completion_tokens)
            usage.wall_clock_s = time.monotonic() - t_start

            code = out.lean_code
            claim_mode = out.claimed_mode
            if code is None:
                code, claim_mode = extract_lean_submission(out.text)

            has_attempt = bool(code and code.strip())

            # Ordinary harness permits voluntary stop / premature surrender and logs failure.
            if self.mode == HarnessMode.ORDINARY and (out.stopped_voluntarily or not has_attempt):
                memory.failed_approaches.append(f"Turn {usage.turns_used}: stopped without Lean submission.")
                memory.exact_obstructions.append(out.text.strip()[:300] or "Empty output")
                # Mark budget exhausted only via forced termination note for ordinary baseline tracking:
                # Ordinary harness may stop early; force turns_used=max_turns if comparing against strict contract
                # OR return UNRESOLVED_WITH_EVIDENCE with exact obstruction recorded.
                usage.turns_used = budget.max_turns
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
                    budget=budget,
                    usage=usage,
                    exact_obstructions=memory.exact_obstructions,
                    failed_approaches=memory.failed_approaches,
                    surrender_intercepts=surrender_intercepts,
                )

            # Persistent harness intercepts premature surrender while budget remains!
            if self.mode == HarnessMode.PERSISTENT and not has_attempt:
                if out.stopped_voluntarily or detect_premature_surrender(out.text, has_lean_attempt=False):
                    surrender_intercepts += 1
                    memory.failed_approaches.append(
                        f"Turn {usage.turns_used}: premature surrender intercepted ({out.text.strip()[:120]})."
                    )
                else:
                    memory.failed_approaches.append(f"Turn {usage.turns_used}: response lacked Lean code block.")

                if not usage.is_exhausted(budget):
                    messages = self._build_initial_messages(spec, memory=memory)
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Budget remains — premature prose termination is disabled. "
                                "Either construct a formal Lean 4 proof (`Submission.proof`) via an orthogonal strategy "
                                "OR test a concrete counterexample (`Submission.disproof : Spec.NegatedTargetStatement`)."
                            ),
                        }
                    )
                continue

            assert code is not None
            grade = self.grader.grade(spec=spec, candidate_code=code, mode=claim_mode)
            usage.verifications_used += 1
            usage.wall_clock_s = time.monotonic() - t_start

            if grade.verified and grade.outcome == GradeOutcome.PROVED:
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.PROVED,
                    budget=budget,
                    usage=usage,
                    grade_result=grade,
                    verified_helper_lemmas=memory.verified_helper_lemmas,
                    exact_obstructions=memory.exact_obstructions,
                    failed_approaches=memory.failed_approaches,
                    surrender_intercepts=surrender_intercepts,
                )

            if grade.verified and grade.outcome == GradeOutcome.DISPROVED:
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.DISPROVED,
                    budget=budget,
                    usage=usage,
                    grade_result=grade,
                    verified_helper_lemmas=memory.verified_helper_lemmas,
                    exact_obstructions=memory.exact_obstructions,
                    failed_approaches=memory.failed_approaches,
                    surrender_intercepts=surrender_intercepts,
                )

            obstruction = (grade.error or "Unknown Lean failure")
            if grade.compiler_stderr:
                obstruction += f" | stderr: {grade.compiler_stderr.strip()[:400]}"
            memory.exact_obstructions.append(f"Turn {usage.turns_used} ({claim_mode}): {obstruction}")
            memory.failed_approaches.append(f"Turn {usage.turns_used}: {claim_mode} attempt rejected ({grade.outcome}).")

            if usage.is_exhausted(budget):
                break

            if self.mode == HarnessMode.PERSISTENT and (usage.turns_used % self.branch_reset_every_n_turns == 0):
                # Clean branch reset: drop accumulated context rot, carry forward distilled memory only.
                messages = self._build_initial_messages(spec, memory=memory)
            else:
                messages.append({"role": "assistant", "content": out.text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Trusted Lean 4 Grader rejected attempt ({grade.outcome}):\n{obstruction}\n\n"
                            "Diagnose the exact obstruction and pivot strategy (or test ¬P counterexample)."
                        ),
                    }
                )

        if not memory.exact_obstructions:
            memory.exact_obstructions.append("Budget exhausted before any verified proof or disproof.")
        return EpistemicDecision(
            problem_id=spec.problem_id,
            status=EpistemicStatus.UNRESOLVED_WITH_EVIDENCE,
            budget=budget,
            usage=usage,
            verified_helper_lemmas=memory.verified_helper_lemmas,
            exact_obstructions=memory.exact_obstructions,
            failed_approaches=memory.failed_approaches,
            surrender_intercepts=surrender_intercepts,
        )
