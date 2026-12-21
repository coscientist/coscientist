from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Callable, Protocol

from coscientist.contract import (
    BudgetUsage,
    ComputeBudget,
    EpistemicDecision,
    EpistemicStatus,
    TerminationReason,
    detect_premature_surrender,
)
from coscientist.grader.models import ClaimMode, GradeOutcome, ProblemSpec
from coscientist.grader.semantic_screen import _strip_lean_comments
from coscientist.grader.trusted_grader import TrustedGrader, render_locked_spec_lean


class HarnessMode(StrEnum):
    ORDINARY = "ordinary"
    PERSISTENT = "persistent"


class ExtractionStatus(StrEnum):
    OK = "ok"
    NO_CODE_BLOCK = "no_code_block"
    AMBIGUOUS = "ambiguous"
    MALFORMED = "malformed"


@dataclass(frozen=True)
class ExtractedSubmission:
    status: ExtractionStatus
    code: str | None = None
    claim_mode: ClaimMode | None = None
    reason: str | None = None


@dataclass
class ModelTurnOutput:
    """
    Model generation output. Carries optional token-native RL trajectory fields
    (prompt_token_ids, completion_token_ids, completion_logprobs, routing_references)
    so Gate 5 on-policy RL can train without string re-tokenization drift.
    """

    text: str
    prompt_tokens: int
    completion_tokens: int
    lean_code: str | None = None
    claimed_mode: ClaimMode | None = None
    stopped_voluntarily: bool = False
    proposed_helper: tuple[str, str] | None = None  # optional (helper_statement, helper_lean_code)
    prompt_token_ids: list[int] | None = None
    completion_token_ids: list[int] | None = None
    completion_logprobs: list[float] | None = None
    routing_references: dict | None = None


class SolverModel(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        remaining_tokens: int,
        deadline_s: float | None = None,
    ) -> ModelTurnOutput: ...


@dataclass(frozen=True)
class VerifiedHelper:
    helper_id: str
    statement: str
    lean_code: str
    spec_sha256: str
    axioms: tuple[str, ...]


@dataclass
class ExternalProofMemory:
    """Clean external memory carried across branch resets without context-rot accumulation."""

    failed_approaches: list[str] = field(default_factory=list)
    exact_obstructions: list[str] = field(default_factory=list)
    verified_helpers: list[VerifiedHelper] = field(default_factory=list)
    strategy_pivots: list[str] = field(default_factory=list)

    def render_handoff_brief(self) -> str:
        sections: list[str] = []
        if self.verified_helpers:
            helper_blocks = [
                f"-- Verified helper `{h.helper_id}`: {h.statement}\n{h.lean_code}"
                for h in self.verified_helpers[-6:]
            ]
            sections.append("Kernel-verified helper lemmas (safe to reuse):\n" + "\n\n".join(helper_blocks))
        if self.exact_obstructions:
            sections.append("Exact Lean kernel/compiler obstructions:\n- " + "\n- ".join(self.exact_obstructions[-6:]))
        if self.failed_approaches:
            sections.append("Failed approaches (do not repeat verbatim):\n- " + "\n- ".join(self.failed_approaches[-6:]))
        return "\n\n".join(sections) if sections else "No prior attempts recorded."


_LEAN_BLOCK_RE = re.compile(r"```lean4?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PROOF_DECL_RE = re.compile(
    r"^\s*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+(?:Submission\.)?proof\b",
    re.MULTILINE,
)
_DISPROOF_DECL_RE = re.compile(
    r"^\s*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s+(?:Submission\.)?disproof\b",
    re.MULTILINE,
)


def extract_lean_submission(text: str) -> ExtractedSubmission:
    """
    Extract the last fenced Lean block and determine whether it declares
    `Submission.proof` or `Submission.disproof` AFTER stripping Lean comments.
    Ambiguous (both declared) and malformed (neither declared) submissions are classified explicitly.
    """
    blocks = _LEAN_BLOCK_RE.findall(text)
    if not blocks:
        return ExtractedSubmission(status=ExtractionStatus.NO_CODE_BLOCK, reason="No fenced ```lean block found.")
    code = blocks[-1].strip()
    if not code:
        return ExtractedSubmission(status=ExtractionStatus.MALFORMED, reason="Empty fenced ```lean block.")

    stripped = _strip_lean_comments(code)
    has_proof = bool(_PROOF_DECL_RE.search(stripped))
    has_disproof = bool(_DISPROOF_DECL_RE.search(stripped))

    if has_proof and has_disproof:
        return ExtractedSubmission(
            status=ExtractionStatus.AMBIGUOUS,
            code=code,
            reason="Submission declares both `proof` and `disproof`; submit exactly one.",
        )
    if has_proof:
        return ExtractedSubmission(status=ExtractionStatus.OK, code=code, claim_mode=ClaimMode.PROOF)
    if has_disproof:
        return ExtractedSubmission(status=ExtractionStatus.OK, code=code, claim_mode=ClaimMode.DISPROOF)
    return ExtractedSubmission(
        status=ExtractionStatus.MALFORMED,
        code=code,
        reason="Lean block declares neither `theorem Submission.proof` nor `theorem Submission.disproof`.",
    )


def _default_prompt_token_estimator(messages: list[dict[str, str]]) -> int:
    # Conservative ~4 chars/token fallback when no exact tokenizer is supplied.
    total_chars = sum(len(m.get("role", "")) + len(m.get("content", "")) + 12 for m in messages)
    return max(1, (total_chars + 3) // 4)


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
    strictly enforced ComputeBudget and identical TrustedGrader verification.
    - Preserves true compute expenditure (never falsifies turns_used or drops submitted code).
    - Enforces real token & monotonic wall-clock deadlines across generation AND grading.
    - Supports independent kernel verification & retention of helper lemmas across branch resets.
    """

    def __init__(
        self,
        *,
        grader: TrustedGrader,
        mode: HarnessMode,
        branch_reset_every_n_turns: int = 3,
        prompt_token_counter: Callable[[list[dict[str, str]]], int] | None = None,
        shared_system_prompt: str | None = None,
    ) -> None:
        self.grader = grader
        self.mode = mode
        self.branch_reset_every_n_turns = max(1, branch_reset_every_n_turns)
        self._count_prompt_tokens = prompt_token_counter or _default_prompt_token_estimator
        self._shared_system_prompt = shared_system_prompt

    def _build_initial_messages(
        self, spec: ProblemSpec, memory: ExternalProofMemory | None = None
    ) -> list[dict[str, str]]:
        if self._shared_system_prompt is not None:
            sys_prompt = self._shared_system_prompt
        else:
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

    def _try_verify_helper(
        self,
        *,
        parent_spec: ProblemSpec,
        helper_idx: int,
        helper_stmt: str,
        helper_code: str,
        deadline_s: float,
    ) -> VerifiedHelper | None:
        helper_spec = ProblemSpec(
            problem_id=f"{parent_spec.problem_id}_helper_{helper_idx}",
            imports=parent_spec.imports,
            prelude_code=parent_spec.prelude_code,
            target_statement=helper_stmt,
            source=f"helper:{parent_spec.problem_id}",
        )
        res = self.grader.grade(
            spec=helper_spec,
            candidate_code=helper_code,
            mode=ClaimMode.PROOF,
            deadline_s=deadline_s,
        )
        if res.verified and res.outcome == GradeOutcome.PROVED:
            return VerifiedHelper(
                helper_id=helper_spec.problem_id,
                statement=helper_stmt,
                lean_code=helper_code,
                spec_sha256=res.spec_sha256,
                axioms=res.axioms,
            )
        return None

    def solve(
        self,
        *,
        spec: ProblemSpec,
        model: SolverModel,
        budget: ComputeBudget,
    ) -> EpistemicDecision:
        import hashlib

        expected_spec_sha = hashlib.sha256(
            render_locked_spec_lean(spec, spec_module="Spec").encode("utf-8")
        ).hexdigest()

        usage = BudgetUsage()
        memory = ExternalProofMemory()
        surrender_intercepts = 0
        t_start = time.monotonic()
        deadline_s = t_start + budget.max_wall_clock_s

        messages = self._build_initial_messages(spec)

        while not usage.is_exhausted(budget):
            now = time.monotonic()
            usage.wall_clock_s = now - t_start
            if usage.is_exhausted(budget):
                break

            est_prompt_tokens = self._count_prompt_tokens(messages)
            remaining_for_completion = budget.max_tokens - usage.tokens_used - est_prompt_tokens
            if remaining_for_completion <= 0:
                usage.tokens_used = max(usage.tokens_used, budget.max_tokens)
                memory.exact_obstructions.append(
                    f"Token budget exhausted before turn {usage.turns_used + 1} "
                    f"(estimated prompt={est_prompt_tokens}, remaining={budget.max_tokens - usage.tokens_used})."
                )
                break

            out = model.generate(
                messages,
                remaining_tokens=remaining_for_completion,
                deadline_s=deadline_s,
            )
            usage.turns_used += 1
            usage.prompt_tokens_used += max(0, out.prompt_tokens)
            usage.completion_tokens_used += max(0, out.completion_tokens)
            usage.tokens_used = usage.prompt_tokens_used + usage.completion_tokens_used
            usage.wall_clock_s = time.monotonic() - t_start

            if usage.tokens_used > budget.max_tokens or usage.wall_clock_s > budget.max_wall_clock_s:
                usage.budget_overrun = True
                memory.exact_obstructions.append(
                    f"Turn {usage.turns_used}: compute ceiling exceeded "
                    f"(tokens={usage.tokens_used}/{budget.max_tokens}, "
                    f"wall={usage.wall_clock_s:.3f}s/{budget.max_wall_clock_s:.3f}s)."
                )
                break

            # Optional verified helper submission on this turn.
            if out.proposed_helper is not None and usage.verifications_used < budget.max_verifications:
                h_stmt, h_code = out.proposed_helper
                vh = self._try_verify_helper(
                    parent_spec=spec,
                    helper_idx=len(memory.verified_helpers) + 1,
                    helper_stmt=h_stmt,
                    helper_code=h_code,
                    deadline_s=deadline_s,
                )
                usage.verifications_used += 1
                usage.wall_clock_s = time.monotonic() - t_start
                if vh is not None:
                    memory.verified_helpers.append(vh)

            # Extract Lean code BEFORE checking `stopped_voluntarily` so valid code is never discarded.
            if out.lean_code is not None and out.claimed_mode is not None:
                extraction = ExtractedSubmission(
                    status=ExtractionStatus.OK,
                    code=out.lean_code,
                    claim_mode=out.claimed_mode,
                )
            else:
                extraction = extract_lean_submission(out.text)

            has_valid_submission = (
                extraction.status == ExtractionStatus.OK
                and extraction.code is not None
                and extraction.claim_mode is not None
            )

            if not has_valid_submission:
                is_surrender = out.stopped_voluntarily or detect_premature_surrender(
                    out.text, has_lean_attempt=False
                )
                reason_detail = extraction.reason or "No valid Lean submission."

                if self.mode == HarnessMode.ORDINARY:
                    memory.failed_approaches.append(
                        f"Turn {usage.turns_used}: ordinary stop ({extraction.status}: {reason_detail})."
                    )
                    memory.exact_obstructions.append(out.text.strip()[:300] or reason_detail)
                    term_reason = (
                        TerminationReason.PREMATURE_SURRENDER
                        if is_surrender
                        else TerminationReason.MALFORMED_OUTPUT
                    )
                    status = (
                        EpistemicStatus.UNRESOLVED_WITH_EVIDENCE
                        if usage.is_exhausted(budget)
                        else EpistemicStatus.PREMATURE_STOP
                    )
                    return EpistemicDecision(
                        problem_id=spec.problem_id,
                        status=status,
                        termination_reason=term_reason,
                        allow_premature_stop=True,
                        expected_spec_sha256=expected_spec_sha,
                        budget=budget,
                        usage=usage,
                        verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                        exact_obstructions=tuple(memory.exact_obstructions),
                        failed_approaches=tuple(memory.failed_approaches),
                        surrender_intercepts=surrender_intercepts,
                    )

                # Persistent harness intercepts premature surrender / malformed output while budget remains.
                if is_surrender:
                    surrender_intercepts += 1
                    memory.failed_approaches.append(
                        f"Turn {usage.turns_used}: premature surrender intercepted ({out.text.strip()[:120]})."
                    )
                else:
                    memory.failed_approaches.append(
                        f"Turn {usage.turns_used}: submission {extraction.status} ({reason_detail})."
                    )
                memory.exact_obstructions.append(f"Turn {usage.turns_used}: {reason_detail}")

                if not usage.is_exhausted(budget):
                    messages = self._build_initial_messages(spec, memory=memory)
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Budget remains ({reason_detail}). Premature prose termination is disabled. "
                                "Submit a single Lean 4 code block defining either `theorem Submission.proof : Spec.TargetStatement` "
                                "or `theorem Submission.disproof : Spec.NegatedTargetStatement`."
                            ),
                        }
                    )
                continue

            # Grade valid submission strictly within remaining wall-clock deadline.
            if usage.verifications_used >= budget.max_verifications or time.monotonic() >= deadline_s:
                usage.wall_clock_s = time.monotonic() - t_start
                memory.exact_obstructions.append("Verification or wall-clock budget exhausted before grading.")
                break

            assert extraction.code is not None and extraction.claim_mode is not None
            grade = self.grader.grade(
                spec=spec,
                candidate_code=extraction.code,
                mode=extraction.claim_mode,
                deadline_s=deadline_s,
            )
            usage.verifications_used += 1
            usage.wall_clock_s = time.monotonic() - t_start

            if usage.wall_clock_s > budget.max_wall_clock_s:
                usage.budget_overrun = True
                memory.exact_obstructions.append(
                    f"Turn {usage.turns_used}: wall-clock ceiling exceeded during grading "
                    f"({usage.wall_clock_s:.3f}s > {budget.max_wall_clock_s:.3f}s)."
                )
                break

            if grade.verified and grade.outcome == GradeOutcome.PROVED:
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.PROVED,
                    termination_reason=TerminationReason.PROVED,
                    expected_spec_sha256=expected_spec_sha,
                    budget=budget,
                    usage=usage,
                    grade_result=grade,
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            if grade.verified and grade.outcome == GradeOutcome.DISPROVED:
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=EpistemicStatus.DISPROVED,
                    termination_reason=TerminationReason.DISPROVED,
                    expected_spec_sha256=expected_spec_sha,
                    budget=budget,
                    usage=usage,
                    grade_result=grade,
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            obstruction = grade.error or "Unknown Lean failure"
            if grade.compiler_stderr:
                obstruction += f" | stderr: {grade.compiler_stderr.strip()[:400]}"
            memory.exact_obstructions.append(f"Turn {usage.turns_used} ({extraction.claim_mode}): {obstruction}")
            memory.failed_approaches.append(
                f"Turn {usage.turns_used}: {extraction.claim_mode} attempt rejected ({grade.outcome})."
            )

            # In ordinary mode, if the model explicitly signaled voluntary stop after a failed attempt, respect it honestly.
            if self.mode == HarnessMode.ORDINARY and out.stopped_voluntarily:
                status = (
                    EpistemicStatus.UNRESOLVED_WITH_EVIDENCE
                    if usage.is_exhausted(budget)
                    else EpistemicStatus.PREMATURE_STOP
                )
                return EpistemicDecision(
                    problem_id=spec.problem_id,
                    status=status,
                    termination_reason=TerminationReason.VOLUNTARY_STOP,
                    allow_premature_stop=True,
                    expected_spec_sha256=expected_spec_sha,
                    budget=budget,
                    usage=usage,
                    verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
                    exact_obstructions=tuple(memory.exact_obstructions),
                    failed_approaches=tuple(memory.failed_approaches),
                    surrender_intercepts=surrender_intercepts,
                )

            if usage.is_exhausted(budget):
                break

            if self.mode == HarnessMode.PERSISTENT and (usage.turns_used % self.branch_reset_every_n_turns == 0):
                memory.strategy_pivots.append(f"Branch reset after turn {usage.turns_used}")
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
            termination_reason=TerminationReason.BUDGET_EXHAUSTED,
            expected_spec_sha256=expected_spec_sha,
            budget=budget,
            usage=usage,
            verified_helper_lemmas=tuple(h.statement for h in memory.verified_helpers),
            exact_obstructions=tuple(memory.exact_obstructions),
            failed_approaches=tuple(memory.failed_approaches),
            surrender_intercepts=surrender_intercepts,
        )


def exact_mcnemar_two_sided_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value for paired binary outcomes."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


@dataclass(frozen=True)
class FactorialReport:
    """2x2 Causal Separation Scorecard (A=base+ord, B=base+per, C=adapted+ord, D=adapted+per)."""

    n_problems: int
    rate_a_base_ordinary: float
    rate_b_base_persistent: float
    rate_c_adapted_ordinary: float
    rate_d_adapted_persistent: float
    lift_harness_b_minus_a: float
    lift_weights_ord_c_minus_a: float
    lift_weights_per_d_minus_b: float
    lift_harness_adapted_d_minus_c: float
    interaction_dc_minus_ba: float
    mcnemar_p_d_vs_b: float


def run_2x2_factorial(
    *,
    grader: TrustedGrader,
    specs: list[ProblemSpec],
    base_model_factory: Callable[[], SolverModel],
    adapted_model_factory: Callable[[], SolverModel],
    budget: ComputeBudget,
    shared_system_prompt: str | None = None,
) -> FactorialReport:
    """
    Execute the mandatory 2x2 factorial evaluation across identical frozen problem order,
    matched ComputeBudget, and identical TrustedGrader.
    """
    if not specs:
        raise ValueError("specs must be non-empty.")

    def _is_solved(d: EpistemicDecision) -> int:
        return 1 if d.status in (EpistemicStatus.PROVED, EpistemicStatus.DISPROVED) else 0

    h_ord = OrchestrationHarness(grader=grader, mode=HarnessMode.ORDINARY, shared_system_prompt=shared_system_prompt)
    h_per = OrchestrationHarness(grader=grader, mode=HarnessMode.PERSISTENT, shared_system_prompt=shared_system_prompt)

    a_res, b_res, c_res, d_res = [], [], [], []
    for spec in specs:
        a_res.append(_is_solved(h_ord.solve(spec=spec, model=base_model_factory(), budget=budget)))
        b_res.append(_is_solved(h_per.solve(spec=spec, model=base_model_factory(), budget=budget)))
        c_res.append(_is_solved(h_ord.solve(spec=spec, model=adapted_model_factory(), budget=budget)))
        d_res.append(_is_solved(h_per.solve(spec=spec, model=adapted_model_factory(), budget=budget)))

    n = len(specs)
    ra = sum(a_res) / n
    rb = sum(b_res) / n
    rc = sum(c_res) / n
    rd = sum(d_res) / n

    n01 = sum(1 for b, d in zip(b_res, d_res) if b == 0 and d == 1)
    n10 = sum(1 for b, d in zip(b_res, d_res) if b == 1 and d == 0)

    return FactorialReport(
        n_problems=n,
        rate_a_base_ordinary=ra,
        rate_b_base_persistent=rb,
        rate_c_adapted_ordinary=rc,
        rate_d_adapted_persistent=rd,
        lift_harness_b_minus_a=rb - ra,
        lift_weights_ord_c_minus_a=rc - ra,
        lift_weights_per_d_minus_b=rd - rb,
        lift_harness_adapted_d_minus_c=rd - rc,
        interaction_dc_minus_ba=(rd - rc) - (rb - ra),
        mcnemar_p_d_vs_b=exact_mcnemar_two_sided_p(n01, n10),
    )
