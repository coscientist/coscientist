from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from coscientist.contract import ComputeBudget, EpistemicStatus
from coscientist.fireworks_solver import GuardedFreeSessionSolver
from coscientist.grader.models import ClaimMode, GradeOutcome, GradeResult, ProblemSpec
from coscientist.harness import (
    HarnessMode,
    ModelTurnOutput,
    OrchestrationHarness,
    extract_truncation_draft_context,
)


class _StubGrader:
    def __init__(self, outcomes: list[tuple[GradeOutcome, str | None, str]]) -> None:
        self._outcomes = list(outcomes)
        self._idx = 0
        self.calls: list[tuple[str, ClaimMode]] = []

    def _current_artifact_digests(self) -> tuple[str, str]:
        return ("a" * 64, "b" * 64)

    def grade(self, *, spec: ProblemSpec, candidate_code: str, mode: ClaimMode, deadline_s: float | None = None) -> GradeResult:
        self.calls.append((candidate_code, mode))
        idx = min(self._idx, len(self._outcomes) - 1)
        self._idx += 1
        outcome, err, stderr = self._outcomes[idx]
        from coscientist.grader.trusted_grader import render_locked_spec_lean
        import hashlib

        spec_sha = hashlib.sha256(render_locked_spec_lean(spec, spec_module="Spec").encode("utf-8")).hexdigest()
        cand_sha = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
        return GradeResult(
            problem_id=spec.problem_id,
            mode=mode,
            outcome=outcome,
            verified=(outcome in (GradeOutcome.PROVED, GradeOutcome.DISPROVED)),
            trusted=True,
            toolchain_version="leanprover/lean4:v4.36.0",
            spec_sha256=spec_sha,
            candidate_sha256=cand_sha,
            checker_binary_sha256="a" * 64,
            error=err,
            compiler_stderr=stderr,
        )


class _ScriptedModel:
    def __init__(self, outputs: list[ModelTurnOutput]) -> None:
        self._outputs = list(outputs)
        self.seen_messages: list[list[dict[str, str]]] = []
        self.seen_remaining_tokens: list[int] = []

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        remaining_tokens: int,
        deadline_s: float | None = None,
    ) -> ModelTurnOutput:
        self.seen_messages.append([dict(m) for m in messages])
        self.seen_remaining_tokens.append(remaining_tokens)
        return self._outputs[len(self.seen_messages) - 1]


def _make_spec() -> ProblemSpec:
    return ProblemSpec(
        problem_id="test_harness_v2_prob",
        imports=("Mathlib",),
        prelude_code="open Real",
        target_statement="∀ x : ℝ, x = x",
        spec_provenance_reviewed=True,
    )


def test_extract_truncation_draft_context_prefers_last_lean_snippet_and_strips_tags() -> None:
    raw = (
        "<|message_model|><|content_thinking|>Let us pick u n = sqrt n.\n"
        "```lean\nimport Spec\nnamespace Submission\ntheorem disproof : Spec.NegatedTargetStatement := by\n  use fun n => Real.sqrt n\n```\n"
        "Now I just need to check Real.sqrt_lt_sqrt signature carefully."
    )
    ctx = extract_truncation_draft_context(raw, max_chars=2400)
    assert "<|content_thinking|>" not in ctx
    assert "import Spec" in ctx
    assert "Real.sqrt n" in ctx
    assert "Real.sqrt_lt_sqrt" in ctx


def test_harness_v2_recovers_after_length_truncation_with_draft_and_reserves_tokens() -> None:
    spec = _make_spec()
    grader = _StubGrader([(GradeOutcome.PROVED, None, "")])
    model = _ScriptedModel(
        [
            ModelTurnOutput(
                text="",
                raw_text="<|content_thinking|>Draft:\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by intro x; rfl",
                prompt_tokens=400,
                completion_tokens=4096,
                termination_clean=False,
                termination_raw="malformed",
            ),
            ModelTurnOutput(
                text="```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by\n  intro x; rfl\nend Submission\n```",
                prompt_tokens=900,
                completion_tokens=180,
                termination_clean=True,
                termination_raw="stop_sequence",
            ),
        ]
    )
    harness = OrchestrationHarness(
        grader=grader,  # type: ignore[arg-type]
        mode=HarnessMode.PERSISTENT,
        prompt_token_counter=lambda msgs: 400 if len(msgs) == 2 else 900,
        harness_v2=True,
        per_turn_completion_cap=6144,
        turn1_completion_cap=4096,
        reserve_final_turn_tokens=2500,
    )
    budget = ComputeBudget(max_tokens=16384, max_verifications=4, max_turns=4, max_wall_clock_s=60.0)
    dec = harness.solve(spec=spec, model=model, budget=budget)

    assert dec.status == EpistemicStatus.PROVED
    assert dec.usage.turns_used == 2
    # Turn 1 had budget-aware prompt and turn1 cap = 4096
    assert "Turn-1 cap: 4096 tokens" in model.seen_messages[0][1]["content"]
    assert "Lean 4.36.0" in model.seen_messages[0][1]["content"]
    assert model.seen_remaining_tokens[0] == 4096
    # Turn 2 received [LENGTH_TRUNCATED] + draft snippet (NOT "Premature prose termination is disabled")
    t2_msg = model.seen_messages[1][-1]["content"]
    assert "[LENGTH_TRUNCATED]" in t2_msg
    assert "Premature prose termination is disabled" not in t2_msg
    assert "theorem proof : Spec.TargetStatement" in t2_msg
    assert dec.turn_traces[0].feedback_message is not None
    assert "[LENGTH_TRUNCATED]" in dec.turn_traces[0].feedback_message


def test_harness_v2_preserves_last_code_and_feedback_across_branch_reset() -> None:
    spec = _make_spec()
    bad_code = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by exact bad_lemma\nend Submission"
    good_code = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by intro x; rfl\nend Submission"
    grader = _StubGrader(
        [
            (GradeOutcome.REJECTED, "Candidate failed Lean compilation (rc=1).", "Candidate.lean:3:10: error: Unknown identifier `bad_lemma`"),
            (GradeOutcome.REJECTED, "Candidate failed Lean compilation (rc=1).", "Candidate.lean:3:10: error: Unknown identifier `bad_lemma2`"),
            (GradeOutcome.REJECTED, "Candidate failed Lean compilation (rc=1).", "Candidate.lean:3:10: error: Unknown identifier `bad_lemma3`"),
            (GradeOutcome.PROVED, None, ""),
        ]
    )
    model = _ScriptedModel(
        [
            ModelTurnOutput(text=f"```lean\n{bad_code}\n```", prompt_tokens=400, completion_tokens=100),
            ModelTurnOutput(text=f"```lean\n{bad_code.replace('bad_lemma', 'bad_lemma2')}\n```", prompt_tokens=600, completion_tokens=100),
            ModelTurnOutput(text=f"```lean\n{bad_code.replace('bad_lemma', 'bad_lemma3')}\n```", prompt_tokens=800, completion_tokens=100),
            ModelTurnOutput(text=f"```lean\n{good_code}\n```", prompt_tokens=700, completion_tokens=100),
        ]
    )
    harness = OrchestrationHarness(
        grader=grader,  # type: ignore[arg-type]
        mode=HarnessMode.PERSISTENT,
        branch_reset_every_n_turns=3,
        prompt_token_counter=lambda _msgs: 500,
        harness_v2=True,
        per_turn_completion_cap=6144,
        reserve_final_turn_tokens=2500,
    )
    budget = ComputeBudget(max_tokens=16384, max_verifications=4, max_turns=4, max_wall_clock_s=60.0)
    dec = harness.solve(spec=spec, model=model, budget=budget)

    assert dec.status == EpistemicStatus.PROVED
    # Turn 3 (which triggers branch reset) MUST still save feedback_message in turn_traces!
    assert dec.turn_traces[2].feedback_message is not None
    assert "bad_lemma3" in dec.turn_traces[2].feedback_message
    # Turn 4 handoff MUST preserve Turn 3's Lean code and exact stderr!
    t4_user = model.seen_messages[3][1]["content"]
    assert "Clean Branch Reset Handoff" in t4_user
    assert "bad_lemma3" in t4_user
    assert "Last submitted Lean 4 attempt" in t4_user


def test_harness_v2_reserves_tokens_so_final_turn_never_starves() -> None:
    spec = _make_spec()
    grader = _StubGrader([(GradeOutcome.PROVED, None, "")])
    model = _ScriptedModel(
        [
            ModelTurnOutput(text="", raw_text="thinking 1", prompt_tokens=500, completion_tokens=6144, termination_clean=False, termination_raw="malformed"),
            ModelTurnOutput(text="", raw_text="thinking 2", prompt_tokens=900, completion_tokens=5840, termination_clean=False, termination_raw="malformed"),
            ModelTurnOutput(text="```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by intro x; rfl\nend Submission\n```", prompt_tokens=900, completion_tokens=400, termination_clean=True),
        ]
    )
    harness = OrchestrationHarness(
        grader=grader,  # type: ignore[arg-type]
        mode=HarnessMode.PERSISTENT,
        prompt_token_counter=lambda msgs: 500 if len(msgs) == 2 else 900,
        harness_v2=True,
        per_turn_completion_cap=6144,
        reserve_final_turn_tokens=3000,
    )
    budget = ComputeBudget(max_tokens=16384, max_verifications=4, max_turns=4, max_wall_clock_s=60.0)
    dec = harness.solve(spec=spec, model=model, budget=budget)
    assert dec.status == EpistemicStatus.PROVED
    # Turn 2 was capped at (16384 - 6644 - 900) - 3000 = 5840, leaving >= 3000 tokens for Turn 3!
    assert model.seen_remaining_tokens[1] == 5840
    assert model.seen_remaining_tokens[2] >= 2000


def test_solver_switches_to_recovery_effort_renderer_on_length_truncated() -> None:
    class _FakeRenderer:
        def __init__(self, effort: float) -> None:
            self.effort = effort

        def build_generation_prompt(self, messages: list[dict[str, str]]) -> list[int]:
            return [1, 2, 3] if self.effort < 0.5 else [1, 2, 3, 4, 5]

    built_efforts: list[float] = []

    def _factory(_tok: Any, eff: float) -> _FakeRenderer:
        built_efforts.append(eff)
        return _FakeRenderer(eff)

    solver = GuardedFreeSessionSolver(
        guard=None,  # type: ignore[arg-type]
        service=None,
        checkpoint_path="dummy",
        tokenizer=object(),
        renderer=_FakeRenderer(0.6),
        tinker_module=None,
        get_text_content_fn=lambda m: "",
        truncation_recovery_effort=0.25,
        recovery_renderer_factory=_factory,
    )
    normal_len = solver.count_prompt_tokens([{"role": "user", "content": "normal turn"}])
    recovery_len = solver.count_prompt_tokens([{"role": "user", "content": "[LENGTH_TRUNCATED] output code now"}])
    assert normal_len == 5
    assert recovery_len == 3
    assert built_efforts == [0.25]
