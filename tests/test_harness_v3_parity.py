from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from coscientist.contract import ComputeBudget
from coscientist.fireworks_guard import INKLING_TOKENIZER_MODEL
from coscientist.grader.models import ClaimMode, GradeOutcome, GradeResult, ProblemSpec
from coscientist.harness import (
    ExternalProofMemory,
    HarnessMode,
    ModelTurnOutput,
    OrchestrationHarness,
    SYSTEM_PROMPT_PERSISTENT,
    build_initial_prompt_messages,
    build_lean_rejection_feedback,
    build_truncation_recovery_message,
    compute_turn_completion_cap,
    compute_turn_splice_budget,
    detect_unclosed_thinking_splice_ids,
    extract_lean_submission,
    extract_truncation_draft_context,
)


def _load_tito_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_rlvr_multiturn_tito.py"
    spec = importlib.util.spec_from_file_location("train_rlvr_multiturn_tito", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_rlvr_multiturn_tito"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_truncation_draft_context_preserves_header_and_fence() -> None:
    long_body = "\n".join(f"  have h{i} : (0 : ℝ) ≤ {i} := by positivity" for i in range(60))
    raw_thinking = (
        "Let me construct the counterexample carefully.\n"
        "```lean\n"
        "import Spec\n"
        "namespace Submission\n"
        "theorem disproof : Spec.NegatedTargetStatement := by\n"
        "  intro h\n"
        f"{long_body}\n"
        "  linarith"
    )
    ctx = extract_truncation_draft_context(raw_thinking, max_chars=1400)
    assert "```lean\nimport Spec\nnamespace Submission\ntheorem disproof : Spec.NegatedTargetStatement" in ctx
    assert ctx.count("```") == 2, f"Expected intact fenced code block, got:\n{ctx}"
    assert len(ctx) <= 1500


def test_detect_unclosed_thinking_splice_ids_real_inkling2_tokenizer() -> None:
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.tokenizers import load_tokenizer

    tok = load_tokenizer(INKLING_TOKENIZER_MODEL)
    renderer = Inkling2Renderer(tok, reasoning_effort=0.6)

    unclosed = tok.encode(
        "<|message_model|><|content_thinking|>Let f x = x^2. We check continuity and non-Lipschitz",
        add_special_tokens=False,
    )
    splice_ids = detect_unclosed_thinking_splice_ids(tok, unclosed)
    assert splice_ids is not None and len(splice_ids) == 3
    assert tok.decode(splice_ids, skip_special_tokens=False) == "<|end_message|><|message_model|><|content_text|>"

    # Splicing + valid answer parses cleanly as STOP_SEQUENCE!
    answer = tok.encode(
        "```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by trivial\nend Submission\n```<|end_message|><|content_model_end_sampling|>",
        add_special_tokens=False,
    )
    msg, term = renderer.parse_response(unclosed + splice_ids + answer)
    assert str(term).lower().endswith("stop_sequence")
    assert any(p.get("type") == "text" and "theorem proof" in p.get("text", "") for p in msg["content"])

    # Already closed thinking or inside content_text -> must return None!
    in_text = tok.encode(
        "<|message_model|><|content_thinking|>Done.<|end_message|><|message_model|><|content_text|>```lean\nimport Spec",
        add_special_tokens=False,
    )
    assert detect_unclosed_thinking_splice_ids(tok, in_text) is None

    complete = unclosed + splice_ids + answer
    assert detect_unclosed_thinking_splice_ids(tok, complete) is None


def test_harness_v3_eval_and_trainer_bit_for_bit_parity() -> None:
    """Opus 5.6 v9->v10 Step 1 parity invariant: identical transcript produces identical prompts,
    identical prompt tokens, identical per-turn caps, identical sticky low effort, and identical remaining budget."""
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.rl.rollout.renderer import model_input_to_token_ids
    from training.utils.tokenizers import load_tokenizer

    tito = _load_tito_module()
    tok = load_tokenizer(INKLING_TOKENIZER_MODEL)
    ren_hi = Inkling2Renderer(tok, reasoning_effort=0.6)
    ren_lo = Inkling2Renderer(tok, reasoning_effort=0.25)

    item = {
        "problem_id": "parity_test_problem",
        "imports": ["Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Tactic"],
        "prelude_code": "open Real",
        "target_statement": "∀ x : ℝ, x + 0 = x",
        "ground_truth": "PROVED",
    }
    spec = ProblemSpec(
        problem_id=item["problem_id"],
        imports=tuple(item["imports"]),
        prelude_code=item["prelude_code"],
        target_statement=item["target_statement"],
        spec_provenance_reviewed=True,
    )

    # 1. Initial prompt parity
    tito_row = tito.build_tito_prompt_row(
        item, max_turns=4, turn1_cap=6144, turn_cap=6144, max_episode_tokens=16384, budget_aware=True
    )
    eval_msgs = build_initial_prompt_messages(
        problem_id=spec.problem_id,
        imports=spec.imports,
        prelude_code=spec.prelude_code,
        target_statement=spec.target_statement,
        system_prompt=SYSTEM_PROMPT_PERSISTENT,
        memory=None,
        preserve_code_on_branch_reset=True,
        budget_aware_prompts=True,
        max_turns=4,
        max_tokens=16384,
        per_turn_completion_cap=6144,
        turn1_completion_cap=6144,
    )
    assert tito_row["messages"] == eval_msgs
    p1_eval = model_input_to_token_ids(ren_hi.build_generation_prompt(eval_msgs))
    p1_tito = model_input_to_token_ids(ren_hi.build_generation_prompt(tito_row["messages"]))
    assert p1_eval == p1_tito

    # 2. Sticky low effort across Turn 2 (after Turn-1 truncation) AND Turn 3 (after Turn-2 Lean error) AND Turn 4 (branch reset)!
    recorded_efforts: list[bool] = []
    recorded_caps: list[int] = []
    recorded_prompts: list[list[dict[str, str]]] = []

    class _FakeGrader:
        def _current_artifact_digests(self):
            return ("a" * 64, "b" * 64)

        def grade(self, *, spec, candidate_code, mode, deadline_s=None):
            return GradeResult(
                problem_id=spec.problem_id,
                mode=mode,
                outcome=GradeOutcome.REJECTED,
                verified=False,
                error="type mismatch",
                compiler_stderr="Candidate.lean:5:2: error: type mismatch",
                toolchain_version="4.36.0",
                spec_sha256="c" * 64,
                candidate_sha256="d" * 64,
                checker_binary_sha256="a" * 64,
            )

    class _FakeV3Model:
        supports_harness_v3_kwargs = True

        def __init__(self) -> None:
            self.turn = 0

        def count(self, msgs, *, force_low_effort: bool = False) -> int:
            r = ren_lo if force_low_effort else ren_hi
            return len(model_input_to_token_ids(r.build_generation_prompt(msgs)))

        def generate(self, messages, *, remaining_tokens, deadline_s=None, force_low_effort=False, answer_splice_budget=0):
            self.turn += 1
            recorded_efforts.append(bool(force_low_effort))
            recorded_caps.append(int(remaining_tokens))
            recorded_prompts.append([dict(m) for m in messages])
            pt = self.count(messages, force_low_effort=force_low_effort)
            if self.turn == 1:
                return ModelTurnOutput(
                    text="",
                    prompt_tokens=pt,
                    completion_tokens=6144,
                    termination_clean=False,
                    termination_raw="MALFORMED",
                    raw_text="```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by\n  intro x",
                )
            return ModelTurnOutput(
                text="```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by sorry\nend Submission\n```",
                prompt_tokens=pt,
                completion_tokens=400,
                termination_clean=True,
                termination_raw="STOP_SEQUENCE",
            )

    model = _FakeV3Model()
    harness = OrchestrationHarness(
        grader=_FakeGrader(),  # type: ignore[arg-type]
        mode=HarnessMode.PERSISTENT,
        prompt_token_counter=model.count,
        harness_v3=True,
        per_turn_completion_cap=6144,
        reserve_final_turn_tokens=3500,
        branch_reset_every_n_turns=3,
    )
    budget = ComputeBudget(max_tokens=16384, max_verifications=4, max_turns=4, max_wall_clock_s=120.0)
    dec = harness.solve(spec=spec, model=model, budget=budget)
    assert dec.usage.turns_used == 4
    # Turn 1: high effort (False); Turns 2, 3, AND 4 (even after branch reset!): sticky low effort (True)!
    assert recorded_efforts == [False, True, True, True]
    # Verify shared compute_turn_completion_cap reproduces exact Turn-1..4 caps identically!
    tok_used = 0
    for idx in range(4):
        pt = model.count(recorded_prompts[idx], force_low_effort=recorded_efforts[idx])
        expected_cap, _ = compute_turn_completion_cap(
            max_episode_tokens=16384,
            tokens_used=tok_used,
            prompt_tokens=pt,
            turn_index=idx + 1,
            max_turns=4,
            per_turn_completion_cap=6144,
            reserve_final_turn_tokens=3500,
        )
        assert recorded_caps[idx] == expected_cap
        tok_used += pt + (6144 if idx == 0 else 400)


def test_recovery_start_carries_true_remaining_budget_and_turns() -> None:
    tito = _load_tito_module()
    rec_msg = build_truncation_recovery_message(
        completion_tokens=6144,
        remaining_budget=9700,
        remaining_turns=3,
        draft_ctx="```lean\nimport Spec\n```",
    )
    row = tito.build_tito_prompt_row(
        {
            "problem_id": "rec_test",
            "imports": ["Mathlib.Tactic"],
            "prelude_code": "",
            "target_statement": "∀ x : ℝ, x = x",
            "ground_truth": "PROVED",
            "prefilled_truncation_recovery_msg": rec_msg,
        },
        max_turns=4,
        turn1_cap=6144,
        turn_cap=6144,
        max_episode_tokens=16384,
    )
    assert row["is_recovery_start"] is True
    assert row["initial_tokens_used"] == 16384 - 9700
    assert row["initial_turns_used"] == 1


def test_balance_loss_segments_caps_losing_episodes_to_two_segments() -> None:
    tito = _load_tito_module()
    mk_seg = lambda tok, trunc=False: {
        "initial_prompt_ids": [1, 2, 3],
        "turn_records": [
            {
                "gap_tokens": [],
                "completion_tokens": [tok, tok + 1],
                "completion_logprobs": [-0.1, -0.2],
                "raw_logprobs": [-0.1, -0.2],
                "routing_matrices": None,
                "finish_reason": "length" if trunc else "stop",
                "text": "x",
            }
        ],
        "was_truncated": trunc,
    }
    entries = [mk_seg(10, trunc=False), mk_seg(20, trunc=True), mk_seg(30, trunc=False), mk_seg(40, trunc=False)]
    # Legacy v10 mode: keeps first truncated + final on loss, all clean on win
    loss_v10 = tito.finalize_episode_segments(
        entries, final_reward=0.0, drop_truncated_segments_on_win=True, balance_loss_segments=True, credit_mode="v10"
    )
    assert len(loss_v10) == 2
    assert loss_v10[0].tokens[-2:] == [20, 21]
    assert loss_v10[1].tokens[-2:] == [40, 41]

    win_v10 = tito.finalize_episode_segments(
        entries, final_reward=1.0, drop_truncated_segments_on_win=True, balance_loss_segments=True, credit_mode="v10"
    )
    assert len(win_v10) == 3
    assert all(s.tokens[-2:] != [20, 21] for s in win_v10)

    # New v11 `last2_clean` mode (Opus 5.6 P2): keeps last 2 clean segments on both wins & losses (trunc ONLY when no clean seg)
    loss_v11 = tito.finalize_episode_segments(
        entries, final_reward=0.0, drop_truncated_segments_on_win=True, balance_loss_segments=True, credit_mode="last2_clean"
    )
    assert len(loss_v11) == 2
    assert loss_v11[0].tokens[-2:] == [30, 31]
    assert loss_v11[1].tokens[-2:] == [40, 41]

    win_v11 = tito.finalize_episode_segments(
        entries, final_reward=1.0, drop_truncated_segments_on_win=True, balance_loss_segments=True, credit_mode="last2_clean"
    )
    assert len(win_v11) == 2
    assert win_v11[0].tokens[-2:] == [30, 31]
    assert win_v11[1].tokens[-2:] == [40, 41]

    loss_only_trunc = tito.finalize_episode_segments(
        [mk_seg(20, trunc=True)], final_reward=0.0, credit_mode="last2_clean"
    )
    assert len(loss_only_trunc) == 1 and loss_only_trunc[0].tokens[-2:] == [20, 21]


def test_harness_v4_errors_before_warnings_and_diagnostic_hints() -> None:
    from coscientist.harness import _clean_lean_stderr, build_lean_rejection_feedback, extract_lean_v4_hints
    from coscientist.quarantine import SEMANTIC_EVAL_DENYLIST_IDS

    # 1. Errors MUST appear before deprecation warnings even under truncation
    raw = (
        "Candidate.lean:1:1: warning: `push_neg` has been deprecated.\n" + ("w" * 1800) + "\n"
        "Candidate.lean:14:2: error: Unknown identifier `div_lt_iff`\n"
    )
    cleaned = _clean_lean_stderr(raw, max_chars=400)
    assert cleaned.startswith("Candidate.lean:14:2: error:")
    assert "Unknown identifier `div_lt_iff`" in cleaned

    # 2. All 5 deterministic Harness V4 signatures
    h1 = extract_lean_v4_hints("tactic 'intro' failed on Spec.TargetStatement")
    assert "unfold Spec.TargetStatement" in h1

    h2 = extract_lean_v4_hints("Unknown identifier `div_lt_iff` and `abs_add`")
    assert "div_lt_iff₀" in h2 and "abs_add_le" in h2

    h3 = extract_lean_v4_hints("Unknown identifier `Tendsto` and `Ioi` and `𝓝`")
    assert "open Filter" in h3 and "open Set" in h3 and "open scoped Topology" in h3

    h4 = extract_lean_v4_hints("Candidate emitted `declaration uses 'sorry'` compiler warning.")
    assert "sorry" in h4.lower()

    h5 = extract_lean_v4_hints("error: unexpected token '||'; expected Bool")
    assert "Boolean OR" in h5

    fb = build_lean_rejection_feedback(outcome="REJECTED", obstruction="Unknown identifier `div_lt_iff`")
    assert "div_lt_iff₀" in fb

    # 3. Semantic duplicates identified by Opus 5.6 are permanently denylisted
    assert "false_v10_strict_dist_shrink_has_fixed_point" in SEMANTIC_EVAL_DENYLIST_IDS
    assert "prove_v10_exp_weighted_am_gm_strict" in SEMANTIC_EVAL_DENYLIST_IDS


def test_interleaved_eval_chunk_summary_merge() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_and_eval_free_sft.py"
    spec = importlib.util.spec_from_file_location("sft_mod_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c1 = {
        "n_unique_problems": 2,
        "problems_solved_any": 1,
        "n_total": 4,
        "solved_total": 2,
        "proved_correct": 2,
        "proved_total": 4,
        "disproved_correct": 0,
        "disproved_total": 0,
        "first_attempt_direction_correct": 4,
        "total_tokens": 10000,
        "solved_by_id": {"p1": True, "p2": False},
        "pass_rate_by_id": {"p1": 1.0, "p2": 0.0},
    }
    c2 = {
        "n_unique_problems": 1,
        "problems_solved_any": 1,
        "n_total": 2,
        "solved_total": 1,
        "proved_correct": 0,
        "proved_total": 0,
        "disproved_correct": 1,
        "disproved_total": 2,
        "first_attempt_direction_correct": 2,
        "total_tokens": 5000,
        "solved_by_id": {"d1": True},
        "pass_rate_by_id": {"d1": 0.5},
    }
    merged = mod._merge_eval_chunk_summaries("v11-step16", [c1, c2])
    assert merged["checkpoint_label"] == "v11-step16"
    assert merged["n_total"] == 6 and merged["solved_total"] == 3 and merged["solve_rate"] == 0.5
    assert merged["n_unique_problems"] == 3 and merged["problems_solved_any"] == 2
    assert merged["proved_correct"] == 2 and merged["disproved_correct"] == 1
    assert merged["avg_tokens_per_problem"] == 2500.0
    assert merged["pass_rate_by_id"] == {"p1": 1.0, "p2": 0.0, "d1": 0.5}


def test_compute_turn_splice_budget_never_overruns_and_handles_lean_label() -> None:
    # Turn 1: plenty of headroom -> untouched 6144 think + full 2048 splice
    t1, s1 = compute_turn_splice_budget(think_cap=6144, raw_rem=15800, answer_splice_tokens=2048)
    assert t1 == 6144 and s1 == 2048
    assert t1 + 3 + s1 <= 15800

    # Late turn with tight budget (3600 remaining): carves splice cleanly inside 3600 (ZERO budget_overrun!)
    t_late, s_late = compute_turn_splice_budget(think_cap=3600, raw_rem=3600, answer_splice_tokens=2048)
    assert t_late >= 1200 and s_late >= 512
    assert t_late + 3 + s_late <= 3600

    # Very tight budget (900 remaining): disables splice rather than starving thinking or overrunning
    t_tiny, s_tiny = compute_turn_splice_budget(think_cap=900, raw_rem=900, answer_splice_tokens=2048)
    assert t_tiny == 900 and s_tiny == 0

    # Fence with extra info tag (` ```lean submission `) extracts cleanly
    ext = extract_lean_submission("```lean submission\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by trivial\nend Submission\n```")
    assert ext.status == "ok" and ext.claim_mode == ClaimMode.PROOF

