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
    # Turn 1: plenty of headroom -> untouched 6144 think + full 2048 splice, leaving >= 3500 reserve intact!
    t1, s1 = compute_turn_splice_budget(
        think_cap=6144, raw_rem=15800, answer_splice_tokens=2048, turn_index=1, max_turns=4, reserve_final_turn_tokens=3500
    )
    assert t1 == 6144 and s1 == 2048
    assert t1 + 3 + s1 <= 15800 - 3500

    # Turn 2+: Harness V4.1 disables post-Turn-1 splicing so late turns are NEVER starved!
    t2, s2 = compute_turn_splice_budget(
        think_cap=3600, raw_rem=7000, answer_splice_tokens=2048, turn_index=2, max_turns=4, reserve_final_turn_tokens=3500
    )
    assert t2 == 3600 and s2 == 0

    # Turn 1 with tight budget where splicing would eat into reserve -> disables splice rather than starving reserve
    t_tight, s_tight = compute_turn_splice_budget(
        think_cap=6144, raw_rem=9500, answer_splice_tokens=2048, turn_index=1, max_turns=4, reserve_final_turn_tokens=3500
    )
    assert t_tight == 6144 and s_tight == 0

    # Fence with extra info tag (` ```lean submission `) extracts cleanly
    ext = extract_lean_submission("```lean submission\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by trivial\nend Submission\n```")
    assert ext.status == "ok" and ext.claim_mode == ClaimMode.PROOF


def test_harness_v41_all_five_opus_fixes() -> None:
    from coscientist.harness import _clean_lean_stderr, extract_lean_v4_hints

    # Defect #1: Strip ANY absolute temp dir prefix (including NVMe ~/.cache/coscientist-tmp/...)
    leaked = "/home/sc/.cache/coscientist-tmp/coscientist_cand_xyz99/Candidate.lean:12:4: error: type mismatch"
    cleaned = _clean_lean_stderr(leaked)
    assert cleaned == "Candidate.lean:12:4: error: type mismatch"
    assert "/home/sc/" not in cleaned and "coscientist-tmp" not in cleaned

    # Defect #3: No false-positive `sorry` hint when Lean prints `sorry` in stderr without `sorry` in candidate!
    h_fp = extract_lean_v4_hints(
        "Candidate.lean:5:2: error: failed to synthesize instance for sorry-free goal",
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by rfl\nend Submission",
    )
    assert "sorry" not in h_fp.lower()
    h_tp = extract_lean_v4_hints(
        "Candidate.lean:5:2: error: type mismatch",
        candidate_code="import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by sorry\nend Submission",
    )
    assert "sorry" in h_tp.lower()

    # Defect #4: Prompt explicitly warns that Spec prelude `open`s do NOT auto-propagate into submission
    msgs = build_initial_prompt_messages(
        problem_id="p_open_test",
        imports=["Mathlib.Tactic"],
        prelude_code="open Filter Topology Set",
        target_statement="True",
        system_prompt=SYSTEM_PROMPT_PERSISTENT,
    )
    assert "do NOT automatically carry" in msgs[1]["content"]

    # Defect #5: Zero benchmark-specific dev77 aliases in scripts/suggest_lemmas.lean
    suggest_src = (Path(__file__).resolve().parents[1] / "scripts" / "suggest_lemmas.lean").read_text(encoding="utf-8")
    for banned in ("strictconvexon_exp", "strictconcaveon_log", "convexon_abs"):
        assert banned not in suggest_src.lower(), f"Benchmark-specific alias leaked: {banned}"


def test_turn_verified_split_credit_zero_rejected_pos_and_split_baselines() -> None:
    from training.utils.rl.rollout.types import Rollout, RolloutRun, rollout_to_prompt_group

    tito = _load_tito_module()

    def mk_entry(turn_idx: int, verified: bool, n_toks: int, trunc: bool = False) -> dict:
        return {
            "initial_prompt_ids": [1, 2, 3],
            "turn_records": [
                {
                    "gap_tokens": [],
                    "completion_tokens": [10 + i for i in range(n_toks)],
                    "completion_logprobs": [-0.1] * n_toks,
                    "raw_logprobs": [-0.1] * n_toks,
                    "routing_matrices": None,
                    "finish_reason": "length" if trunc else "stop",
                    "text": "ok" if verified else "fail",
                }
            ],
            "turn_index": turn_idx,
            "verified": verified,
            "was_truncated": trunc,
        }

    # Case 1: Mixed Turn-1 AND mixed Later-turn recovery
    # Run A: wins Turn 1 (20 toks)
    segs_a, meta_a = tito.finalize_episode_segments_with_meta([mk_entry(1, True, 20)], final_reward=1.0, credit_mode="turn_verified_split")
    # Run B: fails Turn 1 (30 toks), fails Turn 2 (25 toks -> DROPPED!), wins Turn 3 (22 toks)
    segs_b, meta_b = tito.finalize_episode_segments_with_meta(
        [mk_entry(1, False, 30), mk_entry(2, False, 25), mk_entry(3, True, 22)],
        final_reward=1.0,
        credit_mode="turn_verified_split",
    )
    # Run C: fails Turn 1 (40 toks), fails Turn 2 (35 toks -> DROPPED!), fails Turn 3 (38 toks)
    segs_c, meta_c = tito.finalize_episode_segments_with_meta(
        [mk_entry(1, False, 40), mk_entry(2, False, 35), mk_entry(3, False, 38)],
        final_reward=0.0,
        credit_mode="turn_verified_split",
    )
    assert len(segs_a) == 1 and len(segs_b) == 2 and len(segs_c) == 2

    pg = rollout_to_prompt_group(
        Rollout(
            runs=[
                RolloutRun(segments=segs_a, metadata={"ground_truth": "PROVED", "num_segments": len(segs_a), "segment_meta": meta_a}),
                RolloutRun(segments=segs_b, metadata={"ground_truth": "PROVED", "num_segments": len(segs_b), "segment_meta": meta_b}),
                RolloutRun(segments=segs_c, metadata={"ground_truth": "PROVED", "num_segments": len(segs_c), "segment_meta": meta_c}),
            ]
        )
    )
    assert pg is not None
    accepted = tito.apply_turn_verified_split_credit(pg, max_neg_pos_ratio=1.2)
    assert accepted is True
    # Run A T1 > 0, Run B T1 < 0 (even though Run B won on T3!), Run B T3 > 0, Run C T1 < 0, Run C T3 < 0
    assert pg.advantages[0] > 0.0
    assert pg.advantages[1] < 0.0
    assert pg.advantages[2] > 0.0
    assert pg.advantages[3] < 0.0
    assert pg.advantages[4] < 0.0

    counts = {"pos_token_mass": 0.0, "neg_token_mass": 0.0, "winning_turn_pos_mass": 0.0, "rejected_turn_pos_mass": 0.0, "trunc_thinking_neg_mass": 0.0}
    tito.accumulate_group_token_mass(pg, counts)
    assert counts["rejected_turn_pos_mass"] == 0.0, f"Rejected turn got positive credit: {counts}"
    assert abs(counts["winning_turn_pos_mass"] - counts["pos_token_mass"]) < 1e-6
    assert counts["neg_token_mass"] <= 1.201 * counts["pos_token_mass"]

    # Case 2: ALL Turn-1s fail, recovery has variance -> T1 datums PRUNED (0 dilution in NUM_LOSS_TOKENS!), recovery accepted!
    pg2 = rollout_to_prompt_group(
        Rollout(
            runs=[
                RolloutRun(segments=segs_b, metadata={"ground_truth": "PROVED", "num_segments": len(segs_b), "segment_meta": meta_b}),
                RolloutRun(segments=segs_c, metadata={"ground_truth": "PROVED", "num_segments": len(segs_c), "segment_meta": meta_c}),
            ]
        )
    )
    assert pg2 is not None and len(pg2.data) == 4
    assert tito.apply_turn_verified_split_credit(pg2, max_neg_pos_ratio=1.2) is True
    assert len(pg2.data) == 2 and len(pg2.advantages) == 2 and len(pg2.completion_lens) == 2
    assert pg2.advantages[0] > 0.0 and pg2.advantages[1] < 0.0    # Only Turn-3 win vs Turn-3 loss retained!
    counts2 = {"pos_token_mass": 0.0, "neg_token_mass": 0.0, "winning_turn_pos_mass": 0.0, "rejected_turn_pos_mass": 0.0, "trunc_thinking_neg_mass": 0.0}
    tito.accumulate_group_token_mass(pg2, counts2)
    assert counts2["rejected_turn_pos_mass"] == 0.0
    assert abs(counts2["winning_turn_pos_mass"] - counts2["pos_token_mass"]) < 1e-6


def test_eval_dcps_base_sentinel_snapshots_before_load_state() -> None:
    import pytest

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_and_eval_free_sft.py"
    spec = importlib.util.spec_from_file_location("train_and_eval_free_sft", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_and_eval_free_sft"] = mod
    spec.loader.exec_module(mod)

    events: list[tuple[str, str]] = []

    class _FakeFuture:
        def __init__(self, val):
            self._val = val

    class _FakeResult:
        def __init__(self, path: str):
            self.path = path

    class _FakeTC:
        def save_weights_for_sampler(self, name: str):
            events.append(("save_sampler", name))
            return _FakeFuture(_FakeResult(f"acc/run/{name}-sid"))

        def load_state(self, dcp: str):
            events.append(("load_state", dcp))
            return _FakeFuture(None)

    class _FakeGuard:
        def register_sampler_checkpoint(self, name: str, path: str) -> str:
            events.append(("register", name))
            return path

    # Even when BASE is passed AFTER a DCP on the CLI, BASE MUST be snapshotted BEFORE any load_state!
    paths = mod._prepare_eval_dcp_sampler_paths(
        [("v6-step16", "acc/run-v6/async-rl-state-step-16"), ("b0", "BASE")],
        tc=_FakeTC(),
        guard=_FakeGuard(),
        wait_fn=lambda fut, _t: fut._val,
    )
    assert paths == {
        "b0": "acc/run/b0-sid",
        "v6-step16": "acc/run/s1-sid",
    }
    assert events == [
        ("save_sampler", "b0"),
        ("register", "b0"),
        ("load_state", "acc/run-v6/async-rl-state-step-16"),
        ("save_sampler", "s1"),
        ("register", "s1"),
    ]

    # Guard: BASE after mutated weights must raise ValueError!
    with pytest.raises(ValueError, match="mutated"):
        mod._prepare_eval_dcp_sampler_paths(
            [("b0", "BASE")],
            tc=_FakeTC(),
            guard=_FakeGuard(),
            wait_fn=lambda fut, _t: fut._val,
            has_mutated_weights=True,
        )

    # Verify _paired_delta includes perm_p_two_sided!
    d = mod._paired_delta(
        {"solved_by_id": {f"p{i}": i < 2 for i in range(10)}, "pass_rate_by_id": {f"p{i}": 0.2 for i in range(10)}, "proved_rate": 0.2, "disproved_rate": 0.2},
        {"solved_by_id": {f"p{i}": i < 8 for i in range(10)}, "pass_rate_by_id": {f"p{i}": 0.8 for i in range(10)}, "proved_rate": 0.8, "disproved_rate": 0.8},
    )
    assert "perm_p_two_sided" in d and 0.0 < d["perm_p_two_sided"] < 0.01


def test_thinking_preserving_token_datum_enforces_markers_and_prompt_mask() -> None:
    from training.utils.tokenizers import load_tokenizer

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_and_eval_free_sft.py"
    spec = importlib.util.spec_from_file_location("train_and_eval_free_sft_tok", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_and_eval_free_sft_tok"] = mod
    spec.loader.exec_module(mod)

    tok = load_tokenizer(INKLING_TOKENIZER_MODEL)
    p_ids = tok.encode("<|message_user|><|content_text|>Prove ∀ x : ℝ, x = x.<|end_message|>", add_special_tokens=False)
    c_with_think = tok.encode(
        "<|message_model|><|content_thinking|>Use rfl cleanly.<|end_message|>"
        "<|message_model|><|content_text|>```lean\nimport Spec\n```<|end_message|><|content_model_end_sampling|>",
        add_special_tokens=False,
    )
    c_no_think = tok.encode(
        "<|message_model|><|content_text|>```lean\nimport Spec\n```<|end_message|><|content_model_end_sampling|>",
        add_special_tokens=False,
    )

    datum, err = mod.build_thinking_preserving_token_datum(
        p_ids, c_with_think, tokenizer=tok, max_seq_len=4096, require_thinking_markers=True
    )
    assert err is None and datum is not None
    w = datum.loss_fn_inputs["weights"].data
    assert len(w) == len(p_ids) + len(c_with_think) - 1
    assert all(float(v) == 0.0 for v in w[: len(p_ids) - 1]), "Prompt tokens must have weight 0.0!"
    assert abs(sum(float(v) for v in w) - 1.0) < 1e-5, "Mean reduction weights must sum to 1.0!"

    # Stripped-thinking completions MUST be rejected so we never regress to v1/v2 stripped-thinking SFT!
    d_bad, err_bad = mod.build_thinking_preserving_token_datum(
        p_ids, c_no_think, tokenizer=tok, max_seq_len=4096, require_thinking_markers=True
    )
    assert d_bad is None and err_bad == "missing_thinking_marker"




