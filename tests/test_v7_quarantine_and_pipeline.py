from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from coscientist.fireworks_guard import FireworksRunConfig, FreeSessionGuard
from coscientist.fireworks_solver import GuardedFreeSessionSolver
from coscientist.grader import ClaimMode, GradeOutcome, GradeResult
from coscientist.harness import ExtractionStatus, extract_lean_submission
from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
    find_jsonl_quarantine_violations,
)
import train_and_eval_free_sft
import train_rlvr_lean_free


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_v7_clean_datasets_pass_strict_quarantine_and_family_disjointness() -> None:
    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]
    train_v5 = _load_jsonl(data_dir / "train_analysis_v5_clean.jsonl")
    probe_v7 = _load_jsonl(data_dir / "probe_v7_32.jsonl")

    assert len(train_v5) >= 440
    assert len(probe_v7) == 32
    assert sum(1 for r in probe_v7 if r["ground_truth"] == "PROVED") == 24
    assert sum(1 for r in probe_v7 if r["ground_truth"] == "DISPROVED") == 8

    # Zero quarantine violations across frozen-32, fresh-13, and sealed-53
    assert_jsonl_dataset_quarantine(train_v5, eval_paths, allow_eval_module_imports=False)
    assert_jsonl_dataset_quarantine(probe_v7, eval_paths, allow_eval_module_imports=False)

    # Zero family overlap between v7 train and v7 probe
    train_fams = {str(r.get("theorem_family") or r["problem_id"]).lower() for r in train_v5}
    probe_fams = {str(r.get("theorem_family") or r["problem_id"]).lower() for r in probe_v7}
    assert len(probe_fams) == 32
    assert not (train_fams & probe_fams)


def test_quarantine_rejects_raw_v4_leakage_and_duplicate_ids() -> None:
    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]
    raw_v4 = _load_jsonl(data_dir / "train_analysis_v4.jsonl")
    viols = find_jsonl_quarantine_violations(raw_v4, eval_paths, allow_eval_module_imports=False)
    reasons = " | ".join(v.reason for v in viols)
    assert "Duplicate training problem_id" in reasons
    assert "semantic evaluation denylist" in reasons
    assert "directly imports quarantined eval family module" in reasons


def test_stratified_selector_shuffles_mlv4_before_slicing_and_caps_families() -> None:
    train_v5 = _load_jsonl(REPO_ROOT / "data" / "train_analysis_v5_clean.jsonl")
    selected = train_rlvr_lean_free.select_stratified_rl_rows(
        train_v5,
        max_rows=256,
        proved_fraction=0.75,
        max_per_family=6,
        seed=42,
    )
    assert len(selected) == 256
    assert len({r["problem_id"] for r in selected}) == 256
    mlv4_n = sum(1 for r in selected if r["problem_id"].startswith("mlv4_"))
    dis_n = sum(1 for r in selected if r["ground_truth"] == "DISPROVED")
    assert mlv4_n >= 60, f"Expected substantial mlv4 share after shuffling, got {mlv4_n}"
    assert dis_n >= 40, f"Expected balanced DISPROVED share, got {dis_n}"

    fam_counts: dict[str, int] = {}
    for r in selected:
        fam = str(r.get("theorem_family") or r["problem_id"]).lower()
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
    assert max(fam_counts.values()) <= 6


def test_probe_metrics_requires_step0_baseline_and_pairs_by_id(tmp_path: Path) -> None:
    probes_jsonl = tmp_path / "eval_probes.jsonl"
    holder: dict[str, dict[str, float]] = {}
    step_holder = {"step": 8}
    fn = train_rlvr_lean_free.make_probe_metrics_fn(
        probes_jsonl=probes_jsonl,
        baseline_rates_holder=holder,
        step_holder=step_holder,
        baseline_label="base",
    )
    rows = [{"problem_id": "p1"}, {"problem_id": "p2"}]
    run_win = SimpleNamespace(segments=[SimpleNamespace(reward=1.0, logprobs=[-0.5], loss_mask=[1], finish_reason="stop")])
    run_lose = SimpleNamespace(segments=[SimpleNamespace(reward=0.0, logprobs=[-0.5], loss_mask=[1], finish_reason="stop")])

    # If step 0 failed and step 8 arrives first, step 8 MUST NOT silently become the baseline!
    m8 = fn(rows, [[run_win], [run_lose]])
    assert "step0" not in holder
    assert "eval/delta_vs_step0" not in m8

    # Now run step 0 properly, then step 16 with reversed row order and one dropped prompt.
    step_holder["step"] = 0
    m0 = fn(rows, [[run_lose], [run_lose]])
    assert holder["step0"] == {"p1": 0.0, "p2": 0.0}
    assert m0["eval/delta_vs_step0"] == 0.0

    step_holder["step"] = 16
    m16 = fn([{"problem_id": "p2"}, {"problem_id": "p1"}], [[None], [run_win]])
    # p2 is dropped (not scored as 0); p1 paired diff is 1.0 - 0.0 = +1.0!
    assert m16["eval/dropped_prompts"] == 1.0
    assert m16["eval/paired_prompts"] == 1.0
    assert m16["eval/delta_vs_step0"] == 1.0


def test_candidate_compile_timeout_scores_zero_while_sandbox_failure_drops() -> None:
    class _FakeGrader:
        def __init__(self, res: GradeResult) -> None:
            self._res = res

        def grade(self, **kwargs):
            return self._res

    row = {
        "problem_id": "p_timeout",
        "imports": ["Mathlib.Tactic"],
        "prelude_code": "",
        "target_statement": "True",
        "ground_truth": "PROVED",
    }
    completion = "```lean\nimport Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by trivial\nend Submission\n```"

    res_cand_timeout = GradeResult(
        problem_id="p_timeout",
        mode=ClaimMode.PROOF,
        outcome=GradeOutcome.TIMEOUT,
        verified=False,
        infrastructure_failure=True,
        failure_phase="candidate_compile",
        toolchain_version="leanprover/lean4:v4.36.0",
        spec_sha256="0" * 64,
        candidate_sha256="1" * 64,
        error="Candidate compilation timed out after 35.000s.",
    )
    d_zero = train_rlvr_lean_free.lean_rlvr_grade_detail(
        completion, row, _FakeGrader(res_cand_timeout), True, score_candidate_timeout_zero=True
    )
    assert d_zero["reward"] == 0.0
    assert d_zero["infrastructure_failure"] is False
    assert d_zero["candidate_timeout"] is True

    res_sandbox_err = GradeResult(
        problem_id="p_timeout",
        mode=ClaimMode.PROOF,
        outcome=GradeOutcome.SANDBOX_ERROR,
        verified=False,
        infrastructure_failure=True,
        failure_phase="sandbox",
        toolchain_version="leanprover/lean4:v4.36.0",
        spec_sha256="0" * 64,
        candidate_sha256="1" * 64,
        error="Sandbox crashed.",
    )
    d_none = train_rlvr_lean_free.lean_rlvr_grade_detail(
        completion, row, _FakeGrader(res_sandbox_err), True, score_candidate_timeout_zero=True
    )
    assert d_none["reward"] is None
    assert d_none["infrastructure_failure"] is True


def test_harness_extracts_guillemet_end_and_unfenced_qualified_theorem() -> None:
    guillemet = (
        "import Spec\n"
        "namespace «Submission»\n"
        "theorem «proof» : Spec.TargetStatement := by trivial\n"
        "end «Submission»\n"
    )
    ex1 = extract_lean_submission(guillemet)
    assert ex1.status == ExtractionStatus.OK
    assert ex1.claim_mode is not None and ex1.claim_mode.value == "proof"

    qualified_top = (
        "Here is the proof:\n\n"
        "import Spec\n\n"
        "theorem Submission.proof : Spec.TargetStatement := by\n"
        "  trivial\n"
    )
    ex2 = extract_lean_submission(qualified_top)
    assert ex2.status == ExtractionStatus.OK
    assert ex2.claim_mode is not None and ex2.claim_mode.value == "proof"


def test_eval_limit_backfill_and_strict_paired_delta_with_mcnemar() -> None:
    items = train_and_eval_free_sft._load_eval_specs(REPO_ROOT / "data" / "eval_analysis_v1.jsonl", limit=32)
    assert len(items) == 32
    items_20 = train_and_eval_free_sft._load_eval_specs(REPO_ROOT / "data" / "eval_analysis_v1.jsonl", limit=20)
    assert len(items_20) == 20

    b0 = {"solved_by_id": {"a": False, "b": False, "c": False, "d": True}, "proved_rate": 0.25, "disproved_rate": 0.0}
    v6 = {"solved_by_id": {"a": True, "b": True, "c": True, "d": True}, "proved_rate": 1.0, "disproved_rate": 0.0}
    delta = train_and_eval_free_sft._paired_delta(b0, v6)
    assert delta["net_gain_problems"] == 3
    assert delta["mcnemar_p_two_sided"] == pytest.approx(0.25)

    with pytest.raises(RuntimeError, match="Incomplete paired evaluation sets"):
        train_and_eval_free_sft._paired_delta(b0, {"solved_by_id": {"a": True}, "proved_rate": 1.0, "disproved_rate": 0.0})


def test_solver_no_silent_temp_override_unless_explicitly_enabled() -> None:
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    session_name = "accounts/sunghyuncho/trainingSessions/ts-temp"
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name=session_name,
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")
    seen_temps: list[float] = []

    class _FakeSampler:
        def __init__(self, route: str) -> None:
            self.deployment_sampler = SimpleNamespace(model=route)

        def sample(self, **kw):
            seen_temps.append(kw["sampling_params"]["temperature"])
            seq = SimpleNamespace(tokens=[1, 2], logprobs=[-0.1, -0.2])
            return SimpleNamespace(result=lambda timeout=None: SimpleNamespace(sequences=[seq]))

        def close(self) -> None:
            pass

    class _FakeRenderer:
        def build_generation_prompt(self, messages):
            return SimpleNamespace(to_ints=lambda: [1, 2])

        def get_stop_sequences(self):
            return [2]

        def parse_response(self, tokens):
            return ({"content": "ok"}, SimpleNamespace(is_clean=True))

    class _Svc:
        def create_sampling_client(self, *, model_path, tokenizer):
            return _FakeSampler(f"{session_name}/checkpoints/{model_path}")

    msgs = [{"role": "user", "content": "[REPEAT_DETECTED] try again"}]
    s_det = GuardedFreeSessionSolver(
        guard=guard,
        service=_Svc(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_FakeRenderer(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
        temperature=0.0,
    )
    s_det.generate(msgs, remaining_tokens=16)
    s_det.close()
    assert seen_temps[-1] == 0.0

    s_opt = GuardedFreeSessionSolver(
        guard=guard,
        service=_Svc(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_FakeRenderer(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
        temperature=0.0,
        repeat_resample_temperature=0.7,
    )
    s_opt.generate(msgs, remaining_tokens=16)
    s_opt.close()
    assert seen_temps[-1] == 0.7
