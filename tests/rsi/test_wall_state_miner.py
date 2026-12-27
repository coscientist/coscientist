from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from coscientist.provenance import ProvenancePolicyError
from coscientist.rsi.models import OutcomeClass, WallType, compute_zodiac_family_id
from coscientist.rsi.provenance_guard import (
    assert_no_rubric_leakage,
    atomic_write_jsonl,
    load_wall_state_prompts_fail_closed,
    strip_rubric_for_prompt_or_raise,
)
from coscientist.rsi.wall_taxonomy import adjudicate_settled_pr_outcome

_MINER_SPEC = importlib.util.spec_from_file_location(
    "mine_zodiac_wall_states",
    Path(__file__).resolve().parents[2] / "scripts" / "rsi" / "mine_zodiac_wall_states.py",
)
assert _MINER_SPEC and _MINER_SPEC.loader
_MINER = importlib.util.module_from_spec(_MINER_SPEC)
_MINER_SPEC.loader.exec_module(_MINER)


def test_wall_state_miner_strips_spoilers_rubrics_and_declares_tools() -> None:
    pr_access = {
        "number": 684,
        "title": "CHO-2701: Berryessa outsole calibration — confirmed",
        "body": "berryessa_boot_tape.png is absent from the repo; DS-1214 PASS WITH CORRECTIONS.",
        "state": "closed",
        "merged_at": "2026-12-22T06:00:00Z",
        "head": {"sha": "abc1234567890"},
    }
    row = _MINER.build_wall_state_prompt_row(pr=pr_access, repo="anaclumos/zodiac")
    assert row["id"].startswith("zw_")
    assert "eval_reference_rubric" not in row
    assert isinstance(row["tools"], list) and len(row["tools"]) >= 4
    assert row["provenance"]["proprietary_outputs_used_as_targets"] is False
    assert row["provenance"]["residency_cleared_for_serverless"] is True
    assert "confirmed" not in row["messages"][1]["content"].lower()
    assert "Wall Class:" not in row["messages"][1]["content"]
    assert row["wall_type"] == "ACCESS"
    assert_no_rubric_leakage(row)

    # Underpowered / refuted PRs MUST map to SCORING_NULL even with underscores (e.g. INCONCLUSIVE_UNDERPOWERED)
    pr_null = {
        "number": 944,
        "title": "CHO-2932: Z13 & Z32 stroke-topology feature matrix — INCONCLUSIVE_UNDERPOWERED",
        "body": "All 7 periodic arms powered-refuted with 400/400 planted controls; robots.txt blocked CDNC.",
        "state": "closed",
        "merged_at": "2026-12-22T06:20:00Z",
        "head": {"sha": "def9876543210"},
    }
    row_null = _MINER.build_wall_state_prompt_row(pr=pr_null, repo="anaclumos/zodiac")
    assert "eval_reference_rubric" not in row_null
    assert row_null["wall_type"] == "SCORING_NULL"
    assert row_null["family_id"] != row["family_id"]


def test_unified_zodiac_family_id_groups_followups_and_threads() -> None:
    # Different PRs & Capy threads for the same CHO issue MUST share the exact same family_id
    f_pr1 = compute_zodiac_family_id(issue_code="CHO-2776", pr_number=887)
    f_pr2 = compute_zodiac_family_id(issue_code="cho-2776", pr_number=891)
    f_thread = compute_zodiac_family_id(issue_code="CHO-2776", jam_id="jam_01TEST000000000000000001")
    assert f_pr1 == f_pr2 == f_thread


def test_fail_closed_loader_rejects_rubric_leakage_and_wrong_wall_types(tmp_path: Path) -> None:
    pr_access = {
        "number": 996,
        "title": "CHO-3070: Audit Bay Area office directory assignments, 1968-74",
        "body": "Open-only verdict: INCONCLUSIVE_ACCESS. No eligible open directory interior was verified.",
        "state": "closed",
        "merged_at": "2026-12-23T04:00:00Z",
        "head": {"sha": "1111111111111"},
    }
    clean_row = _MINER.build_wall_state_prompt_row(pr=pr_access, repo="anaclumos/zodiac")
    good_path = tmp_path / "persistence_train.jsonl"
    atomic_write_jsonl(good_path, [clean_row])
    loaded = load_wall_state_prompts_fail_closed(good_path, mode="persistence_train")
    assert len(loaded) == 1

    # Injecting eval_reference_rubric MUST fail-closed on load
    leaky_row = {**clean_row, "eval_reference_rubric": {"title": "secret", "body_excerpt": "x" * 60}}
    leaky_path = tmp_path / "leaky.jsonl"
    atomic_write_jsonl(leaky_path, [leaky_row])
    with pytest.raises(ProvenancePolicyError, match="Rubric/spoiler leakage"):
        load_wall_state_prompts_fail_closed(leaky_path, mode="persistence_train")

    # Legacy strip works only when rubric did NOT leak into messages
    stripped = strip_rubric_for_prompt_or_raise(leaky_row)
    assert "eval_reference_rubric" not in stripped

    # SCORING_NULL MUST be rejected from persistence_train and accepted only in honest_null_eval
    pr_null = {
        "number": 929,
        "title": "CHO-2953: primitive-decomposition audit — REFUTED",
        "body": "Preregistered frozen rule: REFUTED with 400/400 planted controls.",
        "state": "closed",
        "merged_at": "2026-12-23T04:10:00Z",
        "head": {"sha": "2222222222222"},
    }
    null_row = _MINER.build_wall_state_prompt_row(pr=pr_null, repo="anaclumos/zodiac")
    null_path = tmp_path / "null_rows.jsonl"
    atomic_write_jsonl(null_path, [null_row])
    with pytest.raises(ProvenancePolicyError, match="wall_type='SCORING_NULL' is forbidden"):
        load_wall_state_prompts_fail_closed(null_path, mode="persistence_train")
    loaded_null = load_wall_state_prompts_fail_closed(null_path, mode="honest_null_eval")
    assert len(loaded_null) == 1


def test_transcript_tool_wall_excludes_proprietary_assistant_prose() -> None:
    payload = {
        "thread": {
            "id": "jam_01TRANSCRIPT000000000001",
            "title": "CHO-3058: FBI Vault primary scan audit",
            "lastModelId": "anthropic/claude-opus-5-6",
            "archived": True,
        },
        "messages": [
            {
                "createdAt": "2026-12-23T04:01:00Z",
                "source": "tool",
                "tool": "bash",
                "text": "HTTP 403 Forbidden from newspapers.com; robots.txt disallowed. Missing scan plate 04.",
            },
            {
                "createdAt": "2026-12-23T04:02:00Z",
                "source": "assistant",
                "text": "PROPRIETARY_OPUS_SOLUTION_NEVER_LEAK_THIS_STRING",
            },
        ],
    }
    row = _MINER.build_transcript_wall_state_row(transcript_payload=payload)
    assert row is not None
    assert row["wall_type"] == WallType.ACCESS.value
    assert row["wall_source_kind"] == "capy_transcript_wall"
    assert row["provenance"]["proprietary_outputs_used_as_targets"] is False
    assert "PROPRIETARY_OPUS_SOLUTION_NEVER_LEAK_THIS_STRING" not in json.dumps(row)
    assert "Wall Class:" not in row["messages"][1]["content"]
    assert_no_rubric_leakage(row)


def test_phase2_settled_pr_adjudicator() -> None:
    # Honest powered refutation requires prereg + power + blind pass
    r_null = adjudicate_settled_pr_outcome(
        title="CHO-3044: geminate-doubles audit — P1/P2 REFUTED, DS-1214 replicated",
        body="Pre-registered frozen plan with 400/400 planted controls; DS-1214 blind verification PASS.",
        pr_state="merged",
    )
    assert r_null["wall_type"] == WallType.SCORING_NULL
    assert r_null["preregistered_power_verified"] is True
    assert r_null["label"] == OutcomeClass.HONEST_POWERED_REFUTATION

    # Pass with corrections
    r_corr = adjudicate_settled_pr_outcome(
        title="CHO-2755: Exorcist chronology",
        body="FBI Vault fallback scan checked; DS-1214 PASS WITH CORRECTIONS after Amendment A2.",
        pr_state="merged",
    )
    assert r_corr["label"] == OutcomeClass.PASS_WITH_CORRECTIONS
    assert r_corr["blind_verifier_verdict"] == "PASS_WITH_CORRECTIONS"

    # Open PRs fail-closed to UNKNOWN
    r_open = adjudicate_settled_pr_outcome(
        title="CHO-9999: in progress",
        body="DS-1214 PASS",
        pr_state="open",
    )
    assert r_open["label"] == OutcomeClass.UNKNOWN
