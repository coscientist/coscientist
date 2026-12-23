from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "publish_coscientist_site.py"
    spec = importlib.util.spec_from_file_location("publish_coscientist_site", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dynamic_rlvr_discovery_and_merge(tmp_path: Path) -> None:
    mod = _load_module()
    runs_dir = tmp_path / "fireworks-training-runs"
    v9 = runs_dir / "rlvr-v9-20261223T085934Z-6691a6"
    v10 = runs_dir / "rlvr-v10-20261224T010000Z-abcdef"
    v9.mkdir(parents=True)
    v10.mkdir(parents=True)

    (v9 / "progress.jsonl").write_text(
        json.dumps({"t": "2026-12-23T09:00:41+00:00", "elapsed_s": 0.0, "event": "run_started", "total_steps": 16}) + "\n"
        + json.dumps({"t": "2026-12-23T10:00:41+00:00", "elapsed_s": 3600.0, "event": "run_finished"}) + "\n",
        encoding="utf-8",
    )
    (v9 / "metrics.jsonl").write_text(
        json.dumps({"train/step": 1, "rollout/raw_reward": 0.5, "rollout/raw_samples": 64, "train/target_tokens": 1000}) + "\n",
        encoding="utf-8",
    )

    (v10 / "progress.jsonl").write_text(
        json.dumps({"t": "2026-12-24T01:00:00+00:00", "elapsed_s": 0.0, "event": "run_started", "total_steps": 16}) + "\n",
        encoding="utf-8",
    )
    (v10 / "metrics.jsonl").write_text(
        json.dumps({"train/step": 1, "rollout/raw_reward": 0.6, "rollout/raw_samples": 64, "train/target_tokens": 2000}) + "\n",
        encoding="utf-8",
    )

    existing = {
        "updated_at": 1000.0,
        "versions": [
            {"id": "v8", "label": "v8", "method": "RLVR", "running": False, "total_steps": 17, "done_steps": 17, "totals": {"trained_tokens": 1}, "eval": {"solved": 24, "n": 32}},
            {"id": "base-clean", "label": "Base Clean", "method": "Base", "running": False, "total_steps": 0, "done_steps": 0, "totals": {"trained_tokens": 0}, "eval": {"solved": 25, "n": 32}},
        ],
    }

    payload = mod.build_site_payload(runs_dirs=[runs_dir], existing_payload=existing)
    ids = [v["id"] for v in payload["versions"]]
    assert ids == ["v10", "v9", "v8", "base-clean"]
    assert payload["versions"][0]["running"] is True
    assert payload["versions"][0]["total_steps"] == 16
    assert payload["versions"][1]["running"] is False
    assert payload["versions"][1]["done_steps"] == 1


def test_sanitization_blocks_internal_identifiers() -> None:
    mod = _load_module()
    for bad in [
        "/home/sc/coscientist",
        "fmwk host",
        "coscientist-rsi/wall_states",
        "ts-14ddf5bed02e457bb62570210c48e13b",
        "run-69204e43d15f4577ab96e1366c0dccc7",
        "hello \u00b7 world",
    ]:
        with pytest.raises(RuntimeError):
            mod._assert_clean(bad)


def test_payload_fingerprints_ignore_ephemeral_clocks() -> None:
    mod = _load_module()
    base = {
        "updated_at": 100.0,
        "versions": [
            {
                "id": "v9",
                "running": True,
                "done_steps": 6,
                "total_steps": 16,
                "elapsed_s": 5000.0,
                "live_phase": "Step 7/40: generating rollouts (50 done)",
                "producer": {"rows_completed": 50, "in_flight_samples": 12},
                "rl_steps": [{"step": 1}],
                "eval": None,
            }
        ],
    }
    clock_only = json.loads(json.dumps(base))
    clock_only["updated_at"] = 999.0
    clock_only["versions"][0]["elapsed_s"] = 5060.0
    clock_only["versions"][0]["producer"]["in_flight_samples"] = 4
    assert mod._payload_fingerprints(base) == mod._payload_fingerprints(clock_only)

    live_only = json.loads(json.dumps(base))
    live_only["versions"][0]["live_phase"] = "Step 7/40: generating rollouts (72 done)"
    m0, l0 = mod._payload_fingerprints(base)
    m1, l1 = mod._payload_fingerprints(live_only)
    assert m0 == m1
    assert l0 != l1

    step_done = json.loads(json.dumps(base))
    step_done["versions"][0]["done_steps"] = 7
    m2, l2 = mod._payload_fingerprints(step_done)
    assert m0 != m2
    assert l0 != l2


def test_multi_dcp_eval_never_picks_wrong_version_baseline(tmp_path: Path) -> None:
    mod = _load_module()
    runs_dir = tmp_path / "fireworks-training-runs"
    v9 = runs_dir / "rlvr-v9-20261223T085934Z-6691a6"
    v9.mkdir(parents=True)
    (v9 / "progress.jsonl").write_text(
        json.dumps({"t": "2026-12-23T09:00:41+00:00", "elapsed_s": 0.0, "event": "run_started", "total_steps": 16}) + "\n"
        + json.dumps({"t": "2026-12-23T14:00:00+00:00", "elapsed_s": 18000.0, "event": "run_finished"}) + "\n",
        encoding="utf-8",
    )
    (v9 / "metrics.jsonl").write_text(
        json.dumps({"train/step": 1, "rollout/raw_reward": 0.5, "rollout/raw_samples": 64, "train/target_tokens": 1000}) + "\n",
        encoding="utf-8",
    )

    ev = runs_dir / "eval-v9-20261223T141315Z-c1481f"
    ev.mkdir(parents=True)
    # Mid-run state: only v6-step16 baseline has finished inside eval-v9-*
    (ev / "summary.json").write_text(
        json.dumps({"sft_eval": {"checkpoint_label": "v6-step16"}}),
        encoding="utf-8",
    )
    (ev / "eval_v6-step16.jsonl").write_text(
        json.dumps({"problem_id": "p1", "ground_truth": "PROVED", "solved": True, "turns_used": 1, "tokens_used": 100, "wall_s": 1.0, "turn_traces": []}) + "\n",
        encoding="utf-8",
    )

    payload = mod.build_site_payload(runs_dirs=[runs_dir], existing_payload={"versions": []})
    assert payload["versions"][0]["id"] == "v9"
    assert payload["versions"][0]["eval"] is None

    # Once v9-step16 finishes, it is picked cleanly
    (ev / "summary.json").write_text(
        json.dumps({"sft_eval": {"checkpoint_label": "v9-step16"}}),
        encoding="utf-8",
    )
    (ev / "eval_v9-step16.jsonl").write_text(
        json.dumps({"problem_id": "p1", "ground_truth": "PROVED", "solved": False, "turns_used": 2, "tokens_used": 200, "wall_s": 2.0, "turn_traces": []}) + "\n",
        encoding="utf-8",
    )
    payload2 = mod.build_site_payload(runs_dirs=[runs_dir], existing_payload={"versions": []})
    assert payload2["versions"][0]["eval"] is not None
    assert payload2["versions"][0]["eval"]["solved"] == 0

