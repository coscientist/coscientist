#!/usr/bin/env python3
"""
Build strictly cross-quarantined `v9` splits incorporating the Opus 5.6 `v8 -> v9` audit:
  1. `data/probe_v9_60.jsonl`: 60 held-out multi-turn probe problems (36 PROVED + 24 DISPROVED),
     zero overlap with all 4 frozen/sealed eval suites and `rlvr-v6` wins.
  2. `data/train_v9_clean.jsonl`: full clean training pool strictly cross-quarantined against
     ALL 4 eval suites AND `data/probe_v9_60.jsonl`.
  3. `data/v9_candidates_prescreen.jsonl`: balanced prescreen pool (all clean DISPROVED +
     matched hard/frontier PROVED) for `$0` multi-turn Harness V2 prescreening.
  4. `data/v9_filler.jsonl`: disjoint clean PROVED filler prompts to top up `v9` training to
     >=150 unique prompts (<=60% PROVED, <=1.5 epochs) without repeating DISPROVED prompts.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
    find_jsonl_quarantine_violations,
)


def _load(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> int:
    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]

    probe_v8 = _load(data_dir / "probe_v8_28.jsonl")
    train_v6 = _load(data_dir / "train_analysis_v6_clean.jsonl")
    extra_v9_dis = _load(data_dir / "train_disproved_v9_extra.jsonl")
    v6_win_ids = {r["problem_id"] for r in _load(data_dir / "harvested_wins_rlvr_v6.jsonl")}
    v8_win_ids = {r["problem_id"] for r in _load(data_dir / "harvested_wins_rlvr_v8.jsonl")}

    rng = random.Random(9001)

    # 1. Build 60-problem held-out probe (`probe_v9_60.jsonl`: 36 PROVED + 24 DISPROVED)
    # Start from probe_v8_28 (22 PROVED + 6 DISPROVED), add 18 fresh DISPROVED from v9_extra
    # and 14 unseen PROVED from train_v6 (never in v6/v8 wins, unique families).
    probe_rows = list(probe_v8)
    probe_ids = {r["problem_id"] for r in probe_rows}
    probe_fams = {str(r.get("theorem_family") or r["problem_id"]).lower() for r in probe_rows}

    dis_pool = list(extra_v9_dis)
    rng.shuffle(dis_pool)
    added_dis = 0
    for r in dis_pool:
        if added_dis >= 18:
            break
        fam = str(r.get("theorem_family") or r["problem_id"]).lower()
        if r["problem_id"] in probe_ids or fam in probe_fams:
            continue
        probe_rows.append(r)
        probe_ids.add(r["problem_id"])
        probe_fams.add(fam)
        added_dis += 1

    # Pick 14 unseen PROVED from train_v6 (prioritizing rows whose imports don't knock out big train families)
    pro_cands = [
        r
        for r in train_v6
        if r["ground_truth"] == "PROVED"
        and r["problem_id"] not in probe_ids
        and r["problem_id"] not in v6_win_ids
        and r["problem_id"] not in v8_win_ids
    ]
    # Prefer families with <= 2 occurrences in train_v6 so moving 1 to probe drops minimal siblings
    fam_counts = Counter(str(r.get("theorem_family") or r["problem_id"]).lower() for r in train_v6)
    pro_cands.sort(key=lambda r: (fam_counts[str(r.get("theorem_family") or r["problem_id"]).lower()], rng.random()))
    added_pro = 0
    for r in pro_cands:
        if added_pro >= 14:
            break
        fam = str(r.get("theorem_family") or r["problem_id"]).lower()
        if fam in probe_fams:
            continue
        probe_rows.append(r)
        probe_ids.add(r["problem_id"])
        probe_fams.add(fam)
        added_pro += 1

    assert len(probe_rows) == 60, f"Expected 60 probe rows, got {len(probe_rows)}"
    assert not (probe_ids & v6_win_ids), "probe_v9_60 overlaps v6 wins!"
    assert_jsonl_dataset_quarantine(probe_rows, eval_paths, allow_eval_module_imports=False)

    probe_v9_path = data_dir / "probe_v9_60.jsonl"
    _write(probe_v9_path, probe_rows)

    # 2. Build full clean v9 training pool (train_v6 + remaining extra_v9_dis), strictly quarantined vs ALL 4 evals + probe_v9_60
    combined_train: list[dict] = []
    seen_t: set[str] = set()
    for r in train_v6 + extra_v9_dis:
        pid = r["problem_id"]
        if pid in probe_ids or pid in seen_t:
            continue
        seen_t.add(pid)
        combined_train.append(r)

    all_q_targets = eval_paths + [probe_v9_path]
    viols = find_jsonl_quarantine_violations(combined_train, all_q_targets, allow_eval_module_imports=False)
    bad_ids = {v.candidate_id for v in viols}
    train_v9_clean = [r for r in combined_train if r["problem_id"] not in bad_ids]
    assert_jsonl_dataset_quarantine(train_v9_clean, all_q_targets, allow_eval_module_imports=False)
    _write(data_dir / "train_v9_clean.jsonl", train_v9_clean)

    # 3. Build balanced prescreen candidates (all clean DISPROVED + matched PROVED) & disjoint filler
    dis_clean = [r for r in train_v9_clean if r["ground_truth"] == "DISPROVED"]
    pro_clean = [r for r in train_v9_clean if r["ground_truth"] == "PROVED"]
    rng.shuffle(dis_clean)

    # Prioritize hard/unseen PROVED (not in v8 wins, or mlv3/mlv4/mathlib) for prescreening
    pro_unseen_ml = [
        r for r in pro_clean
        if r["problem_id"] not in v8_win_ids and r["problem_id"].startswith(("mlv4_", "mlv3_", "mathlib_"))
    ]
    pro_other = [r for r in pro_clean if r not in pro_unseen_ml]
    rng.shuffle(pro_unseen_ml)
    rng.shuffle(pro_other)

    target_pro = len(dis_clean)
    chosen_pro = (pro_unseen_ml + pro_other)[:target_pro]
    prescreen = dis_clean + chosen_pro
    rng.shuffle(prescreen)
    pre_ids = {r["problem_id"] for r in prescreen}
    filler = [r for r in train_v9_clean if r["problem_id"] not in pre_ids]

    assert_jsonl_dataset_quarantine(prescreen, all_q_targets, allow_eval_module_imports=False)
    assert_jsonl_dataset_quarantine(filler, all_q_targets, allow_eval_module_imports=False)

    _write(data_dir / "v9_candidates_prescreen.jsonl", prescreen)
    _write(data_dir / "v9_filler.jsonl", filler)

    print(
        f"probe_v9_60.jsonl:          n={len(probe_rows)} "
        f"(PRO={sum(1 for r in probe_rows if r['ground_truth']=='PROVED')}, "
        f"DIS={sum(1 for r in probe_rows if r['ground_truth']=='DISPROVED')})"
    )
    print(
        f"train_v9_clean.jsonl:       n={len(train_v9_clean)} (dropped={len(bad_ids)} cross-probe viols; "
        f"PRO={len(pro_clean)}, DIS={len(dis_clean)})"
    )
    print(
        f"v9_candidates_prescreen:    n={len(prescreen)} "
        f"(PRO={len(chosen_pro)}, DIS={len(dis_clean)})"
    )
    print(f"v9_filler.jsonl:            n={len(filler)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
