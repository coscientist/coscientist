#!/usr/bin/env python3
"""
Build strictly cross-quarantined `v8` probe, clean training pool, and frontier-prescreen
candidate datasets incorporating Opus 5.6 + Astra `v7 -> v8` audit fixes:
  1. Drops the 4 `rlvr-v6`-exposed prompts from `probe_v7_32.jsonl` -> `data/probe_v8_28.jsonl`.
  2. Applies full `assert_jsonl_dataset_quarantine(..., allow_eval_module_imports=False)`
     between `train_analysis_v5_clean.jsonl` and BOTH all 4 frozen/sealed eval suites
     AND `data/probe_v8_28.jsonl` (eliminating all 11 probe-module-import violations)
     -> `data/train_analysis_v6_clean.jsonl`.
  3. Builds `data/v8_candidates_96.jsonl` (all clean DISPROVED + frontier PROVED candidates)
     and disjoint `data/v8_filler.jsonl` for `$0` single-pass prescreening.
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

V6_EXPOSED_PROBE_IDS = frozenset(
    {
        "train_metric_ball_triangle",
        "mathlib_v2_Analysis.SpecialFunctions.Gaussian.FourierTransform_GaussianFourier.norm_cexp_neg_mul_sq_add_mul_I",
        "false_train_v2_product_unif_cont_is_unif_cont",
        "false_train_v2_zero_deriv_implies_extremum",
    }
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> int:
    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]

    # 1. Build probe_v8_28.jsonl (drop 4 v6-exposed prompts)
    probe_v7 = _load_jsonl(data_dir / "probe_v7_32.jsonl")
    probe_v8 = [r for r in probe_v7 if r["problem_id"] not in V6_EXPOSED_PROBE_IDS]
    assert len(probe_v8) == 28, f"Expected 28 probe rows, got {len(probe_v8)}"

    # Double-check zero overlap with harvested_wins_rlvr_v6.jsonl
    v6_win_ids = {r["problem_id"] for r in _load_jsonl(data_dir / "harvested_wins_rlvr_v6.jsonl")}
    overlap_v6 = {r["problem_id"] for r in probe_v8} & v6_win_ids
    assert not overlap_v6, f"probe_v8 still overlaps v6 wins: {overlap_v6}"
    assert_jsonl_dataset_quarantine(probe_v8, eval_paths, allow_eval_module_imports=False)

    probe_v8_path = data_dir / "probe_v8_28.jsonl"
    _write_jsonl(probe_v8_path, probe_v8)

    # 2. Build train_analysis_v6_clean.jsonl (strictly quarantined against ALL 4 evals AND probe_v8_28)
    train_v5 = _load_jsonl(data_dir / "train_analysis_v5_clean.jsonl")
    extra_dis_path = data_dir / "train_disproved_v8_extra.jsonl"
    if extra_dis_path.is_file():
        extra_dis = _load_jsonl(extra_dis_path)
        seen_t5 = {r["problem_id"] for r in train_v5}
        train_v5.extend(r for r in extra_dis if r["problem_id"] not in seen_t5)
    all_quarantine_targets = eval_paths + [probe_v8_path]
    viols = find_jsonl_quarantine_violations(train_v5, all_quarantine_targets, allow_eval_module_imports=False)
    bad_ids = {v.train_problem_id for v in viols}
    train_v6 = [r for r in train_v5 if r["problem_id"] not in bad_ids]

    # Fail-closed verify ZERO remaining violations against all 4 eval suites AND probe_v8_28!
    assert_jsonl_dataset_quarantine(train_v6, all_quarantine_targets, allow_eval_module_imports=False)
    train_v6_path = data_dir / "train_analysis_v6_clean.jsonl"
    _write_jsonl(train_v6_path, train_v6)

    # 3. Build v8_candidates_120.jsonl (all clean DISPROVED + matched frontier PROVED) and disjoint v8_filler.jsonl
    v7_wins = _load_jsonl(data_dir / "harvested_wins_rlvr_v7.jsonl")
    win_counts = Counter(r["problem_id"] for r in v7_wins)

    dis_all = [r for r in train_v6 if r["ground_truth"] == "DISPROVED"]
    pro_all = [r for r in train_v6 if r["ground_truth"] == "PROVED"]

    rng = random.Random(42)
    pro_1_2 = [r for r in pro_all if win_counts.get(r["problem_id"], 0) in (1, 2)]
    pro_3_ml = [
        r
        for r in pro_all
        if win_counts.get(r["problem_id"], 0) >= 3
        and (r["problem_id"].startswith("mlv4_") or r["problem_id"].startswith("mlv3_") or r["problem_id"].startswith("mathlib_"))
    ]
    pro_0_ml = [
        r
        for r in pro_all
        if win_counts.get(r["problem_id"], 0) == 0
        and (r["problem_id"].startswith("mlv4_") or r["problem_id"].startswith("mlv3_") or r["problem_id"].startswith("mathlib_"))
    ]
    rng.shuffle(pro_1_2)
    rng.shuffle(pro_3_ml)
    rng.shuffle(pro_0_ml)

    # Balance candidate pool ~50/50 PROVED vs DISPROVED (at least 96 total, up to 2 * len(dis_all))
    target_pro = max(48, len(dis_all))
    cands: list[dict] = list(dis_all)
    seen_ids = {r["problem_id"] for r in cands}
    pro_added = 0
    for bucket in (pro_1_2, pro_3_ml, pro_0_ml):
        for r in bucket:
            if pro_added >= target_pro:
                break
            if r["problem_id"] not in seen_ids:
                cands.append(r)
                seen_ids.add(r["problem_id"])
                pro_added += 1
    rng.shuffle(cands)
    filler = [r for r in train_v6 if r["problem_id"] not in seen_ids]

    assert_jsonl_dataset_quarantine(cands, all_quarantine_targets, allow_eval_module_imports=False)
    assert_jsonl_dataset_quarantine(filler, all_quarantine_targets, allow_eval_module_imports=False)

    _write_jsonl(data_dir / "v8_candidates_frontier.jsonl", cands)
    _write_jsonl(data_dir / "v8_filler.jsonl", filler)

    n_pro_p8 = sum(1 for r in probe_v8 if r["ground_truth"] == "PROVED")
    n_dis_p8 = sum(1 for r in probe_v8 if r["ground_truth"] == "DISPROVED")
    n_pro_t6 = sum(1 for r in train_v6 if r["ground_truth"] == "PROVED")
    n_dis_t6 = sum(1 for r in train_v6 if r["ground_truth"] == "DISPROVED")
    n_pro_c = sum(1 for r in cands if r["ground_truth"] == "PROVED")
    n_dis_c = sum(1 for r in cands if r["ground_truth"] == "DISPROVED")
    print(f"probe_v8_28.jsonl:          n={len(probe_v8)} (PROVED={n_pro_p8}, DISPROVED={n_dis_p8})")
    print(f"train_analysis_v6_clean:    n={len(train_v6)} (dropped={len(bad_ids)} probe-import viols; PROVED={n_pro_t6}, DISPROVED={n_dis_t6})")
    print(f"v8_candidates_frontier:     n={len(cands)} (PROVED={n_pro_c} [1-2w={len(pro_1_2)}, 3w_ml={len(pro_3_ml)}], DISPROVED={n_dis_c})")
    print(f"v8_filler.jsonl:            n={len(filler)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
