#!/usr/bin/env python3
"""
Build the Branch B (`distill-v12`) High-Budget Deep-Search Target Pool (`data/search_v12_hard.jsonl`):

  - ALL hard 0-2/8 (`0/n` + `(0, 25%]`) Mathlib PROVED theorems from `train_v9_clean.jsonl` (83)
  - 32 diverse unseen Mathlib PROVED theorems across untouched modules of `train_v9_clean.jsonl`
  - ALL 22 hard/mid-hard (`<= 50%`) existing clean DISPROVED prompts
  - ALL 23 brand-new double-kernel-verified hard DISPROVED conjectures (`train_v12_hard_disproved.jsonl`)
  - Fail-closed quarantine against ALL 6 `DEFAULT_FROZEN_EVAL_FILENAMES` + `probe_v9_60.jsonl`!
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
    find_jsonl_quarantine_violations,
)


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Build hard 0-2/8 + unseen deep-search pool for Branch B distill-v12.")
    ap.add_argument("--n-unseen-proved", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1212)
    ap.add_argument("--out-jsonl", type=Path, default=REPO_ROOT / "data" / "search_v12_hard.jsonl")
    args = ap.parse_args()

    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [data_dir / "probe_v9_60.jsonl"]
    for p in eval_paths:
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"FAIL-CLOSED BLOCKER: missing quarantine eval file {p}")

    v9_clean = {r["problem_id"]: dict(r) for r in _load(data_dir / "train_v9_clean.jsonl")}
    v12_hard_dis = {r["problem_id"]: dict(r) for r in _load(data_dir / "train_v12_hard_disproved.jsonl")}
    extra_dis = {}
    for fn in ("train_v10_extra.jsonl", "train_v11_extra.jsonl"):
        for r in _load(data_dir / fn):
            if str(r.get("ground_truth", "")).upper() == "DISPROVED":
                extra_dis.setdefault(r["problem_id"], dict(r))

    universe = dict(v9_clean)
    universe.update(extra_dis)
    universe.update(v12_hard_dis)

    viols = find_jsonl_quarantine_violations(list(universe.values()), eval_paths, allow_eval_module_imports=False)
    bad_ids = {v.candidate_id for v in viols}
    clean = {pid: r for pid, r in universe.items() if pid not in bad_ids}

    # Gather historical empirical pass rates
    ep_w: dict[str, int] = defaultdict(int)
    ep_n: dict[str, int] = defaultdict(int)
    runs_root = REPO_ROOT / "fireworks-training-runs"
    for pat in ("rlvr-v9-*", "rlvr-v10-*", "rlvr-v11-*"):
        for rdir in sorted(runs_root.glob(pat)):
            for r in _load(rdir / "all_rollouts.jsonl"):
                if r.get("evaluation") or r.get("is_recovery_start"):
                    continue
                pid = r.get("problem_id")
                if pid in clean:
                    ep_n[pid] += 1
                    if float(r.get("reward", 0.0)) >= 0.99:
                        ep_w[pid] += 1
    for pdir in sorted(runs_root.glob("prescreen-v9-*")):
        for tf in sorted(pdir.glob("all_traces_*.jsonl")):
            for r in _load(tf):
                pid = r.get("problem_id")
                if pid in clean:
                    ep_n[pid] += 1
                    if r.get("solved"):
                        ep_w[pid] += 1

    rng = random.Random(args.seed)
    pro_hard: list[dict] = []
    pro_unseen: list[dict] = []
    dis_hard: list[dict] = []
    dis_new: list[dict] = []

    for pid, r in clean.items():
        row = dict(r)
        gt = str(row["ground_truth"]).upper()
        n = ep_n.get(pid, 0)
        rate = (ep_w[pid] / n) if n > 0 else None
        if rate is not None:
            row["emp_pass_rate"] = round(rate, 4)
            row["emp_n"] = n
        if pid in v12_hard_dis:
            row["search_bucket"] = "v12_hard_dis_new"
            dis_new.append(row)
        elif gt == "PROVED":
            if n >= 3 and rate is not None and rate <= 0.25:
                row["search_bucket"] = "pro_0_to_25"
                pro_hard.append(row)
            elif n == 0:
                row["search_bucket"] = "pro_unseen"
                pro_unseen.append(row)
        else:
            if n >= 3 and rate is not None and rate <= 0.50:
                row["search_bucket"] = "dis_0_to_50"
                dis_hard.append(row)

    # Select diverse unseen Mathlib PROVED across distinct modules (round-robin by primary import!)
    by_mod: dict[str, list[dict]] = defaultdict(list)
    for r in pro_unseen:
        imps = [im for im in (r.get("imports") or []) if im != "Mathlib.Tactic"]
        mod = imps[0] if imps else "other"
        by_mod[mod].append(r)
    for lst in by_mod.values():
        rng.shuffle(lst)
    mods = sorted(by_mod.keys())
    rng.shuffle(mods)
    picked_unseen: list[dict] = []
    while len(picked_unseen) < args.n_unseen_proved and mods:
        next_mods = []
        for m in mods:
            if len(picked_unseen) >= args.n_unseen_proved:
                break
            if by_mod[m]:
                picked_unseen.append(by_mod[m].pop())
            if by_mod[m]:
                next_mods.append(m)
        mods = next_mods

    final_rows = pro_hard + picked_unseen + dis_hard + dis_new
    rng.shuffle(final_rows)

    pids = [r["problem_id"] for r in final_rows]
    assert len(pids) == len(set(pids)), "Duplicate problem_ids!"
    assert_jsonl_dataset_quarantine(final_rows, eval_paths, allow_eval_module_imports=False)

    args.out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows), encoding="utf-8")
    n_pro = sum(1 for r in final_rows if r["ground_truth"] == "PROVED")
    n_dis = sum(1 for r in final_rows if r["ground_truth"] == "DISPROVED")
    print(
        f"SUCCESS: Wrote {len(final_rows)} hard search targets to {args.out_jsonl} | "
        f"PROVED={n_pro} (0-25%={len(pro_hard)}, unseen={len(picked_unseen)}) | "
        f"DISPROVED={n_dis} (0-50%={len(dis_hard)}, new_hard={len(dis_new)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
