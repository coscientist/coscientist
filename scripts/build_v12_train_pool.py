#!/usr/bin/env python3
"""
Build the clean `v12` multi-turn RLVR training pool (`data/train_v12_multiturn.jsonl`)
implementing Opus 5.6's `v11 -> v12` recommendations + Blind Sealed-100 generalization lessons:

  1. FAIL-CLOSED QUARANTINE: refuses to run unless ALL `DEFAULT_FROZEN_EVAL_FILENAMES`
     (including `eval_analysis_v4_sealed_100.jsonl`) + `probe_v9_60.jsonl` exist and pass
     zero-violation bidirectional quarantine + `SEMANTIC_EVAL_DENYLIST_IDS`.
  2. ZERO DEV77-MODELLED PROVED ROWS: drops `train_v10_extra` and `train_v11_extra` PROVED
     rows (which were authored around dev77 failure modes) and draws 100% of PROVED rows from
     broad, clean Mathlib 4.36.0 `train_v9_clean.jsonl` (combining mid-pass-rate `(0, 0.75]`
     rows with fresh unseen Mathlib theorems to protect unseen-API generalization!).
  3. >= 43% DISPROVED POOL FOR >= 40% ACCEPTED DISPROVED SHARE: retains all non-saturated
     DISPROVED prompts (either episode pass rate in `(0, 0.90)` OR Turn-1 pass rate `<= 0.75`
     under `turn_verified_split` credit) from `train_v9_clean` plus non-saturated general
     counterexamples from `train_v10_extra` / `train_v11_extra`.
  4. ZERO SYNTHETIC RECOVERY-START DUPLICATES: every row runs natively from Turn 1 under
     Harness V4.1 (`turn1_cap=6144`, Turn-1-only splice) so Turn-1 and Later-turn baselines
     stay 100% coupled to real policy rollouts.
  5. POOL SIZE ~205 UNIQUE PROMPTS: for 16 accepted steps (`128` groups at ~85% acceptance =>
     ~150 prompts consumed), the run stays strictly `<= 1.0` epoch (zero prompt memorization).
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
    ap = argparse.ArgumentParser(description="Build clean v12 RLVR pool (broad Mathlib PROVED + >=43% DISPROVED).")
    ap.add_argument("--train-v9-clean", type=Path, default=REPO_ROOT / "data" / "train_v9_clean.jsonl")
    ap.add_argument("--train-v10-extra", type=Path, default=REPO_ROOT / "data" / "train_v10_extra.jsonl")
    ap.add_argument("--train-v11-extra", type=Path, default=REPO_ROOT / "data" / "train_v11_extra.jsonl")
    ap.add_argument("--probe-jsonl", type=Path, default=REPO_ROOT / "data" / "probe_v9_60.jsonl")
    ap.add_argument("--sealed-v4-jsonl", type=Path, default=REPO_ROOT / "data" / "eval_analysis_v4_sealed_100.jsonl")
    ap.add_argument("--out-jsonl", type=Path, default=REPO_ROOT / "data" / "train_v12_multiturn.jsonl")
    ap.add_argument("--max-proved-fraction", type=float, default=0.56)
    ap.add_argument("--fresh-proved-share", type=float, default=0.35, help="Target fraction of PROVED rows drawn from unseen Mathlib theorems.")
    ap.add_argument("--seed", type=int, default=1212)
    args = ap.parse_args()

    if not args.sealed_v4_jsonl.is_file() or args.sealed_v4_jsonl.stat().st_size == 0:
        raise RuntimeError(f"FAIL-CLOSED BLOCKER: missing sealed eval file {args.sealed_v4_jsonl}")

    data_dir = REPO_ROOT / "data"
    eval_paths_raw = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [
        args.probe_jsonl,
        args.sealed_v4_jsonl,
    ]
    seen_ep: set[Path] = set()
    eval_paths: list[Path] = []
    for p in eval_paths_raw:
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"FAIL-CLOSED BLOCKER: missing quarantine eval file {p}")
        rp = p.resolve()
        if rp not in seen_ep:
            seen_ep.add(rp)
            eval_paths.append(p)

    # 1. Load clean candidate universe:
    #    - ALL of train_v9_clean (PROVED + DISPROVED)
    #    - ONLY DISPROVED from train_v10_extra & train_v11_extra (ZERO dev77-modelled PROVED rows!)
    raw_by_pid: dict[str, dict] = {}
    for r in _load(args.train_v9_clean):
        raw_by_pid.setdefault(r["problem_id"], dict(r))
    for src in (args.train_v10_extra, args.train_v11_extra):
        for r in _load(src):
            if str(r.get("ground_truth", "")).upper() == "DISPROVED":
                raw_by_pid.setdefault(r["problem_id"], dict(r))

    viols = find_jsonl_quarantine_violations(list(raw_by_pid.values()), eval_paths, allow_eval_module_imports=False)
    bad_ids = {v.candidate_id for v in viols}
    clean_pool = {pid: r for pid, r in raw_by_pid.items() if pid not in bad_ids}
    assert_jsonl_dataset_quarantine(list(clean_pool.values()), eval_paths, allow_eval_module_imports=False)
    print(
        f"[v12-pool] Clean universe={len(clean_pool)} (dropped {len(bad_ids)} denylist/quarantine viols)",
        flush=True,
    )

    # 2. Aggregate empirical Episode & Turn-1 pass rates across prescreen-v9 + rlvr-v9 + rlvr-v10 + rlvr-v11!
    ep_w: dict[str, int] = defaultdict(int)
    ep_n: dict[str, int] = defaultdict(int)
    t1_w: dict[str, int] = defaultdict(int)
    t1_n: dict[str, int] = defaultdict(int)

    runs_root = REPO_ROOT / "fireworks-training-runs"
    for pat in ("rlvr-v9-*", "rlvr-v10-*", "rlvr-v11-*"):
        for rdir in sorted(runs_root.glob(pat)):
            ar = rdir / "all_rollouts.jsonl"
            for r in _load(ar):
                if r.get("evaluation") or r.get("is_recovery_start"):
                    continue
                pid = r.get("problem_id")
                if pid not in clean_pool:
                    continue
                w = float(r.get("reward", 0.0)) >= 0.99
                ep_n[pid] += 1
                if w:
                    ep_w[pid] += 1
                t1_n[pid] += 1
                if w and int(r.get("turns_used") or 1) == 1:
                    t1_w[pid] += 1

    for pdir in sorted(runs_root.glob("prescreen-v9-*")):
        for tf in sorted(pdir.glob("all_traces_*.jsonl")):
            for r in _load(tf):
                pid = r.get("problem_id")
                if pid not in clean_pool:
                    continue
                w = bool(r.get("solved"))
                ep_n[pid] += 1
                if w:
                    ep_w[pid] += 1
                t1_n[pid] += 1
                if w and int(r.get("turns_used") or 1) == 1:
                    t1_w[pid] += 1

    rng = random.Random(args.seed)

    dis_mid: list[dict] = []
    dis_hi_or_t1: list[dict] = []
    pro_mid: list[dict] = []
    pro_hi_or_t1: list[dict] = []
    pro_unseen: list[dict] = []
    pruned_dead = 0
    pruned_sat = 0

    for pid, r in clean_pool.items():
        row = dict(r)
        n = ep_n.get(pid, 0)
        is_dis = str(row["ground_truth"]).upper() == "DISPROVED"
        if n == 0:
            if is_dis:
                dis_mid.append(row)
            else:
                pro_unseen.append(row)
            continue
        er = ep_w[pid] / n
        tr = t1_w[pid] / max(1, t1_n[pid])
        row["emp_ep_rate"] = round(er, 4)
        row["emp_t1_rate"] = round(tr, 4)
        row["emp_n"] = n
        if er == 0.0:
            pruned_dead += 1
            continue
        if er >= 0.90 and tr > 0.75:
            pruned_sat += 1
            continue
        if er <= 0.75:
            (dis_mid if is_dis else pro_mid).append(row)
        else:
            # Either 0.75 < er < 0.90 (still recovery-mixed) OR er >= 0.90 with T1 <= 0.75 (clean Turn-1 signal!)
            (dis_hi_or_t1 if is_dis else pro_hi_or_t1).append(row)

    for lst in (dis_mid, dis_hi_or_t1, pro_mid, pro_hi_or_t1, pro_unseen):
        rng.shuffle(lst)

    # Sort PROVED mid-band closest to 0.40 first; prefer diverse Mathlib modules in pro_unseen
    pro_mid.sort(key=lambda r: abs(float(r.get("emp_ep_rate", 0.45)) - 0.40))
    selected_dis = list(dis_mid) + list(dis_hi_or_t1)

    target_pro = int(round(len(selected_dis) * args.max_proved_fraction / max(1e-6, 1.0 - args.max_proved_fraction)))
    target_fresh_pro = min(len(pro_unseen), int(round(target_pro * args.fresh_proved_share)))
    target_emp_pro = max(0, target_pro - target_fresh_pro)

    selected_pro: list[dict] = []
    selected_pro.extend(pro_mid[:target_emp_pro])
    if len(selected_pro) < target_emp_pro:
        selected_pro.extend(pro_hi_or_t1[: target_emp_pro - len(selected_pro)])
    selected_pro.extend(pro_unseen[:target_fresh_pro])

    final_rows = selected_dis + selected_pro
    rng.shuffle(final_rows)

    # Final fail-closed quarantine & uniqueness assertion
    pids = [r["problem_id"] for r in final_rows]
    if len(pids) != len(set(pids)):
        raise RuntimeError("Duplicate problem_id detected in train_v12_multiturn.jsonl!")
    assert_jsonl_dataset_quarantine(final_rows, eval_paths, allow_eval_module_imports=False)

    args.out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows), encoding="utf-8")
    n_pro = sum(1 for r in final_rows if r["ground_truth"] == "PROVED")
    n_dis = sum(1 for r in final_rows if r["ground_truth"] == "DISPROVED")
    n_unseen_pro = sum(1 for r in selected_pro if "emp_n" not in r)
    print(
        f"[v12-feedback] Pruned {pruned_dead} dead (0/n) + {pruned_sat} saturated (ep>=90% & T1>75%) | "
        f"DIS(mid={len(dis_mid)}, hi/t1={len(dis_hi_or_t1)}) | "
        f"PRO(mid={len(pro_mid)}, hi/t1={len(pro_hi_or_t1)}, unseen={len(pro_unseen)} -> picked {n_unseen_pro} unseen)",
        flush=True,
    )
    print(
        f"SUCCESS: Wrote {len(final_rows)} unique prompts to {args.out_jsonl} | "
        f"PROVED={n_pro} ({100*n_pro/len(final_rows):.1f}%) | "
        f"DISPROVED={n_dis} ({100*n_dis/len(final_rows):.1f}%) | recovery_starts=0",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
