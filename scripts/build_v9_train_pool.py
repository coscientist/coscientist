#!/usr/bin/env python3
"""
Build the balanced, multi-turn `v9` RLVR training pool (`data/train_v9_multiturn.jsonl`)
from Harness V2 prescreen rollouts on `v6-step16`:
  1. Keeps all frontier prompts with pass rate in `(0, 0.75]` from `v9_candidates_prescreen.jsonl`.
  2. Extracts genuine `v6-step16` truncated Turn-1 recovery-start rows (`prefilled_truncation_recovery_msg`)
     so ~25-30% of training groups directly train post-truncation recovery with loss ONLY on recovery turns.
  3. Balances DISPROVED/PROVED (<=60% PROVED) and tops up from `v9_filler.jsonl` to >=150 prompts.
  4. Enforces fail-closed quarantine against ALL 4 frozen/sealed eval suites + `probe_v9_60.jsonl`.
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
)


def _load(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Build balanced v9 multi-turn RLVR dataset + recovery-start rows.")
    ap.add_argument("--prescreen-dir", type=Path, required=True)
    ap.add_argument("--candidates-jsonl", type=Path, default=REPO_ROOT / "data" / "v9_candidates_prescreen.jsonl")
    ap.add_argument("--filler-jsonl", type=Path, default=REPO_ROOT / "data" / "v9_filler.jsonl")
    ap.add_argument("--probe-jsonl", type=Path, default=REPO_ROOT / "data" / "probe_v9_60.jsonl")
    ap.add_argument("--out-jsonl", type=Path, default=REPO_ROOT / "data" / "train_v9_multiturn.jsonl")
    ap.add_argument("--min-total", type=int, default=150)
    ap.add_argument("--max-proved-fraction", type=float, default=0.60)
    ap.add_argument("--target-recovery-fraction", type=float, default=0.28)
    ap.add_argument("--seed", type=int, default=909)
    args = ap.parse_args()

    cands = {r["problem_id"]: r for r in _load(args.candidates_jsonl)}
    filler = _load(args.filler_jsonl)

    trace_files = sorted(args.prescreen_dir.glob("all_traces_*.jsonl"))
    if not trace_files:
        raise RuntimeError(f"No all_traces_*.jsonl found in {args.prescreen_dir}")
    trace_file = trace_files[0]

    outcomes: dict[str, list[bool]] = defaultdict(list)
    toks_by_pid: dict[str, list[int]] = defaultdict(list)
    turns_by_pid: dict[str, list[int]] = defaultdict(list)
    recovery_msgs_by_pid: dict[str, list[str]] = defaultdict(list)

    for row in _load(trace_file):
        pid = row["problem_id"]
        if pid not in cands:
            continue
        outcomes[pid].append(bool(row.get("solved")))
        ts = row.get("turn_traces") or []
        turns_by_pid[pid].append(len(ts))
        toks_by_pid[pid].append(sum(int(t.get("completion_tokens", 0)) for t in ts))
        if ts:
            t0 = ts[0]
            fb = str(t0.get("feedback_message") or "")
            if (not t0.get("termination_clean", True)) and "[LENGTH_TRUNCATED]" in fb:
                recovery_msgs_by_pid[pid].append(fb)

    rng = random.Random(args.seed)

    # Categorize candidates by pass rate
    frontier_dis: list[dict] = []
    frontier_pro: list[dict] = []
    hard0_dis: list[dict] = []
    hard0_pro: list[dict] = []
    easy1_dis: list[dict] = []
    easy1_pro: list[dict] = []

    for pid, vals in outcomes.items():
        r = dict(cands[pid])
        rate = sum(1 for x in vals if x) / max(1, len(vals))
        r["prescreen_pass_rate"] = round(rate, 4)
        r["prescreen_k"] = len(vals)
        is_dis = r["ground_truth"] == "DISPROVED"
        if 0.0 < rate <= 0.75:
            (frontier_dis if is_dis else frontier_pro).append(r)
        elif rate == 0.0:
            (hard0_dis if is_dis else hard0_pro).append(r)
        else:
            (easy1_dis if is_dis else easy1_pro).append(r)

    for lst in (frontier_dis, frontier_pro, hard0_dis, hard0_pro, easy1_dis, easy1_pro):
        rng.shuffle(lst)

    print(
        f"[prescreen stats] total={len(outcomes)} | "
        f"frontier(0,0.75]: DIS={len(frontier_dis)} PRO={len(frontier_pro)} | "
        f"zero(0): DIS={len(hard0_dis)} PRO={len(hard0_pro)} | "
        f"easy(>0.75): DIS={len(easy1_dis)} PRO={len(easy1_pro)} | "
        f"prompts_with_T1_trunc={len(recovery_msgs_by_pid)}",
        flush=True,
    )

    # Build base normal prompts:
    # 1) ALL frontier (1-2/K) DISPROVED + hard0 DISPROVED with T1 truncations + any unprescreened clean DISPROVED
    # 2) Avoid flooding RLVR with 3/3 saturated easy DISPROVED that Goedel (0, 0.75] would reject!
    selected_dis: list[dict] = list(frontier_dis)
    seen_dis = {r["problem_id"] for r in selected_dis}
    hard0_dis_trunc = [r for r in hard0_dis if r["problem_id"] in recovery_msgs_by_pid and r["problem_id"] not in seen_dis]
    selected_dis.extend(hard0_dis_trunc)
    seen_dis.update(r["problem_id"] for r in hard0_dis_trunc)
    unprescreened_dis = [
        dict(r) for pid, r in cands.items()
        if r["ground_truth"] == "DISPROVED" and pid not in outcomes and pid not in seen_dis
    ]
    rng.shuffle(unprescreened_dis)
    selected_dis.extend(unprescreened_dis)
    seen_dis.update(r["problem_id"] for r in unprescreened_dis)
    # Top up with remaining hard0 DISPROVED, and only the slowest/multi-turn easy1 DISPROVED (not trivial 1-turn ones!)
    # Count DISPROVED recovery starts toward our DISPROVED target so we don't over-include easy1 DISPROVED!
    rec_dis_avail = sum(1 for pid in recovery_msgs_by_pid if cands[pid]["ground_truth"] == "DISPROVED")
    min_dis_normal_needed = max(0, int((1.0 - args.max_proved_fraction) * args.min_total) - rec_dis_avail)
    easy1_dis.sort(
        key=lambda r: (
            sum(turns_by_pid[r["problem_id"]]) / max(1, len(turns_by_pid[r["problem_id"]])),
            sum(toks_by_pid[r["problem_id"]]) / max(1, len(toks_by_pid[r["problem_id"]])),
        ),
        reverse=True,
    )
    for bucket in (hard0_dis, easy1_dis):
        for r in bucket:
            if len(selected_dis) >= min_dis_normal_needed:
                break
            if r["problem_id"] not in seen_dis:
                selected_dis.append(r)
                seen_dis.add(r["problem_id"])

    # Build recovery-start rows (genuine v6-step16 truncated T1 prompts!)
    rec_rows: list[dict] = []
    rec_pids = list(recovery_msgs_by_pid.keys())
    rng.shuffle(rec_pids)
    target_rec = int(round(args.min_total * args.target_recovery_fraction))
    for pid in rec_pids:
        if len(rec_rows) >= target_rec:
            break
        base_r = dict(cands[pid])
        base_r["prefilled_truncation_recovery_msg"] = rng.choice(recovery_msgs_by_pid[pid])
        base_r["recovery_start_source"] = trace_file.name
        rec_rows.append(base_r)

    # Compute PROVED budget keeping total PROVED fraction <= max_proved_fraction
    rec_pro = sum(1 for r in rec_rows if r["ground_truth"] == "PROVED")
    rec_dis = sum(1 for r in rec_rows if r["ground_truth"] == "DISPROVED")
    total_dis = len(selected_dis) + rec_dis
    # max_pro / (total_dis + max_pro) <= max_proved_fraction  =>  max_pro <= total_dis * p / (1 - p)
    max_total_pro = int(total_dis * args.max_proved_fraction / max(1e-6, 1.0 - args.max_proved_fraction))
    normal_pro_cap = max(0, max_total_pro - rec_pro)

    selected_pro: list[dict] = []
    seen_pro: set[str] = set()
    filler_shuf = list(filler)
    rng.shuffle(filler_shuf)
    for bucket in (frontier_pro, [r for r in hard0_pro if r["problem_id"] in recovery_msgs_by_pid], filler_shuf):
        for r in bucket:
            if len(selected_pro) >= normal_pro_cap:
                break
            if r["problem_id"] not in seen_pro:
                selected_pro.append(dict(r))
                seen_pro.add(r["problem_id"])

    final_rows = selected_dis + selected_pro + rec_rows
    rng.shuffle(final_rows)

    # Fail-closed quarantine check (deduplicating problem_ids for quarantine check since recovery-start rows may share a train pid)
    uniq_for_q = {}
    for r in final_rows:
        uniq_for_q.setdefault(r["problem_id"], r)
    eval_paths = [REPO_ROOT / "data" / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [args.probe_jsonl]
    assert_jsonl_dataset_quarantine(list(uniq_for_q.values()), eval_paths, allow_eval_module_imports=False)

    args.out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows), encoding="utf-8")
    n_pro = sum(1 for r in final_rows if r["ground_truth"] == "PROVED")
    n_dis = sum(1 for r in final_rows if r["ground_truth"] == "DISPROVED")
    n_rec = sum(1 for r in final_rows if r.get("prefilled_truncation_recovery_msg"))
    print(
        f"SUCCESS: Wrote {len(final_rows)} rows ({len(uniq_for_q)} unique prompts) to {args.out_jsonl} | "
        f"PROVED={n_pro} ({100*n_pro/max(1,len(final_rows)):.1f}%) | "
        f"DISPROVED={n_dis} ({100*n_dis/max(1,len(final_rows)):.1f}%) | "
        f"recovery_starts={n_rec} ({100*n_rec/max(1,len(final_rows)):.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
