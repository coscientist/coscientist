#!/usr/bin/env python3
"""
Build the expanded `v10` multi-turn RLVR training pool (`data/train_v10_multiturn.jsonl`)
implementing Opus 5.6's `v9 -> v10` recommendations:

  1. Combines `data/train_v9_clean.jsonl` (486 clean) + `data/train_v10_extra.jsonl` (24 new
     explicit-estimate counterexamples & slope-based proofs).
  2. Uses ALL collected rollout feedback (`prescreen-v9-160x3` + `rlvr-v9` `all_rollouts.jsonl`,
     3,288 rollouts!) to prune saturated easy prompts (`rate > 0.80` with `n >= 4`) and hopeless
     `0/n` prompts (`rate == 0` with `n >= 8` and no truncation recovery) so Goedel `(0, 0.75]`
     acceptance stays high.
  3. Targets >=250 unique prompts (<=60% PROVED, >=40% DISPROVED) + ~15-20% true-budget
     Harness V3 `recovery_start` rows carrying exact `initial_tokens_used`, `initial_turns_used`,
     and fixed intact-header `extract_truncation_draft_context(...)`!
  4. Enforces fail-closed quarantine against ALL frozen/sealed eval suites, `probe_v9_60.jsonl`,
     AND the newly sealed `eval_analysis_v4_sealed_100.jsonl`!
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

from coscientist.harness import build_truncation_recovery_message, extract_truncation_draft_context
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
    ap = argparse.ArgumentParser(description="Build >=250-prompt v10 multi-turn RLVR dataset + true-budget recovery starts.")
    ap.add_argument("--train-base-jsonl", type=Path, default=REPO_ROOT / "data" / "train_v9_clean.jsonl")
    ap.add_argument("--train-extra-jsonl", type=Path, default=REPO_ROOT / "data" / "train_v10_extra.jsonl")
    ap.add_argument("--probe-jsonl", type=Path, default=REPO_ROOT / "data" / "probe_v9_60.jsonl")
    ap.add_argument("--sealed-v4-jsonl", type=Path, default=REPO_ROOT / "data" / "eval_analysis_v4_sealed_100.jsonl")
    ap.add_argument("--out-jsonl", type=Path, default=REPO_ROOT / "data" / "train_v10_multiturn.jsonl")
    ap.add_argument("--min-unique", type=int, default=260)
    ap.add_argument("--max-proved-fraction", type=float, default=0.60)
    ap.add_argument("--target-recovery-fraction", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=1010)
    args = ap.parse_args()

    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [args.probe_jsonl]
    if not args.sealed_v4_jsonl.is_file() or args.sealed_v4_jsonl.stat().st_size == 0:
        raise FileNotFoundError(
            f"Fail-closed quarantine: required sealed eval file missing or empty: {args.sealed_v4_jsonl}"
        )
    eval_paths.append(args.sealed_v4_jsonl)

    # 1. Load & merge base + extra clean training prompts
    all_raw: dict[str, dict] = {}
    for r in _load(args.train_base_jsonl) + _load(args.train_extra_jsonl):
        pid = r["problem_id"]
        if pid not in all_raw:
            all_raw[pid] = dict(r)

    # Drop any row colliding with newly sealed v4 set (if present)
    viols = find_jsonl_quarantine_violations(list(all_raw.values()), eval_paths, allow_eval_module_imports=False)
    bad_ids = {v.candidate_id for v in viols}
    clean_pool = {pid: r for pid, r in all_raw.items() if pid not in bad_ids}
    assert_jsonl_dataset_quarantine(list(clean_pool.values()), eval_paths, allow_eval_module_imports=False)
    print(
        f"[v10-pool] Clean candidate pool: {len(clean_pool)} (dropped {len(bad_ids)} cross-sealed viols; "
        f"PRO={sum(1 for r in clean_pool.values() if r['ground_truth']=='PROVED')}, "
        f"DIS={sum(1 for r in clean_pool.values() if r['ground_truth']=='DISPROVED')})",
        flush=True,
    )

    # 2. Collect ALL empirical pass-rate feedback + real Turn-1 truncation traces from prescreen-v9 & rlvr-v9!
    wins_by_pid: dict[str, int] = defaultdict(int)
    n_by_pid: dict[str, int] = defaultdict(int)
    trunc_samples_by_pid: dict[str, list[dict]] = defaultdict(list)

    runs_root = REPO_ROOT / "fireworks-training-runs"
    for pdir in sorted(runs_root.glob("prescreen-v9-*")):
        for tf in sorted(pdir.glob("all_traces_*.jsonl")):
            for r in _load(tf):
                pid = r.get("problem_id")
                if pid not in clean_pool:
                    continue
                n_by_pid[pid] += 1
                if r.get("solved"):
                    wins_by_pid[pid] += 1
                ts = r.get("turn_traces") or []
                if ts:
                    t0 = ts[0]
                    if (not t0.get("termination_clean", True)) and int(t0.get("completion_tokens", 0) or 0) >= 512:
                        pt = int(t0.get("prompt_tokens") or 520)
                        ct = int(t0.get("completion_tokens") or 6144)
                        fb = str(t0.get("feedback_message") or "")
                        raw_txt = str(t0.get("text") or "") or fb
                        # Re-extract with FIXED Harness V3 intact-header extractor if raw text available, else reuse cleanly
                        draft_ctx = extract_truncation_draft_context(raw_txt, max_chars=1400)
                        used_toks = min(14000, pt + ct)
                        rem_toks = max(2400, 16384 - used_toks)
                        rec_msg = build_truncation_recovery_message(
                            completion_tokens=ct,
                            remaining_budget=rem_toks,
                            remaining_turns=3,
                            draft_ctx=draft_ctx,
                        )
                        trunc_samples_by_pid[pid].append(
                            {
                                "prefilled_truncation_recovery_msg": rec_msg,
                                "initial_tokens_used": used_toks,
                                "initial_turns_used": 1,
                                "recovery_start_source": tf.name,
                            }
                        )

    for rdir in sorted(runs_root.glob("rlvr-v9-*")):
        ar = rdir / "all_rollouts.jsonl"
        for r in _load(ar):
            if r.get("evaluation") or r.get("is_recovery_start"):
                continue
            pid = r.get("problem_id")
            if pid not in clean_pool:
                continue
            n_by_pid[pid] += 1
            if float(r.get("reward", 0.0)) >= 0.99:
                wins_by_pid[pid] += 1

    rng = random.Random(args.seed)

    # 3. Classify all clean prompts using collected empirical feedback
    extra_ids = {r["problem_id"] for r in _load(args.train_extra_jsonl)}

    dis_priority: list[dict] = []
    dis_fresh: list[dict] = []
    dis_easy_backup: list[dict] = []
    pro_priority: list[dict] = []
    pro_fresh: list[dict] = []
    pro_hard_backup: list[dict] = []

    pruned_easy = 0
    pruned_zero = 0

    for pid, r in clean_pool.items():
        n = n_by_pid.get(pid, 0)
        w = wins_by_pid.get(pid, 0)
        rate = (w / n) if n > 0 else None
        is_dis = r["ground_truth"] == "DISPROVED"
        row = dict(r)
        if rate is not None:
            row["empirical_pass_rate"] = round(rate, 4)
            row["empirical_n"] = n

        if pid in extra_ids:
            (dis_priority if is_dis else pro_priority).append(row)
        elif rate is None:
            (dis_fresh if is_dis else pro_fresh).append(row)
        elif 0.0 < rate <= 0.80:
            (dis_priority if is_dis else pro_priority).append(row)
        elif rate > 0.80 and n >= 4:
            pruned_easy += 1
            if is_dis:
                dis_easy_backup.append(row)
        elif rate == 0.0 and n >= 8 and pid not in trunc_samples_by_pid:
            pruned_zero += 1
        else:
            # 0/3..0/7 or 0/n with truncation -> keep as backup frontier
            (dis_fresh if is_dis else pro_hard_backup).append(row)

    for lst in (dis_priority, dis_fresh, dis_easy_backup, pro_priority, pro_fresh, pro_hard_backup):
        rng.shuffle(lst)

    # Prioritize unseen hard Mathlib PROVED (mlv3/mlv4/mathlib) inside pro_fresh
    pro_fresh.sort(key=lambda r: (0 if r["problem_id"].startswith(("mlv4_", "mlv3_", "mathlib_")) else 1, rng.random()))

    print(
        f"[v10-feedback] Pruned {pruned_easy} saturated-easy + {pruned_zero} hopeless-0/n prompts | "
        f"DIS(prio={len(dis_priority)}, fresh={len(dis_fresh)}, easy_bak={len(dis_easy_backup)}) | "
        f"PRO(prio={len(pro_priority)}, fresh={len(pro_fresh)}, hard_bak={len(pro_hard_backup)}) | "
        f"T1_trunc_pids={len(trunc_samples_by_pid)}",
        flush=True,
    )

    # Select ALL high-signal DISPROVED (priority + fresh, then backup if needed to hit >= 100 DISPROVED)
    selected_dis: list[dict] = list(dis_priority) + list(dis_fresh)
    if len(selected_dis) < 105:
        selected_dis.extend(dis_easy_backup[: max(0, 105 - len(selected_dis))])

    # Select true-budget recovery-start rows (~18% of final pool, only on prompts NOT 0/16 hopeless!)
    rec_cands = [
        pid for pid in trunc_samples_by_pid
        if pid in clean_pool and not (n_by_pid.get(pid, 0) >= 12 and wins_by_pid.get(pid, 0) == 0)
    ]
    rng.shuffle(rec_cands)

    # Compute target PROVED normal count so final pool has >= min_unique unique prompts AND <= max_proved_fraction PROVED
    est_total_unique = max(args.min_unique, int(len(selected_dis) / max(0.25, 1.0 - args.max_proved_fraction)))
    target_rec = min(len(rec_cands), int(round(est_total_unique * args.target_recovery_fraction / max(0.5, 1.0 - args.target_recovery_fraction))))
    rec_rows: list[dict] = []
    for pid in rec_cands[:target_rec]:
        base_r = dict(clean_pool[pid])
        meta = rng.choice(trunc_samples_by_pid[pid])
        base_r.update(meta)
        rec_rows.append(base_r)

    rec_dis = sum(1 for r in rec_rows if r["ground_truth"] == "DISPROVED")
    rec_pro = sum(1 for r in rec_rows if r["ground_truth"] == "PROVED")
    total_dis = len(selected_dis) + rec_dis
    max_total_pro = int(total_dis * args.max_proved_fraction / max(1e-6, 1.0 - args.max_proved_fraction))
    normal_pro_target = max(args.min_unique - len(selected_dis), max_total_pro - rec_pro)
    normal_pro_target = min(normal_pro_target, max_total_pro - rec_pro)

    selected_pro: list[dict] = []
    seen_pro: set[str] = set()
    for bucket in (pro_priority, pro_fresh, pro_hard_backup):
        for r in bucket:
            if len(selected_pro) >= normal_pro_target:
                break
            if r["problem_id"] not in seen_pro:
                selected_pro.append(r)
                seen_pro.add(r["problem_id"])

    final_rows = selected_dis + selected_pro + rec_rows
    rng.shuffle(final_rows)

    uniq_for_q = {}
    for r in final_rows:
        uniq_for_q.setdefault(r["problem_id"], r)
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
