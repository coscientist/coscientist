#!/usr/bin/env python3
"""
Build the sharpened `v11` multi-turn RLVR training pool (`data/train_v11_multiturn.jsonl`)
implementing Opus 5.6's `v10 -> v11` P2 & P3 recommendations:

  1. FAIL-CLOSED: refuses to run unless `data/eval_analysis_v4_sealed_100.jsonl` exists and
     is non-empty (so ALL v11 training rows are guaranteed quarantined against the blind
     confirmation benchmark BEFORE training begins!).
  2. Uses ALL empirical rollout outcomes from `rlvr-v10` (`4,624` rollouts!) to keep ONLY
     high-signal non-saturated rows with `0 < pass_rate < 0.90` (drops the 67+ saturated
     >=90% easy rows that inflated v10's filter drop to 56.4%, lifting Goedel acceptance
     toward ~75%!).
  3. Adds ALL 36 newly verified `data/train_v11_extra.jsonl` specs (StrictConvexOn/ConcaveOn,
     ContDiff, LipschitzWith, set/interval integrals, CauchySeq, explicit counterexamples).
  4. Cuts recovery starts from 12% down to ~5% (Opus 5.6 P2), using ONLY prompts in `(0, 0.90)`.
  5. Enforces fail-closed quarantine against ALL frozen/fresh/sealed evals (including
     `eval_analysis_v4_sealed_100.jsonl`), `probe_v9_60.jsonl`, AND `SEMANTIC_EVAL_DENYLIST_IDS`
     (which permanently blocks `false_v10_strict_dist_shrink_has_fixed_point` and
     `prove_v10_exp_weighted_am_gm_strict`).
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
    ap = argparse.ArgumentParser(description="Build sharpened v11 RLVR pool (fail-closed against sealed-v4-100).")
    ap.add_argument("--train-v9-clean", type=Path, default=REPO_ROOT / "data" / "train_v9_clean.jsonl")
    ap.add_argument("--train-v10-extra", type=Path, default=REPO_ROOT / "data" / "train_v10_extra.jsonl")
    ap.add_argument("--train-v11-extra", type=Path, default=REPO_ROOT / "data" / "train_v11_extra.jsonl")
    ap.add_argument("--probe-jsonl", type=Path, default=REPO_ROOT / "data" / "probe_v9_60.jsonl")
    ap.add_argument("--sealed-v4-jsonl", type=Path, default=REPO_ROOT / "data" / "eval_analysis_v4_sealed_100.jsonl")
    ap.add_argument("--out-jsonl", type=Path, default=REPO_ROOT / "data" / "train_v11_multiturn.jsonl")
    ap.add_argument("--target-recovery-fraction", type=float, default=0.05)
    ap.add_argument("--max-proved-fraction", type=float, default=0.62)
    ap.add_argument("--seed", type=int, default=1111)
    args = ap.parse_args()

    # 1. Fail-closed check: sealed_v4_100 MUST exist before building the v11 pool!
    if not args.sealed_v4_jsonl.is_file() or args.sealed_v4_jsonl.stat().st_size == 0:
        raise RuntimeError(
            f"FAIL-CLOSED BLOCKER: {args.sealed_v4_jsonl} does not exist yet! "
            "Build and SHA-256 seal eval_analysis_v4_sealed_100.jsonl before building the v11 training pool."
        )

    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [
        args.probe_jsonl,
        args.sealed_v4_jsonl,
    ]
    # Deduplicate resolved paths
    seen_ep: set[Path] = set()
    uniq_eval_paths: list[Path] = []
    for p in eval_paths:
        rp = p.resolve()
        if rp not in seen_ep:
            seen_ep.add(rp)
            uniq_eval_paths.append(p)

    # 2. Load candidate universe & strip ALL quarantine/denylist violations (including semantic duplicates!)
    raw_by_pid: dict[str, dict] = {}
    for src in (args.train_v9_clean, args.train_v10_extra, args.train_v11_extra):
        for r in _load(src):
            raw_by_pid.setdefault(r["problem_id"], dict(r))

    viols = find_jsonl_quarantine_violations(list(raw_by_pid.values()), uniq_eval_paths, allow_eval_module_imports=False)
    bad_ids = {v.candidate_id for v in viols}
    clean_pool = {pid: r for pid, r in raw_by_pid.items() if pid not in bad_ids}
    assert_jsonl_dataset_quarantine(list(clean_pool.values()), uniq_eval_paths, allow_eval_module_imports=False)
    print(
        f"[v11-pool] Clean universe={len(clean_pool)} (dropped {len(bad_ids)} denylist/quarantine viols: {sorted(bad_ids)[:6]})",
        flush=True,
    )

    # 3. Aggregate empirical pass rates from `rlvr-v10` (4,624 train rollouts!) + collect real Turn-1 truncation starts
    wins_v10: dict[str, int] = defaultdict(int)
    n_v10: dict[str, int] = defaultdict(int)
    trunc_starts: dict[str, list[dict]] = defaultdict(list)

    runs_root = REPO_ROOT / "fireworks-training-runs"
    for rdir in sorted(runs_root.glob("rlvr-v10-*")):
        ar = rdir / "all_rollouts.jsonl"
        for r in _load(ar):
            if r.get("evaluation") or r.get("is_recovery_start"):
                continue
            pid = r.get("problem_id")
            if pid not in clean_pool:
                continue
            n_v10[pid] += 1
            if float(r.get("reward", 0.0)) >= 0.99:
                wins_v10[pid] += 1
            ts = r.get("turn_traces") or []
            if ts and (not ts[0].get("parse_ok", True)) and int(ts[0].get("completion_tokens", 0) or 0) >= 1024:
                pt = int(ts[0].get("prompt_tokens") or 540)
                ct = int(ts[0].get("completion_tokens") or 6144)
                raw_txt = str(ts[0].get("text") or "")
                draft_ctx = extract_truncation_draft_context(raw_txt, max_chars=1400)
                used_toks = min(14000, pt + ct)
                rem_toks = max(2400, 16384 - used_toks)
                rec_msg = build_truncation_recovery_message(
                    completion_tokens=ct,
                    remaining_budget=rem_toks,
                    remaining_turns=3,
                    draft_ctx=draft_ctx,
                )
                trunc_starts[pid].append(
                    {
                        "prefilled_truncation_recovery_msg": rec_msg,
                        "initial_tokens_used": used_toks,
                        "initial_turns_used": 1,
                        "recovery_start_source": rdir.name,
                    }
                )

    v11_extra_ids = {r["problem_id"] for r in _load(args.train_v11_extra)}
    rng = random.Random(args.seed)

    # 4. Select high-signal non-saturated rows:
    #    - ALL verified v11_extra rows (36 brand-new targeted rows)
    #    - ALL v10 rows with empirical pass rate strictly in (0.0, 0.90) (Opus 5.6: 159 rows -> ~75% acceptance!)
    #    - Backfill fresh unseen DISPROVED/PROVED rows from clean_pool if needed to reach ~220-250 unique prompts
    keep_pro: list[dict] = []
    keep_dis: list[dict] = []
    fresh_pro: list[dict] = []
    fresh_dis: list[dict] = []
    pruned_easy = 0
    pruned_zero = 0

    for pid, r in clean_pool.items():
        n = n_v10.get(pid, 0)
        w = wins_v10.get(pid, 0)
        rate = (w / n) if n > 0 else None
        row = dict(r)
        if rate is not None:
            row["v10_pass_rate"] = round(rate, 4)
            row["v10_n"] = n
        is_dis = row["ground_truth"] == "DISPROVED"

        if pid in v11_extra_ids:
            (keep_dis if is_dis else keep_pro).append(row)
        elif rate is not None:
            if 0.0 < rate < 0.90:
                (keep_dis if is_dis else keep_pro).append(row)
            elif rate >= 0.90:
                pruned_easy += 1
            else:
                pruned_zero += 1
        else:
            (fresh_dis if is_dis else fresh_pro).append(row)

    for lst in (keep_pro, keep_dis, fresh_pro, fresh_dis):
        rng.shuffle(lst)

    # Keep ALL non-saturated + v11_extra DISPROVED plus all fresh unseen DISPROVED
    selected_dis = list(keep_dis) + list(fresh_dis)
    # Keep ALL non-saturated + v11_extra PROVED, capped to <= max_proved_fraction of final normal pool
    max_pro = int(len(selected_dis) * args.max_proved_fraction / max(1e-6, 1.0 - args.max_proved_fraction))
    selected_pro = list(keep_pro)
    if len(selected_pro) < max_pro:
        selected_pro.extend(fresh_pro[: max(0, max_pro - len(selected_pro))])
    elif len(selected_pro) > max_pro:
        # Prioritize v11_extra first, then mid-band pass rates (0.12..0.75)
        selected_pro.sort(
            key=lambda r: (
                0 if r["problem_id"] in v11_extra_ids else 1,
                abs(float(r.get("v10_pass_rate", 0.5)) - 0.45),
            )
        )
        selected_pro = selected_pro[:max_pro]

    # Add ~5% true-budget recovery starts ONLY from non-saturated prompts (0 < rate < 0.90)
    normal_rows = selected_dis + selected_pro
    normal_pids = {r["problem_id"] for r in normal_rows}
    rec_cands = [
        pid for pid in trunc_starts
        if pid in normal_pids and 0.0 < (wins_v10.get(pid, 0) / max(1, n_v10.get(pid, 1))) < 0.90
    ]
    rng.shuffle(rec_cands)
    target_rec = min(
        len(rec_cands),
        max(1, int(round(len(normal_rows) * args.target_recovery_fraction / max(0.5, 1.0 - args.target_recovery_fraction)))),
    )
    rec_rows: list[dict] = []
    for pid in rec_cands[:target_rec]:
        base = dict(clean_pool[pid])
        base.update(rng.choice(trunc_starts[pid]))
        rec_rows.append(base)

    final_rows = normal_rows + rec_rows
    rng.shuffle(final_rows)

    uniq_final = {}
    for r in final_rows:
        uniq_final.setdefault(r["problem_id"], r)
    assert_jsonl_dataset_quarantine(list(uniq_final.values()), uniq_eval_paths, allow_eval_module_imports=False)

    args.out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows), encoding="utf-8")
    n_pro = sum(1 for r in final_rows if r["ground_truth"] == "PROVED")
    n_dis = sum(1 for r in final_rows if r["ground_truth"] == "DISPROVED")
    print(
        f"[v11-feedback] Pruned {pruned_easy} saturated (>=90%) + {pruned_zero} 0/n rows from rlvr-v10 | "
        f"kept_v10_non_sat+v11_extra: PRO={len(keep_pro)}, DIS={len(keep_dis)} | fresh: PRO={len(fresh_pro)}, DIS={len(fresh_dis)}",
        flush=True,
    )
    print(
        f"SUCCESS: Wrote {len(final_rows)} rows ({len(uniq_final)} unique prompts) to {args.out_jsonl} | "
        f"PROVED={n_pro} ({100*n_pro/len(final_rows):.1f}%) | DISPROVED={n_dis} ({100*n_dis/len(final_rows):.1f}%) | "
        f"recovery_starts={len(rec_rows)} ({100*len(rec_rows)/len(final_rows):.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
