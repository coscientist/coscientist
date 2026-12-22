#!/usr/bin/env python3
"""
Build decontaminated `v7` RLVR training pool (`data/train_analysis_v5_clean.jsonl`) and
family-disjoint 32-prompt validation probe (`data/probe_v7_32.jsonl`) from `data/train_analysis_v4.jsonl`.

Fixes every P0 data integrity finding from Opus 5.6 + Astra `v6 -> v7` reviews:
1. Deduplicates colliding truncated `problem_id`s with stable 6-char hash suffixes.
2. Enforces fail-closed quarantine against ALL 3 eval suites (`eval_analysis_v1.jsonl`,
   `eval_analysis_v2_fresh.jsonl`, `eval_analysis_v3_sealed.jsonl`):
   - semantic denylist (harmonic duplicate, Rolle sibling, etc.)
   - exact ID, `kernel_expr_sha256`, alpha-normalized statement fingerprint, `theorem_family`
   - direct & reverse proof/dependency citations
   - direct imports of any quarantined evaluation family module
3. Splits out a family-disjoint 32-prompt stratified probe (24 PROVED + 8 DISPROVED, max 1-2/family)
   so validation probes during `v7` measure genuine family-disjoint generalization without ever
   touching `eval_analysis_v3_sealed.jsonl` or `eval_analysis_v1.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
    find_jsonl_quarantine_violations,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _dedupe_problem_ids(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    counts = Counter(str(r["problem_id"]) for r in rows)
    fixed: list[dict[str, Any]] = []
    renamed = 0
    for r in rows:
        item = dict(r)
        pid = str(item["problem_id"])
        if counts[pid] > 1:
            suffix_src = str(item.get("kernel_expr_sha256") or item.get("target_statement") or "")
            h6 = hashlib.sha256(suffix_src.encode("utf-8")).hexdigest()[:6]
            item["problem_id"] = f"{pid}_{h6}"
            renamed += 1
        fixed.append(item)
    assert len({r["problem_id"] for r in fixed}) == len(fixed), "Duplicate problem_id remained after suffixing!"
    return fixed, renamed


def main() -> int:
    data_dir = REPO_ROOT / "data"
    v4_path = data_dir / "train_analysis_v4.jsonl"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES]

    raw_v4 = _load_jsonl(v4_path)
    deduped, renamed = _dedupe_problem_ids(raw_v4)

    # Filter out every single row with any quarantine violation across all 3 eval sets
    clean_pool: list[dict[str, Any]] = []
    dropped_reasons: Counter[str] = Counter()
    for row in deduped:
        viols = find_jsonl_quarantine_violations([row], eval_paths, allow_eval_module_imports=False)
        if viols:
            dropped_reasons[viols[0].reason.split(":")[0]] += 1
            continue
        clean_pool.append(row)

    assert_jsonl_dataset_quarantine(clean_pool, eval_paths, allow_eval_module_imports=False)

    # Group clean rows by theorem_family so the 32-prompt validation probe is 100% family-disjoint from train!
    rng = random.Random(42)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in clean_pool:
        fam = str(r.get("theorem_family") or r["problem_id"]).lower()
        by_family[fam].append(r)

    # Categorize families: prefer single/small-to-medium families for probe so we don't starve huge train families,
    # while ensuring rich representation of `mlv4`, `mlv3`, `mathlib`, `false`, and `sib`.
    proved_fams_mlv4: list[str] = []
    proved_fams_other: list[str] = []
    disproved_fams: list[str] = []
    for fam, items in sorted(by_family.items()):
        gts = {str(x["ground_truth"]).upper() for x in items}
        if gts == {"DISPROVED"}:
            disproved_fams.append(fam)
        elif gts == {"PROVED"}:
            if any(str(x["problem_id"]).startswith("mlv4_") for x in items):
                proved_fams_mlv4.append(fam)
            else:
                proved_fams_other.append(fam)

    # Prefer smaller families (size 1-3) for the 32-prompt family-disjoint probe so we don't
    # remove 20-30 row Mathlib families from training just to sample 1 probe item.
    def _sort_small_first(fams: list[str]) -> list[str]:
        buckets: dict[int, list[str]] = defaultdict(list)
        for f in fams:
            buckets[len(by_family[f])].append(f)
        out: list[str] = []
        for sz in sorted(buckets):
            b = buckets[sz]
            rng.shuffle(b)
            out.extend(b)
        return out

    proved_fams_mlv4 = _sort_small_first(proved_fams_mlv4)
    proved_fams_other = _sort_small_first(proved_fams_other)
    disproved_fams = _sort_small_first(disproved_fams)

    probe_rows: list[dict[str, Any]] = []
    probe_fams: set[str] = set()

    def _pick_from_fams(fams: list[str], target_n: int, max_per_fam: int = 1) -> None:
        picked = 0
        for fam in fams:
            if picked >= target_n:
                break
            if fam in probe_fams:
                continue
            items = list(by_family[fam])
            rng.shuffle(items)
            take = items[: min(max_per_fam, target_n - picked)]
            probe_rows.extend(take)
            probe_fams.add(fam)
            picked += len(take)

    # Target: 32 probe rows = 14 mlv4 PROVED + 10 mlv3/mathlib PROVED + 8 DISPROVED (32 completely disjoint families!)
    _pick_from_fams(proved_fams_mlv4, 14, max_per_fam=1)
    _pick_from_fams(proved_fams_other, 10, max_per_fam=1)
    _pick_from_fams(disproved_fams, 8, max_per_fam=1)

    if len(probe_rows) != 32:
        raise RuntimeError(f"Expected 32 probe rows, got {len(probe_rows)}")

    train_clean = [
        r
        for r in clean_pool
        if str(r.get("theorem_family") or r["problem_id"]).lower() not in probe_fams
    ]

    # Verify strict family-disjointness between train_clean and probe_rows AND against all 3 eval sets!
    train_fams = {str(r.get("theorem_family") or r["problem_id"]).lower() for r in train_clean}
    assert not (train_fams & probe_fams), "Family overlap between train_clean and probe_v7_32!"
    assert_jsonl_dataset_quarantine(train_clean, eval_paths, allow_eval_module_imports=False)
    assert_jsonl_dataset_quarantine(probe_rows, eval_paths, allow_eval_module_imports=False)

    out_train = data_dir / "train_analysis_v5_clean.jsonl"
    out_probe = data_dir / "probe_v7_32.jsonl"
    _write_jsonl(out_train, train_clean)
    _write_jsonl(out_probe, probe_rows)

    print(
        json.dumps(
            {
                "input_v4": len(raw_v4),
                "renamed_duplicate_ids": renamed,
                "quarantine_dropped_total": len(deduped) - len(clean_pool),
                "quarantine_dropped_by_reason": dict(dropped_reasons),
                "clean_pool_total": len(clean_pool),
                "train_v5_clean_total": len(train_clean),
                "train_v5_clean_gt": dict(Counter(r["ground_truth"] for r in train_clean)),
                "train_v5_clean_prefixes": dict(Counter(r["problem_id"].split("_")[0] for r in train_clean)),
                "train_v5_clean_families": len(train_fams),
                "probe_v7_32_total": len(probe_rows),
                "probe_v7_32_gt": dict(Counter(r["ground_truth"] for r in probe_rows)),
                "probe_v7_32_prefixes": dict(Counter(r["problem_id"].split("_")[0] for r in probe_rows)),
                "probe_v7_32_families": len(probe_fams),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
