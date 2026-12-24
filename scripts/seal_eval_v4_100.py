#!/usr/bin/env python3
"""
Assemble, bidirectionally quarantine-verify, and cryptographically SHA-256 seal
the 100-problem Blind Confirmation Benchmark (`data/eval_analysis_v4_sealed_100.jsonl`):
  - 60 untouched Mathlib 4.36.0 PROVED theorems (mined by `build_sealed_v4_100.py`)
  - 40 brand-new untouched DISPROVED conjectures (verified by `build_sealed_v4_disproved_extra.py`)

Writes:
  - `data/eval_analysis_v4_sealed_100.jsonl`
  - `data/eval_analysis_v4_sealed_100.sha256.json`
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    SEMANTIC_EVAL_DENYLIST_IDS,
    assert_jsonl_dataset_quarantine,
    find_jsonl_quarantine_violations,
)


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    data_dir = REPO_ROOT / "data"
    partial_path = data_dir / "eval_analysis_v4_sealed_100.partial.jsonl"
    dis_extra_path = data_dir / "eval_analysis_v4_sealed_disproved_extra.jsonl"

    pro_raw = [r for r in _load(partial_path) if r.get("ground_truth") == "PROVED"]
    dis_raw = [r for r in _load(dis_extra_path) if r.get("ground_truth") == "DISPROVED"]

    # Collect all train imports so sealed PROVED modules never collide with any train import
    train_paths = [
        p
        for p in (
            data_dir / "train_v9_clean.jsonl",
            data_dir / "train_v10_extra.jsonl",
            data_dir / "train_v10_multiturn.jsonl",
            data_dir / "train_v11_extra.jsonl",
        )
        if p.is_file()
    ]
    train_imports: set[str] = set()
    for tp in train_paths:
        for r in _load(tp):
            for imp in r.get("imports") or []:
                if isinstance(imp, str) and imp != "Mathlib.Tactic":
                    train_imports.add(imp)

    cross_targets = [
        data_dir / fn
        for fn in DEFAULT_FROZEN_EVAL_FILENAMES
        if fn != "eval_analysis_v4_sealed_100.jsonl"
    ] + [p for p in [data_dir / "probe_v9_60.jsonl", *train_paths] if p.is_file()]

    # Filter out any rare proof-reference or train-import collisions
    pro_clean = [r for r in pro_raw if r.get("theorem_family") not in train_imports]
    pro_viols = find_jsonl_quarantine_violations(pro_clean, cross_targets, allow_eval_module_imports=True)
    bad_pro = {v.candidate_id for v in pro_viols}
    pro_clean = [r for r in pro_clean if r["problem_id"] not in bad_pro]

    dis_viols = find_jsonl_quarantine_violations(dis_raw, cross_targets, allow_eval_module_imports=True)
    bad_dis = {v.candidate_id for v in dis_viols}
    dis_clean = [r for r in dis_raw if r["problem_id"] not in bad_dis]

    print(
        f"[seal-v4] Clean candidates: PROVED={len(pro_clean)} (dropped {len(pro_raw)-len(pro_clean)}), "
        f"DISPROVED={len(dis_clean)} (dropped {len(dis_raw)-len(dis_clean)})",
        flush=True,
    )
    if len(pro_clean) < 60 or len(dis_clean) < 40:
        raise RuntimeError(
            f"Need >=60 clean PROVED and >=40 clean DISPROVED (have PROVED={len(pro_clean)}, DISPROVED={len(dis_clean)})."
        )

    proved_60 = pro_clean[:60]
    disproved_40 = dis_clean[:40]
    all_rows = proved_60 + disproved_40
    rng = random.Random(20261224)
    rng.shuffle(all_rows)

    # Forward quarantine: sealed_100 vs ALL prior evals, probe, and train sets
    assert_jsonl_dataset_quarantine(all_rows, cross_targets, allow_eval_module_imports=True)

    # Reverse quarantine: EVERY train set (allow_eval_module_imports=False) vs sealed_100
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        for r in all_rows:
            tf.write(json.dumps(r, ensure_ascii=False) + "\n")
        tf_path = Path(tf.name)
    try:
        for tp in train_paths:
            tr_rows = []
            seen: set[str] = set()
            for r in _load(tp):
                if r["problem_id"] in SEMANTIC_EVAL_DENYLIST_IDS and tp.name.startswith("train_v10_"):
                    continue
                if r["problem_id"] not in seen:
                    seen.add(r["problem_id"])
                    tr_rows.append(r)
            assert_jsonl_dataset_quarantine(tr_rows, [tf_path], allow_eval_module_imports=False)
            print(f"[seal-v4] Reverse quarantine PASS: {tp.name} ({len(tr_rows)} unique rows)", flush=True)
    finally:
        tf_path.unlink(missing_ok=True)

    out_path = data_dir / "eval_analysis_v4_sealed_100.jsonl"
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows)
    out_path.write_text(content, encoding="utf-8")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()

    manifest = {
        "file": out_path.name,
        "sha256": digest,
        "sealed_at_utc": datetime.now(UTC).isoformat(),
        "total": len(all_rows),
        "proved": len(proved_60),
        "disproved": len(disproved_40),
        "unique_families": len({r["theorem_family"] for r in all_rows}),
        "proved_unique_mathlib_modules": len({r["theorem_family"] for r in proved_60}),
        "status": "SEALED_UNOPENED_PRE_V11",
        "problem_ids": [r["problem_id"] for r in all_rows],
    }
    manifest_path = data_dir / "eval_analysis_v4_sealed_100.sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"SEALED SUCCESS: {out_path} | total={len(all_rows)} "
        f"(PROVED={len(proved_60)}, DISPROVED={len(disproved_40)}, "
        f"unique_families={manifest['unique_families']}) | sha256={digest}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
