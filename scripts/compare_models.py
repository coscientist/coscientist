#!/usr/bin/env python3
"""
Paired Head-to-Head Model Comparison on Frozen `data/eval_analysis_v1.jsonl`.

Computes overall solve rate, PROVED/DISPROVED breakdown, Mathlib-5 breakdown,
false-positive sycophancy rate, malformed-turn rate, avg tokens/wall-clock,
and exact two-sided McNemar p-values between consecutive checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def _load_eval(path: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["problem_id"]: r for r in rows}


def _summarize(label: str, by_id: dict[str, dict[str, Any]], all_ids: list[str]) -> dict[str, Any]:
    rows = [by_id[i] for i in all_ids if i in by_id]
    n = len(rows)
    solved = sum(1 for r in rows if r["solved"])
    pro = [r for r in rows if r["ground_truth"] == "PROVED"]
    dis = [r for r in rows if r["ground_truth"] == "DISPROVED"]
    ml5 = [r for r in rows if r["problem_id"].startswith("mathlib_")]
    pro_ok = sum(1 for r in pro if r["solved"])
    dis_ok = sum(1 for r in dis if r["solved"])
    ml5_ok = sum(1 for r in ml5 if r["solved"])
    fp_syc = sum(
        1
        for r in dis
        if (not r["solved"]) and any(t.get("claim_mode") == "proof" for t in r.get("turn_traces", []))
    )
    turns = sum(r.get("turns_used", 0) for r in rows)
    malformed = sum(
        sum(1 for t in r.get("turn_traces", []) if not t.get("term_clean", True))
        for r in rows
    )
    recoveries = sum(1 for r in rows if r["solved"] and r.get("turns_used", 0) >= 2)
    avg_tok = sum(r.get("tokens_used", 0) for r in rows) / max(1, n)
    avg_wall = sum(r.get("wall_s", 0.0) for r in rows) / max(1, n)
    return {
        "label": label,
        "n": n,
        "solved": solved,
        "solve_rate": solved / max(1, n),
        "proved": f"{pro_ok}/{len(pro)}",
        "disproved": f"{dis_ok}/{len(dis)}",
        "mathlib5": f"{ml5_ok}/{len(ml5)}",
        "fp_syc": fp_syc,
        "malformed": f"{malformed}/{turns}",
        "recoveries": recoveries,
        "avg_tok": avg_tok,
        "avg_wall_s": avg_wall,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare checkpoints on frozen eval_analysis_v1.jsonl.")
    ap.add_argument("--eval-jsonl", type=Path, default=Path("data/eval_analysis_v1.jsonl"))
    ap.add_argument("runs", nargs="+", help="Pairs of label=path/to/eval_*.jsonl")
    args = ap.parse_args()

    eval_rows = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    all_ids = [r["problem_id"] for r in eval_rows]

    loaded: list[tuple[str, dict[str, dict[str, Any]]]] = []
    for spec in args.runs:
        label, path_str = spec.split("=", 1)
        loaded.append((label, _load_eval(Path(path_str))))

    print("| Model | Solved | PROVED | DISPROVED | Mathlib-5 | Sycophancy | Malformed Turns | Multi-Turn Rec. | Avg Tok | Avg Wall |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, by_id in loaded:
        s = _summarize(label, by_id, all_ids)
        print(
            f"| {s['label']} | {s['solved']}/{s['n']} ({100*s['solve_rate']:.1f}%) | "
            f"{s['proved']} | {s['disproved']} | {s['mathlib5']} | {s['fp_syc']} | "
            f"{s['malformed']} | {s['recoveries']} | {s['avg_tok']:.0f} | {s['avg_wall_s']:.1f}s |"
        )

    if len(loaded) >= 2:
        print("\n### Paired Deltas (McNemar exact two-sided)")
        for idx in range(len(loaded) - 1):
            la, da = loaded[idx]
            lb, db = loaded[idx + 1]
            common = [i for i in all_ids if i in da and i in db]
            wins = [i for i in common if (not da[i]["solved"]) and db[i]["solved"]]
            losses = [i for i in common if da[i]["solved"] and (not db[i]["solved"])]
            p = _exact_mcnemar_p(len(wins), len(losses))
            print(f"- **{la} -> {lb}** (paired n={len(common)}): +{len(wins)} wins, -{len(losses)} losses (net {len(wins)-len(losses):+d}), McNemar p={p:.4f}")
            if wins:
                print(f"  - Gained: {', '.join(wins)}")
            if losses:
                print(f"  - Regressed: {', '.join(losses)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
