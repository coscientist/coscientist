#!/usr/bin/env python3
"""
Curate the Branch B (`distill-v12`) Token-Native Thinking-Preserving SFT dataset
(`data/distill_v12_tokens.jsonl`) from:

  1. High-Budget Deep-Search (`8` turns, `48k` tokens) verified wins on hard `0-2/8` & unseen
     quarantined training problems (`--deep-search-traces`).
  2. ~30% clean `v6-step16` replay mix (`prescreen-v9-160x3`) so distillation reinforces
     newly unlocked hard proofs WITHOUT forgetting existing `v6-step16` skills.

Every row preserves EXACT native Inkling-2 `(prompt_token_ids, completion_token_ids)` with
`<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|content_model_end_sampling|>`
intact (strictly rejecting truncated, spliced, or stripped-thinking rows) and enforces
fail-closed quarantine against ALL 6 eval suites + `probe_v9_60.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.fireworks_guard import INKLING_TOKENIZER_MODEL
from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
    find_jsonl_quarantine_violations,
)


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _extract_clean_token_wins(
    trace_paths: list[Path],
    *,
    tok: object,
    max_seq_len: int,
    max_per_problem: int,
    source_tag: str,
    allowed_pids: set[str] | None = None,
) -> tuple[list[dict], Counter]:
    think_id = int(tok.convert_tokens_to_ids("<|content_thinking|>"))
    text_id = int(tok.convert_tokens_to_ids("<|content_text|>"))
    stop_id = int(tok.convert_tokens_to_ids("<|content_model_end_sampling|>"))

    by_pid: dict[str, list[dict]] = defaultdict(list)
    seen_hashes: set[str] = set()
    skip = Counter()

    for tp in trace_paths:
        for r in _load(tp):
            if not r.get("solved"):
                skip["unsolved"] += 1
                continue
            pid = str(r.get("problem_id") or "")
            if not pid:
                skip["no_pid"] += 1
                continue
            if allowed_pids is not None and pid not in allowed_pids:
                skip["filtered_quarantine"] += 1
                continue
            ts = r.get("turn_traces") or []
            if not ts:
                skip["no_turns"] += 1
                continue
            last = ts[-1]
            if str(last.get("grade_outcome") or "").upper() not in ("PROVED", "DISPROVED"):
                skip["last_not_verified"] += 1
                continue
            if not last.get("termination_clean", False):
                skip["not_clean_term"] += 1
                continue
            if last.get("spliced_answer", False):
                skip["spliced_excluded"] += 1
                continue
            if last.get("infrastructure_failure", False):
                skip["infra_fail"] += 1
                continue
            p_ids = last.get("prompt_token_ids") or []
            c_ids = last.get("completion_token_ids") or []
            if len(p_ids) < 16 or len(c_ids) < 16:
                skip["missing_or_short_tokens"] += 1
                continue
            if len(p_ids) + len(c_ids) > max_seq_len:
                skip["exceeds_max_seq_len"] += 1
                continue
            if think_id not in c_ids or text_id not in c_ids or stop_id not in c_ids:
                skip["missing_thinking_or_stop_markers"] += 1
                continue
            if c_ids.index(think_id) >= c_ids.index(text_id):
                skip["malformed_marker_order"] += 1
                continue

            h = hashlib.sha256(f"{pid}:{c_ids}".encode("utf-8")).hexdigest()[:16]
            if h in seen_hashes:
                skip["duplicate_completion"] += 1
                continue
            seen_hashes.add(h)

            by_pid[pid].append(
                {
                    "problem_id": pid,
                    "imports": r.get("imports") or [],
                    "prelude_code": r.get("prelude_code", ""),
                    "target_statement": r.get("target_statement", ""),
                    "ground_truth": str(r.get("ground_truth", "")).upper(),
                    "turn_index": int(last.get("turn_index") or len(ts)),
                    "episode_turns": len(ts),
                    "prompt_tokens": len(p_ids),
                    "completion_tokens": len(c_ids),
                    "prompt_token_ids": [int(x) for x in p_ids],
                    "completion_token_ids": [int(x) for x in c_ids],
                    "source": source_tag,
                }
            )

    selected: list[dict] = []
    for pid, cands in sorted(by_pid.items()):
        # Prefer diverse turns: pick cleanest Turn-1 win (if any) + cleanest multi-turn recovery win, shortest first
        t1 = sorted([c for c in cands if c["turn_index"] == 1], key=lambda x: x["completion_tokens"])
        mt = sorted([c for c in cands if c["turn_index"] >= 2], key=lambda x: (x["turn_index"], x["completion_tokens"]))
        picked: list[dict] = []
        if t1 and len(picked) < max_per_problem:
            picked.append(t1.pop(0))
        if mt and len(picked) < max_per_problem:
            picked.append(mt.pop(0))
        rem = sorted(t1 + mt, key=lambda x: x["completion_tokens"])
        while rem and len(picked) < max_per_problem:
            picked.append(rem.pop(0))
        selected.extend(picked)
    return selected, skip


def main() -> int:
    ap = argparse.ArgumentParser(description="Build thinking-preserving token SFT dataset for distill-v12.")
    ap.add_argument("--deep-search-traces", type=Path, action="append", required=True)
    ap.add_argument(
        "--replay-traces",
        type=Path,
        action="append",
        default=[
            REPO_ROOT
            / "fireworks-training-runs"
            / "prescreen-v9-160x3-20261223T070619Z-36d5fe"
            / "all_traces_prescreen-v9-160x3.jsonl"
        ],
    )
    ap.add_argument("--max-per-problem", type=int, default=2)
    ap.add_argument("--replay-fraction", type=float, default=0.30)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=1212)
    ap.add_argument("--out-jsonl", type=Path, default=REPO_ROOT / "data" / "distill_v12_tokens.jsonl")
    args = ap.parse_args()

    from training.utils.tokenizers import load_tokenizer

    tok = load_tokenizer(INKLING_TOKENIZER_MODEL)

    data_dir = REPO_ROOT / "data"
    eval_paths = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [data_dir / "probe_v9_60.jsonl"]
    for p in eval_paths:
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"FAIL-CLOSED BLOCKER: missing quarantine eval file {p}")

    # Pre-check candidate problem specs from all traces against quarantine!
    spec_by_pid: dict[str, dict] = {}
    for tp in list(args.deep_search_traces) + list(args.replay_traces):
        for r in _load(tp):
            pid = r.get("problem_id")
            if pid and pid not in spec_by_pid and r.get("target_statement"):
                spec_by_pid[pid] = {
                    "problem_id": pid,
                    "imports": r.get("imports") or [],
                    "prelude_code": r.get("prelude_code", ""),
                    "target_statement": r.get("target_statement", ""),
                    "ground_truth": r.get("ground_truth", ""),
                }
    viols = find_jsonl_quarantine_violations(list(spec_by_pid.values()), eval_paths, allow_eval_module_imports=False)
    bad_ids = {v.candidate_id for v in viols}
    allowed_pids = set(spec_by_pid) - bad_ids
    print(f"[quarantine] Clean trace problems={len(allowed_pids)} (excluded {len(bad_ids)} eval/probe/denylist IDs)", flush=True)

    deep_wins, deep_skip = _extract_clean_token_wins(
        list(args.deep_search_traces),
        tok=tok,
        max_seq_len=args.max_seq_len,
        max_per_problem=args.max_per_problem,
        source_tag="deep_search_8t_48k",
        allowed_pids=allowed_pids,
    )
    deep_pids = {r["problem_id"] for r in deep_wins}
    print(
        f"[deep-search] Extracted {len(deep_wins)} clean thinking-preserved wins across {len(deep_pids)} unique problems "
        f"(PRO={sum(r['ground_truth']=='PROVED' for r in deep_wins)}, "
        f"DIS={sum(r['ground_truth']=='DISPROVED' for r in deep_wins)}, "
        f"T1={sum(r['turn_index']==1 for r in deep_wins)}, MT={sum(r['turn_index']>=2 for r in deep_wins)}) | skips={dict(deep_skip)}",
        flush=True,
    )

    replay_pool, replay_skip = _extract_clean_token_wins(
        list(args.replay_traces),
        tok=tok,
        max_seq_len=args.max_seq_len,
        max_per_problem=1,
        source_tag="v6_replay_prescreen_v9",
        allowed_pids=allowed_pids - deep_pids,
    )
    rng = random.Random(args.seed)
    target_replay = int(round(len(deep_wins) * args.replay_fraction / max(0.05, 1.0 - args.replay_fraction)))
    # Balance replay to bring final dataset toward ~55% PROVED / ~45% DISPROVED!
    rep_pro = [r for r in replay_pool if r["ground_truth"] == "PROVED"]
    rep_dis = [r for r in replay_pool if r["ground_truth"] == "DISPROVED"]
    rng.shuffle(rep_pro)
    rng.shuffle(rep_dis)

    n_deep_pro = sum(1 for r in deep_wins if r["ground_truth"] == "PROVED")
    n_deep_dis = sum(1 for r in deep_wins if r["ground_truth"] == "DISPROVED")
    tot_target = len(deep_wins) + min(target_replay, len(replay_pool))
    desired_dis = int(round(0.45 * tot_target))
    need_rep_dis = max(0, min(len(rep_dis), desired_dis - n_deep_dis, target_replay))
    need_rep_pro = max(0, min(len(rep_pro), target_replay - need_rep_dis))
    picked_replay = rep_dis[:need_rep_dis] + rep_pro[:need_rep_pro]
    if len(picked_replay) < min(target_replay, len(replay_pool)):
        rem_rep = rep_dis[need_rep_dis:] + rep_pro[need_rep_pro:]
        picked_replay.extend(rem_rep[: min(target_replay, len(replay_pool)) - len(picked_replay)])

    final_rows = deep_wins + picked_replay
    rng.shuffle(final_rows)

    uniq_q = {}
    for r in final_rows:
        uniq_q.setdefault(r["problem_id"], r)
    assert_jsonl_dataset_quarantine(list(uniq_q.values()), eval_paths, allow_eval_module_imports=False)

    args.out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final_rows), encoding="utf-8")
    n_pro = sum(1 for r in final_rows if r["ground_truth"] == "PROVED")
    n_dis = sum(1 for r in final_rows if r["ground_truth"] == "DISPROVED")
    n_t1 = sum(1 for r in final_rows if r["turn_index"] == 1)
    n_mt = sum(1 for r in final_rows if r["turn_index"] >= 2)
    avg_c = sum(r["completion_tokens"] for r in final_rows) / max(1, len(final_rows))
    print(
        f"SUCCESS: Wrote {len(final_rows)} thinking-preserving token SFT datums ({len(uniq_q)} unique problems) to {args.out_jsonl}\n"
        f"  deep_search={len(deep_wins)} + replay={len(picked_replay)} | "
        f"PROVED={n_pro} ({100*n_pro/max(1,len(final_rows)):.1f}%) | DISPROVED={n_dis} ({100*n_dis/max(1,len(final_rows)):.1f}%) | "
        f"T1={n_t1} MT={n_mt} | avg_comp_toks={avg_c:.0f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
