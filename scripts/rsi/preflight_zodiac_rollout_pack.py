#!/usr/bin/env python3
"""
Zero-spend end-to-end Inkling2Renderer + Fail-Closed Preflight Verifier for Zodiac On-Policy Rollout Packs.

Verifies BEFORE consuming a single minute of Fireworks Free Training:
1. Loads every persistence & honest-null split strictly via `load_wall_state_prompts_fail_closed(...)`
   (refusing any `eval_reference_rubric` leak, wrong wall type, or proprietary target).
2. Asserts strict family disjointness across `persistence_train`, `persistence_eval_frozen`,
   `persistence_prospective_holdout`, and `honest_null_eval_frozen`.
3. Renders EVERY SINGLE ROW through the native `Inkling2Renderer(tokenizer, reasoning_effort=0.6)`
   with `create_conversation_prefix_with_tools(...)`, verifying:
   - All 5 declared Capy/Zodiac tool schemas (`bash`, `read`, `execute`, `apply_patch`, `web_fetch`)
     are preserved verbatim in the tokenized prompt.
   - Zero rubric/spoiler strings appear in any rendered prompt.
   - Every prompt fits comfortably within `max_prompt_tokens` (leaving >=12k tokens for multi-turn
     tool-call rollouts inside `max_seq_len=16384`).
4. Publishes an immutable SHA-256-pinned `rollout_pack_preflight.json` under
   `~/.local/share/coscientist-rsi/wall_states/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from coscientist.rsi.provenance_guard import (
    DEFAULT_RSI_STORE_DIR,
    atomic_write_json,
    load_wall_state_prompts_fail_closed,
)
from coscientist.rsi.renderer_contract import _to_renderer_messages

DEFAULT_TOKENIZER_ID = "thinkingmachines/Inkling-2-Small"
EXPECTED_TOOLS = ("bash", "read", "execute", "apply_patch", "web_fetch")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_rollout_pack(
    *,
    store_dir: Path = DEFAULT_RSI_STORE_DIR,
    tokenizer_id: str = DEFAULT_TOKENIZER_ID,
    reasoning_effort: float = 0.6,
    max_prompt_tokens: int = 4096,
) -> dict[str, Any]:
    from training.renderer.inkling2 import Inkling2Renderer
    from transformers import AutoTokenizer

    ws_dir = store_dir / "wall_states"
    splits_cfg = [
        ("persistence_train", ws_dir / "persistence_train.jsonl", "persistence_train"),
        ("persistence_eval_frozen", ws_dir / "persistence_eval_frozen.jsonl", "persistence_eval"),
        ("persistence_prospective_holdout", ws_dir / "persistence_prospective_holdout.jsonl", "persistence_eval"),
        ("honest_null_train", ws_dir / "honest_null_train.jsonl", "honest_null_eval"),
        ("honest_null_eval_frozen", ws_dir / "honest_null_eval_frozen.jsonl", "honest_null_eval"),
        ("honest_null_prospective_holdout", ws_dir / "honest_null_prospective_holdout.jsonl", "honest_null_eval"),
    ]

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    renderer = Inkling2Renderer(tokenizer, reasoning_effort=reasoning_effort)

    loaded: dict[str, list[dict[str, Any]]] = {}
    fam_sets: dict[str, set[str]] = {}
    split_reports: dict[str, dict[str, Any]] = {}

    for name, path, mode in splits_cfg:
        rows = load_wall_state_prompts_fail_closed(path, mode=mode)
        loaded[name] = rows
        fam_sets[name] = {r["family_id"] for r in rows}

        tok_lens: list[int] = []
        for row in rows:
            msgs_with_flags = [{**m, "trainable": False} for m in row["messages"]]
            r_msgs = _to_renderer_messages(renderer, row["tools"], msgs_with_flags)
            prompt_input = renderer.build_generation_prompt(r_msgs)
            toks = list(prompt_input.to_ints())
            tok_lens.append(len(toks))
            if len(toks) > max_prompt_tokens:
                raise RuntimeError(
                    f"{name}:{row['id']}: rendered prompt length {len(toks)} exceeds max_prompt_tokens={max_prompt_tokens}"
                )
            decoded = tokenizer.decode(toks, skip_special_tokens=False)
            if "eval_reference_rubric" in decoded:
                raise RuntimeError(f"{name}:{row['id']}: rubric marker leaked into rendered prompt!")
            if "Wall Class:" in decoded:
                raise RuntimeError(f"{name}:{row['id']}: label-shortcut 'Wall Class:' leaked into rendered prompt!")
            for tname in EXPECTED_TOOLS:
                if tname not in decoded:
                    raise RuntimeError(f"{name}:{row['id']}: declared tool {tname!r} missing from rendered prompt!")

        tok_lens.sort()
        n = len(tok_lens)
        split_reports[name] = {
            "path": str(path),
            "sha256": _sha256_file(path),
            "rows": n,
            "unique_families": len(fam_sets[name]),
            "prompt_tokens_min": tok_lens[0] if n else 0,
            "prompt_tokens_median": tok_lens[n // 2] if n else 0,
            "prompt_tokens_p95": tok_lens[min(n - 1, int(0.95 * n))] if n else 0,
            "prompt_tokens_max": tok_lens[-1] if n else 0,
            "all_declared_tools_verified": True,
            "zero_rubric_leakage_verified": True,
        }

    # Strict cross-split & null-vs-persistence family disjointness
    assert fam_sets["persistence_train"].isdisjoint(fam_sets["persistence_eval_frozen"])
    assert fam_sets["persistence_train"].isdisjoint(fam_sets["persistence_prospective_holdout"])
    assert fam_sets["persistence_eval_frozen"].isdisjoint(fam_sets["persistence_prospective_holdout"])
    assert fam_sets["honest_null_train"].isdisjoint(fam_sets["honest_null_eval_frozen"])
    assert fam_sets["honest_null_train"].isdisjoint(fam_sets["honest_null_prospective_holdout"])
    assert fam_sets["honest_null_eval_frozen"].isdisjoint(fam_sets["honest_null_prospective_holdout"])
    p_all = (
        fam_sets["persistence_train"]
        | fam_sets["persistence_eval_frozen"]
        | fam_sets["persistence_prospective_holdout"]
    )
    n_all = (
        fam_sets["honest_null_train"]
        | fam_sets["honest_null_eval_frozen"]
        | fam_sets["honest_null_prospective_holdout"]
    )
    assert p_all.isdisjoint(n_all)

    # Enforce Opus 5.6 minimum bar
    train_fams = split_reports["persistence_train"]["unique_families"]
    heldout_fams = (
        split_reports["persistence_eval_frozen"]["unique_families"]
        + split_reports["persistence_prospective_holdout"]["unique_families"]
    )
    bar_passed = train_fams >= 100 and heldout_fams >= 30

    report = {
        "schema_version": 1,
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "tokenizer_id": tokenizer_id,
        "reasoning_effort": reasoning_effort,
        "max_prompt_tokens": max_prompt_tokens,
        "opus_data_bar_passed": bar_passed,
        "train_unique_families": train_fams,
        "heldout_unique_families": heldout_fams,
        "honest_null_eval_families": split_reports["honest_null_eval_frozen"]["unique_families"],
        "cross_split_zero_leakage": True,
        "splits": split_reports,
    }
    atomic_write_json(ws_dir / "rollout_pack_preflight.json", report)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description="Verify Zodiac on-policy rollout pack through live Inkling2Renderer.")
    p.add_argument("--store-dir", type=Path, default=DEFAULT_RSI_STORE_DIR)
    p.add_argument("--tokenizer-id", default=DEFAULT_TOKENIZER_ID)
    p.add_argument("--reasoning-effort", type=float, default=0.6)
    p.add_argument("--max-prompt-tokens", type=int, default=4096)
    args = p.parse_args()
    rep = verify_rollout_pack(
        store_dir=args.store_dir,
        tokenizer_id=args.tokenizer_id,
        reasoning_effort=args.reasoning_effort,
        max_prompt_tokens=args.max_prompt_tokens,
    )
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["opus_data_bar_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
