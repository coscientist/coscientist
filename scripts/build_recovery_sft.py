#!/usr/bin/env python3
"""
Convert harvested multi-turn Lean 4.36.0 rollout trajectories (strictly from disjoint
TRAINING problems — never held-out eval!) into multi-turn error-recovery SFT chat JSONL.

Because `Inkling2Renderer` uses `TrainOnWhat.LAST_ASSISTANT_MESSAGE`, loss is computed
strictly on the final kernel-verified proof/disproof turn while conditioning on the real
prior failed attempt(s) and exact Lean 4.36.0 compiler diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.harness import SYSTEM_PROMPT_PERSISTENT, opaque_problem_id


def _initial_user_msg(row: dict[str, Any]) -> str:
    prelude = (row.get("prelude_code") or "").strip()
    prelude_note = (
        f"\nOpened namespaces/prelude in `Spec`:\n```lean\n{prelude}\n```\n"
        if prelude
        else ""
    )
    return (
        f"Problem ID: {opaque_problem_id(row['problem_id'])}\n"
        f"Allowed trusted imports (already imported by `Spec`): {', '.join(row['imports'])}\n"
        f"{prelude_note}\n"
        f"Target statement (`Spec.TargetStatement : Prop`):\n```lean\n{row['target_statement']}\n```\n\n"
        "Submit a complete Lean 4 file starting with `import Spec` defining either:\n"
        "- `namespace Submission ... theorem proof : Spec.TargetStatement := ... end Submission`, OR\n"
        "- `namespace Submission ... theorem disproof : Spec.NegatedTargetStatement := ... end Submission`."
    )


def _trajectory_to_chat_messages(row: dict[str, Any]) -> list[dict[str, str]] | None:
    traces = row.get("turn_traces") or []
    if not traces:
        return None
    final_tr = traces[-1]
    if final_tr.get("grade_outcome") not in ("PROVED", "DISPROVED"):
        return None
    final_text = (final_tr.get("text") or "").strip()
    if not final_text:
        return None

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT_PERSISTENT},
        {"role": "user", "content": _initial_user_msg(row)},
    ]

    # Include up to the last 2 failed turns + their EXACT Lean 4.36.0 compiler feedback + lemma hints
    prior = traces[:-1][-2:]
    prior_codes: set[str] = set()
    for tr in prior:
        prior_text = (tr.get("text") or "").strip()
        if not prior_text:
            continue
        prior_codes.add(" ".join(prior_text.split()))
        messages.append({"role": "assistant", "content": prior_text})
        exact_feedback = (tr.get("feedback_message") or "").strip()
        if exact_feedback:
            user_feedback = exact_feedback
        else:
            outcome = tr.get("grade_outcome") or tr.get("extraction_status") or "REJECTED"
            err = (tr.get("grade_error") or "Submission rejected by Lean 4 grader.").strip()[:2000]
            user_feedback = (
                f"Trusted Lean 4 Grader rejected attempt ({outcome}):\n{err}\n\n"
                "Diagnose the exact obstruction and pivot strategy (or test ¬P counterexample)."
            )
        messages.append({"role": "user", "content": user_feedback})

    # Drop degenerate pseudo-recoveries where the final text repeats a failed turn verbatim.
    if prior and " ".join(final_text.split()) in prior_codes:
        return None

    messages.append({"role": "assistant", "content": final_text})
    return messages


def main() -> int:
    ap = argparse.ArgumentParser(description="Build multi-turn error-recovery SFT dataset from harvested rollouts.")
    ap.add_argument("--base-chat-jsonl", type=Path, default=None, help="Optional prior SFT chat JSONL to retain.")
    ap.add_argument("--harvest-jsonl", type=Path, nargs="+", required=True, help="Harvested solved rollout JSONL file(s).")
    ap.add_argument("--eval-jsonl", type=Path, required=True, help="Frozen held-out eval JSONL (enforced zero overlap!).")
    ap.add_argument("--out-jsonl", type=Path, required=True, help="Combined output SFT chat JSONL.")
    ap.add_argument("--recovery-upsample", type=int, default=2, help="Upsample factor for multi-turn compiler-error recoveries.")
    args = ap.parse_args()

    eval_ids = {
        json.loads(ln)["problem_id"]
        for ln in args.eval_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    base_rows = (
        [
            json.loads(ln)
            for ln in args.base_chat_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if args.base_chat_jsonl is not None
        else []
    )

    added_single = 0
    added_recovery = 0
    skipped_eval = 0
    new_rows: list[dict[str, Any]] = []

    for hpath in args.harvest_jsonl:
        for ln in hpath.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row["problem_id"] in eval_ids:
                skipped_eval += 1
                continue
            msgs = _trajectory_to_chat_messages(row)
            if msgs is None:
                continue
            is_recovery = len(msgs) > 3
            chat_rec = {
                "problem_id": row["problem_id"],
                "ground_truth": row["ground_truth"],
                "source_document": f"harvested_{'recovery' if is_recovery else 'self_solved'}",
                "messages": msgs,
            }
            if is_recovery:
                for _ in range(max(1, args.recovery_upsample)):
                    new_rows.append(chat_rec)
                added_recovery += 1
            else:
                new_rows.append(chat_rec)
                added_single += 1

    combined = base_rows + new_rows
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in combined) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {len(combined)} rows -> {args.out_jsonl} "
        f"(base={len(base_rows)}, new_recovery={added_recovery} x{args.recovery_upsample}, "
        f"new_single={added_single}, skipped_eval_overlap={skipped_eval})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
