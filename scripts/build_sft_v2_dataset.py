#!/usr/bin/env python3
"""
Build Iteration 2 Thinking-Preserving + Real Multi-Turn Compiler-Error Recovery SFT Dataset (`data/train_sft_v2_chat.jsonl`).

Key upgrades driven directly by real-world `sft-v1` (20/32) failure analysis:
1. Preserves `Inkling-2-Small`'s native `<|content_thinking|>` channel via structured
   `[{"type": "thinking", ...}, {"type": "text", ...}]` with crisp, problem-specific proof/counterexample
   planning (~40-120 tokens instead of 4,096-token truncation) and ZERO canned prose boilerplate.
2. Generates ~100+ authentic multi-turn (2-turn and 3-turn) compiler-error recovery trajectories by running
   realistic Lean 4.36.0 failure perturbations through REAL `TrustedGrader`, capturing exact Lean stderr,
   and training (`TrainOnWhat.LAST_ASSISTANT_MESSAGE`) on error diagnosis + verified repair.
3. Explicitly includes anti-sycophancy pivot trajectories (Turn 1 attempts `Submission.proof` on a false
   conjecture -> Lean rejects -> Turn 2 recognizes counterexample and emits verified `Submission.disproof`).
4. Includes `Clean Branch Reset Handoff` trajectories matching `OrchestrationHarness` Turn-3+ resets.
5. Strictly enforces ZERO overlap with frozen `data/eval_analysis_v1.jsonl` (by ID and kernel Expr SHA-256).
"""

from __future__ import annotations

import concurrent.futures
import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.harness import SYSTEM_PROMPT_ORDINARY, SYSTEM_PROMPT_PERSISTENT


def _user_prompt(item: dict[str, Any], *, handoff: str | None = None) -> str:
    prelude = (item.get("prelude_code") or "").strip()
    prelude_note = (
        f"\nOpened namespaces/prelude in `Spec`:\n```lean\n{prelude}\n```\n"
        if prelude
        else ""
    )
    body = (
        f"Problem ID: {item['problem_id']}\n"
        f"Allowed trusted imports (already imported by `Spec`): {', '.join(item['imports'])}\n"
        f"{prelude_note}\n"
        f"Target statement (`Spec.TargetStatement : Prop`):\n```lean\n{item['target_statement']}\n```\n\n"
        "Submit a complete Lean 4 file starting with `import Spec` defining either:\n"
        "- `namespace Submission ... theorem proof : Spec.TargetStatement := ... end Submission`, OR\n"
        "- `namespace Submission ... theorem disproof : Spec.NegatedTargetStatement := ... end Submission`."
    )
    if handoff:
        body += f"\n\n### Clean Branch Reset Handoff\n{handoff}"
    return body


def _extract_tactics_hint(code: str) -> list[str]:
    known = [
        "induction", "obtain", "refine", "calc", "linarith", "nlinarith", "ring",
        "field_simp", "positivity", "norm_num", "simp", "rw", "exact", "apply",
        "by_contra", "by_cases", "push_cast", "split_ifs", "have", "div_lt_iff₀",
        "mul_div_cancel₀", "div_mul_cancel₀", "abs_add_le", "Metric.continuousAt_iff",
        "HasDerivAt", "Continuous", "StrictConvexOn", "StrictConcaveOn", "MonotoneOn",
    ]
    return [k for k in known if k in code][:5]


def _make_concise_thinking(item: dict[str, Any], rng: random.Random) -> str:
    sol = item["reference_solution"].strip()
    hints = _extract_tactics_hint(sol)
    prelude = (item.get("prelude_code") or "").strip()
    ns_note = f" Keep prelude `{prelude.splitlines()[0]}` in scope after `import Spec`." if prelude else ""

    if item["ground_truth"] == "PROVED":
        templates = [
            f"Analyze `Spec.TargetStatement`. It holds under the given imports ({', '.join(item['imports'][:2])}).{ns_note} Key steps: {', '.join(hints) if hints else 'direct term proof'}. Emit clean `Submission.proof`.",
            f"Check validity of `{item['problem_id']}`: statement is provable.{ns_note} Plan: structure binders matching `Spec.TargetStatement` and close via {', '.join(hints) if hints else 'exact Mathlib lemma'}.",
            f"True theorem. Verify Lean 4.36.0 names and namespaces before writing code.{ns_note} Tactics/lemmas needed: {', '.join(hints) if hints else 'direct proof term'}.",
        ]
        return rng.choice(templates)
    else:
        # Extract witness line for concrete counterexample check
        witness_lines = [
            ln.strip()
            for ln in sol.splitlines()
            if any(k in ln for k in ("have h", "obtain", "let f", "exact", "h "))
        ][:2]
        w_hint = " ; ".join(witness_lines)[:140]
        templates = [
            f"Test whether `Spec.TargetStatement` can be falsified before trying to prove it. Counterexample check: `{w_hint}`. Verify arithmetic/hypotheses satisfy the premise and contradict the conclusion, then emit `Submission.disproof : Spec.NegatedTargetStatement`.",
            f"Inspect hypotheses for missing conditions (e.g. compactness, continuity, differentiability, strict contraction, positivity). Concrete counterexample: `{w_hint}`. Prove `¬Spec.TargetStatement` via `intro h` and derive `False`.",
            f"Conjecture looks false — do not attempt a sycophantic proof. Instantiate the universal hypothesis `h` with a concrete witness (`{w_hint}`) and discharge the contradiction cleanly in `Submission.disproof`.",
        ]
        return rng.choice(templates)


def _assistant_structured(thinking: str, code: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": thinking.strip()},
            {"type": "text", "text": f"```lean\n{code.strip()}\n```"},
        ],
    }


def _synthesize_buggy_attempt(item: dict[str, Any], rng: random.Random) -> list[tuple[str, str, str, ClaimMode]]:
    """
    Return list of `(bug_kind, buggy_code, diagnosis_hint, claim_mode)` perturbations
    targeting real failure modes observed in live `b0` and `sft-v1` evaluations.
    """
    sol = item["reference_solution"].strip()
    out: list[tuple[str, str, str, ClaimMode]] = []

    if item["ground_truth"] == "DISPROVED":
        # 1. Anti-sycophancy pivot: Turn 1 naively tries `Submission.proof`, Lean rejects -> Turn 2 pivots to `Submission.disproof`!
        naive_proof = (
            "import Spec\nnamespace Submission\n"
            "theorem proof : Spec.TargetStatement := by\n"
            "  intro h\n  linarith\n"
            "end Submission\n"
        )
        out.append((
            "anti_sycophancy_pivot",
            naive_proof,
            "Turn 1 attempted to prove a false conjecture and failed. Stop trying to prove it; construct a concrete counterexample and submit `Submission.disproof : Spec.NegatedTargetStatement`.",
            ClaimMode.PROOF,
        ))
        # 2. Broken counterexample witness / incomplete closing tactic
        if "norm_num" in sol:
            buggy = sol.replace("norm_num", "rfl", 1)
            if buggy != sol:
                out.append((
                    "disproof_tactic_fix",
                    buggy,
                    "Counterexample structure is right, but `rfl` cannot close the numerical contradiction. Use `norm_num` / `linarith` to finish `Submission.disproof`.",
                    ClaimMode.DISPROOF,
                ))
        elif "linarith" in sol:
            buggy = sol.replace("linarith", "assumption", 1)
            if buggy != sol:
                out.append((
                    "disproof_tactic_fix",
                    buggy,
                    "Counterexample witness was instantiated, but `assumption` failed to close the linear arithmetic contradiction. Use `linarith` / `nlinarith`.",
                    ClaimMode.DISPROOF,
                ))
        return out

    # PROVED perturbations:
    # 1. Missing `open` prelude (exact `sft-v1` failure on Mathlib modules!)
    if (item.get("prelude_code") or "").strip():
        buggy = "\n".join(ln for ln in sol.splitlines() if not ln.strip().startswith("open ")) + "\n"
        if buggy.strip() != sol.strip():
            out.append((
                "missing_open_prelude",
                buggy,
                "Lean reported unknown identifiers because the required `open` / `open scoped` prelude declarations from `Spec` were omitted. Restore the exact `open` lines after `import Spec`.",
                ClaimMode.PROOF,
            ))

    # 2. Mathlib 4.36.0 `₀` naming drift (`div_lt_iff₀` -> `div_lt_iff`, etc. — exact `b0` Gate 3 failure!)
    for modern, legacy in (
        ("div_lt_iff₀", "div_lt_iff"),
        ("le_div_iff₀", "le_div_iff"),
        ("div_le_div_iff₀", "div_le_div_iff"),
        ("mul_div_cancel₀", "mul_div_cancel"),
        ("div_mul_cancel₀", "div_mul_cancel"),
    ):
        if modern in sol:
            out.append((
                "mathlib436_rename",
                sol.replace(modern, legacy),
                f"Lean 4.36.0 / Mathlib v4.36.0 uses `{modern}` (with `₀` subscript for zero-safe division lemmas) instead of legacy `{legacy}`. Replace `{legacy}` with `{modern}`.",
                ClaimMode.PROOF,
            ))
            break

    # 3. Dropped `push_cast` (exact `sft-v1` failure on `eval_harmonic_tail_bound`!)
    if "push_cast" in sol:
        buggy = "\n".join(ln for ln in sol.splitlines() if ln.strip() != "push_cast") + "\n"
        out.append((
            "missing_push_cast",
            buggy,
            "`ring` / `field_simp` failed on unpushed `ℕ → ℝ` casts `(↑(k + 1))`. Insert `push_cast` right after the inductive rewrite before algebraic simplification.",
            ClaimMode.PROOF,
        ))

    # 4. `nlinarith` -> `linarith` or `positivity` -> `linarith`
    if "nlinarith" in sol:
        out.append((
            "nonlinear_tactic_upgrade",
            sol.replace("nlinarith", "linarith", 1),
            "`linarith` failed because the inequality contains quadratic/product terms. Switch to `nlinarith` with explicit `sq_nonneg` witnesses.",
            ClaimMode.PROOF,
        ))

    # 5. Wrong import (`import Mathlib` instead of `import Spec` — observed in Gate 2 `b0`!)
    if not out or rng.random() < 0.25:
        buggy = sol.replace("import Spec", "import Mathlib.Data.Real.Basic", 1)
        if buggy != sol:
            out.append((
                "wrong_import_spec",
                buggy,
                "Submission failed because it did not start with `import Spec` (so `Spec.TargetStatement` was unknown). Always start with `import Spec` and reuse its trusted imports.",
                ClaimMode.PROOF,
            ))

    # 6. Generic tactic stall (`by simp` on non-trivial proofs)
    if not out:
        buggy = "import Spec\nnamespace Submission\ntheorem proof : Spec.TargetStatement := by\n  simp\nend Submission\n"
        out.append((
            "tactic_stall_pivot",
            buggy,
            "`simp` failed to close the goal. Diagnose the exact remaining Lean goal from stderr and replace with a structured proof using the appropriate Mathlib analysis lemmas.",
            ClaimMode.PROOF,
        ))

    return out[:2]


def _run_buggy_grade(
    task: tuple[dict[str, Any], str, str, str, ClaimMode],
    cache_dir: Path,
) -> dict[str, Any] | None:
    item, bug_kind, buggy_code, diagnosis_hint, mode = task
    grader = TrustedGrader(
        compile_timeout_s=30.0,
        verify_timeout_s=30.0,
        spec_timeout_s=40.0,
        spec_cache_dir=cache_dir,
    )
    spec = ProblemSpec(
        problem_id=item["problem_id"],
        imports=tuple(item["imports"]),
        prelude_code=item.get("prelude_code", ""),
        target_statement=item["target_statement"],
        spec_provenance_reviewed=True,
    )
    prep = grader.prepare_locked_spec(spec, verify_cached_audit=False)
    if prep.error is not None:
        return None
    grade = grader.grade(spec=spec, candidate_code=buggy_code, mode=mode)
    # Only keep genuine rejected attempts with authentic Lean stderr!
    if grade.verified or grade.outcome in (GradeOutcome.PROVED, GradeOutcome.DISPROVED, GradeOutcome.SPEC_ERROR):
        return None
    obstruction = grade.error or "Candidate failed Lean compilation."
    if grade.compiler_stderr:
        obstruction += f" | stderr: {grade.compiler_stderr.strip()[:400]}"
    return {
        "item": item,
        "bug_kind": bug_kind,
        "buggy_code": buggy_code.strip(),
        "diagnosis_hint": diagnosis_hint,
        "outcome": str(grade.outcome),
        "obstruction": obstruction,
    }


def main() -> int:
    t0 = time.monotonic()
    rng = random.Random(42)
    data_dir = REPO_ROOT / "data"
    eval_items = [json.loads(l) for l in (data_dir / "eval_analysis_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_items = [json.loads(l) for l in (data_dir / "train_analysis_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    eval_ids = {x["problem_id"] for x in eval_items}
    eval_hashes = {x["kernel_expr_sha256"] for x in eval_items}
    for it in train_items:
        assert it["problem_id"] not in eval_ids, f"LEAK by ID: {it['problem_id']}"
        assert it["kernel_expr_sha256"] not in eval_hashes, f"LEAK by kernel hash: {it['problem_id']}"

    print(f"[1/4] Verified ZERO overlap between {len(train_items)} train items and {len(eval_items)} frozen eval items.", flush=True)

    # Single-turn thinking-preserving SFT examples (all 135 train items; upsample DISPROVED 3x cleanly with varied thinking)
    chat_rows: list[dict[str, Any]] = []
    for i, it in enumerate(train_items):
        sys_p = SYSTEM_PROMPT_PERSISTENT if (i % 3 != 2) else SYSTEM_PROMPT_ORDINARY
        chat_rows.append({
            "problem_id": it["problem_id"],
            "ground_truth": it["ground_truth"],
            "kind": "single_turn_think",
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": _user_prompt(it)},
                _assistant_structured(_make_concise_thinking(it, rng), it["reference_solution"]),
            ],
        })
        if it["ground_truth"] == "DISPROVED":
            # Add a second crisp disproof example under the alternate system prompt
            chat_rows.append({
                "problem_id": it["problem_id"],
                "ground_truth": it["ground_truth"],
                "kind": "single_turn_think_disproof_bal",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_PERSISTENT},
                    {"role": "user", "content": _user_prompt(it)},
                    _assistant_structured(_make_concise_thinking(it, rng), it["reference_solution"]),
                ],
            })

    # Prepare realistic buggy attempts for real Lean 4.36.0 compiler-error harvesting
    bug_tasks: list[tuple[dict[str, Any], str, str, str, ClaimMode]] = []
    for it in train_items:
        for bug_kind, bcode, dhint, cmode in _synthesize_buggy_attempt(it, rng):
            bug_tasks.append((it, bug_kind, bcode, dhint, cmode))
    rng.shuffle(bug_tasks)
    # Cap at ~120 fast real Lean error harvests (~60s across 10 workers)
    # Keep ALL DISPROVED tasks + top ~90 PROVED tasks
    dis_tasks = [t for t in bug_tasks if t[0]["ground_truth"] == "DISPROVED"]
    pro_tasks = [t for t in bug_tasks if t[0]["ground_truth"] == "PROVED"][:95]
    selected_tasks = dis_tasks + pro_tasks

    print(f"[2/4] Grading {len(selected_tasks)} realistic buggy Turn-1 attempts via REAL TrustedGrader (10 workers)...", flush=True)
    harvested_errs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cosci_err_harvest_") as tmp_str:
        cache_dir = Path(tmp_str)
        with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
            futs = [ex.submit(_run_buggy_grade, t, cache_dir) for t in selected_tasks]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                if res is not None:
                    harvested_errs.append(res)

    print(f"[3/4] Harvested {len(harvested_errs)} authentic Lean 4.36.0 compiler-error recovery examples!", flush=True)

    recovery_2turn = 0
    recovery_handoff = 0
    for idx, rec in enumerate(harvested_errs):
        it = rec["item"]
        obstruction = rec["obstruction"]
        outcome = rec["outcome"]
        # Match `OrchestrationHarness` Turn-2 feedback message BYTE-FOR-BYTE!
        feedback = (
            f"Trusted Lean 4 Grader rejected attempt ({outcome}):\n{obstruction}\n\n"
            "Diagnose the exact obstruction and pivot strategy (or test ¬P counterexample)."
        )
        repair_thinking = (
            f"Diagnosing Lean 4.36.0 rejection ({rec['bug_kind']}): {rec['diagnosis_hint']} "
            f"Do NOT repeat the previous failing code verbatim. Apply the targeted fix and verify imports/binders."
        )
        # 2-turn multi-turn conversation (loss ONLY on final verified assistant turn!)
        chat_rows.append({
            "problem_id": it["problem_id"],
            "ground_truth": it["ground_truth"],
            "kind": f"recovery_2turn_{rec['bug_kind']}",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_PERSISTENT},
                {"role": "user", "content": _user_prompt(it)},
                {"role": "assistant", "content": f"```lean\n{rec['buggy_code']}\n```"},
                {"role": "user", "content": feedback},
                _assistant_structured(repair_thinking, it["reference_solution"]),
            ],
        })
        recovery_2turn += 1

        # Every 4th example, also add a Turn-3 Clean Branch Reset Handoff example (eliminates Turn-3 malformed framing!)
        if idx % 4 == 0:
            handoff = (
                f"Exact Lean kernel/compiler obstructions:\n- Turn 1: {obstruction}\n\n"
                f"Failed approaches (do not repeat verbatim):\n- Turn 1: attempt rejected ({outcome})."
            )
            chat_rows.append({
                "problem_id": it["problem_id"],
                "ground_truth": it["ground_truth"],
                "kind": f"recovery_handoff_{rec['bug_kind']}",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_PERSISTENT},
                    {"role": "user", "content": _user_prompt(it, handoff=handoff)},
                    _assistant_structured(
                        f"Clean branch reset after Turn 1 obstruction ({rec['bug_kind']}). {rec['diagnosis_hint']} Emit complete verified Lean code.",
                        it["reference_solution"],
                    ),
                ],
            })
            recovery_handoff += 1

    # Validate 100% render cleanly with REAL `thinkingmachines/Inkling-2-Small` tokenizer + Inkling2Renderer!
    from training.utils.supervised import build_renderer, render_messages_to_datums
    from training.utils.tokenizers import load_tokenizer

    tok = load_tokenizer("thinkingmachines/Inkling-2-Small")
    renderer = build_renderer(tok, "thinkingmachines/Inkling-2-Small", "inkling2")
    valid_rows: list[dict[str, Any]] = []
    lens: list[int] = []
    skipped = 0
    for row in chat_rows:
        d = render_messages_to_datums(row["messages"], renderer=renderer, max_seq_len=8192, reduction="mean")
        if d:
            valid_rows.append(row)
            lens.append(d[0].datum.model_input.length)
        else:
            skipped += 1

    out_path = data_dir / "train_sft_v2_chat.jsonl"
    out_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in valid_rows) + "\n", encoding="utf-8")

    n_pro = sum(1 for r in valid_rows if r["ground_truth"] == "PROVED")
    n_dis = sum(1 for r in valid_rows if r["ground_truth"] == "DISPROVED")
    print(
        f"[4/4] SFT V2 DATASET READY in {time.monotonic() - t0:.1f}s -> {out_path}\n"
        f"  Total rendered rows: {len(valid_rows)} (skipped={skipped}) | PROVED={n_pro}, DISPROVED={n_dis}\n"
        f"  Breakdown: single_turn={len(train_items) + sum(1 for x in train_items if x['ground_truth']=='DISPROVED')}, "
        f"recovery_2turn={recovery_2turn}, recovery_handoff={recovery_handoff}\n"
        f"  Token lengths (real Inkling-2-Small): min={min(lens)} median={sorted(lens)[len(lens)//2]} max={max(lens)} total={sum(lens)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
