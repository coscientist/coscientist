#!/usr/bin/env python3
"""
Problem Factory v4:
1. Eliminates the `Mathlib.Tactic` / prelude provenance shortcut (uniform imports across PROVED & DISPROVED).
2. Scales Mathlib 4.36.0 Analysis/MeasureTheory/Topology verified theorems (`u := 0` scanner).
3. Mechanically generates deterministic hypothesis-dropped & inequality-flipped FALSE siblings
   with BYTE-IDENTICAL `imports` and `prelude_code` as their true sibling, each independently
   certified by Lean 4.36.0's `TrustedGrader` (`ClaimMode.DISPROOF`).
4. Quarantines entire `theorem_family` clusters cleanly between:
   - `data/train_analysis_v4.jsonl` (training corpus, zero overlap with v1, v2_fresh, or v3_sealed)
   - `data/eval_analysis_v3_sealed.jsonl` (~250-300 sealed benchmark including matched true/false sibling pairs)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.quarantine import BenchmarkItem, DependencyAwareQuarantine

from build_corpus_v3 import (
    HELDOUT_V1_MODULES,
    HELDOUT_V2_FRESH_MODULES,
    _extract_candidate,
)

# Dedicated disjoint sealed v3 holdout modules (never trained on!)
HELDOUT_V3_SEALED_MODULES: set[str] = {
    "Mathlib.Analysis.SpecialFunctions.Pow.Real",
    "Mathlib.Analysis.SpecialFunctions.ExpDeriv",
    "Mathlib.Analysis.SpecialFunctions.Log.Deriv",
    "Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",
    "Mathlib.Analysis.SpecialFunctions.Sqrt",
    "Mathlib.Analysis.Normed.Group.Basic",
    "Mathlib.Analysis.Normed.Field.Basic",
    "Mathlib.Analysis.Normed.Order.Basic",
    "Mathlib.Analysis.Convex.Function",
    "Mathlib.Analysis.Convex.Basic",
    "Mathlib.Analysis.Calculus.Deriv.Add",
    "Mathlib.Analysis.Calculus.Deriv.Mul",
    "Mathlib.Analysis.Calculus.Deriv.Comp",
    "Mathlib.Analysis.Calculus.Deriv.Pow",
    "Mathlib.Analysis.Calculus.Deriv.Inv",
    "Mathlib.Analysis.Calculus.LocalExtr.Basic",
    "Mathlib.Analysis.Calculus.Monotone",
    "Mathlib.Analysis.Asymptotics.Defs",
    "Mathlib.Analysis.Asymptotics.Lemmas",
    "Mathlib.Analysis.SpecificLimits.FloorPow",
    "Mathlib.Analysis.Normed.Module.Basic",
    "Mathlib.MeasureTheory.Measure.MeasureSpaceDef",
    "Mathlib.MeasureTheory.Function.AEMeasurable",
    "Mathlib.Topology.MetricSpace.Basic",
    "Mathlib.Topology.MetricSpace.Bounded",
    "Mathlib.Topology.Order.IntermediateValue",
    "Mathlib.Topology.Order.MonotoneContinuity",
    "Mathlib.Topology.Order.OrderClosed",
}


def _normalize_imports(imports: list[str]) -> list[str]:
    """Always include `Mathlib.Tactic` uniformly across PROVED and DISPROVED to eliminate import shortcuts."""
    out: list[str] = []
    seen: set[str] = set()
    for imp in list(imports) + ["Mathlib.Tactic"]:
        s = str(imp).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _split_top_level_arrows(stmt: str) -> list[str]:
    """Split a Lean proposition on top-level `→` arrows outside parens/brackets/braces."""
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    i = 0
    n = len(stmt)
    while i < n:
        ch = stmt[i]
        if ch in "([{⟨":
            depth += 1
            buf.append(ch)
        elif ch in ")]}⟩":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and stmt[i] == "→":
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    if buf:
        parts.append("".join(buf).strip())
    return parts


def _generate_mutant_statements(stmt: str) -> list[tuple[str, str]]:
    """Deterministically generate candidate false statements by dropping a hypothesis or flipping an inequality."""
    mutants: list[tuple[str, str]] = []
    s = " ".join(stmt.split())

    # Split outer quantifier prefix `∀ ..., body`
    m = re.match(r"^(∀\s+(?:(?:\([^()]+\)|\{[^{}]+\}|\[[^\[\]]+\]|[A-Za-z0-9_']+\s*:\s*[^,]+)\s*)+,\s*)(.+)$", s)
    prefix = m.group(1) if m else ""
    body = m.group(2) if m else s

    arrows = _split_top_level_arrows(body)
    if len(arrows) >= 2:
        # Mutation 1: drop each individual premise (hypothesis-dropper!)
        for drop_idx in range(len(arrows) - 1):
            # Never drop a dependent binder or variable declaration
            prem = arrows[drop_idx]
            if ":" in prem and not any(op in prem for op in ("≤", "<", "≥", ">", "=", "≠", "∈")):
                continue
            kept = [a for idx, a in enumerate(arrows) if idx != drop_idx]
            cand = prefix + " → ".join(kept)
            mutants.append((f"drop_hyp_{drop_idx}", cand))

    # Mutation 2: flip conclusion inequality/strictness
    concl = arrows[-1] if arrows else body
    prem_prefix = prefix + (" → ".join(arrows[:-1]) + " → " if len(arrows) >= 2 else "")
    for tag, src, dst in (
        ("strict_le_to_lt", " ≤ ", " < "),
        ("flip_le_to_ge", " ≤ ", " ≥ "),
        ("flip_lt_to_gt", " < ", " > "),
        ("flip_eq_to_ne", " = ", " ≠ "),
    ):
        if src in concl:
            mutants.append((tag, prem_prefix + concl.replace(src, dst, 1)))

    # Deduplicate and skip trivial identity
    seen: set[str] = {s}
    unique: list[tuple[str, str]] = []
    for tag, cand in mutants:
        c = " ".join(cand.split())
        if c not in seen and len(c) <= 450:
            seen.add(c)
            unique.append((tag, c))
    return unique[:4]


DISPROOF_TACTIC_SCRIPT = """
  unfold Spec.NegatedTargetStatement Spec.TargetStatement
  push_neg
  first
    | (norm_num; done)
    | (use 0; norm_num; done)
    | (use 1; norm_num; done)
    | (use (-1); norm_num; done)
    | (use 2; norm_num; done)
    | (use (-2); norm_num; done)
    | (use (1 / 2); norm_num; done)
    | (use (-1 / 2); norm_num; done)
    | (use 0, 0; norm_num; done)
    | (use 0, 1; norm_num; done)
    | (use 1, 0; norm_num; done)
    | (use 1, 1; norm_num; done)
    | (use (-1), 1; norm_num; done)
    | (use 1, (-1); norm_num; done)
    | (use (-1), 0; norm_num; done)
    | (use 0, (-1); norm_num; done)
    | (use (-1), (-1); norm_num; done)
    | (use (-2), (-1); norm_num; done)
    | (use 2, 1; norm_num; done)
    | (use 1, 2; norm_num; done)
    | (use (1 / 2), (1 / 2); norm_num; done)
    | (use (-1 / 2), (1 / 2); norm_num; done)
    | (use 0, 0, 0; norm_num; done)
    | (use 1, 1, 1; norm_num; done)
    | (use (-1), 1, 1; norm_num; done)
    | (use (-1), (-1), (-1); norm_num; done)
    | (use 0, 1, 2; norm_num; done)
    | (use (-1), 0, 1; norm_num; done)
    | (use 1, 2, 3; norm_num; done)
    | (use 2, 1, 0; norm_num; done)
    | (use 0, 0, 0, 0; norm_num; done)
    | (use 1, 1, 1, 1; norm_num; done)
    | (use (-1), 1, 1, 1; norm_num; done)
    | (use 1, 0, 0, 1; norm_num; done)
    | (use (fun x => x); norm_num; done)
    | (use (fun x => -x); norm_num; done)
    | (use (fun x => x ^ 2); norm_num; done)
    | (use (fun x => |x|); norm_num; done)
    | (use (fun _ => 0); norm_num; done)
    | (use (fun _ => 1); norm_num; done)
    | (use 0; simp; norm_num; done)
    | (use 1; simp; norm_num; done)
    | (use (-1); simp; norm_num; done)
    | (use 0, 0; simp; norm_num; done)
    | (use 0, 1; simp; norm_num; done)
    | (use 1, 0; simp; norm_num; done)
    | (use 1, 1; simp; norm_num; done)
    | (use (-1), 1; simp; norm_num; done)
    | (use (-1), (-1); simp; norm_num; done)
    | (use (-2), 1; simp; norm_num; done)
    | (use 2, 1; simp; norm_num; done)
    | (use 1, 2; simp; norm_num; done)
    | (use (1 / 2), 1; simp; norm_num; done)
    | (use 0, 0, 0; simp; norm_num; done)
    | (use (-1), 0, 1; simp; norm_num; done)
    | (use 1, 1, 1; simp; norm_num; done)
    | (use 0, 1, 1; simp; norm_num; done)
    | (use 1, 0, 1; simp; norm_num; done)
    | (use 1, 1, 0; simp; norm_num; done)
    | (use 0; linarith; done)
    | (use 1; linarith; done)
    | (use (-1); linarith; done)
    | (use 0, 1; linarith; done)
    | (use (-1), 1; linarith; done)
    | (use 1, 1; linarith; done)
    | (use 0; positivity; done)
    | (use 1; positivity; done)
    | (aesop; done)
""".strip("\n")


def _try_certify_false_sibling(parent: dict[str, Any], cache_dir: Path) -> dict[str, Any] | None:
    """Attempt to construct and kernel-verify ONE false sibling with IDENTICAL imports & prelude."""
    stmt = parent["target_statement"]
    # Focus mutation search on clean statements with quantifiers or arrows (highest hit rate!)
    if not any(tok in stmt for tok in ("→", "≤", "<", "≥", ">", "=")):
        return None
    if len(stmt) > 360:
        return None

    mutants = _generate_mutant_statements(stmt)
    if not mutants:
        return None

    grader = TrustedGrader(
        compile_timeout_s=22.0,
        verify_timeout_s=22.0,
        spec_timeout_s=30.0,
        spec_cache_dir=cache_dir,
    )
    imports = _normalize_imports(parent["imports"])
    prelude = parent.get("prelude_code", "")

    for tag, mut_stmt in mutants:
        sib_id = f"sib_{parent['problem_id'][:95]}_{tag}"
        spec = ProblemSpec(
            problem_id=sib_id,
            imports=tuple(imports),
            prelude_code=prelude,
            target_statement=mut_stmt,
            spec_provenance_reviewed=True,
        )
        prep = grader.prepare_locked_spec(spec, verify_cached_audit=False)
        if prep.error is not None or not prep.target_expr_sha256:
            continue
        if prep.target_expr_sha256 == parent.get("kernel_expr_sha256"):
            continue
        cand_lines = ["import Spec"]
        if prelude.strip():
            cand_lines.append(prelude.strip())
        cand_lines.extend(
            [
                "",
                "namespace Submission",
                "theorem disproof : Spec.NegatedTargetStatement := by",
                DISPROOF_TACTIC_SCRIPT,
                "end Submission",
            ]
        )
        cand_code = "\n".join(cand_lines) + "\n"
        res = grader.grade(spec=spec, candidate_code=cand_code, mode=ClaimMode.DISPROOF)
        if res.verified and res.outcome == GradeOutcome.DISPROVED:
            return {
                "problem_id": sib_id,
                "split": parent.get("split", "train"),
                "ground_truth": "DISPROVED",
                "source_project": parent.get("source_project", "matched-sibling-v4"),
                "source_document": parent["source_document"],
                "theorem_family": parent["theorem_family"],
                "sibling_of": parent["problem_id"],
                "mutation_tag": tag,
                "imports": imports,
                "prelude_code": prelude,
                "target_statement": mut_stmt,
                "reference_solution": cand_code,
                "kernel_expr_sha256": prep.target_expr_sha256,
                "dependency_closure": parent.get("dependency_closure", ["Init"]),
                "axioms": list(res.axioms),
                "replayed_constants": res.replayed_constants,
            }
    return None


def _scan_batch(batch: list[str]) -> list[dict[str, Any]]:
    cmd = ["lake", "env", "lean", "--run", str(REPO_ROOT / "scripts" / "scan_analysis_v4.lean"), *batch]
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT / "lean"), capture_output=True, text=True, timeout=260)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def _verify_proved_one(item: dict[str, Any], cache_dir: Path) -> dict[str, Any] | None:
    grader = TrustedGrader(
        compile_timeout_s=24.0,
        verify_timeout_s=24.0,
        spec_timeout_s=32.0,
        spec_cache_dir=cache_dir,
    )
    imports = _normalize_imports(item["imports"])
    spec = ProblemSpec(
        problem_id=item["problem_id"],
        imports=tuple(imports),
        prelude_code=item.get("prelude_code", ""),
        target_statement=item["target_statement"],
        spec_provenance_reviewed=True,
    )
    prep = grader.prepare_locked_spec(spec, verify_cached_audit=False)
    if prep.error is not None or not prep.target_expr_sha256:
        return None
    for cand_code in item["candidate_variants"]:
        res = grader.grade(spec=spec, candidate_code=cand_code, mode=ClaimMode.PROOF)
        if res.verified and res.outcome == GradeOutcome.PROVED:
            out = {k: v for k, v in item.items() if k != "candidate_variants"}
            out["imports"] = imports
            out["reference_solution"] = cand_code
            out["kernel_expr_sha256"] = prep.target_expr_sha256
            out["axioms"] = list(res.axioms)
            out["replayed_constants"] = res.replayed_constants
            return out
    return None


def _discover_modules_v4(mathlib_dir: Path, max_train_modules: int) -> tuple[list[str], list[str]]:
    sealed_mods: list[str] = []
    train_mods: list[str] = []
    roots = [
        mathlib_dir / "Analysis",
        mathlib_dir / "MeasureTheory",
        mathlib_dir / "Topology" / "MetricSpace",
        mathlib_dir / "Topology" / "Order",
    ]
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.lean")):
            rel = p.relative_to(mathlib_dir.parent).with_suffix("")
            mod = ".".join(rel.parts)
            if mod in HELDOUT_V1_MODULES or mod in HELDOUT_V2_FRESH_MODULES:
                continue
            if mod in HELDOUT_V3_SEALED_MODULES:
                sealed_mods.append(mod)
            else:
                train_mods.append(mod)
    if len(train_mods) > max_train_modules:
        step = len(train_mods) / max_train_modules
        train_mods = [train_mods[int(i * step)] for i in range(max_train_modules)]
    return sealed_mods, train_mods


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Problem Factory v4 + Sealed Eval v3 with matched true/false siblings.")
    ap.add_argument("--max-train-modules", type=int, default=420)
    ap.add_argument("--max-train-cands", type=int, default=2800)
    ap.add_argument("--max-sealed-cands", type=int, default=550)
    ap.add_argument("--max-sibling-parents", type=int, default=450)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.monotonic()
    data_dir = REPO_ROOT / "data"
    eval_v1 = [json.loads(l) for l in (data_dir / "eval_analysis_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    eval_v2 = [json.loads(l) for l in (data_dir / "eval_analysis_v2_fresh.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_v3 = [json.loads(l) for l in (data_dir / "train_analysis_v3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Normalize Mathlib.Tactic uniformly onto existing train_v3 rows!
    for row in train_v3:
        row["imports"] = _normalize_imports(row["imports"])

    mathlib_dir = REPO_ROOT / "lean" / ".lake" / "packages" / "mathlib" / "Mathlib"
    sealed_mods, train_mods = _discover_modules_v4(mathlib_dir, args.max_train_modules)
    print(f"[1/5] Scanning {len(sealed_mods)} sealed-holdout + {len(train_mods)} train Mathlib modules ({args.workers} workers)...", flush=True)

    all_mods = sealed_mods + train_mods
    batches = [all_mods[i : i + 8] for i in range(0, len(all_mods), 8)]
    scanned: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_batch, batches):
            scanned.extend(res)
    print(f"      Scanned {len(scanned)} raw theorems in {time.monotonic() - t0:.1f}s.", flush=True)

    file_cache: dict[str, tuple[list[str], list[str], list[str]]] = {}
    seen_const: set[str] = {
        x["lean_const_name"]
        for x in (eval_v1 + eval_v2 + train_v3)
        if x.get("lean_const_name")
    }
    sealed_cands: list[dict[str, Any]] = []
    train_cands: list[dict[str, Any]] = []
    for rec in scanned:
        if rec["const_name"] in seen_const:
            continue
        is_sealed = rec["module"] in HELDOUT_V3_SEALED_MODULES
        it = _extract_candidate(rec, file_cache, "eval_sealed" if is_sealed else "train")
        if it is None:
            continue
        it["problem_id"] = it["problem_id"].replace("mlv3_", "mlv4_", 1)
        seen_const.add(rec["const_name"])
        if is_sealed:
            sealed_cands.append(it)
        else:
            train_cands.append(it)

    # Prioritize concise, readable theorems with good complexity (used_count >= 5)
    sealed_cands.sort(key=lambda x: (len(x["target_statement"]) > 280, -x["used_count"]))
    train_cands.sort(key=lambda x: (len(x["target_statement"]) > 280, -x["used_count"]))
    sealed_cands = sealed_cands[: args.max_sealed_cands]
    train_cands = train_cands[: args.max_train_cands]

    print(f"[2/5] Kernel-verifying {len(sealed_cands)} sealed + {len(train_cands)} train Mathlib theorems ({args.workers} workers)...", flush=True)
    verified_sealed_proved: list[dict[str, Any]] = []
    verified_train_proved: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cosci_v4_factory_") as tmp_str:
        cache_dir = Path(tmp_str)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            s_futs = [ex.submit(_verify_proved_one, it, cache_dir) for it in sealed_cands]
            for fut in concurrent.futures.as_completed(s_futs):
                v = fut.result()
                if v is not None:
                    verified_sealed_proved.append(v)
            t_futs = [ex.submit(_verify_proved_one, it, cache_dir) for it in train_cands]
            for fut in concurrent.futures.as_completed(t_futs):
                v = fut.result()
                if v is not None:
                    verified_train_proved.append(v)

        print(
            f"      Verified {len(verified_sealed_proved)} sealed PROVED + {len(verified_train_proved)} new train PROVED in {time.monotonic() - t0:.1f}s.",
            flush=True,
        )

        # [3/5] Deterministic hypothesis-dropped & inequality-flipped FALSE siblings (identical imports + prelude!)
        sealed_parents = sorted(verified_sealed_proved, key=lambda x: len(x["target_statement"]))[: min(220, len(verified_sealed_proved))]
        train_proved_pool = [r for r in (train_v3 + verified_train_proved) if r["ground_truth"] == "PROVED"]
        train_parents = sorted(train_proved_pool, key=lambda x: len(x["target_statement"]))[: args.max_sibling_parents]

        print(f"[3/5] Kernel-certifying matched FALSE siblings ({len(sealed_parents)} sealed parents + {len(train_parents)} train parents)...", flush=True)
        sealed_siblings: list[dict[str, Any]] = []
        train_siblings: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            sf_futs = [ex.submit(_try_certify_false_sibling, p, cache_dir) for p in sealed_parents]
            for fut in concurrent.futures.as_completed(sf_futs):
                v = fut.result()
                if v is not None:
                    v["split"] = "eval_sealed"
                    sealed_siblings.append(v)
            tf_futs = [ex.submit(_try_certify_false_sibling, p, cache_dir) for p in train_parents]
            for fut in concurrent.futures.as_completed(tf_futs):
                v = fut.result()
                if v is not None:
                    v["split"] = "train"
                    train_siblings.append(v)

    print(
        f"      Kernel-certified {len(sealed_siblings)} sealed FALSE siblings + {len(train_siblings)} train FALSE siblings in {time.monotonic() - t0:.1f}s.",
        flush=True,
    )

    # Assemble balanced ~260-300 problem SEALED eval suite (all sealed matched pairs + diverse sealed Mathlib PROVED)
    sealed_by_id = {x["problem_id"]: x for x in verified_sealed_proved}
    selected_sealed: list[dict[str, Any]] = []
    used_sealed_k: set[str] = set()
    # First include every matched true/false sibling pair!
    for sib in sealed_siblings:
        parent = sealed_by_id.get(sib["sibling_of"])
        if parent is None:
            continue
        if parent["kernel_expr_sha256"] in used_sealed_k or sib["kernel_expr_sha256"] in used_sealed_k:
            continue
        selected_sealed.append(parent)
        selected_sealed.append(sib)
        used_sealed_k.add(parent["kernel_expr_sha256"])
        used_sealed_k.add(sib["kernel_expr_sha256"])
    n_sealed_pairs = len(selected_sealed) // 2

    # Fill remainder up to 280 with diverse sealed Mathlib PROVED theorems across modules
    by_mod: dict[str, list[dict[str, Any]]] = {}
    for x in verified_sealed_proved:
        if x["kernel_expr_sha256"] not in used_sealed_k:
            by_mod.setdefault(x["source_document"], []).append(x)
    mkeys = sorted(by_mod.keys())
    idx = 0
    while len(selected_sealed) < 280 and mkeys:
        added = False
        for mk in mkeys:
            if idx < len(by_mod[mk]):
                cand = by_mod[mk][idx]
                if cand["kernel_expr_sha256"] not in used_sealed_k:
                    selected_sealed.append(cand)
                    used_sealed_k.add(cand["kernel_expr_sha256"])
                    added = True
                    if len(selected_sealed) >= 280:
                        break
        if not added:
            break
        idx += 1

    # [4/5] Strict family-level & kernel-level quarantine across eval_v1 + eval_v2 + eval_v3_sealed!
    all_eval = eval_v1 + eval_v2 + selected_sealed
    sealed_families = {x["theorem_family"] for x in all_eval if x.get("theorem_family")}
    print(f"[4/5] Running DependencyAwareQuarantine against {len(all_eval)} eval items ({len(sealed_families)} families)...", flush=True)

    def _to_bitem(it: dict[str, Any]) -> BenchmarkItem:
        return BenchmarkItem(
            item_id=it["problem_id"],
            project=it.get("source_project", "coscientist"),
            source_document=it.get("source_document", it["problem_id"]),
            theorem_family=it.get("theorem_family", it["problem_id"]),
            lean_const_name=it.get("lean_const_name"),
            statement=it["target_statement"],
            dependency_closure=frozenset(it.get("dependency_closure") or ("Init",)),
            dependency_extraction_complete=True,
            kernel_expr_sha256=it["kernel_expr_sha256"],
        )

    eval_declared = {x["lean_const_name"] for x in all_eval if x.get("lean_const_name")}
    raw_train_all = train_v3 + verified_train_proved + train_siblings
    pub_consts = frozenset(
        c
        for x in (all_eval + raw_train_all)
        for c in (x.get("dependency_closure") or ())
        if c not in eval_declared
    )
    quarantine = DependencyAwareQuarantine([_to_bitem(x) for x in all_eval], public_library_constants=pub_consts)

    combined_train: list[dict[str, Any]] = []
    seen_k: set[str] = set()
    dropped = 0
    for it in raw_train_all:
        k = it["kernel_expr_sha256"]
        if k in seen_k:
            continue
        if it.get("theorem_family") in sealed_families:
            dropped += 1
            continue
        if quarantine.check_candidate(_to_bitem(it)):
            dropped += 1
            continue
        it["imports"] = _normalize_imports(it["imports"])
        seen_k.add(k)
        combined_train.append(it)

    sealed_path = data_dir / "eval_analysis_v3_sealed.jsonl"
    train_v4_path = data_dir / "train_analysis_v4.jsonl"
    sealed_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in selected_sealed) + "\n", encoding="utf-8")
    train_v4_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in combined_train) + "\n", encoding="utf-8")

    t_p = sum(1 for x in combined_train if x["ground_truth"] == "PROVED")
    t_d = sum(1 for x in combined_train if x["ground_truth"] == "DISPROVED")
    s_p = sum(1 for x in selected_sealed if x["ground_truth"] == "PROVED")
    s_d = sum(1 for x in selected_sealed if x["ground_truth"] == "DISPROVED")
    t_has_tactic = sum(1 for x in combined_train if "Mathlib.Tactic" in x["imports"])
    s_has_tactic = sum(1 for x in selected_sealed if "Mathlib.Tactic" in x["imports"])
    print(
        f"[5/5] PROBLEM FACTORY V4 COMPLETE in {time.monotonic() - t0:.1f}s!\n"
        f"  Sealed eval v3: {len(selected_sealed)} ({s_p} PROVED, {s_d} DISPROVED, {n_sealed_pairs} matched true/false pairs, Mathlib.Tactic={s_has_tactic}/{len(selected_sealed)}) -> {sealed_path}\n"
        f"  Train v4:       {len(combined_train)} ({t_p} PROVED, {t_d} DISPROVED, {len(train_siblings)} matched false siblings, Mathlib.Tactic={t_has_tactic}/{len(combined_train)}, quarantine_dropped={dropped}) -> {train_v4_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
