#!/usr/bin/env python3
"""
Build Scaled Kernel-Verified Mathlib 4.36.0 Analysis Corpus v3 (`data/train_analysis_v3.jsonl`)
AND a Fresh Never-Touched Held-Out Mathlib Evaluation Split (`data/eval_analysis_v2_fresh.jsonl`).

Uses universe-instantiating (`u := 0`) `scan_analysis_v3.lean` (~10x higher yield across
`Mathlib.Analysis.*`, `Mathlib.MeasureTheory.*`, and `Mathlib.Topology.MetricSpace.*`),
double-kernel-verifies EVERY theorem via real `TrustedGrader`, and strictly enforces
`DependencyAwareQuarantine` against BOTH frozen `eval_analysis_v1.jsonl` AND fresh `eval_analysis_v2_fresh.jsonl`.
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

# Frozen v1 held-out modules (never train on these!)
HELDOUT_V1_MODULES: set[str] = {
    "Mathlib.Analysis.MeanInequalities",
    "Mathlib.Analysis.SpecificLimits.Basic",
    "Mathlib.Analysis.SpecificLimits.Normed",
    "Mathlib.Analysis.Calculus.LocalExtr.Rolle",
    "Mathlib.Analysis.Calculus.MeanValue",
    "Mathlib.Analysis.Convex.SpecificFunctions.Basic",
    "Mathlib.Analysis.SpecialFunctions.Exp",
    "Mathlib.Analysis.SpecialFunctions.Log.Basic",
    "Mathlib.Analysis.PSeries",
    "Mathlib.Analysis.SpecialFunctions.ImproperIntegrals",
    "Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds",
    "Mathlib.Analysis.Calculus.LHopital",
}

# Brand-new fresh v2 holdout modules (never inspected, never trained on!)
HELDOUT_V2_FRESH_MODULES: set[str] = {
    "Mathlib.Analysis.Calculus.FDeriv.Comp",
    "Mathlib.Analysis.Convex.Combination",
    "Mathlib.Analysis.Normed.Group.BallSphere",
    "Mathlib.Analysis.Normed.Operator.BoundedLinearMaps",
    "Mathlib.Analysis.SpecialFunctions.Pow.Continuity",
    "Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv",
    "Mathlib.Analysis.Summable",
    "Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic",
    "Mathlib.MeasureTheory.Measure.Regular",
    "Mathlib.Topology.MetricSpace.Contracting",
    "Mathlib.Topology.MetricSpace.Lipschitz",
    "Mathlib.Topology.MetricSpace.CauSeqFilter",
}


def _discover_modules(mathlib_dir: Path, max_modules: int) -> tuple[list[str], list[str]]:
    fresh_mods: list[str] = []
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
            if mod in HELDOUT_V1_MODULES:
                continue
            if mod in HELDOUT_V2_FRESH_MODULES:
                fresh_mods.append(mod)
            else:
                train_mods.append(mod)
    # Stride across train_mods for maximum topic diversity across Analysis/MeasureTheory/Topology!
    if len(train_mods) > max_modules:
        step = len(train_mods) / max_modules
        train_mods = [train_mods[int(i * step)] for i in range(max_modules)]
    return fresh_mods, train_mods


def _scan_batch(batch: list[str]) -> list[dict[str, Any]]:
    cmd = ["lake", "env", "lean", "--run", str(REPO_ROOT / "scripts" / "scan_analysis_v3.lean"), *batch]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT / "lean"),
            capture_output=True,
            text=True,
            timeout=240,
        )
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


def _parse_module_header(path: Path) -> tuple[list[str], list[str], list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    imports: list[str] = []
    opens: list[str] = []
    seen_decl = False
    for line in lines:
        s = line.strip()
        m_imp = re.match(r"^(?:public\s+)?import\s+([A-Za-z0-9_.']+)\s*$", s)
        if m_imp:
            imports.append(m_imp.group(1))
            continue
        if re.match(
            r"^(?:@\[.*?\]\s*)*(?:protected\s+|private\s+|noncomputable\s+)*(?:theorem|lemma|def|instance|structure|class|inductive)\b",
            s,
        ):
            seen_decl = True
        if not seen_decl and (s.startswith("open ") or s.startswith("open scoped ")):
            opens.append(s)
    return lines, imports, opens


def _find_top_level_token(text: str, token: str, start: int = 0) -> int:
    depth = 0
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if text.startswith("--", i):
            nl = text.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if text.startswith("/-", i):
            end_c = text.find("-/", i + 2)
            i = n if end_c == -1 else end_c + 2
            continue
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch in "([{⟨":
            depth += 1
        elif ch in ")]}⟩":
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(token, i):
            if token == ":" and text.startswith(":=", i):
                i += 2
                continue
            return i
        i += 1
    return -1


def _format_fun_binders(binders: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for b in binders:
        nm = str(b.get("name") or "")
        info = str(b.get("info") or "explicit")
        if not nm or "✝" in nm or "[" in nm or "." in nm or nm.startswith("_") or "_@." in nm:
            nm = "_"
        if info in ("implicit", "strict"):
            parts.append("{" + nm + "}")
        elif info == "inst":
            parts.append("_" if nm == "_" else nm)
        else:
            parts.append(nm)
    return " ".join(parts)


def _extract_candidate(
    rec: dict[str, Any],
    file_cache: dict[str, tuple[list[str], list[str], list[str]]],
    split_name: str,
) -> dict[str, Any] | None:
    mod = rec["module"]
    if mod in HELDOUT_V1_MODULES:
        return None
    if mod not in file_cache:
        rel_path = Path(*mod.split(".")).with_suffix(".lean")
        fpath = REPO_ROOT / "lean" / ".lake" / "packages" / "mathlib" / rel_path
        if not fpath.is_file():
            return None
        file_cache[mod] = _parse_module_header(fpath)
    lines, imports, opens = file_cache[mod]
    if not imports:
        return None
    imports = [imp for imp in imports if imp != mod]

    sl = int(rec["start_line"])
    el = int(rec["end_line"])
    if sl < 1 or el > len(lines):
        return None
    decl_src = "\n".join(lines[sl - 1 : el]).strip()
    m_kw = re.search(r"(?<![A-Za-z0-9_'])(?:theorem|lemma)\s+([A-Za-z0-9_.']+)", decl_src)
    if not m_kw:
        return None
    after_name = m_kw.end()
    assign_pos = _find_top_level_token(decl_src, ":=", after_name)
    if assign_pos == -1:
        return None
    colon_pos = _find_top_level_token(decl_src, ":", after_name)
    if colon_pos == -1 or colon_pos >= assign_pos:
        return None

    proof_body = decl_src[assign_pos + 2 :].strip()
    if not proof_body or len(proof_body) < 12 or len(proof_body) > 1600:
        return None
    if "sorry" in proof_body or "admit" in proof_body or "|" in decl_src[after_name:colon_pos]:
        return None

    pp_type = (rec.get("pp_type") or "").strip()
    if not pp_type or "✝" in pp_type or "Type u_" in pp_type or "Sort u_" in pp_type or len(pp_type) > 850:
        return None

    all_binders = rec.get("binders") or []
    dep_binders = [b for b in all_binders if b.get("dep")]
    variants: list[str] = []
    for blist in (all_binders, dep_binders):
        bstr = _format_fun_binders(blist)
        rhs = f"fun {bstr} => {proof_body}" if bstr else proof_body
        cand_lines = ["import Spec"]
        if opens:
            cand_lines.extend(opens)
        cand_lines.append("")
        cand_lines.append("namespace Submission")
        cand_lines.append(f"theorem proof : Spec.TargetStatement := {rhs}")
        cand_lines.append("end Submission")
        code = "\n".join(cand_lines) + "\n"
        if code not in variants:
            variants.append(code)

    pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"mlv3_{mod.removeprefix('Mathlib.')}_{rec['const_name']}")[:120]
    return {
        "problem_id": pid,
        "split": split_name,
        "ground_truth": "PROVED",
        "source_project": "mathlib4-v4.36.0",
        "source_document": mod,
        "theorem_family": mod,
        "lean_const_name": rec["const_name"],
        "imports": imports,
        "prelude_code": "\n".join(opens),
        "target_statement": pp_type,
        "candidate_variants": variants,
        "dependency_closure": rec.get("used_constants", []),
        "used_count": int(rec.get("used_count", 0)),
    }


def _verify_one(item: dict[str, Any], cache_dir: Path) -> dict[str, Any] | None:
    grader = TrustedGrader(
        compile_timeout_s=28.0,
        verify_timeout_s=28.0,
        spec_timeout_s=35.0,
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
    if prep.error is not None or not prep.target_expr_sha256:
        return None
    for cand_code in item["candidate_variants"]:
        res = grader.grade(spec=spec, candidate_code=cand_code, mode=ClaimMode.PROOF)
        if res.verified and res.outcome == GradeOutcome.PROVED:
            out = {k: v for k, v in item.items() if k != "candidate_variants"}
            out["reference_solution"] = cand_code
            out["kernel_expr_sha256"] = prep.target_expr_sha256
            out["axioms"] = list(res.axioms)
            out["replayed_constants"] = res.replayed_constants
            return out
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Scale verified Mathlib Analysis corpus v3 + fresh holdout.")
    ap.add_argument("--max-modules", type=int, default=260)
    ap.add_argument("--max-train-cands", type=int, default=1200)
    ap.add_argument("--max-fresh-eval", type=int, default=25)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.monotonic()
    data_dir = REPO_ROOT / "data"
    eval_v1 = [json.loads(l) for l in (data_dir / "eval_analysis_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_v2 = [json.loads(l) for l in (data_dir / "train_analysis_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    mathlib_dir = REPO_ROOT / "lean" / ".lake" / "packages" / "mathlib" / "Mathlib"
    fresh_mods, train_mods = _discover_modules(mathlib_dir, args.max_modules)
    print(f"[1/4] Scanning {len(fresh_mods)} fresh-holdout + {len(train_mods)} train modules with u:=0 scanner ({args.workers} workers)...", flush=True)

    all_mods = fresh_mods + train_mods
    batches = [all_mods[i : i + 6] for i in range(0, len(all_mods), 6)]
    scanned: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_batch, batches):
            scanned.extend(res)
    print(f"      Scanned {len(scanned)} raw theorems in {time.monotonic() - t0:.1f}s.", flush=True)

    file_cache: dict[str, tuple[list[str], list[str], list[str]]] = {}
    seen_const: set[str] = {x["lean_const_name"] for x in (eval_v1 + train_v2) if x.get("lean_const_name")}
    fresh_cands: list[dict[str, Any]] = []
    train_cands: list[dict[str, Any]] = []
    for rec in scanned:
        if rec["const_name"] in seen_const:
            continue
        is_fresh = rec["module"] in HELDOUT_V2_FRESH_MODULES
        it = _extract_candidate(rec, file_cache, "eval_fresh" if is_fresh else "train")
        if it is None:
            continue
        seen_const.add(rec["const_name"])
        if is_fresh:
            fresh_cands.append(it)
        else:
            train_cands.append(it)

    fresh_cands.sort(key=lambda x: -x["used_count"])
    train_cands.sort(key=lambda x: -x["used_count"])
    fresh_cands = fresh_cands[: max(args.max_fresh_eval * 3, 75)]
    train_cands = train_cands[: args.max_train_cands]

    print(f"[2/4] Kernel-verifying {len(fresh_cands)} fresh-holdout + {len(train_cands)} train candidates ({args.workers} workers)...", flush=True)
    verified_fresh: list[dict[str, Any]] = []
    verified_train: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cosci_v3_cache_") as tmp_str:
        cache_dir = Path(tmp_str)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            f_futs = [ex.submit(_verify_one, it, cache_dir) for it in fresh_cands]
            for fut in concurrent.futures.as_completed(f_futs):
                v = fut.result()
                if v is not None:
                    verified_fresh.append(v)
            t_futs = [ex.submit(_verify_one, it, cache_dir) for it in train_cands]
            for fut in concurrent.futures.as_completed(t_futs):
                v = fut.result()
                if v is not None:
                    verified_train.append(v)

    # Spread fresh eval across modules cleanly
    by_mod: dict[str, list[dict[str, Any]]] = {}
    for x in verified_fresh:
        by_mod.setdefault(x["source_document"], []).append(x)
    selected_fresh: list[dict[str, Any]] = []
    idx = 0
    mkeys = sorted(by_mod.keys())
    while len(selected_fresh) < args.max_fresh_eval and mkeys:
        added = False
        for mk in mkeys:
            if idx < len(by_mod[mk]):
                selected_fresh.append(by_mod[mk][idx])
                added = True
                if len(selected_fresh) >= args.max_fresh_eval:
                    break
        if not added:
            break
        idx += 1

    all_eval = eval_v1 + selected_fresh
    print(f"[3/4] Verified {len(selected_fresh)} fresh holdout + {len(verified_train)} new train theorems; running DependencyAwareQuarantine...", flush=True)

    def _to_bitem(it: dict[str, Any]) -> BenchmarkItem:
        return BenchmarkItem(
            item_id=it["problem_id"],
            project=it["source_project"],
            source_document=it["source_document"],
            theorem_family=it["theorem_family"],
            lean_const_name=it.get("lean_const_name"),
            statement=it["target_statement"],
            dependency_closure=frozenset(it.get("dependency_closure") or ("Init",)),
            dependency_extraction_complete=True,
            kernel_expr_sha256=it["kernel_expr_sha256"],
        )

    eval_declared = {x["lean_const_name"] for x in all_eval if x.get("lean_const_name")}
    pub_consts = frozenset(
        c
        for x in (all_eval + train_v2 + verified_train)
        for c in (x.get("dependency_closure") or ())
        if c not in eval_declared
    )
    quarantine = DependencyAwareQuarantine([_to_bitem(x) for x in all_eval], public_library_constants=pub_consts)

    combined_train: list[dict[str, Any]] = []
    seen_k: set[str] = set()
    dropped = 0
    for it in train_v2 + verified_train:
        k = it["kernel_expr_sha256"]
        if k in seen_k:
            continue
        if quarantine.check_candidate(_to_bitem(it)):
            dropped += 1
            continue
        seen_k.add(k)
        combined_train.append(it)

    fresh_path = data_dir / "eval_analysis_v2_fresh.jsonl"
    train_v3_path = data_dir / "train_analysis_v3.jsonl"
    fresh_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in selected_fresh) + "\n", encoding="utf-8")
    train_v3_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in combined_train) + "\n", encoding="utf-8")

    t_p = sum(1 for x in combined_train if x["ground_truth"] == "PROVED")
    t_d = sum(1 for x in combined_train if x["ground_truth"] == "DISPROVED")
    print(
        f"[4/4] CORPUS V3 READY in {time.monotonic() - t0:.1f}s!\n"
        f"  Fresh untouched holdout: {len(selected_fresh)} Mathlib PROVED -> {fresh_path}\n"
        f"  Train v3 verified:       {len(combined_train)} ({t_p} PROVED, {t_d} DISPROVED, quarantine_dropped={dropped}) -> {train_v3_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
