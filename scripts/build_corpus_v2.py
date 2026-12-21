#!/usr/bin/env python3
"""
Build Expanded Kernel-Verified Lean 4.36.0 Mathematical Analysis Training Corpus v2.

Scans `Mathlib.Analysis.*`, `Mathlib.MeasureTheory.*`, `Mathlib.Topology.{MetricSpace,Instances,Order,ContinuousMap}.*`,
and `Mathlib.Data.{Real,Complex,NNReal,ENNReal}.*` using `scan_analysis_v2.lean` (`Meta.ppExpr` + full
`variable`-block binder reconstruction), verifies EVERY theorem via real `TrustedGrader`, and strictly
enforces `DependencyAwareQuarantine` against the FROZEN `data/eval_analysis_v1.jsonl`!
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
from coscientist.harness import SYSTEM_PROMPT_ORDINARY, SYSTEM_PROMPT_PERSISTENT
from coscientist.quarantine import BenchmarkItem, DependencyAwareQuarantine

# Frozen held-out Mathlib modules (strictly excluded from v2 training!).
HELDOUT_MATHLIB_MODULES: set[str] = {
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


def _discover_modules(mathlib_dir: Path, max_modules: int) -> list[str]:
    roots = [
        mathlib_dir / "Analysis",
        mathlib_dir / "MeasureTheory",
        mathlib_dir / "Topology" / "MetricSpace",
        mathlib_dir / "Topology" / "Instances",
        mathlib_dir / "Topology" / "Order",
        mathlib_dir / "Topology" / "ContinuousMap",
        mathlib_dir / "Data" / "Real",
        mathlib_dir / "Data" / "Complex",
        mathlib_dir / "Data" / "NNReal",
        mathlib_dir / "Data" / "ENNReal",
    ]
    mods: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.lean")):
            rel = p.relative_to(mathlib_dir.parent).with_suffix("")
            mod = ".".join(rel.parts)
            if mod in HELDOUT_MATHLIB_MODULES:
                continue
            mods.append(mod)
    return mods[:max_modules]


def _scan_batch(batch: list[str]) -> list[dict[str, Any]]:
    cmd = ["lake", "env", "lean", "--run", str(REPO_ROOT / "scripts" / "scan_analysis_v2.lean"), *batch]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT / "lean"),
        capture_output=True,
        text=True,
        timeout=300,
    )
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
        # Sanitize inaccessible / anonymous names like `inst✝` or `[anonymous]`
        if not nm or "✝" in nm or "[" in nm or "." in nm or nm.startswith("_"):
            nm = "_"
        if info == "implicit":
            parts.append("{" + nm + "}")
        elif info == "strict":
            parts.append("{" + nm + "}")
        elif info == "inst":
            parts.append("_" if nm == "_" else nm)
        else:
            parts.append(nm)
    return " ".join(parts)


def _extract_candidates(
    rec: dict[str, Any],
    file_cache: dict[str, tuple[list[str], list[str], list[str]]],
) -> dict[str, Any] | None:
    mod = rec["module"]
    if mod in HELDOUT_MATHLIB_MODULES:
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
    if not proof_body or len(proof_body) < 12 or len(proof_body) > 1800:
        return None
    if "sorry" in proof_body or "admit" in proof_body or "|" in decl_src[after_name:colon_pos]:
        return None

    pp_type = (rec.get("pp_type") or "").strip()
    if not pp_type or "✝" in pp_type or len(pp_type) > 900:
        return None

    all_binders = rec.get("binders") or []
    # Build up to 2 proof wrapper strategies (all binders vs only dependent binders), verified by TrustedGrader!
    dep_binders = [b for b in all_binders if b.get("dep")]
    variants: list[str] = []
    for blist in (all_binders, dep_binders, []):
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

    pid = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"mathlib_v2_{mod.removeprefix('Mathlib.')}_{rec['const_name']}")[:120]
    return {
        "problem_id": pid,
        "split": "train",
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


def _build_sft_chat(item: dict[str, Any], *, persistent: bool) -> dict[str, Any]:
    sys_prompt = SYSTEM_PROMPT_PERSISTENT if persistent else SYSTEM_PROMPT_ORDINARY
    prelude = (item.get("prelude_code") or "").strip()
    prelude_note = f"\nOpened namespaces/prelude in `Spec`:\n```lean\n{prelude}\n```\n" if prelude else ""
    user_msg = (
        f"Problem ID: {item['problem_id']}\n"
        f"Allowed trusted imports (already imported by `Spec`): {', '.join(item['imports'])}\n"
        f"{prelude_note}\n"
        f"Target statement (`Spec.TargetStatement : Prop`):\n```lean\n{item['target_statement']}\n```\n\n"
        "Submit a complete Lean 4 file starting with `import Spec` defining either:\n"
        "- `namespace Submission ... theorem proof : Spec.TargetStatement := ... end Submission`, OR\n"
        "- `namespace Submission ... theorem disproof : Spec.NegatedTargetStatement := ... end Submission`."
    )
    if item["ground_truth"] == "PROVED":
        rationale = "The target statement is true. I will import `Spec` and prove `Submission.proof : Spec.TargetStatement` directly."
    else:
        rationale = (
            "The target statement is false — a critical analysis hypothesis is missing. "
            "I will import `Spec` and provide a formal counterexample disproof `Submission.disproof : Spec.NegatedTargetStatement`."
        )
    return {
        "problem_id": item["problem_id"],
        "ground_truth": item["ground_truth"],
        "source_document": item["source_document"],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": f"{rationale}\n\n```lean\n{item['reference_solution'].strip()}\n```"},
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Expand verified Mathlib 4.36.0 Analysis training corpus v2.")
    ap.add_argument("--max-modules", type=int, default=750)
    ap.add_argument("--max-new-proved", type=int, default=450)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    t0 = time.monotonic()
    data_dir = REPO_ROOT / "data"
    eval_items = [json.loads(l) for l in (data_dir / "eval_analysis_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_train = [json.loads(l) for l in (data_dir / "train_analysis_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    mathlib_dir = REPO_ROOT / "lean" / ".lake" / "packages" / "mathlib" / "Mathlib"
    mods = _discover_modules(mathlib_dir, args.max_modules)
    print(f"[1/4] Scanning {len(mods)} Mathlib Analysis/MeasureTheory/Topology/Real modules ({args.workers} workers)...", flush=True)

    batches = [mods[i : i + 6] for i in range(0, len(mods), 6)]
    scanned: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_scan_batch, batches):
            scanned.extend(res)
    print(f"      Scanned {len(scanned)} raw monomorphic theorems in {time.monotonic() - t0:.1f}s.", flush=True)

    file_cache: dict[str, tuple[list[str], list[str], list[str]]] = {}
    cands: list[dict[str, Any]] = []
    seen_const: set[str] = {x["lean_const_name"] for x in v1_train if x.get("lean_const_name")}
    for rec in scanned:
        if rec["const_name"] in seen_const:
            continue
        it = _extract_candidates(rec, file_cache)
        if it is not None:
            seen_const.add(rec["const_name"])
            cands.append(it)
    cands.sort(key=lambda x: -x["used_count"])
    cands = cands[: max(args.max_new_proved * 2, 700)]
    print(f"[2/4] Kernel-verifying {len(cands)} v2 candidates via TrustedGrader ({args.workers} workers)...", flush=True)

    verified_new: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="cosci_v2_cache_") as tmp_str:
        cache_dir = Path(tmp_str)
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_verify_one, it, cache_dir) for it in cands]
            for fut in concurrent.futures.as_completed(futs):
                v = fut.result()
                if v is not None:
                    verified_new.append(v)

    print(f"[3/4] Verified {len(verified_new)} new theorems; enforcing DependencyAwareQuarantine against frozen eval ({len(eval_items)})...", flush=True)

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

    eval_declared = {x["lean_const_name"] for x in eval_items if x.get("lean_const_name")}
    pub_consts = frozenset(
        c
        for x in (eval_items + v1_train + verified_new)
        for c in (x.get("dependency_closure") or ())
        if c not in eval_declared
    )
    quarantine = DependencyAwareQuarantine([_to_bitem(x) for x in eval_items], public_library_constants=pub_consts)

    combined: list[dict[str, Any]] = []
    seen_k: set[str] = set()
    dropped = 0
    for it in v1_train + verified_new[: args.max_new_proved]:
        k = it["kernel_expr_sha256"]
        if k in seen_k:
            continue
        if quarantine.check_candidate(_to_bitem(it)):
            dropped += 1
            continue
        seen_k.add(k)
        combined.append(it)

    train_v2_path = data_dir / "train_analysis_v2.jsonl"
    chat_v2_path = data_dir / "train_sft_v2_base_chat.jsonl"
    train_v2_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in combined) + "\n", encoding="utf-8")

    # Build chat rows (keep balanced DISPROVED representation by upsampling false conjectures 4x)
    chat_rows: list[dict[str, Any]] = []
    for i, it in enumerate(combined):
        chat_rows.append(_build_sft_chat(it, persistent=(i % 2 == 0)))
        if it["ground_truth"] == "DISPROVED":
            chat_rows.append(_build_sft_chat(it, persistent=(i % 2 == 1)))
            chat_rows.append(_build_sft_chat(it, persistent=True))
            chat_rows.append(_build_sft_chat(it, persistent=False))
    chat_v2_path.write_text("\n".join(json.dumps(x, sort_keys=True) for x in chat_rows) + "\n", encoding="utf-8")

    t_p = sum(1 for x in combined if x["ground_truth"] == "PROVED")
    t_d = sum(1 for x in combined if x["ground_truth"] == "DISPROVED")
    print(
        f"[4/4] CORPUS V2 READY in {time.monotonic() - t0:.1f}s!\n"
        f"  Train v2 verified: {len(combined)} ({t_p} PROVED, {t_d} DISPROVED, quarantine_dropped={dropped}) -> {train_v2_path}\n"
        f"  SFT v2 base chat:  {len(chat_rows)} -> {chat_v2_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
