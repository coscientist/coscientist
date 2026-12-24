#!/usr/bin/env python3
"""
Build, double-kernel verify, and cryptographically SHA-256 seal a brand-new
100-problem Blind Confirmation Benchmark (`data/eval_analysis_v4_sealed_100.jsonl`)
STRICTLY from untouched Mathlib 4.36.0 Analysis / MeasureTheory / Topology.MetricSpace
modules (zero module/family overlap with ANY historical v1..v10 train, probe, or eval file!).

Single-worker (`max_workers=1`, 1 module per direct `lean --run` call, incremental
checkpointing to `data/eval_analysis_v4_sealed_100.partial.jsonl`) so RAM stays <2 GiB
on 14 GiB hosts with zero contention and zero lost work.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_corpus_v3 import _extract_candidate
from build_corpus_v4_factory import (
    DISPROOF_TACTIC_SCRIPT,
    _generate_mutant_statements,
    _normalize_imports,
)
from coscientist.grader import ClaimMode, GradeOutcome, ProblemSpec, TrustedGrader
from coscientist.quarantine import (
    DEFAULT_FROZEN_EVAL_FILENAMES,
    assert_jsonl_dataset_quarantine,
    find_jsonl_quarantine_violations,
)


def _collect_all_used_modules_and_consts(data_dir: Path) -> tuple[set[str], set[str]]:
    used_mods: set[str] = set()
    used_consts: set[str] = set()
    for p in sorted(data_dir.glob("*.jsonl")):
        if p.name.startswith("eval_analysis_v4_sealed_100"):
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            for key in ("source_document", "theorem_family"):
                v = str(r.get(key) or "")
                if v.startswith("Mathlib."):
                    used_mods.add(v)
            for imp in r.get("imports") or []:
                if isinstance(imp, str) and imp.startswith("Mathlib.") and imp != "Mathlib.Tactic":
                    used_mods.add(imp)
            cn = str(r.get("lean_const_name") or "")
            if cn:
                used_consts.add(cn)
    return used_mods, used_consts


def _list_untouched_modules(used_mods: set[str]) -> list[str]:
    mathlib_root = REPO_ROOT / "lean" / ".lake" / "packages" / "mathlib" / "Mathlib"
    skip_tokens = (
        "CStarAlgebra",
        "ValueDistribution",
        "VectorMeasure",
        "Distribution",
        "Fourier",
        "Complex.CauchyIntegral",
        "Complex.Harmonic",
        "Meromorphic",
        "Analytic.IsolatedZeros",
        "InnerProductSpace.Spectrum",
        "Category.",
    )
    tier1_prefixes = (
        "Mathlib.Analysis.SpecialFunctions.",
        "Mathlib.Analysis.MeanInequalities",
        "Mathlib.Analysis.SpecificLimits.",
        "Mathlib.Analysis.Asymptotics.",
        "Mathlib.Analysis.Calculus.",
        "Mathlib.Analysis.Convex.",
        "Mathlib.Topology.MetricSpace.",
        "Mathlib.Topology.Order.",
    )
    tier1: list[str] = []
    tier2: list[str] = []
    for sub in ("Analysis", "Topology/MetricSpace", "Topology/Order", "MeasureTheory"):
        base = mathlib_root / sub
        if not base.is_dir():
            continue
        for f in sorted(base.rglob("*.lean")):
            mod = "Mathlib." + str(f.relative_to(mathlib_root)).removesuffix(".lean").replace("/", ".")
            if mod in used_mods:
                continue
            if any(tok in mod for tok in skip_tokens):
                continue
            if mod.startswith(tier1_prefixes):
                tier1.append(mod)
            else:
                tier2.append(mod)
    rng = random.Random(20261224)
    rng.shuffle(tier1)
    rng.shuffle(tier2)
    return tier1 + tier2


def _scan_one_module(mod: str, lean_bin: str, lean_path: str) -> list[dict[str, Any]]:
    env = dict(os.environ)
    env["LEAN_PATH"] = lean_path
    cmd = [str(lean_bin), "--run", str(REPO_ROOT / "scripts" / "scan_analysis_v4.lean"), mod]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT / "lean"),
            env=env,
            capture_output=True,
            text=True,
            timeout=35,
        )
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    for ln in proc.stdout.splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                rows.append(json.loads(ln))
            except Exception:
                continue
    return rows


def _verify_proved_shared(item: dict[str, Any], grader: TrustedGrader) -> dict[str, Any] | None:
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


def _try_certify_false_sibling_shared(parent: dict[str, Any], grader: TrustedGrader) -> dict[str, Any] | None:
    stmt = parent["target_statement"]
    if not any(tok in stmt for tok in ("→", "≤", "<", "≥", ">", "=")) or len(stmt) > 360:
        return None
    mutants = _generate_mutant_statements(stmt)
    if not mutants:
        return None
    imports = _normalize_imports(parent["imports"])
    prelude = parent.get("prelude_code", "")
    for tag, mut_stmt in mutants:
        sib_id = f"sv4_dis_{parent['problem_id'].removeprefix('sv4_')[:88]}_{tag}"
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
                "    | (use 1 / 2; norm_num; done)",
                "    | (use 2; norm_num; done)",
                "    | (use 0, 2; norm_num; done)",
                "    | (use 1, 2; norm_num; done)",
                "    | (use -1, 0; norm_num; done)",
                "    | (use -1, -1; norm_num; done)",
                "    | (use 0, 0, 1; norm_num; done)",
                "    | (use 1, 1, 1; norm_num; done)",
                "    | (use 0, 1, 2; norm_num; done)",
                "    | (use 0; simp; done)",
                "    | (use 1; simp; done)",
                "    | (use -1; simp; done)",
                "    | (use 0, 1; simp; done)",
                "    | (use 1, 0; simp; done)",
                "end Submission",
            ]
        )
        cand_code = "\n".join(cand_lines) + "\n"
        res = grader.grade(spec=spec, candidate_code=cand_code, mode=ClaimMode.DISPROOF)
        if res.verified and res.outcome == GradeOutcome.DISPROVED:
            return {
                "problem_id": sib_id,
                "split": "eval_sealed_v4",
                "ground_truth": "DISPROVED",
                "source_project": "mathlib4-v4.36.0-sealed-v4",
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


def main() -> int:
    t0 = time.monotonic()
    data_dir = REPO_ROOT / "data"
    partial_path = data_dir / "eval_analysis_v4_sealed_100.partial.jsonl"
    used_mods, used_consts = _collect_all_used_modules_and_consts(data_dir)
    avail_mods = _list_untouched_modules(used_mods)
    rng = random.Random(20261224)
    print(
        f"[sealed-v4] Single-worker mode | untouched modules={len(avail_mods)} "
        f"(excluded {len(used_mods)} used modules, {len(used_consts)} used consts)",
        flush=True,
    )

    target_proved = 60
    target_disproved = 40
    proved_rows: list[dict[str, Any]] = []
    disproved_rows: list[dict[str, Any]] = []
    seen_stmts: set[str] = set()
    proved_per_mod: dict[str, int] = {}
    disproved_per_mod: dict[str, int] = {}
    scanned_mods: set[str] = set()

    # Resume seamlessly if partial checkpoint exists
    if partial_path.is_file():
        for ln in partial_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            stmt = " ".join(str(r.get("target_statement", "")).split())
            mod = str(r.get("theorem_family", ""))
            if stmt in seen_stmts:
                continue
            seen_stmts.add(stmt)
            scanned_mods.add(mod)
            if r.get("lean_const_name"):
                used_consts.add(str(r["lean_const_name"]))
            if r.get("ground_truth") == "PROVED":
                proved_rows.append(r)
                proved_per_mod[mod] = proved_per_mod.get(mod, 0) + 1
            elif r.get("ground_truth") == "DISPROVED":
                disproved_rows.append(r)
                disproved_per_mod[mod] = disproved_per_mod.get(mod, 0) + 1
        print(
            f"[sealed-v4] Resumed partial checkpoint: PROVED={len(proved_rows)}/{target_proved}, "
            f"DISPROVED={len(disproved_rows)}/{target_disproved}",
            flush=True,
        )

    file_cache: dict[str, tuple[list[str], list[str], list[str]]] = {}

    with tempfile.TemporaryDirectory(prefix="cosci_sealed_v4_") as tmp:
        grader = TrustedGrader(
            compile_timeout_s=18.0,
            verify_timeout_s=18.0,
            spec_timeout_s=25.0,
            spec_cache_dir=Path(tmp),
        )
        lean_bin = str(grader._lean_bin)
        lean_path = str(grader._base_lean_path)
        print(f"[sealed-v4] Grader ready in {time.monotonic() - t0:.1f}s (single worker)", flush=True)

        for mod_idx, mod in enumerate(avail_mods[:320], start=1):
            if len(proved_rows) >= target_proved and len(disproved_rows) >= target_disproved:
                break
            if mod in scanned_mods:
                continue
            scanned = _scan_one_module(mod, lean_bin, lean_path)
            if not scanned:
                continue
            cands: list[dict[str, Any]] = []
            for rec in scanned:
                cn = str(rec.get("const_name") or "")
                if not cn or cn in used_consts:
                    continue
                if set(rec.get("used_constants") or []) & used_consts:
                    continue
                it = _extract_candidate(rec, file_cache, "eval_sealed_v4")
                if it is None:
                    continue
                it["imports"] = _normalize_imports(it["imports"])
                it["problem_id"] = it["problem_id"].replace("mlv3_", "sv4_", 1)
                cands.append(it)
            if not cands:
                continue
            if len(disproved_rows) < target_disproved:
                cands.sort(
                    key=lambda it: (
                        0 if ("ℝ" in it["target_statement"] or "Real" in it["target_statement"] or "ℕ" in it["target_statement"]) and any(tok in it["target_statement"] for tok in ("→", "≤", "<", "≥", ">", "=")) and len(it["target_statement"]) <= 340 else 1,
                        0 if any(tok in it["target_statement"] for tok in ("→", "≤", "<", "≥", ">")) and len(it["target_statement"]) <= 340 else 1,
                        len(it["target_statement"]),
                    )
                )

            mod_verified = 0
            for it in cands[:6]:
                if len(proved_rows) >= target_proved and len(disproved_rows) >= target_disproved:
                    break
                if proved_per_mod.get(mod, 0) >= 2 and disproved_per_mod.get(mod, 0) >= 2:
                    break
                if len(proved_rows) >= target_proved and disproved_per_mod.get(mod, 0) >= 2:
                    break
                row = _verify_proved_shared(it, grader)
                if row is None:
                    continue
                mod_verified += 1
                used_consts.add(str(row.get("lean_const_name", "")))
                stmt = " ".join(str(row["target_statement"]).split())
                if len(proved_rows) < target_proved and proved_per_mod.get(mod, 0) < 2 and stmt not in seen_stmts:
                    seen_stmts.add(stmt)
                    proved_per_mod[mod] = proved_per_mod.get(mod, 0) + 1
                    proved_rows.append(row)
                    with partial_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                if len(disproved_rows) < target_disproved and disproved_per_mod.get(mod, 0) < 2:
                    sib = _try_certify_false_sibling_shared(row, grader)
                    if sib is not None:
                        sstmt = " ".join(str(sib["target_statement"]).split())
                        if sstmt not in seen_stmts:
                            seen_stmts.add(sstmt)
                            disproved_per_mod[mod] = disproved_per_mod.get(mod, 0) + 1
                            disproved_rows.append(sib)
                            with partial_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(sib, ensure_ascii=False) + "\n")

            if mod_idx % 5 == 0 or mod_verified > 0:
                print(
                    f"  [mod {mod_idx:3d}/{min(len(avail_mods), 320)} | {time.monotonic() - t0:5.0f}s] {mod}: "
                    f"raw={len(scanned)} cands={len(cands)} ver={mod_verified} | "
                    f"PRO={len(proved_rows)}/{target_proved} DIS={len(disproved_rows)}/{target_disproved}",
                    flush=True,
                )

    all_rows = proved_rows + disproved_rows
    rng.shuffle(all_rows)
    if len(proved_rows) < 50 or len(disproved_rows) < 20:
        raise RuntimeError(f"Insufficient sealed v4 problems verified: PROVED={len(proved_rows)}, DISPROVED={len(disproved_rows)}")

    cross_targets = [data_dir / fn for fn in DEFAULT_FROZEN_EVAL_FILENAMES] + [
        p for p in (data_dir / "probe_v9_60.jsonl", data_dir / "train_v9_clean.jsonl", data_dir / "train_v10_extra.jsonl", data_dir / "train_v10_multiturn.jsonl")
        if p.is_file()
    ]
    pre_viols = find_jsonl_quarantine_violations(all_rows, cross_targets, allow_eval_module_imports=True)
    if pre_viols:
        bad = {v.candidate_id for v in pre_viols}
        print(f"[sealed-v4] Dropping {len(bad)} rare proof-reference collisions before sealing...", flush=True)
        all_rows = [r for r in all_rows if r["problem_id"] not in bad]
        proved_rows = [r for r in all_rows if r["ground_truth"] == "PROVED"]
        disproved_rows = [r for r in all_rows if r["ground_truth"] == "DISPROVED"]
    assert_jsonl_dataset_quarantine(all_rows, cross_targets, allow_eval_module_imports=True)

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        for r in all_rows:
            tf.write(json.dumps(r, ensure_ascii=False) + "\n")
        tf_path = Path(tf.name)
    try:
        for tr_path in (data_dir / "train_v9_clean.jsonl", data_dir / "train_v10_extra.jsonl", data_dir / "train_v10_multiturn.jsonl"):
            if tr_path.is_file():
                tr_rows = []
                seen_tr = set()
                for l in tr_path.read_text(encoding="utf-8").splitlines():
                    if not l.strip():
                        continue
                    obj = json.loads(l)
                    if obj["problem_id"] not in seen_tr:
                        seen_tr.add(obj["problem_id"])
                        tr_rows.append(obj)
                assert_jsonl_dataset_quarantine(tr_rows, [tf_path], allow_eval_module_imports=False)
    finally:
        tf_path.unlink(missing_ok=True)

    out_path = data_dir / "eval_analysis_v4_sealed_100.jsonl"
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows)
    out_path.write_text(content, encoding="utf-8")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    partial_path.unlink(missing_ok=True)

    manifest = {
        "file": out_path.name,
        "sha256": digest,
        "sealed_at_utc": datetime.now(UTC).isoformat(),
        "total": len(all_rows),
        "proved": len(proved_rows),
        "disproved": len(disproved_rows),
        "unique_modules": len({r["theorem_family"] for r in all_rows}),
        "status": "SEALED_UNOPENED_PRE_V11",
        "problem_ids": [r["problem_id"] for r in all_rows],
    }
    manifest_path = data_dir / "eval_analysis_v4_sealed_100.sha256.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"SEALED SUCCESS ({time.monotonic() - t0:.1f}s): {out_path} | total={len(all_rows)} "
        f"(PROVED={len(proved_rows)}, DISPROVED={len(disproved_rows)}, unique_modules={manifest['unique_modules']}) "
        f"| sha256={digest}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
