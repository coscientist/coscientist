#!/usr/bin/env python3
"""
Generate strictly sanitized live telemetry JSON (`site/public/status.json`) for the
Coscientist 1 Shadcn/Next.js dashboard (`https://coscientist.app`) and optionally deploy.

Enforces zero internal identifiers (no session IDs, no run IDs, no account names,
no local paths, no secrets) and zero interpuncts (`\u00b7`).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
STATUS_JSON_PATH = SITE_DIR / "public" / "status.json"
RUNS_DIR = REPO_ROOT / "fireworks-training-runs"

FORBIDDEN_PATTERNS = (
    re.compile(r"\bts-[0-9a-f]{12,}\b"),
    re.compile(r"\brun-[0-9a-f]{12,}\b"),
    re.compile(r"sunghyuncho", re.IGNORECASE),
    re.compile(r"anaclumos", re.IGNORECASE),
    re.compile(r"/Users/"),
    re.compile(r"/root/"),
    re.compile(r"sandworm", re.IGNORECASE),
    re.compile(r"\bsbx_[0-9a-f-]{8,}\b"),
    re.compile(r"file://"),
    re.compile(r"FIREWORKS_API_KEY"),
    re.compile(r"\bfw_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"trainingSessions"),
    re.compile(r"trainingRuns"),
    re.compile(r"cosci-i2s-"),
    re.compile(r"\u00b7"),  # zero interpuncts
)


def _latest_dir(glob_pat: str) -> Path | None:
    cands = sorted(RUNS_DIR.glob(glob_pat), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None


def _parse_run_html_live(run_dir: Path) -> dict[str, Any]:
    hp = run_dir / "run.html"
    if not hp.is_file():
        return {}
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', hp.read_text(encoding="utf-8"), re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except Exception:
        return {}


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"accounts/[^\s)]+", "", s)
    s = re.sub(r"\bts-[0-9a-f]{8,}\b", "", s)
    s = re.sub(r"\brun-[0-9a-f]{8,}\b", "", s)
    s = s.replace("\u00b7", " ")
    return " ".join(s.split())


def _domain_tag(item: dict[str, Any]) -> str:
    pid = str(item.get("problem_id", ""))
    gt = str(item.get("ground_truth", ""))
    if gt == "DISPROVED":
        return "Counterexample"
    if "MeasureTheory" in pid:
        return "Measure Theory"
    if "Topology" in pid or "MetricSpace" in pid:
        return "Topology"
    if "Convex" in pid:
        return "Convex Analysis"
    if "Calculus" in pid or "Deriv" in pid:
        return "Calculus"
    if "Normed" in pid:
        return "Normed Spaces"
    if "SpecialFunctions" in pid or "Exp" in pid or "Log" in pid or "Trig" in pid:
        return "Special Functions"
    if "SpecificLimits" in pid or "Asymptotics" in pid:
        return "Limits"
    return "Real Analysis"


def _load_eval_summary(eval_jsonl: Path) -> dict[str, Any] | None:
    if not eval_jsonl.is_file():
        return None
    rows = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return None
    n = len(rows)
    solved = sum(1 for r in rows if r.get("solved"))
    pro = [r for r in rows if r.get("ground_truth") == "PROVED"]
    dis = [r for r in rows if r.get("ground_truth") == "DISPROVED"]
    ml5 = [r for r in rows if str(r.get("problem_id", "")).startswith("mathlib_")]
    turns = sum(int(r.get("turns_used", 0)) for r in rows)
    malf = sum(sum(1 for t in r.get("turn_traces", []) if not t.get("term_clean", True)) for r in rows)
    rec = sum(1 for r in rows if r.get("solved") and int(r.get("turns_used", 0)) >= 2)
    syc = sum(
        1
        for r in dis
        if (not r.get("solved")) and any(t.get("claim_mode") == "proof" for t in r.get("turn_traces", []))
    )
    avg_tok = sum(float(r.get("tokens_used", 0)) for r in rows) / max(1, n)
    avg_wall = sum(float(r.get("wall_s", 0.0)) for r in rows) / max(1, n)
    return {
        "n": n,
        "solved": solved,
        "solve_rate": round(solved / max(1, n), 4),
        "proved_ok": sum(1 for r in pro if r.get("solved")),
        "proved_n": len(pro),
        "proved_rate": round(sum(1 for r in pro if r.get("solved")) / max(1, len(pro)), 4),
        "disproved_ok": sum(1 for r in dis if r.get("solved")),
        "disproved_n": len(dis),
        "disproved_rate": round(sum(1 for r in dis if r.get("solved")) / max(1, len(dis)), 4),
        "mathlib5_ok": sum(1 for r in ml5 if r.get("solved")),
        "mathlib5_n": len(ml5),
        "sycophancy": syc,
        "malformed_turns": malf,
        "total_turns": turns,
        "malformed_rate": round(malf / max(1, turns), 4),
        "multi_turn_recoveries": rec,
        "avg_tokens": round(avg_tok),
        "avg_wall_s": round(avg_wall, 1),
    }


def _load_sft_curve(run_dir: Path) -> list[dict[str, Any]]:
    sm = run_dir / "step_metrics.jsonl"
    if not sm.is_file():
        return []
    pts: list[dict[str, Any]] = []
    for ln in sm.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        pts.append(
            {
                "step": int(d.get("step", 0)),
                "loss": round(float(d["loss"]), 5) if isinstance(d.get("loss"), (int, float)) else None,
                "grad_norm": round(float(d["grad_norm"]), 4) if isinstance(d.get("grad_norm"), (int, float)) else None,
                "tokens": int(d.get("total_tokens", 0) or 0),
                "step_s": round(float(d.get("step_s", 0.0)), 2),
            }
        )
    return pts


def _load_rl_version(ver_id: str, label: str, run_dir: Path, eval_glob: str | None = None) -> dict[str, Any]:
    html_data = _parse_run_html_live(run_dir)
    raw_events: list[dict[str, Any]] = html_data.get("events") or []
    if not raw_events and (run_dir / "progress.jsonl").is_file():
        raw_events = [json.loads(l) for l in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    mp = run_dir / "metrics.jsonl"
    steps: list[dict[str, Any]] = []
    producer: dict[str, Any] = {}
    if mp.is_file():
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if "producer/event" in d:
                producer = {
                    "published_version": int(d.get("producer/published_version", 0)),
                    "in_flight_samples": int(d.get("producer/in_flight_samples", 0)),
                    "rows_submitted": int(d.get("producer/rows_submitted_total", 0)),
                    "rows_completed": int(d.get("producer/rows_completed_total", 0)),
                    "rows_rejected": int(d.get("producer/rows_rejected_total", 0)),
                    "buffered_groups": int(d.get("producer/buffered_groups", 0)),
                    "recoverable_errors": int(d.get("producer/recoverable_errors_total", 0)),
                }
            if "rollout/raw_reward" in d:
                steps.append(
                    {
                        "step": int(d.get("train/step", 0)),
                        "raw_reward": round(float(d["rollout/raw_reward"]), 4),
                        "filtered_reward": round(float(d.get("rollout/filtered_reward", 0.0)), 4),
                        "raw_samples": int(d.get("rollout/raw_samples", 0)),
                        "filtered_samples": int(d.get("rollout/filtered_samples", 0)),
                        "filter_ratio": round(float(d.get("rollout/filter_ratio", 0.0)), 4),
                        "truncated_ratio": round(float(d.get("rollout/truncated_ratio", 0.0)), 4),
                        "completion_tokens_mean": round(float(d.get("rollout/completion_tokens_mean", 0.0))),
                        "trainable_tokens_min": round(float(d.get("rollout/trainable_tokens_min", 0.0))),
                        "trainable_tokens_max": round(float(d.get("rollout/trainable_tokens_max", 0.0))),
                        "target_tokens": int(d.get("train/target_tokens", 0)),
                        "grad_norm": round(float(d.get("train/grad_norm", 0.0)), 5),
                        "ppo_kl": round(float(d.get("train/ppo_kl", 0.0)), 5),
                        "ppo_clip_frac": round(float(d.get("train/ppo_clip_frac", 0.0)), 4),
                        "ppo_ratio_mean": round(float(d.get("train/ppo_ratio_mean", 1.0)), 5),
                        "inference_k3": round(float(d.get("train/inference_k3", 0.0)), 6),
                        "step_time_s": round(float(d.get("perf/step_time", 0.0)), 1),
                        "train_time_s": round(float(d.get("perf/train_time", 0.0)), 1),
                        "wait_time_s": round(float(d.get("perf/train_wait_time", 0.0)), 1),
                        "train_tokens_per_s": round(float(d.get("perf/train_tokens_per_s", 0.0)), 1),
                        "sampler_latency_mean_s": round(float(d.get("sampler/client_latency_s_mean", 0.0)), 1),
                        "sampler_errors": int(d.get("sampler/errors", 0)),
                        "prompt_cache_hit_ratio": round(float(d.get("sampler/prompt_cache_hit_ratio", 0.0)), 4),
                    }
                )

    wins_path = run_dir / "harvested_wins.jsonl"
    domain_counts: Counter[str] = Counter()
    proved_wins = 0
    disproved_wins = 0
    recent_wins: list[dict[str, Any]] = []
    if wins_path.is_file():
        win_rows = [json.loads(l) for l in wins_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for wr in win_rows:
            if str(wr.get("ground_truth", "PROVED")) == "DISPROVED":
                disproved_wins += 1
            else:
                proved_wins += 1
            domain_counts[_domain_tag(wr)] += 1
        noise_tokens = (
            "inst",
            "HAdd",
            "HMul",
            "HSub",
            "HPow",
            "OfNat",
            "OrderHom",
            "qParam",
            "UniqueDiff",
            "HasFDeriv",
            "HasStrictDeriv",
            "atTop",
            "sSup",
            "''",
        )
        seen_stmts: set[str] = set()
        proved_recent: list[dict[str, Any]] = []
        disproved_recent: list[dict[str, Any]] = []
        for wr in reversed(win_rows):
            stmt = _clean_text(str(wr.get("target_statement", "")))
            if not stmt or stmt in seen_stmts:
                continue
            if len(stmt) > 90 or any(tok in stmt for tok in noise_tokens):
                continue
            seen_stmts.add(stmt)
            entry = {
                "outcome": str(wr.get("ground_truth", "PROVED")),
                "domain": _domain_tag(wr),
                "statement": stmt,
            }
            if entry["outcome"] == "DISPROVED":
                if len(disproved_recent) < 6:
                    disproved_recent.append(entry)
            else:
                if len(proved_recent) < 6:
                    proved_recent.append(entry)
            if len(proved_recent) >= 6 and len(disproved_recent) >= 6:
                break
        for i in range(max(len(proved_recent), len(disproved_recent))):
            if i < len(proved_recent):
                recent_wins.append(proved_recent[i])
            if i < len(disproved_recent):
                recent_wins.append(disproved_recent[i])

    fin = next((e for e in reversed(raw_events) if e.get("event") == "run_finished"), None)
    stop = next((e for e in reversed(raw_events) if e.get("event") == "stopped"), None)
    start_ev = next((e for e in raw_events if e.get("event") == "run_started"), {})
    live_raw = html_data.get("live") or {}
    finished = bool(fin or stop or html_data.get("finished") or (run_dir / "result.json").is_file())

    eval_summary = None
    if eval_glob:
        ed = _latest_dir(eval_glob)
        if ed and (ed / "summary.json").is_file():
            try:
                sm = json.loads((ed / "summary.json").read_text(encoding="utf-8"))
            except Exception:
                sm = {}
            sft_eval_obj = sm.get("sft_eval")
            if sft_eval_obj is not None:
                eval_files: list[Path] = []
                if isinstance(sft_eval_obj, dict) and sft_eval_obj.get("checkpoint_label"):
                    labeled = ed / f"eval_{sft_eval_obj['checkpoint_label']}.jsonl"
                    if labeled.is_file():
                        eval_files.append(labeled)
                non_b0 = [
                    ef for ef in sorted(ed.glob("eval_*.jsonl")) if ef.name != "eval_b0.jsonl"
                ]
                eval_files.extend(ef for ef in non_b0 if ver_id in ef.name and ef not in eval_files)
                eval_files.extend(ef for ef in non_b0 if ef not in eval_files)
                for ef in eval_files:
                    eval_summary = _load_eval_summary(ef)
                    if eval_summary:
                        break

    done_steps = steps[-1]["step"] if steps else 0
    total_steps = done_steps if (finished and done_steps > 0) else int(start_ev.get("total_steps") or 15)

    return {
        "id": ver_id,
        "label": label,
        "method": "RLVR",
        "running": not finished,
        "started_at": html_data.get("started_at"),
        "elapsed_s": raw_events[-1].get("elapsed_s", 0) if raw_events else 0,
        "total_steps": total_steps,
        "done_steps": done_steps,
        "live_phase": "Complete" if finished else _clean_text(live_raw.get("status")),
        "producer": producer,
        "totals": {
            "trained_tokens": sum(s["target_tokens"] for s in steps),
            "raw_samples": sum(s["raw_samples"] for s in steps),
            "verified_wins": proved_wins + disproved_wins,
            "proved_wins": proved_wins,
            "disproved_wins": disproved_wins,
            "avg_step_s": round(sum(s["step_time_s"] for s in steps) / len(steps), 1) if steps else 0.0,
        },
        "rl_steps": steps,
        "domain_share": [{"domain": k, "count": v} for k, v in domain_counts.most_common()],
        "recent_wins": recent_wins,
        "eval": eval_summary,
    }


def _load_sft_or_base(ver_id: str, label: str, method: str, run_dir: Path | None, eval_file: str) -> dict[str, Any] | None:
    if run_dir is None:
        return None
    curve = _load_sft_curve(run_dir)
    ev = _load_eval_summary(run_dir / eval_file)
    return {
        "id": ver_id,
        "label": label,
        "method": method,
        "running": False,
        "total_steps": len(curve),
        "done_steps": len(curve),
        "totals": {
            "trained_tokens": sum(p["tokens"] for p in curve),
            "final_loss": curve[-1]["loss"] if curve else None,
            "final_grad_norm": curve[-1]["grad_norm"] if curve else None,
        },
        "sft_steps": curve,
        "eval": ev,
    }


def _load_existing_versions() -> dict[str, dict[str, Any]]:
    if not STATUS_JSON_PATH.is_file():
        return {}
    try:
        raw = json.loads(STATUS_JSON_PATH.read_text(encoding="utf-8"))
        out: dict[str, dict[str, Any]] = {}
        for v in raw.get("versions") or []:
            vid = str(v.get("id") or "")
            if vid:
                out[vid] = v
        return out
    except Exception:
        return {}


def build_site_payload() -> dict[str, Any]:
    existing = _load_existing_versions()
    versions: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(ver_id: str, item: dict[str, Any] | None) -> None:
        chosen = item if item is not None else existing.get(ver_id)
        if chosen is not None and ver_id not in seen:
            versions.append(chosen)
            seen.add(ver_id)

    v8_dir = _latest_dir("rlvr-v8-*")
    _add("v8", _load_rl_version("v8", "v8", v8_dir, eval_glob="eval-v8-20*") if v8_dir else None)

    v7_dir = _latest_dir("rlvr-v7-*")
    _add("v7", _load_rl_version("v7", "v7", v7_dir, eval_glob="eval-v7-20*") if v7_dir else None)

    v6_dir = _latest_dir("rlvr-v6-*")
    _add("v6", _load_rl_version("v6", "v6", v6_dir, eval_glob="eval-v6-20*") if v6_dir else None)

    v5_dir = _latest_dir("rlvr-v5-*")
    _add("v5", _load_rl_version("v5", "v5", v5_dir, eval_glob="eval-v5-20*") if v5_dir else None)

    v4_dir = _latest_dir("rlvr-v4-*")
    _add("v4", _load_rl_version("v4", "v4", v4_dir, eval_glob="eval-v4-20*") if v4_dir else None)

    for args in (
        ("base-clean", "Base Clean", "Base", _latest_dir("b0-clean-e06-*"), "eval_b0.jsonl"),
        ("v2", "v2", "SFT", _latest_dir("sft-v2-*"), "eval_sft-v2.jsonl"),
        ("v1", "v1", "SFT", _latest_dir("sft-v1-20261221T222627Z-*") or _latest_dir("sft-v1-*"), "eval_sft-v1.jsonl"),
        ("base-v0", "Base v0", "Base", _latest_dir("b0-eval-v1-*"), "eval_b0.jsonl"),
    ):
        _add(args[0], _load_sft_or_base(*args))

    for vid, v in existing.items():
        if vid not in seen:
            versions.append(v)
            seen.add(vid)

    return {
        "updated_at": time.time(),
        "versions": versions,
    }


def _assert_clean(text: str) -> None:
    for pat in FORBIDDEN_PATTERNS:
        m = pat.search(text)
        if m:
            raise RuntimeError(f"Sanitization failed: matched {m.group(0)!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build site/public/status.json and optionally deploy to Vercel.")
    ap.add_argument("--deploy", action="store_true", help="Deploy site/ to production on Vercel.")
    args = ap.parse_args()

    payload = build_site_payload()
    json_str = json.dumps(payload, indent=2) + "\n"
    _assert_clean(json_str)

    STATUS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_JSON_PATH.write_text(json_str, encoding="utf-8")
    print(f"[site] Wrote {STATUS_JSON_PATH} ({len(payload['versions'])} versions)", flush=True)

    if args.deploy:
        proc = subprocess.run(["vercel", "deploy", "--prod", "--yes"], cwd=str(REPO_ROOT), check=False)
        return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
