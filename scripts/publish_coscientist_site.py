#!/usr/bin/env python3
"""
Generate strictly sanitized live telemetry JSON (`site/public/status.json`) for the
Coscientist 1 Shadcn/Next.js dashboard (`https://coscientist.app`) and optionally
publish it automatically to GitHub `main` (triggering Vercel production deploys)
or directly via Vercel CLI.

Enforces zero internal identifiers (no session IDs, no run IDs, no account names,
no local paths, no secrets) and zero interpuncts (`\u00b7`).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
STATUS_JSON_PATH = SITE_DIR / "public" / "status.json"
RUNS_DIR = REPO_ROOT / "fireworks-training-runs"
DEFAULT_GITHUB_REPO = "coscientist/coscientist"
DEFAULT_GITHUB_BRANCH = "main"
REMOTE_STATUS_PATH = "site/public/status.json"

RLVR_DIR_RE = re.compile(r"^rlvr-v(\d+)-")
DISTILL_DIR_RE = re.compile(r"^(?:eval-v(\d+)-distill|distill-v(\d+))-")
VERSION_ID_RE = re.compile(r"^v(\d+)$")

FORBIDDEN_PATTERNS = (
    re.compile(r"\bts-[0-9a-f]{12,}\b"),
    re.compile(r"\brun-[0-9a-f]{12,}\b"),
    re.compile(r"sunghyuncho", re.IGNORECASE),
    re.compile(r"anaclumos", re.IGNORECASE),
    re.compile(r"/Users/"),
    re.compile(r"/home/"),
    re.compile(r"/root/"),
    re.compile(r"\bfmwk\b", re.IGNORECASE),
    re.compile(r"coscientist-rsi", re.IGNORECASE),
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


def _resolve_runs_dirs(extra_globs: list[str] | None = None) -> list[Path]:
    dirs: list[Path] = []
    seen: set[Path] = set()

    def _add_dir(p: Path) -> None:
        if not p.is_dir():
            return
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            dirs.append(rp)

    _add_dir(RUNS_DIR)
    for pat in extra_globs or []:
        expanded = os.path.expanduser(pat)
        matches = glob.glob(expanded)
        if matches:
            for m in sorted(matches):
                _add_dir(Path(m))
        else:
            _add_dir(Path(expanded))
    return dirs


def _dir_activity_mtime(run_dir: Path) -> float:
    best = run_dir.stat().st_mtime
    for fname in ("metrics.jsonl", "run.html", "progress.jsonl", "harvested_wins.jsonl", "summary.json", "result.json"):
        p = run_dir / fname
        if p.is_file():
            try:
                best = max(best, p.stat().st_mtime)
            except OSError:
                pass
    return best


def _latest_dir(glob_pat: str, runs_dirs: list[Path] | None = None) -> Path | None:
    search_dirs = runs_dirs if runs_dirs is not None else [RUNS_DIR]
    cands: list[Path] = []
    for base in search_dirs:
        if base.is_dir():
            cands.extend(p for p in base.glob(glob_pat) if p.is_dir())
    if not cands:
        return None
    cands.sort(key=_dir_activity_mtime, reverse=True)
    return cands[0]


def _discover_distill_dirs(runs_dirs: list[Path]) -> dict[int, Path]:
    by_ver: dict[int, list[Path]] = {}
    for base in runs_dirs:
        if not base.is_dir():
            continue
        for p in base.iterdir():
            if not p.is_dir():
                continue
            m = DISTILL_DIR_RE.match(p.name)
            if not m:
                continue
            # Exclude pairwise K=16 eval runs (e.g. eval-v12-distill-vs-b0-dev77-k16-*) that have no SFT training curve
            if "-vs-" in p.name or not (p / "step_metrics.jsonl").is_file():
                continue
            ver_num = int(m.group(1) or m.group(2))
            by_ver.setdefault(ver_num, []).append(p)
    out: dict[int, Path] = {}
    for ver_num, cands in by_ver.items():
        cands.sort(key=_dir_activity_mtime, reverse=True)
        out[ver_num] = cands[0]
    return out


def _load_distill_version(
    ver_id: str,
    label: str,
    run_dir: Path,
    *,
    fallback_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    curve = _load_sft_curve(run_dir)
    eval_file: Path | None = None
    for cand in sorted(run_dir.glob("eval_*.jsonl")):
        if cand.name != "eval_b0.jsonl":
            eval_file = cand
            break
    ev = _load_eval_summary(eval_file) if eval_file is not None else fallback_eval
    summary_p = run_dir / "summary.json"
    summary_data: dict[str, Any] = {}
    if summary_p.is_file():
        try:
            summary_data = json.loads(summary_p.read_text(encoding="utf-8"))
        except Exception:
            summary_data = {}
    running = False
    if not summary_data.get("session_deleted", False) and (time.time() - _dir_activity_mtime(run_dir)) < 900:
        running = True
    total_steps = max(len(curve), int(summary_data.get("steps_completed") or 0))
    return {
        "id": ver_id,
        "label": label,
        "method": "Distill-SFT",
        "running": running,
        "total_steps": total_steps,
        "done_steps": len(curve),
        "totals": {
            "trained_tokens": sum(p["tokens"] for p in curve),
            "final_loss": curve[-1]["loss"] if curve else None,
            "final_grad_norm": curve[-1]["grad_norm"] if curve else None,
        },
        "sft_steps": curve,
        "eval": ev,
    }


def _discover_rlvr_dirs(runs_dirs: list[Path]) -> dict[int, Path]:
    by_ver: dict[int, list[Path]] = {}
    for base in runs_dirs:
        if not base.is_dir():
            continue
        for p in base.glob("rlvr-v*-*"):
            if not p.is_dir():
                continue
            m = RLVR_DIR_RE.match(p.name)
            if not m:
                continue
            ver_num = int(m.group(1))
            by_ver.setdefault(ver_num, []).append(p)
    out: dict[int, Path] = {}
    for ver_num, cands in by_ver.items():
        cands.sort(key=_dir_activity_mtime, reverse=True)
        out[ver_num] = cands[0]
    return out


def _parse_run_html_live(run_dir: Path) -> dict[str, Any]:
    hp = run_dir / "run.html"
    if not hp.is_file():
        return {}
    for attempt in range(2):
        try:
            text = hp.read_text(encoding="utf-8")
            m = re.search(r'<script id="data" type="application/json">(.*?)</script>', text, re.DOTALL)
            if not m:
                return {}
            return json.loads(m.group(1))
        except Exception:
            if attempt == 0:
                time.sleep(0.15)
    return {}


def _parse_iso_timestamp(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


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


def _load_rl_version(
    ver_id: str,
    label: str,
    run_dir: Path,
    eval_glob: str | None = None,
    runs_dirs: list[Path] | None = None,
    fallback_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    html_data = _parse_run_html_live(run_dir)
    raw_events: list[dict[str, Any]] = html_data.get("events") or []
    if not raw_events and (run_dir / "progress.jsonl").is_file():
        parsed_events: list[dict[str, Any]] = []
        for ln in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                parsed_events.append(json.loads(ln))
            except Exception:
                continue
        raw_events = parsed_events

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
        win_rows: list[dict[str, Any]] = []
        for ln in wins_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                win_rows.append(json.loads(ln))
            except Exception:
                continue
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
        ed = _latest_dir(eval_glob, runs_dirs=runs_dirs)
        if ed and (ed / "summary.json").is_file():
            try:
                sm = json.loads((ed / "summary.json").read_text(encoding="utf-8"))
            except Exception:
                sm = {}
            sft_eval_obj = sm.get("sft_eval")
            if sft_eval_obj is not None:
                eval_files: list[Path] = []
                lbl = sft_eval_obj.get("checkpoint_label") if isinstance(sft_eval_obj, dict) else None
                if isinstance(lbl, str) and lbl and (lbl.startswith(ver_id) or not re.match(r"^v\d+", lbl)):
                    labeled = ed / f"eval_{lbl}.jsonl"
                    if labeled.is_file():
                        eval_files.append(labeled)
                non_b0 = [
                    ef for ef in sorted(ed.glob("eval_*.jsonl")) if ef.name != "eval_b0.jsonl"
                ]
                eval_files.extend(ef for ef in non_b0 if ef.name.startswith(f"eval_{ver_id}") and ef not in eval_files)
                # Only fall back to non-versioned legacy names (e.g., eval_sft.jsonl), never another version's baseline
                eval_files.extend(
                    ef
                    for ef in non_b0
                    if (not re.match(r"^eval_v\d+", ef.name)) and ef not in eval_files
                )
                for ef in eval_files:
                    eval_summary = _load_eval_summary(ef)
                    if eval_summary:
                        break
    if eval_summary is None and fallback_eval is not None:
        eval_summary = fallback_eval

    done_steps = steps[-1]["step"] if steps else 0
    total_steps = done_steps if (finished and done_steps > 0) else int(start_ev.get("total_steps") or 16)
    started_at = html_data.get("started_at")
    if started_at is None:
        started_at = _parse_iso_timestamp(start_ev.get("t"))

    return {
        "id": ver_id,
        "label": label,
        "method": "RLVR",
        "running": not finished,
        "started_at": started_at,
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


def _index_versions(raw_payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not raw_payload:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for v in raw_payload.get("versions") or []:
        vid = str(v.get("id") or "")
        if vid:
            out[vid] = v
    return out


def _load_existing_versions(existing_payload: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    if existing_payload is not None:
        return _index_versions(existing_payload)
    if not STATUS_JSON_PATH.is_file():
        return {}
    try:
        raw = json.loads(STATUS_JSON_PATH.read_text(encoding="utf-8"))
        return _index_versions(raw)
    except Exception:
        return {}


def build_site_payload(
    runs_dirs: list[Path] | None = None,
    existing_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_dirs = runs_dirs if runs_dirs is not None else _resolve_runs_dirs()
    existing = _load_existing_versions(existing_payload)
    versions: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(ver_id: str, item: dict[str, Any] | None) -> None:
        chosen = item if item is not None else existing.get(ver_id)
        if chosen is not None and ver_id not in seen:
            versions.append(chosen)
            seen.add(ver_id)

    # Dynamically discover all rlvr-vN AND distill-vN runs on disk + preserve existing versions from status.json
    disk_rlvr = _discover_rlvr_dirs(resolved_dirs)
    disk_distill = _discover_distill_dirs(resolved_dirs)
    all_nums: set[int] = set(disk_rlvr.keys()) | set(disk_distill.keys())
    for vid, v in existing.items():
        m = VERSION_ID_RE.match(vid)
        if m and (v.get("method") in ("RLVR", "Distill-SFT") or int(m.group(1)) >= 4):
            all_nums.add(int(m.group(1)))

    for ver_num in sorted(all_nums, reverse=True):
        ver_id = f"v{ver_num}"
        rdir = disk_rlvr.get(ver_num)
        ddir = disk_distill.get(ver_num)
        prev_eval = (existing.get(ver_id) or {}).get("eval")
        if ddir is not None and (rdir is None or _dir_activity_mtime(ddir) >= _dir_activity_mtime(rdir)):
            loaded = _load_distill_version(ver_id, ver_id, ddir, fallback_eval=prev_eval)
        elif rdir is not None:
            loaded = _load_rl_version(
                ver_id,
                ver_id,
                rdir,
                eval_glob=f"eval-{ver_id}-20*",
                runs_dirs=resolved_dirs,
                fallback_eval=prev_eval,
            )
        else:
            loaded = None
        _add(ver_id, loaded)

    for args in (
        ("base-clean", "Base Clean", "Base", _latest_dir("b0-clean-e06-*", runs_dirs=resolved_dirs), "eval_b0.jsonl"),
        ("v2", "v2", "SFT", _latest_dir("sft-v2-*", runs_dirs=resolved_dirs), "eval_sft-v2.jsonl"),
        (
            "v1",
            "v1",
            "SFT",
            _latest_dir("sft-v1-20261221T222627Z-*", runs_dirs=resolved_dirs)
            or _latest_dir("sft-v1-*", runs_dirs=resolved_dirs),
            "eval_sft-v1.jsonl",
        ),
        ("base-v0", "Base v0", "Base", _latest_dir("b0-eval-v1-*", runs_dirs=resolved_dirs), "eval_b0.jsonl"),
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


def _payload_fingerprints(payload: dict[str, Any] | None) -> tuple[str, str]:
    """Return (milestone_hash, live_hash) ignoring ephemeral clock fields."""
    if not payload:
        return ("", "")
    milestones: list[dict[str, Any]] = []
    live_view: list[dict[str, Any]] = []
    for v in payload.get("versions") or []:
        milestones.append(
            {
                "id": v.get("id"),
                "running": v.get("running"),
                "done_steps": v.get("done_steps"),
                "total_steps": v.get("total_steps"),
                "rl_steps_n": len(v.get("rl_steps") or []),
                "eval": v.get("eval"),
            }
        )
        v_copy = dict(v)
        v_copy.pop("elapsed_s", None)
        prod = dict(v_copy.get("producer") or {})
        prod.pop("in_flight_samples", None)
        if prod:
            v_copy["producer"] = prod
        live_view.append(v_copy)
    m_hash = hashlib.sha256(json.dumps(milestones, sort_keys=True).encode("utf-8")).hexdigest()
    l_hash = hashlib.sha256(json.dumps(live_view, sort_keys=True).encode("utf-8")).hexdigest()
    return (m_hash, l_hash)


def _describe_commit_message(payload: dict[str, Any]) -> str:
    versions = payload.get("versions") or []
    running = next((v for v in versions if v.get("running")), None)
    if running is not None:
        vid = running.get("id", "run")
        done = int(running.get("done_steps", 0))
        total = int(running.get("total_steps", 0))
        wins = int((running.get("totals") or {}).get("verified_wins", 0))
        return f"Publish live {vid} telemetry (step {done}/{total}, {wins} wins) to coscientist.app"
    latest = versions[0] if versions else {}
    vid = latest.get("id", "status")
    done = int(latest.get("done_steps", 0))
    ev = latest.get("eval")
    if isinstance(ev, dict) and ev.get("solved") is not None and ev.get("n") is not None:
        return f"Publish {vid} telemetry ({ev['solved']}/{ev['n']} eval) to coscientist.app"
    return f"Publish {vid} telemetry (step {done}) to coscientist.app"


def _fetch_remote_status(repo: str, branch: str) -> tuple[dict[str, Any] | None, str | None]:
    proc = subprocess.run(
        ["gh", "api", f"repos/{repo}/contents/{REMOTE_STATUS_PATH}?ref={branch}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh api GET failed ({proc.returncode}): {proc.stderr.strip()}")
    meta = json.loads(proc.stdout)
    sha = meta.get("sha")
    content_b64 = meta.get("content") or ""
    raw_bytes = base64.b64decode(content_b64)
    return json.loads(raw_bytes.decode("utf-8")), sha


def _push_remote_status(repo: str, branch: str, json_str: str, sha: str | None, message: str) -> str:
    body: dict[str, Any] = {
        "message": message,
        "content": base64.b64encode(json_str.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if sha:
        body["sha"] = sha
    proc = subprocess.run(
        ["gh", "api", "--method", "PUT", f"repos/{repo}/contents/{REMOTE_STATUS_PATH}", "--input", "-"],
        input=json.dumps(body),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh api PUT failed ({proc.returncode}): {proc.stderr.strip()}")
    resp = json.loads(proc.stdout)
    return str((resp.get("commit") or {}).get("sha", ""))[:12]


def _publish_once_github(
    runs_dirs: list[Path],
    repo: str,
    branch: str,
    mirror_path: Path | None,
    min_live_interval_s: float,
    last_push_t: float,
    force: bool = False,
) -> tuple[bool, float]:
    remote_payload, remote_sha = _fetch_remote_status(repo, branch)
    payload = build_site_payload(runs_dirs=runs_dirs, existing_payload=remote_payload)
    json_str = json.dumps(payload, indent=2) + "\n"
    _assert_clean(json_str)

    if mirror_path is not None:
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = mirror_path.with_suffix(".tmp")
        tmp.write_text(json_str, encoding="utf-8")
        tmp.replace(mirror_path)

    rem_m, rem_l = _payload_fingerprints(remote_payload)
    new_m, new_l = _payload_fingerprints(payload)
    now = time.time()

    should_push = False
    reason = ""
    if force:
        should_push = True
        reason = "forced"
    elif new_m != rem_m:
        should_push = True
        reason = "milestone"
    elif new_l != rem_l and (now - last_push_t) >= min_live_interval_s:
        should_push = True
        reason = "live-heartbeat"

    if not should_push:
        return False, last_push_t

    msg = _describe_commit_message(payload)
    commit_sha = _push_remote_status(repo, branch, json_str, remote_sha, msg)
    print(
        f"[site] Pushed ({reason}) {commit_sha} -> {repo}@{branch}: {msg}",
        flush=True,
    )
    return True, now


def main() -> int:
    ap = argparse.ArgumentParser(description="Build site/public/status.json and optionally publish to coscientist.app.")
    ap.add_argument("--deploy", action="store_true", help="Deploy site/ to production via Vercel CLI.")
    ap.add_argument("--github-push", action="store_true", help="Publish sanitized status.json directly to GitHub main (triggers Vercel auto-deploy).")
    ap.add_argument("--watch", action="store_true", help="Continuously watch training runs and auto-publish updates to GitHub main.")
    ap.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO, help="GitHub owner/repo for --github-push / --watch.")
    ap.add_argument("--github-branch", default=DEFAULT_GITHUB_BRANCH, help="GitHub branch for --github-push / --watch.")
    ap.add_argument("--poll-interval-s", type=float, default=60.0, help="Polling interval in seconds for --watch.")
    ap.add_argument("--min-live-interval-s", type=float, default=300.0, help="Minimum seconds between intra-step live updates in --watch.")
    ap.add_argument("--runs-glob", action="append", default=[], help="Extra fireworks-training-runs directory or glob pattern to watch (repeatable).")
    ap.add_argument("--mirror-path", default="", help="Optional local mirror file path for --watch / --github-push (avoids dirtying git worktree).")
    ap.add_argument("--force", action="store_true", help="Force a push even if semantic payload is unchanged (for --github-push).")
    args = ap.parse_args()

    runs_dirs = _resolve_runs_dirs(args.runs_glob)
    mirror_path = Path(os.path.expanduser(args.mirror_path)) if args.mirror_path else None

    if args.watch:
        print(
            f"[site] Watching {len(runs_dirs)} run root(s) every {args.poll_interval_s:.0f}s "
            f"(live throttle {args.min_live_interval_s:.0f}s) -> {args.github_repo}@{args.github_branch}",
            flush=True,
        )
        last_push_t = 0.0
        while True:
            try:
                # Re-resolve globs every tick so newly created worktrees/run dirs are discovered automatically.
                current_dirs = _resolve_runs_dirs(args.runs_glob)
                _, last_push_t = _publish_once_github(
                    runs_dirs=current_dirs,
                    repo=args.github_repo,
                    branch=args.github_branch,
                    mirror_path=mirror_path,
                    min_live_interval_s=args.min_live_interval_s,
                    last_push_t=last_push_t,
                    force=False,
                )
            except KeyboardInterrupt:
                print("[site] Watch stopped by signal.", flush=True)
                return 0
            except Exception as exc:
                print(f"[site] Watch tick error (will retry): {exc}", file=sys.stderr, flush=True)
            time.sleep(max(5.0, args.poll_interval_s))

    if args.github_push:
        _publish_once_github(
            runs_dirs=runs_dirs,
            repo=args.github_repo,
            branch=args.github_branch,
            mirror_path=mirror_path,
            min_live_interval_s=0.0,
            last_push_t=0.0,
            force=args.force,
        )
        return 0

    payload = build_site_payload(runs_dirs=runs_dirs)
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
