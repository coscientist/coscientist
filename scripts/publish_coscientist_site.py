#!/usr/bin/env python3
"""
Build and deploy the public multi-version live RL telemetry dashboard for **Coscientist 1**
(`https://coscientist.app` on Vercel), inspired by MiMo-RL's open live telemetry layout.

Reads live training/evaluation metrics across ALL Coscientist 1 iterations (SFT + GRPO/RLVR)
from local run logs, strictly strips ALL internal identifiers (no session IDs, no run IDs,
no account names, no local file paths, no checkpoint paths), verifies zero leaks via regex
assertions, writes `site/status.json` + `site/index.html`, and optionally deploys to Vercel.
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
RUNS_DIR = REPO_ROOT / "fireworks-training-runs"

FORBIDDEN_LEAK_PATTERNS = (
    re.compile(r"\bts-[0-9a-f]{12,}\b"),
    re.compile(r"\brun-[0-9a-f]{12,}\b"),
    re.compile(r"sunghyuncho", re.IGNORECASE),
    re.compile(r"/Users/"),
    re.compile(r"file://"),
    re.compile(r"FIREWORKS_API_KEY"),
    re.compile(r"\bfw_[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"trainingSessions"),
    re.compile(r"trainingRuns"),
    re.compile(r"cosci-i2s-"),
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


def _sanitize_phase(text: str | None) -> str:
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"accounts/[^\s)]+", "", s)
    s = re.sub(r"\bts-[0-9a-f]{8,}\b", "", s)
    s = re.sub(r"\brun-[0-9a-f]{8,}\b", "", s)
    return " ".join(s.split())


def _domain_tag(item: dict[str, Any]) -> str:
    pid = str(item.get("problem_id", ""))
    gt = str(item.get("ground_truth", ""))
    if gt == "DISPROVED":
        return "Counterexample / Disproof"
    if "MeasureTheory" in pid:
        return "Measure Theory"
    if "Topology" in pid or "MetricSpace" in pid:
        return "Topology & Metric Spaces"
    if "Convex" in pid:
        return "Convex Analysis"
    if "Calculus" in pid or "Deriv" in pid:
        return "Calculus & Derivatives"
    if "Normed" in pid:
        return "Normed & Banach Spaces"
    if "SpecialFunctions" in pid or "Exp" in pid or "Log" in pid or "Trig" in pid:
        return "Special Functions"
    if "SpecificLimits" in pid or "Asymptotics" in pid:
        return "Limits & Asymptotics"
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
        "disproved_ok": sum(1 for r in dis if r.get("solved")),
        "disproved_n": len(dis),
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
                "epoch": int(d.get("epoch", 1)),
                "loss": round(float(d["loss"]), 5) if isinstance(d.get("loss"), (int, float)) else None,
                "grad_norm": round(float(d["grad_norm"]), 4) if isinstance(d.get("grad_norm"), (int, float)) else None,
                "lr": float(d.get("lr", 0.0)),
                "tokens": int(d.get("total_tokens", 0) or 0),
                "step_s": round(float(d.get("step_s", 0.0)), 2),
            }
        )
    return pts


def _load_rl_version(ver_id: str, label: str, desc: str, run_dir: Path, eval_glob: str | None = None) -> dict[str, Any]:
    html_data = _parse_run_html_live(run_dir)
    raw_events: list[dict[str, Any]] = html_data.get("events") or []
    if not raw_events and (run_dir / "progress.jsonl").is_file():
        raw_events = [json.loads(l) for l in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Parse detailed RL step metrics & latest producer live snapshot
    mp = run_dir / "metrics.jsonl"
    steps: list[dict[str, Any]] = []
    producer_live: dict[str, Any] = {}
    if mp.is_file():
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if "producer/event" in d:
                producer_live = {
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
                        "active_tokens": int(d.get("train/active_tokens", 0)),
                        "grad_norm": round(float(d.get("train/grad_norm", 0.0)), 5),
                        "ppo_kl": round(float(d.get("train/ppo_kl", 0.0)), 5),
                        "ppo_clip_frac": round(float(d.get("train/ppo_clip_frac", 0.0)), 4),
                        "ppo_ratio_mean": round(float(d.get("train/ppo_ratio_mean", 1.0)), 5),
                        "inference_k3": round(float(d.get("train/inference_k3", 0.0)), 6),
                        "lr": float(d.get("train/lr", 0.0)),
                        "step_time_s": round(float(d.get("perf/step_time", 0.0)), 1),
                        "train_time_s": round(float(d.get("perf/train_time", 0.0)), 1),
                        "wait_time_s": round(float(d.get("perf/train_wait_time", 0.0)), 1),
                        "weight_update_s": round(float(d.get("perf/weight_update_time", 0.0)), 1),
                        "train_tokens_per_s": round(float(d.get("perf/train_tokens_per_s", 0.0)), 1),
                        "sampler_latency_mean_s": round(float(d.get("sampler/client_latency_s_mean", 0.0)), 1),
                        "sampler_ttft_mean_s": round(float(d.get("sampler/ttft_s_mean", 0.0)), 2),
                        "sampler_errors": int(d.get("sampler/errors", 0)),
                        "prompt_cache_hit_ratio": round(float(d.get("sampler/prompt_cache_hit_ratio", 0.0)), 4),
                    }
                )

    # Harvested genuine-thought Lean 4.36.0 kernel wins breakdown (strictly anonymized!)
    wins_path = run_dir / "harvested_wins.jsonl"
    domain_counts: Counter[str] = Counter()
    proved_wins = 0
    disproved_wins = 0
    recent_wins: list[dict[str, Any]] = []
    if wins_path.is_file():
        win_rows = [json.loads(l) for l in wins_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for idx, wr in enumerate(win_rows, 1):
            gt = str(wr.get("ground_truth", "PROVED"))
            if gt == "DISPROVED":
                disproved_wins += 1
            else:
                proved_wins += 1
            dom = _domain_tag(wr)
            domain_counts[dom] += 1
        for idx, wr in enumerate(win_rows[-12:][::-1]):
            stmt = str(wr.get("target_statement", "")).strip()
            if len(stmt) > 130:
                stmt = stmt[:127] + "…"
            recent_wins.append(
                {
                    "outcome": wr.get("ground_truth", "PROVED"),
                    "domain": _domain_tag(wr),
                    "statement_preview": stmt,
                }
            )

    # Clean milestone timeline (ZERO session/run IDs!)
    clean_events: list[dict[str, Any]] = []
    for e in raw_events:
        ev = e.get("event")
        if ev in ("session_starting", "waiting"):
            continue
        item: dict[str, Any] = {"elapsed_s": e.get("elapsed_s", 0), "event": ev}
        if ev == "run_started":
            item["detail"] = f"{e.get('total_steps', '')} steps planned".strip()
        elif ev == "session_started":
            item["detail"] = "cluster ready"
        elif ev in ("training_started", "step_started", "step_training", "sampler_publishing", "checkpoint_saving", "checkpoint_saved"):
            item["step"] = e.get("step")
        elif ev == "step_finished":
            item["step"] = e.get("step")
            item["total_steps"] = e.get("total_steps")
            item["reward"] = round(float(e["reward"]), 4) if isinstance(e.get("reward"), (int, float)) else None
        elif ev == "run_finished":
            item["steps"] = e.get("steps")
            item["duration_s"] = e.get("duration_s")
        elif ev == "stopped":
            item["step"] = e.get("step")
            item["reason"] = e.get("reason")
        else:
            continue
        clean_events.append(item)

    fin = next((e for e in reversed(raw_events) if e.get("event") == "run_finished"), None)
    stop = next((e for e in reversed(raw_events) if e.get("event") == "stopped"), None)
    start_ev = next((e for e in raw_events if e.get("event") == "run_started"), {})
    live_raw = html_data.get("live") or {}
    finished = bool(fin or stop or html_data.get("finished"))

    eval_summary = None
    if eval_glob:
        ed = _latest_dir(eval_glob)
        if ed:
            for ef in sorted(ed.glob("eval_*.jsonl")):
                eval_summary = _load_eval_summary(ef)
                if eval_summary:
                    break

    total_steps = int(start_ev.get("total_steps") or 15)
    done_steps = steps[-1]["step"] if steps else 0
    total_trained_tokens = sum(s["target_tokens"] for s in steps)
    total_raw_samples = sum(s["raw_samples"] for s in steps)

    return {
        "id": ver_id,
        "label": label,
        "method": "GRPO / RLVR",
        "description": desc,
        "status": "finished" if fin else ("stopped" if stop else ("finished" if finished else "running")),
        "base_model": "Inkling-2-Small (594B / 17B active MoE)",
        "verifier": "Lean 4.36.0 · Mathlib v4.36.0 (double-kernel replay)",
        "started_at": html_data.get("started_at"),
        "elapsed_s": raw_events[-1].get("elapsed_s", 0) if raw_events else 0,
        "total_steps": total_steps,
        "done_steps": done_steps,
        "live_phase": _sanitize_phase(live_raw.get("status")),
        "producer": producer_live,
        "totals": {
            "trained_tokens": total_trained_tokens,
            "raw_samples": total_raw_samples,
            "verified_wins": proved_wins + disproved_wins,
            "proved_wins": proved_wins,
            "disproved_wins": disproved_wins,
            "avg_step_s": round(sum(s["step_time_s"] for s in steps) / len(steps), 1) if steps else 0.0,
        },
        "rl_steps": steps,
        "domain_share": [{"domain": k, "count": v} for k, v in domain_counts.most_common()],
        "recent_wins": recent_wins,
        "events": clean_events[-24:],
        "eval": eval_summary,
    }


def _load_sft_or_base_version(
    ver_id: str,
    label: str,
    method: str,
    desc: str,
    run_dir: Path | None,
    eval_file_name: str,
    *,
    notes: str = "",
) -> dict[str, Any] | None:
    if run_dir is None:
        return None
    sft_curve = _load_sft_curve(run_dir)
    ev = _load_eval_summary(run_dir / eval_file_name)
    total_tokens = sum(p["tokens"] for p in sft_curve)
    return {
        "id": ver_id,
        "label": label,
        "method": method,
        "description": desc,
        "notes": notes,
        "status": "finished",
        "base_model": "Inkling-2-Small (594B / 17B active MoE)",
        "verifier": "Lean 4.36.0 · Mathlib v4.36.0 (double-kernel replay)",
        "total_steps": len(sft_curve),
        "done_steps": len(sft_curve),
        "totals": {
            "trained_tokens": total_tokens,
            "final_loss": sft_curve[-1]["loss"] if sft_curve else None,
            "final_grad_norm": sft_curve[-1]["grad_norm"] if sft_curve else None,
        },
        "sft_steps": sft_curve,
        "eval": ev,
    }


def build_site_payload() -> dict[str, Any]:
    versions: list[dict[str, Any]] = []

    # Active / newest RLVR versions first!
    v5_dir = _latest_dir("rlvr-v5-*")
    if v5_dir:
        versions.append(
            _load_rl_version(
                "v5",
                "v5 · Multi-Turn RLVR",
                "STaR + Multi-turn verifiable Lean 4.36.0 GRPO with MoE R3 expert-route replay.",
                v5_dir,
                eval_glob="eval-v5-*",
            )
        )

    v4_dir = _latest_dir("rlvr-v4-*")
    if v4_dir:
        versions.append(
            _load_rl_version(
                "v4",
                "v4 · GRPO RLVR",
                "Zero-leak binary Lean 4.36.0 GRPO with Goedel-Prover-V2 (0, 0.75] dynamic filtering and MoE R3 route replay on 310 verified Analysis problems.",
                v4_dir,
                eval_glob="eval-v4-*",
            )
        )

    # Zero-leak clean base reference
    b0_clean = _load_sft_or_base_version(
        "base-clean",
        "Base (Clean Harness)",
        "Base + Harness",
        "Zero-leak prompt IDs, effort=0.6, 6144 completion cap, 2,000-char Lean diagnostics, live in-scope lemma suggestions, and repeat-loop escape.",
        _latest_dir("b0-clean-e06-*"),
        "eval_b0.jsonl",
        notes="Cracked Mathlib-5 (2/5) and reached 78.1% (25/32) with 0 true sycophancy.",
    )
    if b0_clean:
        versions.append(b0_clean)

    # SFT v2
    v2 = _load_sft_or_base_version(
        "v2",
        "v2 · Thinking SFT",
        "SFT (LoRA r=16)",
        "388 structured rows (160 unique verified problems + 150 synthetic error recoveries + 38 branch-reset handoffs), cosine lr=8e-5, 2 epochs.",
        _latest_dir("sft-v2-*"),
        "eval_sft-v2.jsonl",
        notes="Reached 0/64 malformed turns and highest T1 accuracy (16/32), revealing that synthetic thinking hurt multi-turn repair and motivating on-policy RLVR (v4).",
    )
    if v2:
        versions.append(v2)

    # SFT v1
    v1 = _load_sft_or_base_version(
        "v1",
        "v1 · Direct SFT",
        "SFT (LoRA r=16)",
        "104 double-kernel-verified Lean 4.36.0 Analysis rows (74 unique problems), cosine lr=2e-4, 3 epochs.",
        _latest_dir("sft-v1-20261221T222627Z-*") or _latest_dir("sft-v1-*"),
        "eval_sft-v1.jsonl",
        notes="Cut average tokens 3.2× (7,021 → 2,206) and wall-clock 4.9× (118s → 24s) vs initial baseline.",
    )
    if v1:
        versions.append(v1)

    # Initial base reference
    b0_init = _load_sft_or_base_version(
        "base-v0",
        "Base (Initial)",
        "Base Model",
        "Unmodified Inkling-2-Small under initial 4096-token cap and default effort=0.9.",
        _latest_dir("b0-eval-v1-*"),
        "eval_b0.jsonl",
        notes="58.3% of turns truncated at 4096 tokens inside thinking before emitting Lean code.",
    )
    if b0_init:
        versions.append(b0_init)

    # Compute corpus scale snapshot
    corpus_stats = {}
    for key, fname in (
        ("eval_v1", "eval_analysis_v1.jsonl"),
        ("eval_v2_fresh", "eval_analysis_v2_fresh.jsonl"),
        ("train_v3", "train_analysis_v3.jsonl"),
    ):
        fp = REPO_ROOT / "data" / fname
        if fp.is_file():
            rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
            corpus_stats[key] = {
                "total": len(rows),
                "proved": sum(1 for r in rows if r.get("ground_truth") == "PROVED"),
                "disproved": sum(1 for r in rows if r.get("ground_truth") == "DISPROVED"),
            }

    active_id = next((v["id"] for v in versions if v.get("status") == "running"), versions[0]["id"] if versions else "v4")

    return {
        "title": "Coscientist 1",
        "tagline": "Relentless, unsycophantic formal mathematical analysis prover in Lean 4",
        "architecture": "Inkling-2-Small (594B total / 17B active MoE) · LoRA + MoE R3 Route Replay",
        "verifier": "Lean 4.36.0 · Mathlib v4.36.0 · Double-Kernel Replay Sandbox",
        "published_at": time.time(),
        "active_version_id": active_id,
        "corpus": corpus_stats,
        "versions": versions,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Coscientist 1</title>
<meta name="description" content="Coscientist 1 — Live verifiable Lean 4 reinforcement learning progress, telemetry, and multi-version mathematical analysis benchmarks.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 32 32%27%3E%3Crect width=%2732%27 height=%2732%27 rx=%278%27 fill=%27%23280016%27/%3E%3Ctext x=%2716%27 y=%2722%27 text-anchor=%27middle%27 font-family=%27Georgia,serif%27 font-size=%2719%27 fill=%27%23f9f7f5%27%3E%E2%88%80%3C/text%3E%3C/svg%3E">
<style>
:root{
  --bg:#f8f6f3;--card:#ffffff;--tile:#f1ece7;--ink:#1d1218;--muted:#6d6368;--line:#e4ded8;
  --accent:#a71e7e;--accent-soft:rgba(167,30,126,.10);--blue:#2563eb;--teal:#0f766e;--amber:#b45309;--ok:#15803d;--bad:#dc2626;--track:#ebe4ea;
  --sans:'Inter',ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
  --serif:ui-serif,Georgia,serif;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#0d0d0f;--card:#151519;--tile:#1d1d23;--ink:#f3f1f4;--muted:#9b95a0;--line:#272730;
  --accent:#f472b6;--accent-soft:rgba(244,114,182,.14);--blue:#60a5fa;--teal:#2dd4bf;--amber:#fbbf24;--ok:#4ade80;--bad:#f87171;--track:#2a2a35;
}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--sans);-webkit-font-smoothing:antialiased}
main{max-width:1120px;margin:0 auto;padding:22px 18px 64px}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:12px;padding-bottom:14px;margin-bottom:20px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:10px}
.mark{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:7px;background:var(--ink);color:var(--bg);font:700 15px/1 var(--serif)}
.brand-name{font:600 13px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase}
.brand-sub{color:var(--muted);font:500 12px/1 var(--mono)}
.hero{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:16px}
h1{font:700 32px/1.15 var(--sans);letter-spacing:-.03em;margin:0}
.tagline{color:var(--muted);margin:6px 0 0;font-size:14px}
.pill{display:inline-flex;align-items:center;gap:6px;padding:3px 11px;border-radius:999px;font:600 12px/1.4 var(--sans);border:1px solid currentColor;vertical-align:middle;margin-left:10px}
.pill.running{color:var(--accent);background:var(--accent-soft)}
.pill.finished{color:var(--ok)}
.pill.stopped{color:var(--amber)}
.dot{width:7px;height:7px;border-radius:50%;background:currentColor;animation:beat 1.5s ease-in-out infinite}
@keyframes beat{50%{opacity:.22}}
@media (prefers-reduced-motion:reduce){.dot{animation:none}}
.specs{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:12.5px;color:var(--muted);margin-bottom:18px}
.specs b{color:var(--ink);font-weight:600}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:18px;padding-bottom:12px;border-bottom:1px solid var(--line)}
.tab{appearance:none;border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:999px;padding:6px 14px;font:500 13px/1.2 var(--sans);cursor:pointer;display:inline-flex;align-items:center;gap:7px;transition:border-color .15s,background .15s}
.tab:hover{border-color:var(--accent)}
.tab.active{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.tab .mini-dot{width:6px;height:6px;border-radius:50%;background:var(--accent)}
.tab.active .mini-dot{background:var(--ok)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-bottom:16px}
.tile{background:var(--tile);border-radius:12px;padding:12px 14px}
.tile .k{color:var(--muted);font:500 11px/1.3 var(--mono);text-transform:uppercase;letter-spacing:.04em}
.tile .v{font:600 22px/1.25 var(--sans);font-variant-numeric:tabular-nums;margin-top:4px}
.tile .sub{color:var(--muted);font-size:11.5px;margin-top:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin-bottom:14px}
.card h2{font:600 15px/1.3 var(--sans);margin:0 0 6px;display:flex;align-items:center;justify-content:space-between;gap:8px}
.card .tag{font:500 11px/1 var(--mono);color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.section-label{font:600 11px/1 var(--mono);text-transform:uppercase;letter-spacing:.09em;color:var(--muted);margin:20px 0 10px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px;margin-bottom:14px}
@media (max-width:520px){.grid2{grid-template-columns:1fr}}
.bar{height:7px;border-radius:999px;background:var(--track);margin:10px 0 6px;overflow:hidden}
.bar span{display:block;height:100%;background:var(--accent);border-radius:999px;transition:width .4s ease}
.rowhead{display:flex;justify-content:space-between;gap:12px;font-weight:600}
.note{color:var(--muted);font-size:13px}
.live-strip{display:flex;flex-wrap:wrap;gap:10px 18px;margin-top:10px;padding-top:10px;border-top:1px solid var(--line);font:12px/1.4 var(--mono);color:var(--muted)}
.live-strip b{color:var(--ink)}
.legend{display:flex;flex-wrap:wrap;gap:12px;color:var(--muted);font-size:12px;margin-bottom:4px}
.legend-item{display:inline-flex;align-items:center;gap:6px}
.swatch{width:14px;height:2.5px;border-radius:2px;display:inline-block}
.chart svg{width:100%;height:200px;display:block}
svg text{fill:var(--muted);font:11px var(--mono)}
.empty{height:180px;display:grid;place-items:center;color:var(--muted);font-size:13px}
table{width:100%;border-collapse:collapse;font-size:13px}
th,td{padding:8px 8px;border-top:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font:500 11.5px/1.3 var(--mono);text-transform:uppercase;letter-spacing:.04em;border-top:none}
.num{text-align:right;font-variant-numeric:tabular-nums}
.strong{font-weight:600}
.badge{display:inline-block;padding:2px 7px;border-radius:6px;font:600 11px/1.2 var(--mono)}
.badge.proved{background:rgba(21,128,61,.12);color:var(--ok)}
.badge.disproved{background:var(--accent-soft);color:var(--accent)}
.badge.domain{background:var(--tile);color:var(--ink);font-weight:500}
.stmt{font:12px/1.4 var(--mono);color:var(--muted);overflow-wrap:anywhere}
.bar-row{display:grid;grid-template-columns:180px 1fr 48px;align-items:center;gap:10px;margin:7px 0;font-size:12.5px}
.bar-row .mini-bar{height:8px;border-radius:999px;background:var(--track);overflow:hidden}
.bar-row .mini-bar span{display:block;height:100%;background:var(--accent);border-radius:999px}
details summary{cursor:pointer;color:var(--muted);font-size:12.5px;margin-top:8px}
footer{margin-top:28px;padding-top:14px;border-top:1px solid var(--line);color:var(--muted);font-size:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px}
</style></head>
<body><main>
<div class="topbar">
  <div class="brand">
    <span class="mark" aria-hidden="true">∀</span>
    <span class="brand-name">Coscientist 1</span>
  </div>
  <div class="brand-sub" id="sync-note">Live RL Telemetry · coscientist.app</div>
</div>
<div id="app"></div>
</main>
<script id="data" type="application/json">__INLINE_JSON__</script>
<script>
const app = document.getElementById("app");
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const dur = s => { s = Math.max(0, Math.round(s || 0)); if (s < 60) return s + "s"; const m = Math.floor(s / 60);
  return m < 60 ? m + "m " + String(s % 60).padStart(2, "0") + "s" : Math.floor(m / 60) + "h " + String(m % 60).padStart(2, "0") + "m"; };
const num = v => typeof v !== "number" ? "–" : Number.isInteger(v) ? String(v) : Math.abs(v) >= 100 ? v.toFixed(0) : String(+v.toPrecision(4));
const pct = v => typeof v !== "number" ? "–" : +(v * 100).toFixed(1) + "%";
const compact = n => {
  if (typeof n !== "number") return "–";
  if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(n);
};

let DATA = JSON.parse(document.getElementById("data").textContent);
let SELECTED = DATA.active_version_id || "overview";

function lineChart(title, tag, series, opts = {}) {
  const W = 520, H = 200, Lm = 46, R = 14, T = 14, B = 26;
  const all = series.flatMap(s => s.pts).filter(p => typeof p[1] === "number");
  const legend = series.length > 1
    ? `<div class="legend">${series.map(s => `<span class="legend-item"><span class="swatch" style="background:${s.color};${s.dash ? "opacity:.6" : ""}"></span>${esc(s.label)}</span>`).join("")}</div>`
    : "";
  if (!all.length) {
    return `<div class="card chart"><h2><span>${esc(title)}</span><span class="tag">${esc(tag)}</span></h2>${legend}<div class="empty">Waiting for data points…</div></div>`;
  }
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  let y0 = opts.yMin != null ? opts.yMin : Math.min(...ys);
  let y1 = opts.yMax != null ? opts.yMax : Math.max(...ys);
  if (!(y1 > y0)) { const pad = Math.abs(y0) * 0.15 || 0.1; y0 = Math.max(0, y0 - pad); y1 += pad; }
  const X = x => Lm + (x - x0) / (x1 - x0) * (W - Lm - R);
  const Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const fmt = v => opts.isPct ? pct(v) : num(v);
  const yMid = (y0 + y1) / 2;
  const grid = [y0, yMid, y1].map(yv => `<line x1="${Lm}" y1="${Y(yv).toFixed(1)}" x2="${W - R}" y2="${Y(yv).toFixed(1)}" stroke="var(--line)" stroke-dasharray="${yv === y0 ? "" : "3 3"}"/>`).join("");
  const marks = series.map(s => {
    const pts = s.pts.filter(p => typeof p[1] === "number");
    const poly = pts.length > 1
      ? `<polyline points="${pts.map(p => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ")}" fill="none" stroke="${s.color}" stroke-width="2.2" ${s.dash ? 'stroke-dasharray="5 4" opacity="0.65"' : ""} vector-effect="non-scaling-stroke"/>`
      : "";
    const dots = pts.length <= 40
      ? pts.map(p => `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${s.dash ? 3 : 3.8}" fill="${s.color}"><title>step ${p[0]}: ${fmt(p[1])}</title></circle>`).join("")
      : "";
    return poly + dots;
  }).join("");
  return `<div class="card chart"><h2><span>${esc(title)}</span><span class="tag">${esc(tag)}</span></h2>${legend}
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
      ${grid}
      <text x="4" y="${T + 8}">${fmt(y1)}</text>
      <text x="4" y="${Y(yMid).toFixed(1)}">${fmt(yMid)}</text>
      <text x="4" y="${H - B}">${fmt(y0)}</text>
      <text x="${Lm}" y="${H - 7}">step ${x0}</text>
      ${x1 > x0 ? `<text x="${W - R}" y="${H - 7}" text-anchor="end">step ${x1}</text>` : ""}
      ${marks}
    </svg></div>`;
}

function renderBenchmarkTable(versions, highlightId) {
  const evalVers = versions.filter(v => v.eval);
  if (!evalVers.length) return "";
  return `<div class="card"><h2><span>Held-Out Lean 4.36.0 Mathematical Analysis Benchmark</span><span class="tag">32 frozen problems</span></h2>
    <div style="overflow-x:auto"><table>
      <thead><tr><th>Version</th><th>Method</th><th class="num">Solved</th><th class="num">Proved</th><th class="num">Disproved</th><th class="num">Mathlib-5</th><th class="num">Sycophancy</th><th class="num">Malformed</th><th class="num">Avg Tok</th><th class="num">Avg Wall</th></tr></thead>
      <tbody>${evalVers.map(v => {
        const e = v.eval;
        const hi = v.id === highlightId ? ' style="background:var(--accent-soft)"' : "";
        return `<tr${hi}><td class="strong">${esc(v.label)}</td><td>${esc(v.method)}</td><td class="num strong">${e.solved}/${e.n} (${pct(e.solve_rate)})</td><td class="num">${e.proved_ok}/${e.proved_n}</td><td class="num">${e.disproved_ok}/${e.disproved_n}</td><td class="num">${e.mathlib5_ok}/${e.mathlib5_n}</td><td class="num">${e.sycophancy}</td><td class="num">${e.malformed_turns}/${e.total_turns} (${pct(e.malformed_rate)})</td><td class="num">${compact(e.avg_tokens)}</td><td class="num">${e.avg_wall_s}s</td></tr>`;
      }).join("")}</tbody>
    </table></div></div>`;
}

function renderRLView(v) {
  const steps = v.rl_steps || [];
  const last = steps[steps.length - 1] || {};
  const live = v.status === "running";
  const frac = v.total_steps ? Math.min(1, Math.max(0, v.done_steps / v.total_steps)) : 0;
  const elapsedVal = live && typeof v.started_at === "number" ? dur(Date.now() / 1000 - v.started_at) : dur(v.elapsed_s);
  const p = v.producer || {};

  let html = `<div class="tiles">
    <div class="tile"><div class="k">Step</div><div class="v">${v.done_steps} / ${v.total_steps}</div><div class="sub">${esc(v.method)}</div></div>
    <div class="tile"><div class="k">Raw Reward</div><div class="v">${num(last.raw_reward)}</div><div class="sub">Group filtered: ${num(last.filtered_reward)}</div></div>
    <div class="tile"><div class="k">Verified Wins</div><div class="v">${v.totals.verified_wins}</div><div class="sub">${v.totals.proved_wins} proved · ${v.totals.disproved_wins} disproved</div></div>
    <div class="tile"><div class="k">Tokens Trained</div><div class="v">${compact(v.totals.trained_tokens)}</div><div class="sub">${v.totals.raw_samples} rollouts graded</div></div>
    <div class="tile"><div class="k">Truncation</div><div class="v">${pct(last.truncated_ratio)}</div><div class="sub">Avg resp: ${compact(last.completion_tokens_mean)} tok</div></div>
    <div class="tile"><div class="k">Elapsed</div><div class="v" id="live-elapsed" data-start="${live && v.started_at ? v.started_at : ""}">${elapsedVal}</div><div class="sub">Avg step: ${v.totals.avg_step_s ? dur(v.totals.avg_step_s) : "–"}</div></div>
  </div>`;

  if (live) {
    html += `<div class="card">
      <div class="rowhead"><span>Live Rollout & Policy Sync (${esc(v.label)})</span><span>${v.done_steps} / ${v.total_steps} steps</span></div>
      <div class="bar"><span style="width:${(frac * 100).toFixed(1)}%"></span></div>
      <div class="note">${esc(v.live_phase || "Generating Lean 4.36.0 rollouts…")}</div>
      <div class="live-strip">
        <span>Policy ver: <b>v${p.published_version ?? v.done_steps}</b></span>
        <span>In-flight samples: <b>${p.in_flight_samples ?? "–"}</b></span>
        <span>Buffered groups: <b>${p.buffered_groups ?? "–"}</b></span>
        <span>Rows submitted: <b>${p.rows_submitted ?? "–"}</b></span>
        <span>Completed: <b>${p.rows_completed ?? "–"}</b></span>
        <span>Filtered out: <b>${p.rows_rejected ?? "–"}</b></span>
        <span>Sampler errors: <b>${last.sampler_errors ?? 0}</b></span>
      </div>
    </div>`;
  }

  html += `<div class="section-label">Actor & Policy Optimization</div><div class="grid2">`;
  html += lineChart("Verifiable Lean 4 Reward", "actor / reward", [
    {label: "Raw verified reward", color: "var(--accent)", pts: steps.map(s => [s.step, s.raw_reward])},
    {label: "Filtered group reward", color: "var(--ink)", dash: true, pts: steps.map(s => [s.step, s.filtered_reward])}
  ], {yMin: 0, yMax: 1});
  html += lineChart("Policy Stability (KL · Clip · Grad Norm)", "actor / stability", [
    {label: "Grad norm", color: "var(--blue)", pts: steps.map(s => [s.step, s.grad_norm])},
    {label: "PPO clip frac", color: "var(--amber)", pts: steps.map(s => [s.step, s.ppo_clip_frac])},
    {label: "PPO KL", color: "var(--teal)", pts: steps.map(s => [s.step, s.ppo_kl])}
  ], {yMin: 0});
  html += `</div>`;

  html += `<div class="section-label">Dynamic Sampling & Rollout Efficiency (dynsam)</div><div class="grid2">`;
  html += lineChart("Response Length & Truncation", "dynsam / tokens", [
    {label: "Mean completion tokens", color: "var(--accent)", pts: steps.map(s => [s.step, s.completion_tokens_mean])},
    {label: "Min trainable tokens", color: "var(--teal)", dash: true, pts: steps.map(s => [s.step, s.trainable_tokens_min])}
  ], {yMin: 0});
  html += lineChart("Step Timing & Throughput", "perf / timing", [
    {label: "Step wall time (s)", color: "var(--blue)", pts: steps.map(s => [s.step, s.step_time_s])},
    {label: "Train time (s)", color: "var(--accent)", dash: true, pts: steps.map(s => [s.step, s.train_time_s])},
    {label: "Tokens/sec", color: "var(--ok)", pts: steps.map(s => [s.step, s.train_tokens_per_s])}
  ], {yMin: 0});
  html += `</div>`;

  if (steps.length) {
    html += `<div class="card"><h2><span>Per-Step Production Telemetry</span><span class="tag">${steps.length} steps completed</span></h2>
      <div style="overflow-x:auto"><table>
        <thead><tr><th>Step</th><th class="num">Raw Rew</th><th class="num">Group Rew</th><th class="num">Filter</th><th class="num">Trunc</th><th class="num">Avg Tok</th><th class="num">Trained Tok</th><th class="num">Grad Norm</th><th class="num">PPO KL</th><th class="num">Clip</th><th class="num">MoE K3</th><th class="num">Step Time</th><th class="num">Sampler Lat</th></tr></thead>
        <tbody>${steps.map(s => `<tr>
          <td class="strong">${s.step}</td>
          <td class="num strong">${num(s.raw_reward)}</td>
          <td class="num">${num(s.filtered_reward)}</td>
          <td class="num">${pct(s.filter_ratio)}</td>
          <td class="num">${pct(s.truncated_ratio)}</td>
          <td class="num">${compact(s.completion_tokens_mean)}</td>
          <td class="num">${compact(s.target_tokens)}</td>
          <td class="num">${num(s.grad_norm)}</td>
          <td class="num">${num(s.ppo_kl)}</td>
          <td class="num">${pct(s.ppo_clip_frac)}</td>
          <td class="num">${num(s.inference_k3)}</td>
          <td class="num">${dur(s.step_time_s)}</td>
          <td class="num">${s.sampler_latency_mean_s}s</td>
        </tr>`).join("")}</tbody>
      </table></div></div>`;
  }

  // Domain composition & verified wins feed
  const doms = v.domain_share || [];
  const maxDom = doms.length ? Math.max(...doms.map(d => d.count)) : 1;
  html += `<div class="grid2">`;
  html += `<div class="card"><h2><span>Verified Rollout Composition by Domain</span><span class="tag">${v.totals.verified_wins} wins</span></h2>
    ${doms.length ? doms.map(d => `<div class="bar-row"><span>${esc(d.domain)}</span><div class="mini-bar"><span style="width:${(d.count / maxDom * 100).toFixed(1)}%"></span></div><span class="num strong">${d.count}</span></div>`).join("") : '<div class="empty">No verified rollouts yet.</div>'}
  </div>`;

  const evs = [...(v.events || [])].reverse();
  const evText = e => {
    switch (e.event) {
      case "run_started": return ["Started", e.detail || ""];
      case "session_started": return ["Cluster connected", "ready"];
      case "training_started": return ["Training started", ""];
      case "step_started": return [`Step ${e.step} started`, ""];
      case "step_training": return [`Step ${e.step} updating policy`, ""];
      case "sampler_publishing": return [`Step ${e.step} publishing weights`, ""];
      case "step_finished": return [`Step ${e.step}${e.total_steps ? " / " + e.total_steps : ""} finished`, e.reward != null ? `reward ${num(e.reward)}` : ""];
      case "checkpoint_saving": return ["Saving checkpoint", `step ${e.step}`];
      case "checkpoint_saved": return ["Checkpoint saved", `step ${e.step}`];
      case "run_finished": return ["Training finished", `${e.steps || 0} steps`];
      default: return [e.event, ""];
    }
  };
  html += `<div class="card"><h2><span>Live Training Timeline</span><span class="tag">${evs.length} milestones</span></h2>
    <table><tbody>${evs.slice(0, 9).map(e => { const [w, i] = evText(e); return `<tr><td style="width:72px;color:var(--muted);font-variant-numeric:tabular-nums">${dur(e.elapsed_s)}</td><td>${esc(w)}</td><td class="num" style="color:var(--muted)">${esc(i)}</td></tr>`; }).join("")}</tbody></table>
  </div></div>`;

  if (v.recent_wins && v.recent_wins.length) {
    html += `<div class="card"><h2><span>Recent Kernel-Verified Proofs & Disproofs</span><span class="tag">Lean 4.36.0 kernel replay</span></h2>
      <table><thead><tr><th>Result</th><th>Domain</th><th>Target Statement</th></tr></thead>
      <tbody>${v.recent_wins.map(w => `<tr>
        <td><span class="badge ${w.outcome === "DISPROVED" ? "disproved" : "proved"}">${esc(w.outcome)}</span></td>
        <td><span class="badge domain">${esc(w.domain)}</span></td>
        <td class="stmt">${esc(w.statement_preview)}</td>
      </tr>`).join("")}</tbody></table></div>`;
  }

  return html;
}

function renderSFTView(v) {
  const steps = v.sft_steps || [];
  let html = `<div class="card"><h2><span>${esc(v.label)}</span><span class="tag">${esc(v.method)}</span></h2>
    <p class="note" style="margin:4px 0 8px">${esc(v.description)}</p>
    ${v.notes ? `<p style="margin:0;font-size:13px"><b>Key finding:</b> ${esc(v.notes)}</p>` : ""}</div>`;
  if (steps.length) {
    html += `<div class="grid2">`;
    html += lineChart("Training Cross-Entropy Loss", "sft / loss", [
      {label: "Loss", color: "var(--accent)", pts: steps.map(s => [s.step, s.loss])}
    ], {yMin: 0});
    html += lineChart("Gradient Norm", "sft / grad_norm", [
      {label: "Grad norm", color: "var(--blue)", pts: steps.map(s => [s.step, s.grad_norm])}
    ], {yMin: 0});
    html += `</div>`;
  }
  return html;
}

function render(D) {
  DATA = D;
  const versions = D.versions || [];
  const activeV = versions.find(v => v.status === "running") || versions[0];
  const anyLive = versions.some(v => v.status === "running");

  const c = D.corpus || {};
  const corpusLine = c.train_v3
    ? `<b>${c.train_v3.total}</b> verified train (${c.train_v3.proved} proved · ${c.train_v3.disproved} disproved) · <b>${(c.eval_v1?.total || 0) + (c.eval_v2_fresh?.total || 0)}</b> frozen held-out eval`
    : "";

  let html = `<div class="hero">
    <div>
      <h1>${esc(D.title || "Coscientist 1")}<span class="pill ${anyLive ? "running" : "finished"}">${anyLive ? '<span class="dot"></span>Live RL' : "Published"}</span></h1>
      <p class="tagline">${esc(D.tagline)}</p>
    </div>
  </div>
  <div class="specs">
    <span><b>Model:</b> ${esc(D.architecture)}</span>
    <span><b>Verifier:</b> ${esc(D.verifier)}</span>
    ${corpusLine ? `<span><b>Corpus:</b> ${corpusLine}</span>` : ""}
  </div>`;

  // Multi-version tabs (All Versions Overview + every individual v)
  html += `<div class="tabs">`;
  html += `<button class="tab${SELECTED === "overview" ? " active" : ""}" data-tab="overview">All Versions (${versions.length})</button>`;
  for (const v of versions) {
    html += `<button class="tab${SELECTED === v.id ? " active" : ""}" data-tab="${esc(v.id)}">${v.status === "running" ? '<span class="mini-dot"></span>' : ""}${esc(v.label)}</button>`;
  }
  html += `</div>`;

  if (SELECTED === "overview") {
    html += renderBenchmarkTable(versions, activeV ? activeV.id : "");
    // Progression chart across evaluated versions
    const evalSeq = [...versions].reverse().filter(v => v.eval);
    if (evalSeq.length >= 2) {
      html += `<div class="grid2">`;
      html += lineChart("Benchmark Progression Across Versions", "eval / solve_rate", [
        {label: "Overall solve rate", color: "var(--accent)", pts: evalSeq.map((v, i) => [i + 1, v.eval.solve_rate])},
        {label: "Disproved (anti-sycophancy)", color: "var(--teal)", pts: evalSeq.map((v, i) => [i + 1, v.eval.disproved_ok / Math.max(1, v.eval.disproved_n)])}
      ], {yMin: 0, yMax: 1, isPct: true});
      html += lineChart("Efficiency & Clean Framing", "eval / malformed_rate", [
        {label: "Malformed turn rate", color: "var(--bad)", pts: evalSeq.map((v, i) => [i + 1, v.eval.malformed_rate])}
      ], {yMin: 0, yMax: 1, isPct: true});
      html += `</div>`;
    }
    if (activeV && activeV.rl_steps) {
      html += `<div class="section-label">Active Live Training · ${esc(activeV.label)}</div>`;
      html += renderRLView(activeV);
    }
  } else {
    const v = versions.find(x => x.id === SELECTED) || activeV;
    if (v) {
      html += v.rl_steps ? renderRLView(v) : renderSFTView(v);
      html += renderBenchmarkTable(versions, v.id);
    }
  }

  const pubTime = D.published_at ? new Date(D.published_at * 1000).toUTCString() : "";
  html += `<footer><span>Coscientist 1 · Open Verifiable Lean 4 Post-Training Telemetry</span><span>Last synced: ${esc(pubTime)}</span></footer>`;
  app.innerHTML = html;

  app.querySelectorAll("[data-tab]").forEach(btn => {
    btn.addEventListener("click", () => { SELECTED = btn.dataset.tab; render(DATA); });
  });
}

render(DATA);
setInterval(() => {
  const el = document.getElementById("live-elapsed");
  if (el && el.dataset.start) el.textContent = dur(Date.now() / 1000 - Number(el.dataset.start));
}, 1000);
setInterval(() => {
  fetch("/status.json", {cache: "no-store"}).then(r => r.ok ? r.json() : null).then(d => { if (d) render(d); }).catch(() => {});
}, 30000);
</script></body></html>
"""


def _assert_clean_public_output(text: str, label: str) -> None:
    for pat in FORBIDDEN_LEAK_PATTERNS:
        m = pat.search(text)
        if m:
            raise RuntimeError(f"Sanitization check failed in {label}: matched forbidden token {m.group(0)!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate and deploy Coscientist 1 multi-version dashboard to coscientist.app.")
    ap.add_argument("--deploy", action="store_true", help="Deploy site/ to production on Vercel.")
    args = ap.parse_args()

    payload = build_site_payload()
    json_str = json.dumps(payload, indent=2)
    inline_json = json.dumps(payload).replace("</", "<\\/")
    html_str = HTML_TEMPLATE.replace("__INLINE_JSON__", inline_json)

    _assert_clean_public_output(json_str, "status.json")
    _assert_clean_public_output(html_str, "index.html")

    SITE_DIR.mkdir(parents=True, exist_ok=True)
    (SITE_DIR / "status.json").write_text(json_str + "\n", encoding="utf-8")
    (SITE_DIR / "index.html").write_text(html_str, encoding="utf-8")
    print(
        f"[site] Built sanitized Coscientist 1 dashboard -> {SITE_DIR / 'index.html'} "
        f"({len(payload['versions'])} versions, active={payload['active_version_id']})",
        flush=True,
    )

    if args.deploy:
        proc = subprocess.run(["vercel", "deploy", "--prod", "--yes"], cwd=str(SITE_DIR), check=False)
        return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
