#!/usr/bin/env python3
"""
Verify LaTeX mathematical writing and KaTeX-parseable compilation on a Coscientist 1
checkpoint at $0 using an active Fireworks free serverless training session.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from coscientist.fireworks_guard import (
    FireworksRunConfig,
    close_rest_client_synchronously,
    close_sampler_synchronously,
    close_service_synchronously,
    future_result_once,
)

PROMPTS: list[dict[str, str]] = [
    {
        "id": "latex_proved_subadditivity_sqrt",
        "kind": "proof",
        "prompt": (
            "Write a concise, rigorous proof in LaTeX of the following theorem: "
            "for all $x, y \\in \\mathbb{R}$ with $x \\ge 0$ and $y \\ge 0$, "
            "$\\sqrt{x + y} \\le \\sqrt{x} + \\sqrt{y}$. "
            "Use standard inline `$...$` and display `$$...$$` LaTeX math (no preamble)."
        ),
    },
    {
        "id": "latex_disproved_bounded_seq",
        "kind": "disproof",
        "prompt": (
            "Determine whether the following claim is true or false, and write a complete "
            "LaTeX proof or counterexample (no preamble): "
            "Every bounded sequence $(a_n)_{n=1}^{\\infty}$ of real numbers converges."
        ),
    },
    {
        "id": "latex_epsilon_delta_square",
        "kind": "proof",
        "prompt": (
            "Prove in clean LaTeX using an $\\varepsilon$-$\\delta$ argument (with `\\forall`, "
            "`\\exists`, and `align*` inside `$$...$$`, no preamble) that $f(x) = x^2$ is "
            "continuous at $x_0 = 2$."
        ),
    },
    {
        "id": "latex_lean_translation",
        "kind": "translation",
        "prompt": (
            "Translate this Lean 4 statement and give a complete human-readable LaTeX proof "
            "(no preamble, using `$...$` and `$$...$$`): "
            "`theorem target : ∀ (x y : ℝ), 2 * x * y ≤ x ^ 2 + y ^ 2`."
        ),
    },
]

MATH_BLOCK_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$)"
)


def _extract_math_expressions(text: str) -> list[dict[str, Any]]:
    exprs: list[dict[str, Any]] = []
    for m in MATH_BLOCK_RE.finditer(text):
        tok = m.group(0)
        if tok.startswith("$$") and tok.endswith("$$"):
            exprs.append({"tex": tok[2:-2].strip(), "display": True})
        elif tok.startswith("\\[") and tok.endswith("\\]"):
            exprs.append({"tex": tok[2:-2].strip(), "display": True})
        elif tok.startswith("\\(") and tok.endswith("\\)"):
            exprs.append({"tex": tok[2:-2].strip(), "display": False})
        elif tok.startswith("$") and tok.endswith("$"):
            exprs.append({"tex": tok[1:-1].strip(), "display": False})
    return exprs


def _validate_with_katex(exprs: list[dict[str, Any]]) -> dict[str, Any]:
    script = r"""
import katex from "katex";
const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const items = JSON.parse(Buffer.concat(chunks).toString("utf8"));
const errors = [];
for (const item of items) {
  try {
    katex.renderToString(item.tex, { displayMode: !!item.display, throwOnError: true, strict: "ignore" });
  } catch (err) {
    errors.push({ tex: item.tex.slice(0, 120), error: String(err?.message || err) });
  }
}
console.log(JSON.stringify({ total: items.length, valid: items.length - errors.length, errors }));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(SITE_DIR),
        input=json.dumps(exprs).encode("utf-8"),
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify LaTeX capability of Coscientist 1 at $0.")
    ap.add_argument("--resume-dcp", default=None, help="Optional DCP checkpoint to test (default: base Inkling-2-Small).")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument(
        "--train-unembed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable LoRA on unembed/lm_head (set --train-unembed when loading RLVR DCP checkpoints trained with train_unembed=True).",
    )
    ap.add_argument("--reasoning-effort", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--account-id", default=os.environ.get("FIREWORKS_ACCOUNT_ID", "sunghyuncho"))
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    from fireworks.training import tinker
    from fireworks.training.sdk import FireworksClient, FiretitanServiceClient
    from training.renderer import get_text_content
    from training.renderer.inkling2 import Inkling2Renderer
    from training.utils.tokenizers import load_tokenizer

    cfg = FireworksRunConfig(
        account_id=args.account_id,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        train_unembed=args.train_unembed,
    )
    tok = load_tokenizer(cfg.tokenizer_model)
    renderer = Inkling2Renderer(tok, reasoning_effort=args.reasoning_effort)

    api_key = os.environ["FIREWORKS_API_KEY"]
    fw = FireworksClient(api_key=api_key)
    service: Any = None
    session_name: str | None = None
    sampler: Any = None

    try:
        sid = f"ts-{uuid.uuid4().hex}"
        marker = f"cosci-latex-{int(time.time())}"
        reserved = fw.reserve_training_session(sid, display_name=marker)
        session_name = str(reserved.get("name") or f"accounts/{cfg.account_id}/trainingSessions/{sid}")
        service = FiretitanServiceClient.from_reserved_training_session(
            session_name,
            expected_display_name=marker,
            api_key=api_key,
        )
        tc = service.create_lora_training_client(
            base_model=cfg.base_model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            train_unembed=cfg.train_unembed,
            training_tier="free",
        )
        if args.resume_dcp:
            print(f"[latex] Loading DCP: {args.resume_dcp}", flush=True)
            future_result_once(tc.load_state(args.resume_dcp), 600.0)
        s_res = future_result_once(tc.save_weights_for_sampler("latex-probe"), 600.0)
        ckpt_path = s_res.path
        sampler = service.create_sampling_client(model_path=ckpt_path, tokenizer=tok)

        results: list[dict[str, Any]] = []
        for item in PROMPTS:
            t0 = time.monotonic()
            msgs = [
                {
                    "role": "system",
                    "content": "You are Coscientist 1, a rigorous mathematical analysis assistant. Answer concisely using valid KaTeX-compatible LaTeX math.",
                },
                {"role": "user", "content": item["prompt"]},
            ]
            prompt_input = renderer.build_generation_prompt(msgs)
            params = tinker.SamplingParams(
                max_tokens=args.max_tokens,
                temperature=0.0,
                stop=renderer.get_stop_sequences(),
            )
            sample_res = future_result_once(
                sampler.sample(prompt=prompt_input, num_samples=1, sampling_params=params),
                180.0,
            )
            seq = sample_res.sequences[0]
            parsed, _ = renderer.parse_response(seq.tokens)
            text = get_text_content(parsed)
            exprs = _extract_math_expressions(text)
            katex_res = _validate_with_katex(exprs)
            dt = round(time.monotonic() - t0, 1)
            row = {
                "id": item["id"],
                "kind": item["kind"],
                "wall_s": dt,
                "math_blocks": katex_res["total"],
                "katex_valid": katex_res["valid"],
                "katex_errors": katex_res["errors"],
                "passed": katex_res["total"] >= 2 and len(katex_res["errors"]) == 0,
                "output": text,
            }
            results.append(row)
            print(
                f"  [{item['id']}] passed={row['passed']} blocks={row['katex_valid']}/{row['math_blocks']} ({dt}s)",
                flush=True,
            )

        summary = {
            "checkpoint": args.resume_dcp or "base",
            "train_unembed": cfg.train_unembed,
            "passed": sum(1 for r in results if r["passed"]),
            "total": len(results),
            "total_math_blocks": sum(r["math_blocks"] for r in results),
            "valid_math_blocks": sum(r["katex_valid"] for r in results),
            "results": results,
        }
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)
        return 0 if summary["passed"] == summary["total"] else 1
    finally:
        if sampler is not None:
            try:
                close_sampler_synchronously(sampler)
            except Exception:
                pass
        if service is not None:
            try:
                close_service_synchronously(service)
            except Exception:
                pass
        if session_name:
            try:
                fw.delete_training_session(session_name)
                print(f"[cleanup] Deleted free session: {session_name}", flush=True)
            except Exception as exc:
                print(f"[cleanup] Failed deleting {session_name}: {exc}", flush=True)
        try:
            close_rest_client_synchronously(fw)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
