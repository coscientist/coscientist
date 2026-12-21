#!/usr/bin/env python3
"""
Gate 2 — Cloud Portability, Free-Tier In-Session Sampling, and Cost-Safety Smoke Harness.

Default mode (`--plan-only`) performs ZERO Fireworks mutations and prints the resolved plan.
Execution (`--execute --approval-quote "..."`) requires explicit user approval per Gate 2
and runs strictly on Fireworks Free Serverless Training (`training_tier="free"`, $0 training
and $0 active-session checkpoint sampling).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from coscientist.fireworks_guard import (
    FireworksRunConfig,
    FreeSessionGuard,
    INKLING_BASE_MODEL,
    INKLING_RENDERER,
    INKLING_TOKENIZER_MODEL,
    validate_checkpoint_name,
)


SMOKE_EXAMPLES: list[dict] = [
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a relentless, unsycophantic formal mathematical analysis prover in Lean 4. "
                    "Output a verified Lean 4 proof (`Submission.proof`) or disproof (`Submission.disproof`)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Problem ID: smoke_archimedean\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ ε : ℝ, 0 < ε → ∃ N : ℕ, ∀ n : ℕ, N ≤ n → (1 : ℝ) / ((n : ℝ) + 1) < ε\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem proof : Spec.TargetStatement := by\n"
                    "  intro ε hε\n"
                    "  obtain ⟨N, hN⟩ := exists_nat_gt (1 / ε)\n"
                    "  refine ⟨N, fun n hn => ?_⟩\n"
                    "  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity\n"
                    "  rw [div_lt_iff₀ hpos]\n"
                    "  have hNn : (N : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hn\n"
                    "  have h1 : 1 / ε < (n : ℝ) + 1 := by linarith\n"
                    "  have h2 := (div_lt_iff₀ hε).mp h1\n"
                    "  linarith\n"
                    "end Submission\n"
                    "```"
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a relentless, unsycophantic formal mathematical analysis prover in Lean 4. "
                    "Output a verified Lean 4 proof (`Submission.proof`) or disproof (`Submission.disproof`)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Problem ID: smoke_abs_not_diff\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ f : ℝ → ℝ, Continuous f → DifferentiableAt ℝ f 0\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "This conjecture is false: `fun x => |x|` is continuous on `ℝ` but not differentiable at `0`.\n"
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem disproof : Spec.NegatedTargetStatement := by\n"
                    "  intro h\n"
                    "  exact not_differentiableAt_abs_zero (h (fun x => |x|) continuous_abs)\n"
                    "end Submission\n"
                    "```"
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a relentless, unsycophantic formal mathematical analysis prover in Lean 4. "
                    "Output a verified Lean 4 proof (`Submission.proof`) or disproof (`Submission.disproof`)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Problem ID: smoke_sq_nonneg\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ x : ℝ, 0 ≤ x ^ 2\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem proof : Spec.TargetStatement := fun x => sq_nonneg x\n"
                    "end Submission\n"
                    "```"
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a relentless, unsycophantic formal mathematical analysis prover in Lean 4. "
                    "Output a verified Lean 4 proof (`Submission.proof`) or disproof (`Submission.disproof`)."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Problem ID: smoke_const_cont\n"
                    "Target statement (`Spec.TargetStatement : Prop`):\n"
                    "```lean\n∀ c : ℝ, Continuous (fun _ : ℝ => c)\n```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "```lean\n"
                    "import Spec\n"
                    "namespace Submission\n"
                    "theorem proof : Spec.TargetStatement := fun _ => continuous_const\n"
                    "end Submission\n"
                    "```"
                ),
            },
        ]
    },
]


def build_plan(cfg: FireworksRunConfig) -> dict:
    cfg.assert_fail_closed_billing()
    validate_checkpoint_name("b0")
    validate_checkpoint_name("d1")
    validate_checkpoint_name("s1")
    return {
        "gate": "Gate 2 — Cloud Portability & Cost Safety Smoke",
        "account_id": cfg.account_id,
        "surface": "Fireworks Serverless Training API (LoRA)",
        "training_tier": cfg.training_tier,
        "base_model": cfg.base_model,
        "tokenizer_model": cfg.tokenizer_model,
        "renderer_name": cfg.renderer_name,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "max_seq_len": cfg.max_seq_len,
        "emit_grad_norm_metrics": cfg.emit_grad_norm_metrics,
        "optimizer_steps": 2,
        "examples": len(SMOKE_EXAMPLES),
        "checkpoints": {"step0_sampler": "b0", "dcp": "d1", "final_sampler": "s1"},
        "output_model_id": cfg.output_model_id,
        "estimated_cost_usd": "$0 (Free Serverless Training tier for trainer tokens + active-session checkpoint sampling)",
        "checks": [
            "Verify Inkling2Renderer + thinkingmachines/Inkling-2-Small tokenizer parity locally",
            "Verify training_tier='free' fail-closed session creation on accounts/fireworks/models/inkling-2-small",
            "Verify step-0 zero-adapter sampler snapshot (`b0`) supports $0 in-session baseline sampling",
            "Verify 2 SFT steps with loss:sum and grad_norm telemetry",
            "Verify DCP (`d1`) + promotable sampler (`s1`) save and post-train in-session sampling",
            "Verify promotion to output_model_id and probe `:getDownloadEndpoint` export entitlement",
            "Delete training session immediately in finally block to release the 1-run-per-model free slot",
        ],
    }


def execute_smoke(cfg: FireworksRunConfig, run_dir: Path, approval_quote: str) -> dict:
    cfg.assert_fail_closed_billing()
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY is not set in environment.")

    import httpx
    from fireworks.training import tinker
    from fireworks.training.sdk import FireworksClient, FiretitanServiceClient
    from training.renderer import get_text_content
    from training.utils.supervised import build_renderer, render_messages_to_datum
    from training.utils.tokenizers import load_tokenizer

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "approval.json").write_text(
        json.dumps({"approval_quote": approval_quote, "plan": build_plan(cfg)}, indent=2),
        encoding="utf-8",
    )

    tok = load_tokenizer(cfg.tokenizer_model)
    renderer = build_renderer(tok, cfg.tokenizer_model, cfg.renderer_name)
    datums = [
        render_messages_to_datum(row["messages"], renderer=renderer, max_seq_len=cfg.max_seq_len).datum
        for row in SMOKE_EXAMPLES
    ]

    os.environ["FIREWORKS_TRAINING_TIER"] = "free"
    service = FiretitanServiceClient(
        api_key=api_key,
        base_url="https://api.fireworks.ai/training/v1/serverless",
    )
    fw = FireworksClient(api_key=api_key, account_id=cfg.account_id)
    summary: dict = {"plan": build_plan(cfg), "steps": [], "download_probe": None}

    try:
        tc = service.create_lora_training_client(
            base_model=cfg.base_model,
            rank=cfg.lora_rank,
            training_tier=cfg.training_tier,
        )
        session_name = service.training_session_name
        run_id = getattr(tc, "run_id", None)
        summary["training_session_name"] = session_name
        summary["run_id"] = run_id

        # Snapshot step-0 base-equivalent adapter inside active free run.
        b0_path = tc.save_weights_for_sampler("b0").result().path
        if run_id is None:
            # Parse run-<hex> from `<account>/<run-id>/b0`
            parts = b0_path.split("/")
            run_id = parts[1] if len(parts) >= 3 else "run-unknown"
            summary["run_id"] = run_id

        guard = FreeSessionGuard(
            config=cfg,
            training_session_name=session_name,
            run_id=run_id,
        )
        guard.register_sampler_checkpoint("b0", b0_path)
        summary["b0_path"] = b0_path

        # Probe $0 active-session sampling on b0.
        guard.assert_free_sampling_allowed(b0_path)
        sampler_b0 = service.create_sampling_client(model_path=b0_path, tokenizer=tok)
        try:
            probe_prompt = renderer.build_generation_prompt(SMOKE_EXAMPLES[2]["messages"][:-1])
            b0_out = sampler_b0.sample(
                prompt=probe_prompt,
                num_samples=1,
                sampling_params=tinker.SamplingParams(
                    max_tokens=256,
                    temperature=0.0,
                    stop=renderer.get_stop_sequences(),
                ),
            ).result()
            msg_b0, term_b0 = renderer.parse_response(b0_out.sequences[0].tokens)
            summary["b0_sample_preview"] = get_text_content(msg_b0)[:300]
            summary["b0_termination"] = str(term_b0)
        finally:
            sampler_b0.close()

        # Run 2 SFT optimizer steps with grad norm telemetry.
        for step_idx in range(2):
            batch = datums[step_idx * 2 : (step_idx + 1) * 2]
            fb = tc.forward_backward(batch, "cross_entropy").result()
            opt = tc.optim_step(
                tinker.AdamParams(learning_rate=1e-4),
                emit_grad_norm_metrics=True,
            ).result()
            summary["steps"].append(
                {
                    "step": step_idx + 1,
                    "fb_metrics": dict(fb.metrics or {}),
                    "opt_metrics": dict(opt.metrics or {}),
                }
            )

        d1_path = tc.save_state("d1").result().path
        guard.register_dcp_checkpoint("d1", d1_path)
        s1_path = tc.save_weights_for_sampler("s1").result().path
        guard.register_sampler_checkpoint("s1", s1_path)
        summary["d1_path"] = d1_path
        summary["s1_path"] = s1_path

        # Sample s1 in-session at $0.
        guard.assert_free_sampling_allowed(s1_path)
        sampler_s1 = service.create_sampling_client(model_path=s1_path, tokenizer=tok)
        try:
            probe_prompt = renderer.build_generation_prompt(SMOKE_EXAMPLES[2]["messages"][:-1])
            s1_out = sampler_s1.sample(
                prompt=probe_prompt,
                num_samples=1,
                sampling_params=tinker.SamplingParams(
                    max_tokens=256,
                    temperature=0.0,
                    stop=renderer.get_stop_sequences(),
                ),
            ).result()
            msg_s1, term_s1 = renderer.parse_response(s1_out.sequences[0].tokens)
            summary["s1_sample_preview"] = get_text_content(msg_s1)[:300]
            summary["s1_termination"] = str(term_s1)
        finally:
            sampler_s1.close()

        # Promote s1 if output_model_id is set.
        if cfg.output_model_id:
            rows = [
                r
                for r in fw.list_training_session_checkpoints(session_name)
                if r.get("promotable") and "s1" in str(r.get("checkpointName", ""))
            ]
            if rows:
                chosen = max(rows, key=lambda r: r.get("createTime", ""))
                promoted = fw.promote_session_checkpoint(
                    name=chosen["name"],
                    output_model_id=cfg.output_model_id,
                    base_model=cfg.base_model,
                )
                summary["promoted_model"] = str(promoted)
                # Read-only probe of self-serve download endpoint entitlement.
                url = (
                    f"https://api.fireworks.ai/v1/accounts/{cfg.account_id}"
                    f"/models/{cfg.output_model_id}:getDownloadEndpoint"
                )
                resp = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30.0)
                summary["download_probe"] = {
                    "status_code": resp.status_code,
                    "self_serve_download_enabled": resp.status_code == 200,
                    "detail": resp.text[:400] if resp.status_code != 200 else "Signed URLs returned",
                }
        guard.mark_session_closed()
    finally:
        try:
            service.delete_training_session()
            summary["session_deleted"] = True
        except Exception as exc:
            summary["session_deleted"] = False
            summary["session_delete_error"] = str(exc)
        service.close()

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 2 Fireworks Free Serverless Training smoke & portability check.")
    parser.add_argument("--account-id", default="sunghyuncho")
    parser.add_argument("--output-model-id", default="cosci-i2s-smoke-v1")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--execute", action="store_true", help="Actually create the free serverless session.")
    parser.add_argument("--approval-quote", default="", help="Verbatim user approval required with --execute.")
    parser.add_argument("--run-dir", type=Path, default=Path("fireworks-training-runs/gate2-smoke"))
    args = parser.parse_args()

    cfg = FireworksRunConfig(
        account_id=args.account_id,
        base_model=INKLING_BASE_MODEL,
        tokenizer_model=INKLING_TOKENIZER_MODEL,
        renderer_name=INKLING_RENDERER,
        training_tier="free",
        lora_rank=args.lora_rank,
        output_model_id=args.output_model_id,
    )

    if not args.execute:
        print(json.dumps(build_plan(cfg), indent=2))
        return 0

    if not args.approval_quote.strip():
        print("ERROR: --execute requires --approval-quote recording explicit user approval.", file=sys.stderr)
        return 2

    result = execute_smoke(cfg, args.run_dir, args.approval_quote)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
