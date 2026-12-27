#!/usr/bin/env python3
"""
Promote a Fireworks Free-Tier DCP checkpoint permanently into a named Fireworks model
(`accounts/<account_id>/models/<output_model_id>`) at $0 via a short-lived Free Training
session (immune to the ~96-hour Free-Tier DCP durable-storage TTL!).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from coscientist.fireworks_guard import (
    BillingGuardError,
    FireworksRunConfig,
    FreeSessionGuard,
    INKLING_BASE_MODEL,
    INKLING_RENDERER,
    INKLING_TOKENIZER_MODEL,
    build_active_free_session_probe,
    close_rest_client_synchronously,
    close_service_synchronously,
    future_result_once,
    redact_secrets,
)


def _load_state_with_retry(tc: Any, dcp_path: str, max_attempts: int = 4) -> None:
    for att in range(1, max_attempts + 1):
        try:
            future_result_once(tc.load_state(dcp_path), 600.0)
            return
        except Exception as exc:
            if isinstance(exc, BillingGuardError) or att >= max_attempts:
                raise
            wait_s = 15.0 * att
            print(f"[promote] Transient load_state failure ({att}/{max_attempts}, sleep {wait_s:.0f}s): {exc}", flush=True)
            time.sleep(wait_s)


def main() -> int:
    ap = argparse.ArgumentParser(description="Promote a Fireworks DCP checkpoint permanently at $0.")
    ap.add_argument("--dcp", required=True, help="Full DCP path, e.g. sunghyuncho/run-.../d1")
    ap.add_argument("--output-model-id", required=True, help="Permanent model ID, e.g. coscientist-1p0-distill-v12")
    ap.add_argument("--account-id", default="sunghyuncho")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--train-unembed", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    args = ap.parse_args()

    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY is not set.")

    cfg = FireworksRunConfig(
        account_id=args.account_id,
        base_model=INKLING_BASE_MODEL,
        tokenizer_model=INKLING_TOKENIZER_MODEL,
        renderer_name=INKLING_RENDERER,
        training_tier="free",
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        train_unembed=args.train_unembed,
        max_seq_len=args.max_seq_len,
        output_model_id=args.output_model_id,
    )
    cfg.assert_fail_closed_billing(require_free_only=True)

    from fireworks.training.sdk import FireworksClient, FiretitanServiceClient

    fw: Any = None
    service: Any = None
    session_name: str | None = None
    result: dict[str, Any] = {
        "dcp": args.dcp,
        "output_model_id": args.output_model_id,
        "promoted_model": None,
        "verified_state": None,
        "session_deleted": False,
        "error": None,
    }
    try:
        fw = FireworksClient(api_key=api_key)
        if fw.account_id != cfg.account_id:
            raise BillingGuardError(f"Account mismatch: {fw.account_id!r} != {cfg.account_id!r}")

        session_id = f"ts-{uuid.uuid4().hex}"
        marker = f"cosci-promote-{args.output_model_id}"[:63]
        reserved = fw.reserve_training_session(session_id, display_name=marker)
        session_name = str(reserved.get("name") or f"accounts/{cfg.account_id}/trainingSessions/{session_id}")
        print(f"[promote] Reserved free session: {session_name}", flush=True)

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
        run_id = getattr(tc, "run_id", None)
        client_sid = getattr(tc, "session_id", None)
        probe = build_active_free_session_probe(
            cfg=cfg, fw=fw, service=service, tc=tc,
            session_name=session_name, run_id=run_id, client_session_id=client_sid,
        )
        guard = FreeSessionGuard(
            config=cfg,
            training_session_name=session_name,
            run_id=run_id,
            client_session_id=client_sid,
            session_active_probe=probe,
        )

        print(f"[promote] Loading DCP: {args.dcp}", flush=True)
        _load_state_with_retry(tc, args.dcp)

        print("[promote] Saving sampler checkpoint s1...", flush=True)
        s_res = future_result_once(tc.save_weights_for_sampler("s1"), 600.0)
        guard.register_sampler_checkpoint("s1", s_res.path)
        s1_qual = guard.qualified_sampler_name("s1")
        expected_cname = f"{run_id}-{s1_qual}"

        poll_end = time.monotonic() + 180.0
        chosen_name: str | None = None
        while time.monotonic() < poll_end:
            rows = fw.list_training_session_checkpoints(session_name) or []
            for r in rows:
                if r.get("promotable") is True and r.get("checkpointName") == expected_cname:
                    chosen_name = r.get("name")
                    break
            if chosen_name:
                break
            time.sleep(3.0)
        if not chosen_name:
            raise RuntimeError(f"Promotable checkpoint {expected_cname!r} did not appear within 180s.")

        print(f"[promote] Promoting {chosen_name} -> {args.output_model_id}", flush=True)
        prom = fw.promote_session_checkpoint(
            name=chosen_name,
            output_model_id=args.output_model_id,
            base_model=cfg.base_model,
        )
        promoted = prom.get("name") if isinstance(prom, dict) else str(prom)
        result["promoted_model"] = promoted

        # Verify permanent model READY via REST GET
        model_url = f"https://api.fireworks.ai/v1/accounts/{cfg.account_id}/models/{args.output_model_id}"
        for _ in range(30):
            try:
                req = urllib.request.Request(model_url, headers={"Authorization": f"Bearer {api_key}"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    md = json.loads(resp.read().decode())
                state = md.get("state")
                result["verified_state"] = state
                if state == "READY":
                    break
            except Exception:
                pass
            time.sleep(3.0)
        print(f"[promote] SUCCESS: {promoted} state={result['verified_state']}", flush=True)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
        print(f"[promote] ERROR: {result['error']}", file=sys.stderr, flush=True)
    finally:
        if service is not None:
            try:
                close_service_synchronously(service)
            except Exception:
                pass
        if session_name is not None and fw is not None:
            try:
                fw.delete_training_session(session_name)
                result["session_deleted"] = True
                print(f"[promote] Deleted free session: {session_name}", flush=True)
            except Exception as exc:
                print(f"[promote] session delete error: {redact_secrets(str(exc))}", file=sys.stderr, flush=True)
        if fw is not None:
            try:
                close_rest_client_synchronously(fw)
            except Exception:
                pass
        print(json.dumps(result, indent=2), flush=True)
    return 0 if result["error"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
