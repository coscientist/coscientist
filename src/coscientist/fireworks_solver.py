from __future__ import annotations

import concurrent.futures
import threading
import time
from typing import Any

from coscientist.fireworks_guard import (
    BillingGuardError,
    FreeSessionGuard,
    future_result_once,
    is_clean_parse_termination,
)
from coscientist.harness import ModelTurnOutput


class GuardedFreeSessionSolver:
    """
    Executable `SolverModel` backed by an owned checkpoint inside an active Fireworks
    Free Serverless Training session (`training_tier="free"`, $0 active-session sampling).

    Security & methodology invariants:
      - Checks wall-clock `deadline_s` BEFORE creating any sampler or submitting requests (Astra H11).
      - Synchronizes `guard.assert_free_sampling_allowed(checkpoint_path)` under a lock
        immediately before `create_sampling_client` AND inside the worker immediately before
        `sampler.sample(...)` so a closed guard/solver can never execute a late sample (Astra H11).
      - Uses `future_result_once` (never invokes `fut.result()` twice on internal `TypeError` — Astra H1).
      - Propagates `termination_clean` & `termination_raw` from `renderer.parse_response` so
        malformed outputs are never misclassified as natural surrender (Astra Gate 3).
      - Preserves token-native `prompt_token_ids`, `completion_token_ids`, and `completion_logprobs`.
    """

    def __init__(
        self,
        *,
        guard: FreeSessionGuard,
        service: Any,
        checkpoint_path: str,
        tokenizer: Any,
        renderer: Any,
        tinker_module: Any,
        get_text_content_fn: Any,
        temperature: float = 0.0,
        max_completion_cap: int = 4096,
    ) -> None:
        self.guard = guard
        self.service = service
        self.checkpoint_path = checkpoint_path
        self.tokenizer = tokenizer
        self.renderer = renderer
        self._tinker = tinker_module
        self._get_text_content = get_text_content_fn
        self.temperature = temperature
        self.max_completion_cap = max_completion_cap
        self._sampler: Any = None
        self._closed: bool = False
        self._lock = threading.RLock()

    def _ensure_sampler(self) -> Any:
        with self._lock:
            if self._closed:
                raise BillingGuardError("BLOCKED: GuardedFreeSessionSolver is closed.")
            self.guard.assert_free_sampling_allowed(self.checkpoint_path)
            if self._sampler is None:
                self._sampler = self.service.create_sampling_client(
                    model_path=self.checkpoint_path,
                    tokenizer=self.tokenizer,
                )
            return self._sampler

    def count_prompt_tokens(self, messages: list[dict[str, str]]) -> int:
        prompt = self.renderer.build_generation_prompt(messages)
        if hasattr(prompt, "length"):
            return int(prompt.length)
        if hasattr(prompt, "to_ints"):
            return len(prompt.to_ints())
        if isinstance(prompt, list):
            return len(prompt)
        raise TypeError(f"Cannot determine exact token length from rendered prompt type {type(prompt).__name__}")

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        remaining_tokens: int,
        deadline_s: float | None = None,
    ) -> ModelTurnOutput:
        with self._lock:
            if self._closed:
                raise BillingGuardError("BLOCKED: GuardedFreeSessionSolver is closed.")

        # Enforce deadline BEFORE creating a sampler or building a prompt (Astra H11)!
        if deadline_s is not None and time.monotonic() >= deadline_s:
            raise TimeoutError("Wall-clock deadline already expired before sampling.")

        sampler = self._ensure_sampler()

        if deadline_s is not None and time.monotonic() >= deadline_s:
            raise TimeoutError("Wall-clock deadline expired after sampler initialization.")

        prompt = self.renderer.build_generation_prompt(messages)
        prompt_token_ids: list[int] | None = None
        if hasattr(prompt, "to_ints"):
            prompt_token_ids = list(prompt.to_ints())
            prompt_len = len(prompt_token_ids)
        elif hasattr(prompt, "length"):
            prompt_len = int(prompt.length)
        else:
            prompt_len = len(prompt) if isinstance(prompt, list) else 0

        max_tokens = max(1, min(int(remaining_tokens), self.max_completion_cap))

        if deadline_s is not None and time.monotonic() >= deadline_s:
            raise TimeoutError("Wall-clock deadline expired before sampling submission.")

        def _do_sample() -> Any:
            with self._lock:
                if self._closed or self._sampler is not sampler:
                    raise BillingGuardError("BLOCKED: Solver closed before sample() submission.")
                if deadline_s is not None and time.monotonic() >= deadline_s:
                    raise TimeoutError("Wall-clock deadline expired inside sampling worker.")
                # Fresh synchronized fail-closed billing & liveness reconciliation right before sample()!
                self.guard.assert_free_sampling_allowed(self.checkpoint_path)
                rem_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
                if rem_s <= 0:
                    raise TimeoutError("Wall-clock deadline expired before sample() submission.")
                fut = sampler.sample(
                    prompt=prompt,
                    num_samples=1,
                    sampling_params=self._tinker.SamplingParams(
                        max_tokens=max_tokens,
                        temperature=self.temperature,
                        stop=self.renderer.get_stop_sequences(),
                    ),
                )
            wait_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
            return future_result_once(fut, wait_s)

        timeout_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
        if timeout_s <= 0:
            raise TimeoutError("Wall-clock deadline already expired before sampling.")

        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        f = ex.submit(_do_sample)
        try:
            out = f.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError(f"Sampler call exceeded deadline ({timeout_s:.3f}s).") from exc
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        if deadline_s is not None and time.monotonic() > deadline_s:
            raise TimeoutError("Wall-clock deadline exceeded while waiting for sampler output.")

        seq = out.sequences[0]
        comp_tokens = list(seq.tokens)
        comp_logprobs = list(seq.logprobs) if getattr(seq, "logprobs", None) is not None else None
        msg, term = self.renderer.parse_response(comp_tokens)
        text = self._get_text_content(msg)
        term_clean = is_clean_parse_termination(term)

        return ModelTurnOutput(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=len(comp_tokens),
            prompt_token_ids=prompt_token_ids,
            completion_token_ids=comp_tokens,
            completion_logprobs=comp_logprobs,
            termination_clean=term_clean,
            termination_raw=str(term),
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            sampler = self._sampler
            self._sampler = None
        if sampler is not None:
            sampler.close()
