from __future__ import annotations

import concurrent.futures
import threading
import time
from typing import Any

from coscientist.fireworks_guard import (
    BillingGuardError,
    FreeSessionGuard,
    close_sampler_synchronously,
    future_result_once,
    is_clean_parse_termination,
    sampler_has_pending_work,
)
from coscientist.harness import ModelTurnOutput


class GuardedFreeSessionSolver:
    """
    Executable `SolverModel` backed by an owned checkpoint inside an active Fireworks
    Free Serverless Training session (`training_tier="free"`, $0 active-session sampling).

    Security, lifecycle & methodology invariants:
      - Checks wall-clock `deadline_s` BEFORE creating any sampler or submitting requests (Astra H11).
      - Synchronizes `guard.assert_free_sampling_allowed(checkpoint_path)` under a lock
        immediately before `create_sampling_client` AND inside the worker immediately before
        `sampler.sample(...)` so a closed guard/solver can never execute a late sample (Astra H11).
      - Tracks EVERY in-flight `generate` call, background worker future, and SDK `sample()` future.
        `cancel_in_flight()` aborts timed-out SDK futures immediately; `close(timeout_s=...)`
        marks the solver closed, cancels all SDK futures, calls `close_sampler_synchronously`
        (`drain_timeout_s=0.0`) so `FiretitanSamplingClient` terminates all pending requests
        synchronously, and waits for ALL tracked worker threads to drain BEFORE returning so
        no sample can ever remain pending or arrive after `delete_training_session()` (Astra Pass 4!).
      - Uses `future_result_once` (never invokes `fut.result()` twice on internal `TypeError` — Astra H1).
      - Propagates `termination_clean` & `termination_raw` from `renderer.parse_response`.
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
        self._idle_cond = threading.Condition(self._lock)
        self._in_flight_generates: int = 0
        self._active_workers: set[concurrent.futures.Future[Any]] = set()
        self._active_sdk_futures: dict[int, Any] = {}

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

    def cancel_in_flight(self) -> None:
        """Proactively cancel any currently pending SDK sample futures (outside lock to avoid callback deadlock)."""
        with self._lock:
            sdk_futs = list(self._active_sdk_futures.values())
        for sdk_fut in sdk_futs:
            cancel_fn = getattr(sdk_fut, "cancel", None)
            if callable(cancel_fn):
                try:
                    cancel_fn()
                except Exception:
                    pass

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
            self._in_flight_generates += 1

        try:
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
                sdk_fut: Any = None
                try:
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
                        sdk_fut = sampler.sample(
                            prompt=prompt,
                            num_samples=1,
                            sampling_params=self._tinker.SamplingParams(
                                max_tokens=max_tokens,
                                temperature=self.temperature,
                                stop=self.renderer.get_stop_sequences(),
                            ),
                        )
                        self._active_sdk_futures[id(sdk_fut)] = sdk_fut

                    wait_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
                    return future_result_once(sdk_fut, wait_s)
                finally:
                    if sdk_fut is not None:
                        with self._lock:
                            self._active_sdk_futures.pop(id(sdk_fut), None)
                            self._idle_cond.notify_all()

            timeout_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
            if timeout_s <= 0:
                raise TimeoutError("Wall-clock deadline already expired before sampling.")

            ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            f = ex.submit(_do_sample)
            with self._lock:
                self._active_workers.add(f)

            def _on_worker_done(done_f: concurrent.futures.Future[Any]) -> None:
                with self._lock:
                    self._active_workers.discard(done_f)
                    self._idle_cond.notify_all()

            f.add_done_callback(_on_worker_done)
            try:
                out = f.result(timeout=timeout_s)
            except concurrent.futures.TimeoutError as exc:
                self.cancel_in_flight()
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
        finally:
            with self._lock:
                self._in_flight_generates -= 1
                self._idle_cond.notify_all()

    def close(self, *, timeout_s: float = 15.0) -> None:
        """
        Synchronously close the solver and abort/drain ALL pending SDK requests and worker threads
        so ZERO samples can remain pending or arrive after `delete_training_session()` (Astra Pass 4!).
        """
        close_deadline = time.monotonic() + max(0.1, timeout_s)
        with self._lock:
            self._closed = True
            sampler = self._sampler
            self._sampler = None
            sdk_futs = list(self._active_sdk_futures.values())

        for sdk_fut in sdk_futs:
            cancel_fn = getattr(sdk_fut, "cancel", None)
            if callable(cancel_fn):
                try:
                    cancel_fn()
                except Exception:
                    pass

        if sampler is not None:
            rem = max(0.1, close_deadline - time.monotonic())
            close_sampler_synchronously(sampler, join_timeout_s=rem)

        # Wait until EVERY in-flight generate() call, worker thread, and SDK future has exited!
        with self._idle_cond:
            while self._in_flight_generates > 0 or self._active_workers or self._active_sdk_futures:
                rem = close_deadline - time.monotonic()
                if rem <= 0:
                    raise RuntimeError(
                        f"GuardedFreeSessionSolver.close timed out with active work "
                        f"(generates={self._in_flight_generates}, workers={len(self._active_workers)}, "
                        f"sdk_futures={len(self._active_sdk_futures)})."
                    )
                self._idle_cond.wait(timeout=min(0.05, rem))

        if sampler is not None and sampler_has_pending_work(sampler):
            raise RuntimeError("Sampling client still reports pending work after synchronous close(drain_timeout_s=0).")
