from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from typing import Any

from coscientist.fireworks_guard import (
    BillingGuardError,
    FreeSessionGuard,
    cancel_sdk_future,
    close_sampler_synchronously,
    future_result_once,
    is_clean_parse_termination,
    is_sdk_future_done,
    sampler_has_pending_work,
    unwrap_sdk_futures,
    wait_sdk_future_settled,
)
from coscientist.harness import ModelTurnOutput


class GuardedFreeSessionSolver:
    """
    Executable `SolverModel` backed by an owned checkpoint inside an active Fireworks
    Free Serverless Training session (`training_tier="free"`, $0 active-session sampling).

    Security, lifecycle & methodology invariants:
      - Pre-computes prompt, stop sequences, and SamplingParams BEFORE admission probe & lock
        and re-checks `deadline_s` AFTER every step (closes Astra H11, Pass 5 H6 & Pass 6 H4).
      - Never holds `_lock` across slow admission probes or blocking sample submissions so
        `close()` can immediately mark closed and shut down samplers without lock contention.
      - Retains closed sampler references in `_closed_samplers` so `has_pending_work()`
        always observes lingering SDK threads/loops even after `_sampler` is cleared (Astra Pass 6 H3).
      - Retains timed-out SDK futures until actually done and rejects non-finite logprobs.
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
        self._closed_samplers: list[Any] = []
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
            if self._sampler is not None:
                return self._sampler
        # Run admission check outside lock; bind under lock.
        self.guard.assert_free_sampling_allowed(self.checkpoint_path)
        with self._lock:
            if self._closed:
                raise BillingGuardError("BLOCKED: GuardedFreeSessionSolver is closed.")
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

    def has_pending_work(self) -> bool:
        with self._lock:
            if self._in_flight_generates > 0 or self._active_workers:
                return True
            if any(not is_sdk_future_done(f) for f in self._active_sdk_futures.values()):
                return True
            samplers = [s for s in ([self._sampler] + list(self._closed_samplers)) if s is not None]
        return any(sampler_has_pending_work(s) for s in samplers)

    def cancel_in_flight(self) -> None:
        """Proactively cancel any currently pending SDK sample futures (outside lock to avoid callback deadlock)."""
        with self._lock:
            sdk_futs = list(self._active_sdk_futures.values())
        for sdk_fut in sdk_futs:
            cancel_sdk_future(sdk_fut)

    def _register_sdk_future(self, sdk_fut: Any) -> int:
        fid = id(sdk_fut)
        self._active_sdk_futures[fid] = sdk_fut

        def _cleanup_if_done(_done_f: Any) -> None:
            if is_sdk_future_done(sdk_fut):
                with self._lock:
                    self._active_sdk_futures.pop(fid, None)
                    self._idle_cond.notify_all()

        for item in unwrap_sdk_futures(sdk_fut):
            add_cb = getattr(item, "add_done_callback", None)
            if callable(add_cb):
                try:
                    add_cb(_cleanup_if_done)
                except Exception:
                    pass
        return fid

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
            # Enforce deadline BEFORE creating a sampler or building a prompt!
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

            # Pre-compute stop sequences & SamplingParams BEFORE admission probe and check deadline (Astra Pass 6 H4)!
            if deadline_s is not None and time.monotonic() >= deadline_s:
                raise TimeoutError("Wall-clock deadline expired before constructing sampling params.")
            stop_seqs = self.renderer.get_stop_sequences()
            if deadline_s is not None and time.monotonic() >= deadline_s:
                raise TimeoutError("Wall-clock deadline expired while fetching stop sequences.")
            sampling_params = self._tinker.SamplingParams(
                max_tokens=max_tokens,
                temperature=self.temperature,
                stop=stop_seqs,
            )
            if deadline_s is not None and time.monotonic() >= deadline_s:
                raise TimeoutError("Wall-clock deadline expired before sampling submission.")

            def _do_sample() -> Any:
                sdk_fut: Any = None
                fid: int | None = None
                try:
                    with self._lock:
                        if self._closed or self._sampler is not sampler:
                            raise BillingGuardError("BLOCKED: Solver closed before sample() submission.")
                    if deadline_s is not None and time.monotonic() >= deadline_s:
                        raise TimeoutError("Wall-clock deadline expired inside sampling worker.")

                    # Fresh admission check OUTSIDE `_lock` so close() is never blocked by slow probes (Astra Pass 6 H4)!
                    self.guard.assert_free_sampling_allowed(self.checkpoint_path)

                    # Re-check closed state AND deadline right before calling sampler.sample()!
                    with self._lock:
                        if self._closed or self._sampler is not sampler:
                            raise BillingGuardError("BLOCKED: Solver closed during admission probe.")
                    rem_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
                    if rem_s <= 0:
                        raise TimeoutError("Wall-clock deadline expired during admission probe before sample().")

                    # Submit OUTSIDE `_lock` so blocking submissions cannot block close() (Astra Pass 6 H4)!
                    sdk_fut = sampler.sample(
                        prompt=prompt,
                        num_samples=1,
                        sampling_params=sampling_params,
                    )
                    with self._lock:
                        fid = self._register_sdk_future(sdk_fut)
                        if self._closed or self._sampler is not sampler:
                            cancel_sdk_future(sdk_fut)
                            raise BillingGuardError("BLOCKED: Solver closed concurrently with sample() submission.")

                    wait_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
                    return future_result_once(sdk_fut, wait_s)
                except Exception:
                    if sdk_fut is not None:
                        cancel_sdk_future(sdk_fut)
                    raise
                finally:
                    if sdk_fut is not None and fid is not None and is_sdk_future_done(sdk_fut):
                        with self._lock:
                            self._active_sdk_futures.pop(fid, None)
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
            raw_logprobs = getattr(seq, "logprobs", None)
            comp_logprobs: list[float] | None = None
            if raw_logprobs is not None:
                comp_logprobs = []
                for idx, lp in enumerate(raw_logprobs):
                    if isinstance(lp, bool) or not math.isfinite(float(lp)):
                        raise ValueError(f"Sampler returned non-finite logprob at index {idx}: {lp!r}")
                    comp_logprobs.append(float(lp))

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
        Synchronously close the solver and abort/drain ALL pending SDK requests, background
        transports, and worker threads so ZERO work remains live before session deletion (Astra Pass 6 H3/H4).
        """
        close_deadline = time.monotonic() + max(0.1, timeout_s)
        with self._lock:
            self._closed = True
            sampler = self._sampler
            self._sampler = None
            if sampler is not None and sampler not in self._closed_samplers:
                self._closed_samplers.append(sampler)
            sdk_futs = list(self._active_sdk_futures.values())

        for sdk_fut in sdk_futs:
            cancel_sdk_future(sdk_fut)

        close_err: Exception | None = None
        if sampler is not None:
            rem = max(0.05, close_deadline - time.monotonic())
            try:
                close_sampler_synchronously(sampler, join_timeout_s=rem)
            except Exception as exc:
                close_err = exc

        # Wait for all unwrapped SDK futures to settle cleanly.
        for sdk_fut in sdk_futs:
            rem = max(0.0, close_deadline - time.monotonic())
            if wait_sdk_future_settled(sdk_fut, rem):
                with self._lock:
                    self._active_sdk_futures.pop(id(sdk_fut), None)
                    self._idle_cond.notify_all()

        # Wait until EVERY in-flight generate() call, worker thread, and SDK future has exited!
        with self._idle_cond:
            while True:
                for fid, sf in list(self._active_sdk_futures.items()):
                    if is_sdk_future_done(sf):
                        self._active_sdk_futures.pop(fid, None)
                if self._in_flight_generates == 0 and not self._active_workers and not self._active_sdk_futures:
                    break
                rem = close_deadline - time.monotonic()
                if rem <= 0:
                    raise RuntimeError(
                        f"GuardedFreeSessionSolver.close timed out with active work "
                        f"(generates={self._in_flight_generates}, workers={len(self._active_workers)}, "
                        f"sdk_futures={len(self._active_sdk_futures)})."
                    )
                self._idle_cond.wait(timeout=min(0.05, rem))

        if close_err is not None:
            raise close_err
        if sampler is not None and sampler_has_pending_work(sampler):
            raise RuntimeError("Sampling client still reports pending work after synchronous close(drain_timeout_s=0).")
