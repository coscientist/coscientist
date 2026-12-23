from __future__ import annotations

import asyncio
import concurrent.futures
import math
import threading
import time
from typing import Any

from coscientist.fireworks_guard import (
    BillingGuardError,
    DaemonWorkHandle,
    FreeSessionGuard,
    cancel_sdk_future,
    close_sampler_synchronously,
    future_result_once,
    is_clean_parse_termination,
    is_sdk_future_done,
    sampler_has_pending_work,
    unwrap_sdk_futures,
    verify_sampler_session_route,
    wait_sdk_future_settled,
)
from coscientist.harness import ModelTurnOutput, detect_unclosed_thinking_splice_ids

# Serializes non-thread-safe HuggingFace Rust tokenizer mutations inside Inkling2Renderer
# (`split_special_tokens` / `Already borrowed`) whenever callers share a renderer across threads.
_DEFAULT_RENDERER_LOCK = threading.RLock()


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

    supports_harness_v3_kwargs: bool = True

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
        renderer_lock: Any | None = None,
        repeat_resample_temperature: float | None = None,
        truncation_recovery_effort: float | None = None,
        recovery_renderer_factory: Any | None = None,
        sticky_low_effort_after_truncation: bool = False,
        answer_splice_tokens: int = 0,
    ) -> None:
        self.guard = guard
        self.service = service
        self.checkpoint_path = checkpoint_path
        self.tokenizer = tokenizer
        self.renderer = renderer
        self._renderer_lock = renderer_lock if renderer_lock is not None else _DEFAULT_RENDERER_LOCK
        self._tinker = tinker_module
        self._get_text_content = get_text_content_fn
        self.temperature = temperature
        self.repeat_resample_temperature = repeat_resample_temperature
        self.truncation_recovery_effort = truncation_recovery_effort
        self._recovery_renderer_factory = recovery_renderer_factory
        self.sticky_low_effort_after_truncation = bool(sticky_low_effort_after_truncation)
        self.answer_splice_tokens = max(0, int(answer_splice_tokens))
        self._effort_renderers: dict[float, Any] = {}
        self.max_completion_cap = max_completion_cap
        self._sampler: Any = None
        self._closed_samplers: list[Any] = []
        self._late_close_errors: list[str] = []
        self._closed: bool = False
        self._lock = threading.RLock()
        self._idle_cond = threading.Condition(self._lock)
        self._in_flight_generates: int = 0
        self._active_workers: set[concurrent.futures.Future[Any]] = set()
        self._active_sdk_futures: dict[int, Any] = {}

    def _ensure_sampler(self, *, deadline_s: float | None = None) -> Any:
        with self._lock:
            if self._closed:
                raise BillingGuardError("BLOCKED: GuardedFreeSessionSolver is closed.")
            if self._sampler is not None:
                verify_sampler_session_route(
                    self._sampler,
                    session_name=self.guard.training_session_name,
                    model_path=self.checkpoint_path,
                )
                return self._sampler

        # Run admission check AND sampler creation INSIDE the deadline-bounded worker OUTSIDE `_lock`
        # AND explicitly track caller abandonment independently of `self._closed` so a timed-out
        # creation NEVER leaks an unclosed sampler even if the solver stays open (closes Astra Pass 8 H8.4)!
        if deadline_s is not None and time.monotonic() >= deadline_s:
            raise TimeoutError("Wall-clock deadline already expired before sampler initialization.")

        caller_abandoned = [False]
        caller_claimed = [False]

        def _create() -> Any:
            with self._lock:
                if self._closed or caller_abandoned[0]:
                    raise BillingGuardError("BLOCKED: GuardedFreeSessionSolver closed or caller timed out before admission.")
            if deadline_s is not None and time.monotonic() >= deadline_s:
                raise TimeoutError("Wall-clock deadline expired before admission check.")
            self.guard.assert_free_sampling_allowed(self.checkpoint_path)
            with self._lock:
                if self._closed or caller_abandoned[0]:
                    raise BillingGuardError("BLOCKED: GuardedFreeSessionSolver closed or caller timed out before create_sampling_client.")
            if deadline_s is not None and time.monotonic() >= deadline_s:
                raise TimeoutError("Wall-clock deadline expired during admission check before create_sampling_client.")
            return self.service.create_sampling_client(
                model_path=self.checkpoint_path,
                tokenizer=self.tokenizer,
            )

        timeout_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
        if timeout_s <= 0:
            raise TimeoutError("Wall-clock deadline expired before create_sampling_client.")

        f = DaemonWorkHandle(_create, name="cosci-create-sampler")
        with self._lock:
            self._active_workers.add(f)

        def _on_create_done(done_f: Any) -> None:
            # Keep `done_f` in `_active_workers` until any abandoned/orphaned late sampler is ALSO synchronously closed!
            try:
                if not done_f.cancelled():
                    try:
                        created_late = done_f.result(timeout=0.0)
                    except Exception:
                        created_late = None
                    if created_late is not None:
                        with self._lock:
                            should_close = (
                                (self._closed or caller_abandoned[0])
                                and not caller_claimed[0]
                                and created_late is not self._sampler
                            )
                            if should_close and created_late not in self._closed_samplers:
                                self._closed_samplers.append(created_late)
                        if should_close:
                            try:
                                close_sampler_synchronously(created_late, join_timeout_s=5.0)
                            except Exception as exc:
                                with self._lock:
                                    self._late_close_errors.append(f"{type(exc).__name__}: {exc}")
            finally:
                with self._lock:
                    self._active_workers.discard(done_f)
                    self._idle_cond.notify_all()

        f.add_done_callback(_on_create_done)
        try:
            if not f.wait(timeout=timeout_s):
                with self._lock:
                    caller_abandoned[0] = True
                # Handle tight race where f finished right after wait returned: close if unowned.
                if f.done() and not f.cancelled():
                    try:
                        late_obj = f.result(timeout=0.0)
                    except Exception:
                        late_obj = None
                    if late_obj is not None:
                        with self._lock:
                            need_close = not caller_claimed[0] and late_obj is not self._sampler
                            if need_close and late_obj not in self._closed_samplers:
                                self._closed_samplers.append(late_obj)
                        if need_close:
                            try:
                                close_sampler_synchronously(late_obj, join_timeout_s=5.0)
                            except Exception as exc:
                                with self._lock:
                                    self._late_close_errors.append(f"{type(exc).__name__}: {exc}")
                raise TimeoutError(f"create_sampling_client exceeded deadline ({timeout_s:.3f}s).")
            created = f.result(timeout=0.0)
            with self._lock:
                caller_claimed[0] = True
        except BaseException:
            with self._lock:
                if not caller_claimed[0]:
                    caller_abandoned[0] = True
            raise

        # Verify actual SDK route bound to active free session (NEVER standalone trainingSamplers — Astra Pass 7 C2)!
        try:
            verify_sampler_session_route(
                created,
                session_name=self.guard.training_session_name,
                model_path=self.checkpoint_path,
            )
        except Exception:
            with self._lock:
                if created not in self._closed_samplers:
                    self._closed_samplers.append(created)
            try:
                close_sampler_synchronously(created, join_timeout_s=5.0)
            except Exception as exc:
                with self._lock:
                    self._late_close_errors.append(f"{type(exc).__name__}: {exc}")
            raise

        to_close_outside_lock: Any = None
        closed_during_init = False
        with self._lock:
            if self._closed:
                closed_during_init = True
                if created not in self._closed_samplers:
                    self._closed_samplers.append(created)
                to_close_outside_lock = created
            elif self._sampler is None:
                self._sampler = created
            elif created is not self._sampler:
                if created not in self._closed_samplers:
                    self._closed_samplers.append(created)
                to_close_outside_lock = created
            chosen = self._sampler

        if to_close_outside_lock is not None:
            try:
                close_sampler_synchronously(to_close_outside_lock, join_timeout_s=5.0)
            except Exception as exc:
                with self._lock:
                    self._late_close_errors.append(f"{type(exc).__name__}: {exc}")
        if closed_during_init:
            raise BillingGuardError("BLOCKED: GuardedFreeSessionSolver closed during sampler initialization.")
        return chosen

    def _select_renderer_for_messages(
        self,
        messages: list[dict[str, str]],
        *,
        force_low_effort: bool = False,
    ) -> Any:
        if self.truncation_recovery_effort is not None and messages:
            use_low = bool(force_low_effort)
            if not use_low:
                if self.sticky_low_effort_after_truncation:
                    use_low = any("[LENGTH_TRUNCATED]" in str(m.get("content", "")) for m in messages)
                else:
                    use_low = "[LENGTH_TRUNCATED]" in str(messages[-1].get("content", ""))
            if use_low:
                eff = float(self.truncation_recovery_effort)
                with self._renderer_lock:
                    cached = self._effort_renderers.get(eff)
                    if cached is not None:
                        return cached
                    if self._recovery_renderer_factory is not None:
                        built = self._recovery_renderer_factory(self.tokenizer, eff)
                    else:
                        from training.renderer.inkling2 import Inkling2Renderer

                        built = Inkling2Renderer(self.tokenizer, reasoning_effort=eff)
                    self._effort_renderers[eff] = built
                    return built
        return self.renderer

    def count_prompt_tokens(
        self,
        messages: list[dict[str, str]],
        *,
        force_low_effort: bool = False,
    ) -> int:
        active_renderer = self._select_renderer_for_messages(messages, force_low_effort=force_low_effort)
        with self._renderer_lock:
            prompt = active_renderer.build_generation_prompt(messages)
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

    def cancel_in_flight(self, *, timeout_s: float = 0.01) -> None:
        """Proactively cancel pending SDK sample futures with bounded timeout (Astra Pass 14 H14.3)."""
        with self._lock:
            sdk_futs = list(self._active_sdk_futures.values())
        cancel_deadline = time.monotonic() + max(0.002, timeout_s)
        for sdk_fut in sdk_futs:
            rem = cancel_deadline - time.monotonic()
            if rem <= 0:
                break
            cancel_sdk_future(sdk_fut, timeout_s=min(0.008, max(0.002, rem)))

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
        force_low_effort: bool = False,
        answer_splice_budget: int | None = None,
    ) -> ModelTurnOutput:
        with self._lock:
            if self._closed:
                raise BillingGuardError("BLOCKED: GuardedFreeSessionSolver is closed.")
            self._in_flight_generates += 1

        try:
            # Enforce deadline BEFORE creating a sampler or building a prompt!
            if deadline_s is not None and time.monotonic() >= deadline_s:
                raise TimeoutError("Wall-clock deadline already expired before sampling.")

            sampler = self._ensure_sampler(deadline_s=deadline_s)

            if deadline_s is not None and time.monotonic() >= deadline_s:
                raise TimeoutError("Wall-clock deadline expired after sampler initialization.")

            active_renderer = self._select_renderer_for_messages(messages, force_low_effort=force_low_effort)
            with self._renderer_lock:
                prompt = active_renderer.build_generation_prompt(messages)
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
            with self._renderer_lock:
                stop_seqs = active_renderer.get_stop_sequences()
            if deadline_s is not None and time.monotonic() >= deadline_s:
                raise TimeoutError("Wall-clock deadline expired while fetching stop sequences.")
            eff_temp = self.temperature
            if self.repeat_resample_temperature is not None and eff_temp == 0.0 and messages:
                last_content = str(messages[-1].get("content", ""))
                if "[REPEAT_DETECTED]" in last_content:
                    eff_temp = float(self.repeat_resample_temperature)

            def _run_one_sample(sample_prompt: Any, sample_max_tokens: int) -> Any:
                sp = self._tinker.SamplingParams(
                    max_tokens=max(1, int(sample_max_tokens)),
                    temperature=eff_temp,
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
                        verify_sampler_session_route(
                            sampler,
                            session_name=self.guard.training_session_name,
                            model_path=self.checkpoint_path,
                        )

                        # Re-check closed state AND deadline right before calling sampler.sample()!
                        with self._lock:
                            if self._closed or self._sampler is not sampler:
                                raise BillingGuardError("BLOCKED: Solver closed during admission probe.")
                        rem_s = (deadline_s - time.monotonic()) if deadline_s is not None else 180.0
                        if rem_s <= 0:
                            raise TimeoutError("Wall-clock deadline expired during admission probe before sample().")

                        # Submit OUTSIDE `_lock` so blocking submissions cannot block close() (Astra Pass 6 H4)!
                        sdk_fut = sampler.sample(
                            prompt=sample_prompt,
                            num_samples=1,
                            sampling_params=sp,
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

                f = DaemonWorkHandle(_do_sample, name="cosci-solver-sample")
                with self._lock:
                    self._active_workers.add(f)

                def _on_worker_done(done_f: Any) -> None:
                    with self._lock:
                        self._active_workers.discard(done_f)
                        self._idle_cond.notify_all()

                f.add_done_callback(_on_worker_done)
                if not f.wait(timeout=timeout_s):
                    self.cancel_in_flight(timeout_s=min(0.01, max(0.002, timeout_s * 0.25)))
                    raise TimeoutError(f"Sampler call exceeded deadline ({timeout_s:.3f}s).")
                res = f.result(timeout=0.0)
                if deadline_s is not None and time.monotonic() > deadline_s:
                    raise TimeoutError("Wall-clock deadline exceeded while waiting for sampler output.")
                return res

            out = _run_one_sample(prompt, max_tokens)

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

            with self._renderer_lock:
                msg, term = active_renderer.parse_response(comp_tokens)
            text = self._get_text_content(msg)
            term_clean = is_clean_parse_termination(term)
            spliced_answer = False

            eff_splice_budget = (
                int(answer_splice_budget)
                if answer_splice_budget is not None
                else self.answer_splice_tokens
            )
            if (
                eff_splice_budget >= 64
                and (not term_clean)
                and prompt_token_ids is not None
                and hasattr(self._tinker, "ModelInput")
                and (deadline_s is None or (deadline_s - time.monotonic()) > 15.0)
            ):
                with self._renderer_lock:
                    splice_ids = detect_unclosed_thinking_splice_ids(self.tokenizer, comp_tokens)
                if splice_ids:
                    cont_prompt = self._tinker.ModelInput.from_ints(prompt_token_ids + comp_tokens + splice_ids)
                    ans_out = _run_one_sample(cont_prompt, eff_splice_budget)
                    ans_seq = ans_out.sequences[0]
                    ans_tokens = list(ans_seq.tokens)
                    ans_raw_lps = getattr(ans_seq, "logprobs", None)
                    if comp_logprobs is not None and ans_raw_lps is not None:
                        comp_logprobs = (
                            list(comp_logprobs)
                            + [0.0] * len(splice_ids)
                            + [float(lp) for lp in ans_raw_lps]
                        )
                    elif ans_raw_lps is None:
                        comp_logprobs = None
                    comp_tokens = list(comp_tokens) + list(splice_ids) + ans_tokens
                    with self._renderer_lock:
                        msg, term = active_renderer.parse_response(comp_tokens)
                    text = self._get_text_content(msg)
                    term_clean = is_clean_parse_termination(term)
                    spliced_answer = True

            raw_text: str | None = None
            if (not term_clean or not text.strip()) and comp_tokens and hasattr(self.tokenizer, "decode"):
                try:
                    with self._renderer_lock:
                        raw_text = str(self.tokenizer.decode(comp_tokens, skip_special_tokens=True))
                except Exception:
                    raw_text = None

            return ModelTurnOutput(
                text=text,
                prompt_tokens=prompt_len,
                completion_tokens=len(comp_tokens),
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=comp_tokens,
                completion_logprobs=comp_logprobs,
                termination_clean=term_clean,
                termination_raw=str(term),
                raw_text=raw_text,
                spliced_answer=spliced_answer,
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
        close_deadline = time.monotonic() + max(0.01, timeout_s)
        with self._lock:
            self._closed = True
            sampler = self._sampler
            self._sampler = None
            if sampler is not None and sampler not in self._closed_samplers:
                self._closed_samplers.append(sampler)
            sdk_futs = list(self._active_sdk_futures.values())

        for sdk_fut in sdk_futs:
            rem_c = close_deadline - time.monotonic()
            if rem_c <= 0:
                break
            cancel_sdk_future(sdk_fut, timeout_s=min(0.008, max(0.002, rem_c * 0.25)))

        close_err: BaseException | None = None
        if sampler is not None:
            rem = max(0.005, close_deadline - time.monotonic())
            try:
                close_sampler_synchronously(sampler, join_timeout_s=rem)
            except (Exception, asyncio.CancelledError) as exc:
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
        with self._lock:
            late_errs = list(self._late_close_errors)
            all_samplers = [s for s in ([sampler] + list(self._closed_samplers)) if s is not None]
        if late_errs:
            raise RuntimeError(f"Orphaned sampling client close failed: {'; '.join(late_errs)}")
        if any(sampler_has_pending_work(s) for s in all_samplers):
            raise RuntimeError("Sampling client still reports pending work after synchronous close(drain_timeout_s=0).")
