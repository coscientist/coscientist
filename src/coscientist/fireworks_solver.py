from __future__ import annotations

import concurrent.futures
import time
from typing import Any

from coscientist.fireworks_guard import FreeSessionGuard
from coscientist.harness import ModelTurnOutput


class GuardedFreeSessionSolver:
    """
    Executable `SolverModel` backed by an owned checkpoint inside an active Fireworks
    Free Serverless Training session (`training_tier="free"`, $0 active-session sampling).

    Security & methodology invariants:
      - Calls `guard.assert_free_sampling_allowed(checkpoint_path)` immediately before
        creating the sampler AND immediately before EVERY `.sample(...)` request.
      - Uses the exact Inkling 2 renderer/tokenizer (`count_prompt_tokens`) so harness
        token ceilings are exact (no heuristic underestimation).
      - Preserves token-native `prompt_token_ids`, `completion_token_ids`, and
        `completion_logprobs` for zero-drift Gate 4/5 SFT & on-policy RL trajectory reuse.
      - Enforces cancellable wall-clock `deadline_s` on every sample call.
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

    def _ensure_sampler(self) -> Any:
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
        sampler = self._ensure_sampler()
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

        # Fresh fail-closed billing & liveness reconciliation immediately before sampling!
        self.guard.assert_free_sampling_allowed(self.checkpoint_path)

        timeout_s = max(0.05, deadline_s - time.monotonic()) if deadline_s is not None else 180.0
        if deadline_s is not None and time.monotonic() >= deadline_s:
            raise TimeoutError("Wall-clock deadline already expired before sampling.")

        def _do_sample() -> Any:
            fut = sampler.sample(
                prompt=prompt,
                num_samples=1,
                sampling_params=self._tinker.SamplingParams(
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                    stop=self.renderer.get_stop_sequences(),
                ),
            )
            try:
                return fut.result(timeout=timeout_s)
            except TypeError:
                return fut.result()

        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        f = ex.submit(_do_sample)
        try:
            out = f.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError(f"Sampler call exceeded deadline ({timeout_s:.3f}s).") from exc
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        seq = out.sequences[0]
        comp_tokens = list(seq.tokens)
        comp_logprobs = list(seq.logprobs) if getattr(seq, "logprobs", None) is not None else None
        msg, _term = self.renderer.parse_response(comp_tokens)
        text = self._get_text_content(msg)

        return ModelTurnOutput(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=len(comp_tokens),
            prompt_token_ids=prompt_token_ids,
            completion_token_ids=comp_tokens,
            completion_logprobs=comp_logprobs,
        )

    def close(self) -> None:
        if self._sampler is not None:
            try:
                self._sampler.close()
            finally:
                self._sampler = None
