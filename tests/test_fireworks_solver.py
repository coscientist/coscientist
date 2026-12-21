from __future__ import annotations

from types import SimpleNamespace

import pytest

from coscientist.fireworks_guard import BillingGuardError, FireworksRunConfig, FreeSessionGuard
from coscientist.fireworks_solver import GuardedFreeSessionSolver


def test_guarded_free_session_solver_enforces_liveness_and_preserves_tokens() -> None:
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    live = {"ok": True}
    calls: list[str] = []

    def _probe() -> bool:
        calls.append("probe")
        return live["ok"]

    guard = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-solver",
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=_probe,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")

    class _FakePrompt:
        def to_ints(self):
            return [10, 20, 30, 40]

    class _FakeRenderer:
        def build_generation_prompt(self, messages):
            return _FakePrompt()

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            return ({"content": "```lean\nimport Spec\n```"}, SimpleNamespace(is_clean=True))

    class _FakeSampler:
        def sample(self, **kwargs):
            calls.append("sample")
            seq = SimpleNamespace(tokens=[101, 102, 200006], logprobs=[-0.1, -0.2, -0.05])
            return SimpleNamespace(result=lambda timeout=None: SimpleNamespace(sequences=[seq]))

        def close(self):
            calls.append("close")

    class _FakeService:
        def create_sampling_client(self, *, model_path, tokenizer):
            calls.append("create_sampler")
            assert model_path == b0
            return _FakeSampler()

    solver = GuardedFreeSessionSolver(
        guard=guard,
        service=_FakeService(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_FakeRenderer(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )
    assert solver.count_prompt_tokens([{"role": "user", "content": "hi"}]) == 4

    out = solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=64)
    assert calls == ["probe", "create_sampler", "probe", "sample"]
    assert out.prompt_tokens == 4
    assert out.completion_tokens == 3
    assert out.prompt_token_ids == [10, 20, 30, 40]
    assert out.completion_token_ids == [101, 102, 200006]
    assert out.completion_logprobs == [-0.1, -0.2, -0.05]

    # Flip liveness probe to False -> next generate MUST fail closed before calling sample()!
    live["ok"] = False
    with pytest.raises(BillingGuardError, match="liveness probe returned False"):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=64)
    assert calls.count("sample") == 1

    solver.close()
    assert calls[-1] == "close"
