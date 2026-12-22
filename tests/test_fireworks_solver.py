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
        def __init__(self, route: str):
            self.deployment_sampler = SimpleNamespace(model=route)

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
            return _FakeSampler(f"{guard.training_session_name}/checkpoints/{model_path}")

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


def test_pass3_solver_deadline_before_sampler_single_result_malformed_and_bearer_redaction() -> None:
    """Astra Pass 3 H1, H11, M2, and Gate 3 malformed-termination regressions on solver & guard."""
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    calls: list[str] = []

    # (a) Guard redacts synthetic Bearer credential on probe exception (Astra M2)
    def _secret_probe() -> bool:
        raise RuntimeError("HTTP 401 Authorization: Bearer SUPER_SECRET_TOKEN_XYZ")

    g_sec = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-sec",
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=_secret_probe,
    )
    b0_sec = g_sec.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")
    with pytest.raises(BillingGuardError) as exc_info:
        g_sec.assert_free_sampling_allowed(b0_sec)
    assert "SUPER_SECRET_TOKEN_XYZ" not in str(exc_info.value)

    # (b) Expired deadline_s MUST fail BEFORE create_sampling_client() (Astra H11)
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-dl",
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")

    result_calls = {"n": 0}
    mode = {"raise_te": False, "malformed": False}

    class _FakeFut:
        def result(self, timeout=None):
            result_calls["n"] += 1
            if mode["raise_te"]:
                mode["raise_te"] = False
                raise TypeError("internal future type error")
            seq = SimpleNamespace(tokens=[101, 102], logprobs=[-0.1, -0.2])
            return SimpleNamespace(sequences=[seq])

    class _FakeSampler:
        def __init__(self, route: str):
            self.deployment_sampler = SimpleNamespace(model=route)

        def sample(self, **kwargs):
            calls.append("sample")
            return _FakeFut()

        def close(self):
            calls.append("close")

    class _FakeService:
        def create_sampling_client(self, *, model_path, tokenizer):
            calls.append("create_sampler")
            return _FakeSampler(f"{guard.training_session_name}/checkpoints/{model_path}")

    class _FakeRenderer:
        def build_generation_prompt(self, msgs):
            return SimpleNamespace(to_ints=lambda: [1, 2])

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            term = SimpleNamespace(is_clean=not mode["malformed"])
            return ({"content": "I give up"}, term)

    solver = GuardedFreeSessionSolver(
        guard=guard,
        service=_FakeService(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_FakeRenderer(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )

    with pytest.raises(TimeoutError):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=32, deadline_s=time.monotonic() - 1.0)
    assert "create_sampler" not in calls

    # (c) Internal TypeError in fut.result(timeout=...) is NEVER called twice (Astra H1)
    mode["raise_te"] = True
    with pytest.raises(TypeError, match="internal future type error"):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=32)
    assert result_calls["n"] == 1

    # (d) Malformed termination propagates `termination_clean=False` (Astra Gate 3)
    mode["malformed"] = True
    out = solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=32)
    assert out.termination_clean is False

    # (e) Closed solver refuses subsequent generate() BEFORE calling sample()
    solver.close()
    prev_samples = calls.count("sample")
    with pytest.raises(BillingGuardError, match="closed"):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=32)
    assert calls.count("sample") == prev_samples


def test_pass5_solver_retains_pending_future_blocks_post_probe_expiry_and_rejects_nan_logprob() -> None:
    """Astra Pass 5 M1 (future tracking), H6 (post-probe deadline), and M5 (NaN logprob) on solver."""
    import concurrent.futures
    import threading
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    probe_delay = {"s": 0.0}
    sample_calls = {"n": 0}
    return_nan = {"flag": False}
    release_pending = threading.Event()

    def _probe() -> bool:
        if probe_delay["s"] > 0:
            time.sleep(probe_delay["s"])
        return True

    guard = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-p5",
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=_probe,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")

    class _UncancellableRunningFuture(concurrent.futures.Future):
        def cancel(self) -> bool:
            return False

    class _FakeSampler:
        def __init__(self, route: str):
            self.deployment_sampler = SimpleNamespace(model=route)

        def sample(self, **kwargs):
            sample_calls["n"] += 1
            if return_nan["flag"]:
                seq = SimpleNamespace(tokens=[101, 200006], logprobs=[-0.1, float("nan")])
                return SimpleNamespace(result=lambda timeout=None: SimpleNamespace(sequences=[seq]))
            fut = _UncancellableRunningFuture()
            fut.set_running_or_notify_cancel()

            def _finish():
                release_pending.wait(timeout=2.0)
                if not fut.done():
                    fut.set_exception(RuntimeError("finished"))

            threading.Thread(target=_finish, daemon=True).start()
            return fut

        def close(self):
            release_pending.set()

    class _FakeService:
        def create_sampling_client(self, *, model_path, tokenizer):
            return _FakeSampler(f"{guard.training_session_name}/checkpoints/{model_path}")

    class _FakeRenderer:
        def build_generation_prompt(self, msgs):
            return SimpleNamespace(to_ints=lambda: [1, 2])

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            return ({"content": "ok"}, SimpleNamespace(is_clean=True))

    solver = GuardedFreeSessionSolver(
        guard=guard,
        service=_FakeService(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_FakeRenderer(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )

    # (a) M1: Timed-out pending future MUST stay tracked until done!
    with pytest.raises(TimeoutError):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=16, deadline_s=time.monotonic() + 0.05)
    assert len(solver._active_sdk_futures) == 1
    assert solver.has_pending_work() is True
    release_pending.set()
    time.sleep(0.05)
    assert len(solver._active_sdk_futures) == 0

    # (b) H6: Slow admission probe exceeding deadline MUST block sample() submission!
    probe_delay["s"] = 0.08
    before_calls = sample_calls["n"]
    with pytest.raises(TimeoutError):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=16, deadline_s=time.monotonic() + 0.03)
    assert sample_calls["n"] == before_calls

    # (c) M5: NaN completion logprob rejected!
    probe_delay["s"] = 0.0
    return_nan["flag"] = True
    with pytest.raises(ValueError, match="non-finite logprob"):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=16)

    solver.close()


def test_pass6_h4_delayed_stop_sequences_blocks_post_deadline_sampling() -> None:
    """Astra Pass 6 H4: delayed `get_stop_sequences()` exceeding deadline MUST NOT submit sample()!"""
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    samples = {"n": 0}

    guard = FreeSessionGuard(
        config=cfg,
        training_session_name="accounts/sunghyuncho/trainingSessions/ts-stop",
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")

    class _SlowStopRenderer:
        def build_generation_prompt(self, msgs):
            return SimpleNamespace(to_ints=lambda: [1, 2])

        def get_stop_sequences(self):
            time.sleep(0.12)
            return [200006]

        def parse_response(self, tokens):
            return ({"content": "ok"}, SimpleNamespace(is_clean=True))

    class _Sampler:
        def __init__(self, route: str):
            self.deployment_sampler = SimpleNamespace(model=route)

        def sample(self, **kw):
            samples["n"] += 1
            return SimpleNamespace(result=lambda timeout=None: SimpleNamespace(sequences=[SimpleNamespace(tokens=[1])]))

        def close(self):
            pass

    class _Svc:
        def create_sampling_client(self, *, model_path, tokenizer):
            return _Sampler(f"{guard.training_session_name}/checkpoints/{model_path}")

    solver = GuardedFreeSessionSolver(
        guard=guard,
        service=_Svc(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_SlowStopRenderer(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )
    with pytest.raises(TimeoutError):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=16, deadline_s=time.monotonic() + 0.04)
    assert samples["n"] == 0
    solver.close()


def test_pass7_c2_h4_standalone_route_rejected_and_slow_sampler_init_bounded() -> None:
    """Astra Pass 7 C2 & H4: standalone `trainingSamplers` route rejected; slow `create_sampling_client` bounded by deadline and non-blocking to close()!"""
    import threading
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    sname = "accounts/sunghyuncho/trainingSessions/ts-route"

    guard = FreeSessionGuard(
        config=cfg,
        training_session_name=sname,
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")

    # (a) C2: Sampler whose deployment_sampler.model points to standalone `/trainingSamplers/` MUST be rejected!
    samples = {"n": 0}
    closed_standalone = {"flag": False}

    class _StandaloneSampler:
        def __init__(self):
            self.deployment_sampler = SimpleNamespace(
                model=f"accounts/sunghyuncho/trainingSamplers/checkpoints/{b0}"
            )

        def sample(self, **kw):
            samples["n"] += 1
            raise AssertionError("Standalone sampler must never sample!")

        def close(self):
            closed_standalone["flag"] = True

    class _StandaloneSvc:
        def create_sampling_client(self, *, model_path, tokenizer):
            return _StandaloneSampler()

    class _SimpleRenderer:
        def build_generation_prompt(self, msgs):
            return SimpleNamespace(to_ints=lambda: [1, 2])

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            return ({"content": "ok"}, SimpleNamespace(is_clean=True))

    solver_sa = GuardedFreeSessionSolver(
        guard=guard,
        service=_StandaloneSvc(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_SimpleRenderer(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )
    with pytest.raises(BillingGuardError, match="standalone route"):
        solver_sa.generate([{"role": "user", "content": "hi"}], remaining_tokens=16)
    assert samples["n"] == 0
    assert closed_standalone["flag"] is True
    solver_sa.close()

    # (b) H4: Slow `create_sampling_client` exceeds deadline -> TimeoutError promptly (and closes late sampler)!
    release_init = threading.Event()
    late_closed = {"flag": False}

    class _LateSampler:
        def close(self):
            late_closed["flag"] = True

    class _SlowInitSvc:
        def create_sampling_client(self, *, model_path, tokenizer):
            release_init.wait(timeout=2.0)
            return _LateSampler()

    solver_slow = GuardedFreeSessionSolver(
        guard=guard,
        service=_SlowInitSvc(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_SimpleRenderer(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )
    t0 = time.monotonic()
    with pytest.raises(TimeoutError, match="create_sampling_client"):
        solver_slow.generate([{"role": "user", "content": "hi"}], remaining_tokens=16, deadline_s=t0 + 0.05)
    assert time.monotonic() - t0 < 0.25
    release_init.set()
    solver_slow.close(timeout_s=2.0)
    assert late_closed["flag"] is True


def test_pass8_h84_late_sampler_before_close_and_initial_admission_deadline() -> None:
    """
    Astra Pass 8 H8.4 regressions:
      1. Delayed `create_sampling_client` released BEFORE `solver.close()` MUST STILL be closed (zero leaked samplers)!
      2. Slow initial admission probe (240ms) under a 40ms deadline MUST return promptly (<120ms)!
    """
    import threading
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    session_name = "accounts/sunghyuncho/trainingSessions/ts-p8h84"

    # (1) Release creation while solver is STILL OPEN -> abandoned sampler MUST be closed immediately!
    guard1 = FreeSessionGuard(
        config=cfg,
        training_session_name=session_name,
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=lambda: True,
    )
    b0 = guard1.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")
    release_c = threading.Event()
    closed_evt = threading.Event()

    class _TrackedSampler:
        def __init__(self) -> None:
            self._closed = False
            self.deployment_sampler = SimpleNamespace(model=f"{session_name}/checkpoints/{b0}")

        def close(self) -> None:
            self._closed = True
            closed_evt.set()

    created_holder: list[_TrackedSampler] = []

    class _DelayedCreateSvc:
        def create_sampling_client(self, *, model_path, tokenizer):
            release_c.wait(timeout=2.0)
            s = _TrackedSampler()
            created_holder.append(s)
            return s

    class _R:
        def build_generation_prompt(self, msgs):
            return SimpleNamespace(to_ints=lambda: [1, 2])

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            return ({"content": "ok"}, SimpleNamespace(is_clean=True))

    solver1 = GuardedFreeSessionSolver(
        guard=guard1,
        service=_DelayedCreateSvc(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_R(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )
    with pytest.raises(TimeoutError):
        solver1.generate([{"role": "user", "content": "hi"}], remaining_tokens=16, deadline_s=time.monotonic() + 0.035)
    assert solver1.has_pending_work() is True
    # Release creation while solver1 is STILL OPEN!
    release_c.set()
    assert closed_evt.wait(timeout=2.0) is True
    assert len(created_holder) == 1 and created_holder[0]._closed is True
    solver1.close(timeout_s=2.0)

    # (2) Slow initial admission probe (240ms) under a 40ms deadline returns promptly!
    def _slow_probe() -> bool:
        time.sleep(0.24)
        return True

    guard2 = FreeSessionGuard(
        config=cfg,
        training_session_name=session_name,
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=_slow_probe,
    )
    b0_2 = guard2.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")
    create_calls = {"n": 0}

    class _CountSvc:
        def create_sampling_client(self, *, model_path, tokenizer):
            create_calls["n"] += 1
            return _TrackedSampler()

    solver2 = GuardedFreeSessionSolver(
        guard=guard2,
        service=_CountSvc(),
        checkpoint_path=b0_2,
        tokenizer=object(),
        renderer=_R(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        solver2.generate([{"role": "user", "content": "hi"}], remaining_tokens=16, deadline_s=t0 + 0.04)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.14
    solver2.close(timeout_s=2.0)
    assert create_calls["n"] == 0


def test_pass10_h105_opaque_sampler_without_route_rejected() -> None:
    """Astra Pass 10 H10.5: An opaque sampler wrapper exposing only `sample`/`close` MUST fail closed with 0 samples!"""
    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    session_name = "accounts/sunghyuncho/trainingSessions/ts-h105"
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name=session_name,
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")
    samples = {"n": 0}
    closed = {"flag": False}

    class _OpaqueSampler:
        def sample(self, **kw):
            samples["n"] += 1
            return SimpleNamespace(result=lambda timeout=None: SimpleNamespace(sequences=[SimpleNamespace(tokens=[1])]))

        def close(self):
            closed["flag"] = True

    class _OpaqueSvc:
        def create_sampling_client(self, *, model_path, tokenizer):
            return _OpaqueSampler()

    class _R:
        def build_generation_prompt(self, msgs):
            return SimpleNamespace(to_ints=lambda: [1, 2])

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            return ({"content": "ok"}, SimpleNamespace(is_clean=True))

    solver = GuardedFreeSessionSolver(
        guard=guard,
        service=_OpaqueSvc(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_R(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )
    with pytest.raises(BillingGuardError, match="no verifiable active-session route"):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=16)
    assert samples["n"] == 0
    assert closed["flag"] is True
    solver.close()


def test_pass11_l112_settled_sample_timeout_preserved() -> None:
    """Astra Pass 11 L11.2: Immediately settled TimeoutError from sampler.sample().result() propagates verbatim!"""
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    session_name = "accounts/sunghyuncho/trainingSessions/ts-l112"
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name=session_name,
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")

    class _ImmediateTimeoutSampler:
        def __init__(self, route: str) -> None:
            self.deployment_sampler = SimpleNamespace(model=route)

        def sample(self, **kw):
            def _boom(timeout=None):
                raise TimeoutError("custom immediate sampler timeout")

            return SimpleNamespace(result=_boom)

        def close(self) -> None:
            pass

    class _Svc:
        def create_sampling_client(self, *, model_path, tokenizer):
            return _ImmediateTimeoutSampler(f"{session_name}/checkpoints/{model_path}")

    class _R:
        def build_generation_prompt(self, msgs):
            return SimpleNamespace(to_ints=lambda: [1, 2])

        def get_stop_sequences(self):
            return [200006]

        def parse_response(self, tokens):
            return ({"content": "ok"}, SimpleNamespace(is_clean=True))

    solver = GuardedFreeSessionSolver(
        guard=guard,
        service=_Svc(),
        checkpoint_path=b0,
        tokenizer=object(),
        renderer=_R(),
        tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
        get_text_content_fn=lambda m: m["content"],
    )
    with pytest.raises(TimeoutError, match="custom immediate sampler timeout"):
        solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=16, deadline_s=time.monotonic() + 10.0)
    solver.close()


def test_guarded_solver_serializes_non_reentrant_shared_renderer_across_threads() -> None:
    """Regression for Inkling2Renderer Rust tokenizer `Already borrowed` race across concurrent eval workers."""
    import concurrent.futures
    import threading
    import time

    cfg = FireworksRunConfig(account_id="sunghyuncho")
    run_id = "run-0123456789abcdef0123456789abcdef"
    client_sid = "1234abcd"
    session_name = "accounts/sunghyuncho/trainingSessions/ts-rborrow"
    guard = FreeSessionGuard(
        config=cfg,
        training_session_name=session_name,
        run_id=run_id,
        client_session_id=client_sid,
        session_active_probe=lambda: True,
    )
    b0 = guard.register_sampler_checkpoint("b0", f"sunghyuncho/{run_id}/b0-{client_sid}")

    class _NonReentrantRenderer:
        def __init__(self) -> None:
            self._busy_lock = threading.Lock()
            self.calls = 0

        def _enter(self) -> None:
            if not self._busy_lock.acquire(blocking=False):
                raise RuntimeError("Already borrowed")
            self.calls += 1

        def _exit(self) -> None:
            self._busy_lock.release()

        def build_generation_prompt(self, messages):
            self._enter()
            try:
                time.sleep(0.002)
                return SimpleNamespace(to_ints=lambda: [1, 2, 3])
            finally:
                self._exit()

        def get_stop_sequences(self):
            self._enter()
            try:
                time.sleep(0.001)
                return [200006]
            finally:
                self._exit()

        def parse_response(self, tokens):
            self._enter()
            try:
                time.sleep(0.002)
                return ({"content": "ok"}, SimpleNamespace(is_clean=True))
            finally:
                self._exit()

    class _FastSampler:
        def __init__(self, route: str) -> None:
            self.deployment_sampler = SimpleNamespace(model=route)

        def sample(self, **kw):
            seq = SimpleNamespace(tokens=[10, 11, 200006], logprobs=[-0.1, -0.2, -0.05])
            return SimpleNamespace(result=lambda timeout=None: SimpleNamespace(sequences=[seq]))

        def close(self) -> None:
            pass

    class _Svc:
        def create_sampling_client(self, *, model_path, tokenizer):
            return _FastSampler(f"{session_name}/checkpoints/{model_path}")

    shared_renderer = _NonReentrantRenderer()
    shared_tok = object()

    def _worker(_idx: int) -> str:
        solver = GuardedFreeSessionSolver(
            guard=guard,
            service=_Svc(),
            checkpoint_path=b0,
            tokenizer=shared_tok,
            renderer=shared_renderer,
            tinker_module=SimpleNamespace(SamplingParams=lambda **kw: kw),
            get_text_content_fn=lambda m: m["content"],
        )
        try:
            assert solver.count_prompt_tokens([{"role": "user", "content": "hi"}]) == 3
            out = solver.generate([{"role": "user", "content": "hi"}], remaining_tokens=16)
            return out.text
        finally:
            solver.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(24)))
    assert results == ["ok"] * 24
    assert shared_renderer.calls == 24 * 4
