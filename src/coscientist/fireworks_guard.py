from __future__ import annotations

import concurrent.futures
import inspect
import logging
import os
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


INKLING_BASE_MODEL = "accounts/fireworks/models/inkling-2-small"
INKLING_TOKENIZER_MODEL = "thinkingmachines/Inkling-2-Small"
INKLING_RENDERER = "inkling2"
INKLING_SERVERLESS_MAX_CTX = 262_144
FREE_SERVERLESS_MODELS: frozenset[str] = frozenset(
    {
        "accounts/fireworks/models/inkling-2-small",
        "accounts/fireworks/models/glm-5p3-flash",
    }
)
MAX_SERVERLESS_CKPT_NAME_LEN = 17
# Strict lowercase DNS-label patterns matching Fireworks SDK validation (fullmatch, no trailing \n; closes Astra M3).
CHECKPOINT_NAME_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,15}[a-z0-9])?")
OUTPUT_MODEL_ID_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
SERVERLESS_RUN_ID_RE = re.compile(r"run-[0-9a-f]{32}")
CLIENT_SESSION_ID_RE = re.compile(r"[0-9a-f]{8}")
# Account ID: 1..63 lowercase DNS label. Session ID: `ts-` + lowercase DNS label body, total length <= 63 (no uppercase, `_`, or trailing `-`).
TRAINING_SESSION_NAME_RE = re.compile(
    r"accounts/((?:[a-z0-9]|[a-z0-9][a-z0-9-]{0,61}[a-z0-9]))/trainingSessions/(ts-(?:[a-z0-9]|[a-z0-9][a-z0-9-]{0,58}[a-z0-9]))"
)

_SECRET_RE = re.compile(
    r"(?:"
    r"https?://[^\s'\"<>]*[?&](?:X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token|AWSAccessKeyId|"
    r"X-Goog-Signature|X-Goog-Credential|GoogleAccessId|Signature|token|key|api_key|access_token)=[^\s'\"<>]+|"
    r"(?:X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token|AWSAccessKeyId|"
    r"X-Goog-Signature|X-Goog-Credential|GoogleAccessId|Signature|api_key|access_token)\s*=\s*[^\s&'\"<>]+|"
    r"Bearer\s+[^\s'\"<>]+|"
    r"fw_[A-Za-z0-9_-]{8,}"
    r")",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """
    Strip signed-URL tokens (`X-Amz-Signature`, `X-Goog-Signature`, `Signature`, etc.),
    `Bearer` credentials, and Fireworks API keys before logging, raising, or persisting (closes Astra M2).
    """
    return _SECRET_RE.sub("[REDACTED]", text)


def is_clean_parse_termination(term: Any) -> bool:
    """Strict clean-termination check matching Inkling/cookbook `ParseTermination` (closes Astra M1 & Gate 3)."""
    if hasattr(term, "is_clean"):
        return bool(term.is_clean)
    normalized = str(term).strip().lower()
    return normalized in {"clean", "stop", "parsetermination.clean", "parsetermination.stop"}


class DeadlineExceededError(TimeoutError):
    """Raised ONLY when our own wall-clock/operation deadline expires (never for settled backend TimeoutError)."""


class DaemonWorkHandle:
    """
    Future-compatible work handle backed by a DAEMON thread so permanently blocked SDK/network
    operations NEVER stall Python interpreter exit (unlike `ThreadPoolExecutor`, whose `atexit`
    hook joins non-daemon worker threads — closes Astra Pass 14 H14.4!).
    """

    def __init__(self, fn: Callable[[], Any], *, name: str) -> None:
        self._done_ev = threading.Event()
        self._val: Any = None
        self._exc: BaseException | None = None
        self._callbacks: list[Callable[[DaemonWorkHandle], None]] = []
        self._cb_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, args=(fn,), name=name, daemon=True)
        self._thread.start()

    def _run(self, fn: Callable[[], Any]) -> None:
        try:
            self._val = fn()
        except BaseException as exc:
            self._exc = exc
        finally:
            self._done_ev.set()
            with self._cb_lock:
                cbs = list(self._callbacks)
                self._callbacks.clear()
            for cb in cbs:
                try:
                    cb(self)
                except Exception:
                    pass

    def done(self) -> bool:
        return self._done_ev.is_set()

    def cancelled(self) -> bool:
        return False

    def wait(self, timeout: float | None = None) -> bool:
        return self._done_ev.wait(timeout=timeout)

    def result(self, timeout: float | None = None) -> Any:
        if not self._done_ev.wait(timeout=timeout):
            raise DeadlineExceededError("DaemonWorkHandle wait timed out.")
        if self._exc is not None:
            raise self._exc
        return self._val

    def add_done_callback(self, cb: Callable[[DaemonWorkHandle], None]) -> None:
        run_now = False
        with self._cb_lock:
            if self._done_ev.is_set():
                run_now = True
            else:
                self._callbacks.append(cb)
        if run_now:
            try:
                cb(self)
            except Exception:
                pass


def wait_work_handle(handle: Any, timeout_s: float) -> bool:
    """Wait up to `timeout_s` for a `DaemonWorkHandle` or `concurrent.futures.Future` to finish."""
    if handle is None:
        return True
    if isinstance(handle, DaemonWorkHandle):
        return handle.wait(timeout=max(0.0, timeout_s))
    if callable(getattr(handle, "done", None)):
        try:
            if handle.done():
                return True
        except Exception:
            pass
    try:
        done_set, _ = concurrent.futures.wait([handle], timeout=max(0.0, timeout_s))
        return handle in done_set
    except Exception:
        return bool(callable(getattr(handle, "done", None)) and handle.done())


def run_with_daemon_deadline(
    fn: Callable[[], Any],
    timeout_s: float,
    label: str,
    *,
    future_sink: list[tuple[str, Any]] | None = None,
) -> Any:
    """
    Bound blocking SDK/service calls on a DAEMON thread with exact deadline enforcement:
    - Preserves settled `TimeoutError` messages verbatim (raises `DeadlineExceededError` ONLY on real timeout).
    - Appends `(label, handle)` to `future_sink` ONLY after the thread actually starts (so thread-start
      failures leave `future_sink` empty for fail-closed `never_started` detection — Astra Pass 14 H14.1!).
    - Never blocks Python interpreter exit if the wrapped call hangs permanently (Astra Pass 14 H14.4!).
    """
    if timeout_s <= 0:
        raise DeadlineExceededError(f"Deadline already expired before {label}.")
    handle = DaemonWorkHandle(fn, name=f"cosci-{label}")
    if future_sink is not None:
        future_sink.append((label, handle))
    if not handle.wait(timeout=timeout_s):
        raise DeadlineExceededError(f"Operation '{label}' exceeded deadline ({timeout_s:.3f}s).")
    return handle.result(timeout=0.0)


def future_result_once(fut: Any, timeout_s: float) -> Any:
    """
    Wait on an SDK future with exact timeout WITHOUT ever invoking `.result()` a second time
    if the future raises an internal `TypeError` (closes Astra H1, Pass 11 L11.2 & Pass 12 L11.2).
    Distinguishes genuine deadline expiry (raises `DeadlineExceededError`) from an
    already-settled `TimeoutError` raised by the operation itself (re-raised verbatim).
    """
    if timeout_s <= 0:
        raise DeadlineExceededError("Deadline already expired before waiting on SDK future.")
    result_fn = fut.result
    accepts_timeout = False
    try:
        sig = inspect.signature(result_fn)
        params = sig.parameters
        accepts_timeout = "timeout" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_timeout = True
    t_wait = time.monotonic()
    try:
        if accepts_timeout:
            return result_fn(timeout=timeout_s)
        return result_fn()
    except TimeoutError as exc:
        inner_futs = unwrap_sdk_futures(fut)
        has_done_probe = any(callable(getattr(f, "done", None)) for f in inner_futs)
        still_pending = any(callable(getattr(f, "done", None)) and not f.done() for f in inner_futs)
        if still_pending or (
            not has_done_probe and not str(exc) and (time.monotonic() - t_wait) >= timeout_s * 0.85
        ):
            raise DeadlineExceededError(f"SDK future exceeded deadline ({timeout_s:.3f}s).") from exc
        raise


def unwrap_sdk_futures(fut: Any) -> list[Any]:
    """
    Recursively unwrap Fireworks SDK future wrappers (`_MappedAPIFuture._inner`,
    `AwaitableConcurrentFuture._future` / `.future()`, `_APIFuture._future`,
    `_CombinedAPIFuture.futures`) so cancellation and settlement reach the true
    underlying `concurrent.futures.Future` objects (closes Astra Pass 5 H4).
    """
    if fut is None:
        return []
    result: list[Any] = []
    seen: set[int] = set()
    stack: list[Any] = [fut]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        result.append(cur)
        for attr in ("_inner", "_future"):
            child = getattr(cur, attr, None)
            if child is not None and id(child) not in seen:
                stack.append(child)
        future_getter = getattr(cur, "future", None)
        if callable(future_getter):
            try:
                child = future_getter()
                if child is not None and id(child) not in seen:
                    stack.append(child)
            except Exception:
                pass
        children = getattr(cur, "futures", None)
        if isinstance(children, (list, tuple, set)):
            for child in children:
                if child is not None and id(child) not in seen:
                    stack.append(child)
    return result


_ACTIVE_CANCEL_LOCK = threading.Lock()
_ACTIVE_CANCEL_HANDLES: dict[int, list[DaemonWorkHandle]] = {}


def _has_active_cancel_handle(obj: Any) -> bool:
    oid = id(obj)
    with _ACTIVE_CANCEL_LOCK:
        handles = _ACTIVE_CANCEL_HANDLES.get(oid)
        if not handles:
            return False
        live = [h for h in handles if not h.done()]
        if live:
            _ACTIVE_CANCEL_HANDLES[oid] = live
            return True
        _ACTIVE_CANCEL_HANDLES.pop(oid, None)
        return False


def cancel_sdk_future(fut: Any, *, timeout_s: float = 0.015) -> bool:
    """
    Cancel an SDK future AND every underlying wrapped future (e.g. `_MappedAPIFuture._inner`)
    inside a bounded DAEMON thread so blocking done-callbacks (such as SDK `_discard_pending`
    contending on a held `_pending_lock`) can NEVER defeat caller/cleanup deadlines (closes
    Astra Pass 14 H14.3!). While any cancel callback is still running, `is_sdk_future_done(fut)`
    reports False so session deletion is blocked until callbacks actually settle.
    """
    items = unwrap_sdk_futures(fut)
    cancel_fns = [getattr(item, "cancel", None) for item in items if callable(getattr(item, "cancel", None))]
    if not cancel_fns:
        return True

    def _do_cancels() -> None:
        for fn in cancel_fns:
            try:
                fn()
            except Exception:
                pass

    try:
        handle = DaemonWorkHandle(_do_cancels, name="cosci-cancel-sdk-fut")
    except Exception:
        return False

    item_ids = [id(it) for it in items]
    with _ACTIVE_CANCEL_LOCK:
        for oid in item_ids:
            _ACTIVE_CANCEL_HANDLES.setdefault(oid, []).append(handle)

    def _cleanup_cancel_handle(_done_h: DaemonWorkHandle) -> None:
        with _ACTIVE_CANCEL_LOCK:
            for oid in item_ids:
                hl = _ACTIVE_CANCEL_HANDLES.get(oid)
                if hl:
                    rem = [h for h in hl if h is not _done_h and not h.done()]
                    if rem:
                        _ACTIVE_CANCEL_HANDLES[oid] = rem
                    else:
                        _ACTIVE_CANCEL_HANDLES.pop(oid, None)

    handle.add_done_callback(_cleanup_cancel_handle)
    return handle.wait(timeout=max(0.001, timeout_s))


def is_sdk_future_done(fut: Any) -> bool:
    """Return True only if every unwrapped future reports done AND no cancel callback is still active."""
    for item in unwrap_sdk_futures(fut):
        if _has_active_cancel_handle(item):
            return False
        done_fn = getattr(item, "done", None)
        if callable(done_fn):
            try:
                if not done_fn():
                    return False
            except Exception:
                return False
    return True


def wait_sdk_future_settled(fut: Any, timeout_s: float) -> bool:
    """
    Cancel and wait (bounded by `timeout_s`) until an SDK future and ALL wrapped
    underlying futures (e.g. `_MappedAPIFuture._inner`) have fully settled (Astra Pass 5 H4 & Pass 14 H14.3).
    """
    import time as _time

    deadline = _time.monotonic() + max(0.0, timeout_s)
    cancel_budget = min(0.01, max(0.002, timeout_s * 0.25)) if timeout_s > 0 else 0.002
    cancel_ok = cancel_sdk_future(fut, timeout_s=cancel_budget)
    if not cancel_ok:
        return False
    if is_sdk_future_done(fut):
        return True
    # Wait leaf-first (reversed unwrap order puts deepest concurrent.futures.Future first)
    for item in reversed(unwrap_sdk_futures(fut)):
        done_fn = getattr(item, "done", None)
        if callable(done_fn):
            try:
                if done_fn():
                    continue
            except Exception:
                pass
        rem = deadline - _time.monotonic()
        if rem <= 0:
            return is_sdk_future_done(fut)
        res_fn = getattr(item, "result", None)
        if callable(res_fn):
            try:
                future_result_once(item, rem)
            except TimeoutError:
                return is_sdk_future_done(fut)
            except Exception:
                # CancelledError or task exception means the future has settled!
                pass
    return is_sdk_future_done(fut)


class ServiceCloseIncompleteError(RuntimeError):
    """Raised when `service.close()` returns while underlying SDK HTTP pools remain active/unclosed (Astra Pass 9 H9.1)."""


def _obj_reports_open(obj: Any) -> bool:
    """Return True if an SDK pool or HTTP client explicitly reports open (`_closed is False` or `is_closed`/`is_closed()` is False)."""
    if obj is None:
        return False
    if getattr(obj, "_closed", None) is False:
        return True
    ic = getattr(obj, "is_closed", None)
    if callable(ic):
        try:
            if ic() is False:
                return True
        except Exception:
            return True
    elif ic is False:
        return True
    return False


def close_service_synchronously(service: Any) -> None:
    """
    Close a `FiretitanServiceClient` (or test double) while POSITIVELY verifying that:
      0. `service.close` actually exists and is callable (Astra Pass 11 H11.1).
      1. `holder._transport_closed` and `holder._closed` became True (catches blocked event loops
         where `pool.close()` NEVER even entered before the SDK's 5s timeout — Astra Pass 10 H10.1!).
      2. EVERY pool present BEFORE, created DURING shutdown (e.g. SDK telemetry pool created by
         `telemetry._trigger_flush()` inside `holder.close()` — Astra Pass 11 H11.1!), OR present
         AFTER shutdown entered AND completed `close()` cleanly with `_closed != False` and `is_closed != False`.
      3. EVERY active & retired HTTP client (`_clients`, `_retired_clients`, and inner `_client`)
         completed close cleanly without raising and no longer reports open (`is_closed()` / `is_closed` / `_closed`).
    """
    if service is None:
        return
    close_fn = getattr(service, "close", None)
    if not callable(close_fn):
        raise ServiceCloseIncompleteError(
            f"Service object {type(service).__name__} exposes no callable close() method."
        )

    holder = getattr(service, "holder", None)
    seen_pool_ids: set[int] = set()
    seen_client_ids: set[int] = set()
    pool_records: list[dict[str, Any]] = []
    client_records: list[dict[str, Any]] = []
    scan_lock = threading.Lock()

    def _register_client(c: Any) -> None:
        if c is None:
            return
        with scan_lock:
            if id(c) in seen_client_ids:
                return
            seen_client_ids.add(id(c))
            inner_http = getattr(c, "_client", None)
            orig_c_close = getattr(c, "close", None)
            crec: dict[str, Any] = {
                "client": c,
                "inner_http": inner_http,
                "orig_close": orig_c_close,
                "patched": False,
                "entered": False,
                "completed": False,
                "error": None,
            }
            if callable(orig_c_close):
                if inspect.iscoroutinefunction(orig_c_close):
                    async def _obs_c_async(*args: Any, _orig=orig_c_close, _rec=crec, **kwargs: Any) -> Any:
                        _rec["entered"] = True
                        try:
                            res = await _orig(*args, **kwargs)
                            _rec["completed"] = True
                            return res
                        except BaseException as exc:
                            _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                            raise

                    c_wrap: Any = _obs_c_async
                else:
                    def _obs_c_sync(*args: Any, _orig=orig_c_close, _rec=crec, **kwargs: Any) -> Any:
                        _rec["entered"] = True
                        try:
                            res = _orig(*args, **kwargs)
                        except BaseException as exc:
                            _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                            raise
                        if inspect.isawaitable(res):
                            async def _await_c() -> Any:
                                try:
                                    val = await res
                                    _rec["completed"] = True
                                    return val
                                except BaseException as exc:
                                    _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                                    raise

                            return _await_c()
                        _rec["completed"] = True
                        return res

                    c_wrap = _obs_c_sync
                try:
                    setattr(c, "close", c_wrap)
                    crec["patched"] = True
                except Exception:
                    crec["patched"] = False
            else:
                crec["error"] = f"HTTP client {type(c).__name__} exposes no callable close() method"
            client_records.append(crec)

    def _scan_pool_clients(p: Any) -> None:
        for attr in ("_clients", "_retired_clients"):
            clist = getattr(p, attr, None)
            if isinstance(clist, (list, tuple, set)):
                for c in list(clist):
                    _register_client(c)

    def _register_pool(p: Any) -> None:
        if p is None:
            return
        _scan_pool_clients(p)
        with scan_lock:
            if id(p) in seen_pool_ids:
                return
            seen_pool_ids.add(id(p))
            orig_close = getattr(p, "close", None)
            if not callable(orig_close):
                # Never silently skip a pool lacking callable close() (closes Astra Pass 12 H12.1)!
                pool_records.append(
                    {
                        "pool": p,
                        "orig_close": orig_close,
                        "patched": False,
                        "entered": False,
                        "completed": False,
                        "error": f"HTTP pool {type(p).__name__} exposes no callable close() method",
                    }
                )
                return
            rec: dict[str, Any] = {
                "pool": p,
                "orig_close": orig_close,
                "patched": False,
                "entered": False,
                "completed": False,
                "error": None,
            }
            if inspect.iscoroutinefunction(orig_close):
                async def _obs_async_close(*args: Any, _pool=p, _orig=orig_close, _rec=rec, **kwargs: Any) -> Any:
                    _scan_pool_clients(_pool)
                    _rec["entered"] = True
                    try:
                        res = await _orig(*args, **kwargs)
                        _rec["completed"] = True
                        return res
                    except BaseException as exc:
                        _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                        raise

                wrapper: Any = _obs_async_close
            else:
                def _obs_sync_or_awaitable_close(*args: Any, _pool=p, _orig=orig_close, _rec=rec, **kwargs: Any) -> Any:
                    _scan_pool_clients(_pool)
                    _rec["entered"] = True
                    try:
                        res = _orig(*args, **kwargs)
                    except BaseException as exc:
                        _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                        raise
                    if inspect.isawaitable(res):
                        async def _await_res() -> Any:
                            try:
                                val = await res
                                _rec["completed"] = True
                                return val
                            except BaseException as exc:
                                _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                                raise

                        return _await_res()
                    _rec["completed"] = True
                    return res

                wrapper = _obs_sync_or_awaitable_close

            try:
                setattr(p, "close", wrapper)
                rec["patched"] = True
            except Exception:
                rec["patched"] = False
            pool_records.append(rec)

    def _scan_holder_pools() -> None:
        if holder is None:
            return
        cp = getattr(holder, "_client_pools", None)
        if isinstance(cp, dict):
            for p in list(cp.values()):
                _register_pool(p)
        ap = getattr(holder, "_auxiliary_pools", None)
        if isinstance(ap, (list, tuple, set)):
            for p in list(ap):
                _register_pool(p)

    # 1. Scan all pools & clients BEFORE service.close().
    _scan_holder_pools()

    # 2. Wrap `holder._create_client_connection_pool` AND `holder.run_coroutine_threadsafe` so ANY pool
    #    or client created DURING `service.close()` (such as SDK telemetry flush creating
    #    `ClientConnectionPoolType.TELEMETRY`!) is intercepted and wrapped BEFORE `pool.close()` runs
    #    (closes Astra Pass 11 H11.1 completely)!
    orig_create_pool = getattr(holder, "_create_client_connection_pool", None) if holder is not None else None
    patched_create_pool = False
    if holder is not None and callable(orig_create_pool):
        def _obs_create_pool(*args: Any, **kwargs: Any) -> Any:
            p = orig_create_pool(*args, **kwargs)
            _register_pool(p)
            return p

        try:
            setattr(holder, "_create_client_connection_pool", _obs_create_pool)
            patched_create_pool = True
        except Exception:
            patched_create_pool = False

    orig_holder_rcts = getattr(holder, "run_coroutine_threadsafe", None) if holder is not None else None
    patched_rcts = False
    if holder is not None and callable(orig_holder_rcts):
        def _obs_rcts(coro: Any, *args: Any, **kwargs: Any) -> Any:
            _scan_holder_pools()
            return orig_holder_rcts(coro, *args, **kwargs)

        try:
            setattr(holder, "run_coroutine_threadsafe", _obs_rcts)
            patched_rcts = True
        except Exception:
            patched_rcts = False

    close_exc: BaseException | None = None
    try:
        close_fn()
    except BaseException as exc:
        close_exc = exc
    finally:
        # 3. Scan ONE MORE TIME after service.close() to catch any late pool that never entered close()!
        _scan_holder_pools()
        if patched_create_pool and holder is not None:
            try:
                setattr(holder, "_create_client_connection_pool", orig_create_pool)
            except Exception:
                pass
        if patched_rcts and holder is not None:
            try:
                setattr(holder, "run_coroutine_threadsafe", orig_holder_rcts)
            except Exception:
                pass
        for rec in pool_records:
            if rec["patched"]:
                try:
                    setattr(rec["pool"], "close", rec["orig_close"])
                except Exception:
                    pass
        for crec in client_records:
            if crec["patched"]:
                try:
                    setattr(crec["client"], "close", crec["orig_close"])
                except Exception:
                    pass

    incomplete_reasons: list[str] = []
    if hasattr(service, "_service_closed") and getattr(service, "_service_closed", None) is not True:
        incomplete_reasons.append(
            f"Service _service_closed={getattr(service, '_service_closed', None)!r} after service.close()"
        )
    if hasattr(service, "_closed") and getattr(service, "_closed", None) is not True:
        incomplete_reasons.append(
            f"Service _closed={getattr(service, '_closed', None)!r} after service.close()"
        )
    if holder is not None:
        if hasattr(holder, "_transport_closed") and getattr(holder, "_transport_closed", None) is not True:
            incomplete_reasons.append(
                f"SDK holder _transport_closed={getattr(holder, '_transport_closed', None)!r} after service.close()"
            )
        if hasattr(holder, "_closed") and getattr(holder, "_closed", None) is not True:
            incomplete_reasons.append(
                f"SDK holder _closed={getattr(holder, '_closed', None)!r} after service.close()"
            )

    for rec in pool_records:
        if not rec["entered"]:
            incomplete_reasons.append("HTTP pool close() never executed before service.close() returned")
        elif not rec["completed"]:
            incomplete_reasons.append(
                f"HTTP pool close did not complete (error={rec['error'] or 'still active / timed out'})"
            )
        elif rec["error"] is not None:
            incomplete_reasons.append(f"HTTP pool close failed ({rec['error']})")
        if _obj_reports_open(rec["pool"]):
            incomplete_reasons.append("HTTP pool still reports open (_closed/is_closed=False) after service.close()")

    for crec in client_records:
        if crec["error"] is not None:
            incomplete_reasons.append(f"HTTP client close failed ({crec['error']})")
        elif crec["entered"] and not crec["completed"]:
            incomplete_reasons.append("HTTP client close did not complete before service.close() returned")
        elif callable(crec["orig_close"]) and not crec["entered"]:
            incomplete_reasons.append("HTTP client close() never executed before service.close() returned")
        if _obj_reports_open(crec["client"]) or _obj_reports_open(crec["inner_http"]):
            incomplete_reasons.append("Underlying HTTP client still reports open (is_closed=False) after service.close()")

    if isinstance(close_exc, (KeyboardInterrupt, SystemExit)):
        raise close_exc
    if incomplete_reasons:
        raise ServiceCloseIncompleteError(
            "Service HTTP pool shutdown incomplete: " + "; ".join(incomplete_reasons)
        )
    if close_exc is not None:
        if isinstance(close_exc, Exception):
            raise close_exc
        raise ServiceCloseIncompleteError(
            f"Service close aborted ({type(close_exc).__name__}): {redact_secrets(str(close_exc))}"
        )


def close_rest_client_synchronously(fw: Any) -> None:
    """
    Close a `FireworksClient` (or REST client test double) while POSITIVELY verifying that:
      1. `fw.close` exists and is callable (raises `ServiceCloseIncompleteError` otherwise).
      2. Captured sync/async HTTP clients (`_sync_client`, `_async_client`, `_client`, `_http_client`)
         AND their underlying HTTPX transports (`_transport`, `_mounts`) discovered BEFORE and AFTER
         `fw.close()` actually entered and completed `close()`/`aclose()` cleanly without raising
         (catches HTTPX setting `is_closed=True` BEFORE failing `await self._transport.aclose()`
         when Fireworks `_RestClient.close()` suppresses the exception — closes Astra Pass 13 H13.2
         & Pass 14 H14.2!).
    """
    if fw is None:
        return
    close_fn = getattr(fw, "close", None)
    if not callable(close_fn):
        raise ServiceCloseIncompleteError(
            f"REST client {type(fw).__name__} exposes no callable close() method."
        )

    captured_records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    def _register_transport_obj(label: str, obj: Any, *, wrap_methods: bool) -> None:
        if obj is None or id(obj) in seen_ids:
            return
        seen_ids.add(id(obj))
        was_open = _obj_reports_open(obj)
        rec: dict[str, Any] = {
            "label": label,
            "obj": obj,
            "was_open": was_open,
            "patches": [],
            "entered": False,
            "completed": False,
            "error": None,
        }
        if wrap_methods:
            for meth_name in ("aclose", "close"):
                orig_m = getattr(obj, meth_name, None)
                if not callable(orig_m):
                    continue
                if inspect.iscoroutinefunction(orig_m):
                    async def _obs_async(*args: Any, _orig=orig_m, _rec=rec, **kwargs: Any) -> Any:
                        _rec["entered"] = True
                        try:
                            res = await _orig(*args, **kwargs)
                            _rec["completed"] = True
                            return res
                        except BaseException as exc:
                            _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                            raise

                    wrapped: Any = _obs_async
                else:
                    def _obs_sync(*args: Any, _orig=orig_m, _rec=rec, **kwargs: Any) -> Any:
                        _rec["entered"] = True
                        try:
                            res = _orig(*args, **kwargs)
                        except BaseException as exc:
                            _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                            raise
                        if inspect.isawaitable(res):
                            async def _await_res() -> Any:
                                try:
                                    val = await res
                                    _rec["completed"] = True
                                    return val
                                except BaseException as exc:
                                    _rec["error"] = f"{type(exc).__name__}: {redact_secrets(str(exc))}"
                                    raise

                            return _await_res()
                        _rec["completed"] = True
                        return res

                    wrapped = _obs_sync
                try:
                    setattr(obj, meth_name, wrapped)
                    rec["patches"].append((meth_name, orig_m))
                except Exception:
                    pass
        captured_records.append(rec)

        # Also inspect inner HTTPX transport(s) (`_transport`, `_mounts`)!
        inner_tr = getattr(obj, "_transport", None)
        if inner_tr is not None:
            _register_transport_obj(f"{label}._transport", inner_tr, wrap_methods=wrap_methods)
        mounts = getattr(obj, "_mounts", None)
        if isinstance(mounts, dict):
            for mk, mv in list(mounts.items()):
                if mv is not None:
                    _register_transport_obj(f"{label}._mounts[{mk!r}]", mv, wrap_methods=wrap_methods)

    def _capture_transports(*, wrap_methods: bool) -> None:
        for attr in ("_sync_client", "_async_client", "_client", "_http_client"):
            obj = getattr(fw, attr, None)
            if obj is not None:
                _register_transport_obj(attr, obj, wrap_methods=wrap_methods)

    _capture_transports(wrap_methods=True)

    close_exc: BaseException | None = None
    try:
        close_fn()
    except BaseException as exc:
        close_exc = exc
    finally:
        for rec in captured_records:
            for meth_name, orig_m in rec["patches"]:
                try:
                    setattr(rec["obj"], meth_name, orig_m)
                except Exception:
                    pass
        _capture_transports(wrap_methods=False)

    if isinstance(close_exc, (KeyboardInterrupt, SystemExit)):
        raise close_exc

    open_reasons: list[str] = []
    if _obj_reports_open(fw):
        open_reasons.append(f"REST client {type(fw).__name__} still reports open after close()")
    for rec in captured_records:
        lbl = rec["label"]
        if rec["error"] is not None:
            open_reasons.append(f"REST transport {lbl} close failed ({rec['error']})")
        elif rec["entered"] and not rec["completed"]:
            open_reasons.append(f"REST transport {lbl} close did not complete before fw.close() returned")
        elif rec["was_open"] and rec["patches"] and not rec["entered"]:
            open_reasons.append(f"REST transport {lbl} close() never executed during fw.close()")
        if _obj_reports_open(rec["obj"]):
            open_reasons.append(f"REST client transport {lbl} still reports open (is_closed=False) after close()")

    if open_reasons:
        raise ServiceCloseIncompleteError("REST client shutdown incomplete: " + "; ".join(open_reasons))
    if close_exc is not None:
        if isinstance(close_exc, Exception):
            raise close_exc
        raise ServiceCloseIncompleteError(
            f"REST client close aborted ({type(close_exc).__name__}): {redact_secrets(str(close_exc))}"
        )


_CAPTURED_SAMPLER_LOCK = threading.Lock()
_CAPTURED_SAMPLER_THREADS: dict[int, list[threading.Thread]] = {}
_CAPTURED_SAMPLER_LOOPS: dict[int, list[Any]] = {}
_CAPTURED_SAMPLER_ERRORS: dict[int, list[str]] = {}
_CAPTURED_SAMPLER_INCOMPLETE: set[int] = set()
_CAPTURED_SAMPLER_CLOSE_WORKERS: dict[int, tuple[threading.Event, threading.Thread, list[BaseException | None]]] = {}
_CAPTURED_SAMPLER_CLOSED_CLEAN_WEAK: dict[int, weakref.ref[Any]] = {}
_CAPTURED_SAMPLER_CLOSED_CLEAN_STRONG: dict[int, Any] = {}


def _is_sampler_cleanly_closed(sampler: Any) -> bool:
    sid = id(sampler)
    with _CAPTURED_SAMPLER_LOCK:
        wref = _CAPTURED_SAMPLER_CLOSED_CLEAN_WEAK.get(sid)
        if wref is not None and wref() is sampler:
            return True
        if _CAPTURED_SAMPLER_CLOSED_CLEAN_STRONG.get(sid) is sampler:
            return True
    return False


def _mark_sampler_cleanly_closed(sampler: Any) -> None:
    sid = id(sampler)
    with _CAPTURED_SAMPLER_LOCK:
        try:
            def _cleanup_weak(_r: Any, _sid: int = sid) -> None:
                with _CAPTURED_SAMPLER_LOCK:
                    _CAPTURED_SAMPLER_CLOSED_CLEAN_WEAK.pop(_sid, None)

            _CAPTURED_SAMPLER_CLOSED_CLEAN_WEAK[sid] = weakref.ref(sampler, _cleanup_weak)
        except TypeError:
            if len(_CAPTURED_SAMPLER_CLOSED_CLEAN_STRONG) >= 128:
                oldest = next(iter(_CAPTURED_SAMPLER_CLOSED_CLEAN_STRONG))
                _CAPTURED_SAMPLER_CLOSED_CLEAN_STRONG.pop(oldest, None)
            _CAPTURED_SAMPLER_CLOSED_CLEAN_STRONG[sid] = sampler


def _clear_sampler_cleanly_closed(sampler: Any) -> None:
    sid = id(sampler)
    with _CAPTURED_SAMPLER_LOCK:
        _CAPTURED_SAMPLER_CLOSED_CLEAN_WEAK.pop(sid, None)
        _CAPTURED_SAMPLER_CLOSED_CLEAN_STRONG.pop(sid, None)


def _record_sampler_internals(sampler: Any) -> tuple[list[threading.Thread], list[Any]]:
    """
    Snapshot `_loop_thread`, `_drain_thread`, and `_loop` BEFORE calling `sampler.close()`,
    because `FiretitanSamplingClient._shutdown_loop()` clears `self._loop_thread = None`
    and `self._loop = None` even when the thread failed to join (closes Astra Pass 6 H3!).
    """
    threads: list[threading.Thread] = []
    loops: list[Any] = []
    for attr in ("_loop_thread", "_drain_thread"):
        th = getattr(sampler, attr, None)
        if isinstance(th, threading.Thread):
            threads.append(th)
    loop = getattr(sampler, "_loop", None)
    if loop is not None:
        loops.append(loop)
    sid = id(sampler)
    with _CAPTURED_SAMPLER_LOCK:
        cur_t = _CAPTURED_SAMPLER_THREADS.setdefault(sid, [])
        for th in threads:
            if th not in cur_t:
                cur_t.append(th)
        cur_l = _CAPTURED_SAMPLER_LOOPS.setdefault(sid, [])
        for lp in loops:
            if lp not in cur_l:
                cur_l.append(lp)
        return list(cur_t), list(cur_l)


class _SdkCloseErrorHandler(logging.Handler):
    """Scoped handler observing transport-close/loop-shutdown errors logged & suppressed by FiretitanSamplingClient."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if (
            "Failed to close FiretitanSamplingClient cleanly" in msg
            or "Skipped closing FiretitanSamplingClient loop" in msg
            or (record.exc_info and "close" in msg.lower())
        ):
            detail = msg
            if record.exc_info and record.exc_info[1] is not None:
                detail += f" ({type(record.exc_info[1]).__name__}: {redact_secrets(str(record.exc_info[1]))})"
            self.messages.append(detail)


def close_sampler_synchronously(sampler: Any, *, join_timeout_s: float = 5.0) -> None:
    """
    Synchronously abort pending requests and close a `FiretitanSamplingClient` (or test double)
    BEFORE deleting the owning training session (closes Astra Pass 4, Pass 5 H3 & Pass 6 H3).

    Independently captures `_loop_thread`, `_drain_thread`, `_loop`, and SDK-suppressed
    transport-close errors BEFORE calling `close(drain_timeout_s=0.0)` so that even when
    `FiretitanSamplingClient._shutdown_loop()` clears its references after a failed join or
    swallows transport-close exceptions, incomplete shutdown is ALWAYS detected and raised!
    """
    import time as _time

    if sampler is None:
        return
    deadline = _time.monotonic() + max(0.01, join_timeout_s)
    sid = id(sampler)

    # Sequential successful closes are idempotent: do NOT re-invoke `sampler.close()` if this exact
    # sampler instance already completed clean synchronous shutdown (closes Astra Pass 13 H13.3)!
    if _is_sampler_cleanly_closed(sampler):
        if not sampler_has_pending_work(sampler) and not _obj_reports_open(sampler):
            return
        _clear_sampler_cleanly_closed(sampler)

    # If a previous bounded close worker for this sampler is STILL active, wait on it instead of
    # invoking `sampler.close()` a second time (closes Astra Pass 12 H12.1 & Pass 13 H13.3)!
    with _CAPTURED_SAMPLER_LOCK:
        existing_worker = _CAPTURED_SAMPLER_CLOSE_WORKERS.get(sid)
    if existing_worker is not None:
        ev_ex, th_ex, exc_box_ex = existing_worker
        if not ev_ex.is_set():
            rem_existing = max(0.001, deadline - _time.monotonic())
            ev_ex.wait(timeout=rem_existing)
            if not ev_ex.is_set():
                with _CAPTURED_SAMPLER_LOCK:
                    _CAPTURED_SAMPLER_INCOMPLETE.add(sid)
                raise DeadlineExceededError(
                    f"Sampler close worker still active after cleanup timeout ({join_timeout_s:.3f}s)."
                )
        with _CAPTURED_SAMPLER_LOCK:
            _CAPTURED_SAMPLER_CLOSE_WORKERS.pop(sid, None)
        if exc_box_ex[0] is not None:
            prev_exc = exc_box_ex[0]
            if isinstance(prev_exc, (KeyboardInterrupt, SystemExit)):
                raise prev_exc
            if isinstance(prev_exc, Exception):
                raise prev_exc
            raise RuntimeError(f"Sampler close aborted ({type(prev_exc).__name__}): {redact_secrets(str(prev_exc))}")
        if sampler_has_pending_work(sampler) or _obj_reports_open(sampler):
            with _CAPTURED_SAMPLER_LOCK:
                _CAPTURED_SAMPLER_INCOMPLETE.add(sid)
            raise RuntimeError("Sampler shutdown remained incomplete after previous close worker finished.")
        _mark_sampler_cleanly_closed(sampler)
        return

    close_fn = getattr(sampler, "close", None)
    if not callable(close_fn):
        with _CAPTURED_SAMPLER_LOCK:
            _CAPTURED_SAMPLER_INCOMPLETE.add(sid)
        raise ServiceCloseIncompleteError(
            f"Sampler object {type(sampler).__name__} exposes no callable close() method."
        )

    # Snapshot live thread/loop references BEFORE the SDK can null them!
    _record_sampler_internals(sampler)

    # Copy pending futures under bounded `_pending_lock` acquisition (NEVER block caller unboundedly
    # when another thread holds `_pending_lock` — closes Astra Pass 13 H13.3!).
    pending_lock = getattr(sampler, "_pending_lock", None)
    pending_set = getattr(sampler, "_pending", None)
    pending_copy: list[Any] = []
    if pending_lock is not None and pending_set is not None:
        acq_fn = getattr(pending_lock, "acquire", None)
        rel_fn = getattr(pending_lock, "release", None)
        if callable(acq_fn) and callable(rel_fn):
            lock_wait = min(0.005, max(0.001, (deadline - _time.monotonic()) * 0.25))
            acquired = False
            try:
                try:
                    acquired = bool(acq_fn(timeout=lock_wait))
                except TypeError:
                    acquired = bool(acq_fn(False))
                if acquired:
                    pending_copy = list(pending_set)
            except Exception:
                pending_copy = []
            finally:
                if acquired:
                    try:
                        rel_fn()
                    except Exception:
                        pass
        else:
            try:
                with pending_lock:
                    pending_copy = list(pending_set)
            except Exception:
                pending_copy = []
    cancel_incomplete = False
    for pfut in pending_copy:
        rem_cancel = deadline - _time.monotonic()
        if rem_cancel <= 0:
            cancel_incomplete = True
            break
        per_cancel = min(0.005, max(0.001, rem_cancel * 0.25))
        if not cancel_sdk_future(pfut, timeout_s=per_cancel):
            cancel_incomplete = True
    if cancel_incomplete:
        with _CAPTURED_SAMPLER_LOCK:
            _CAPTURED_SAMPLER_INCOMPLETE.add(sid)

    # Observe SDK-suppressed transport-close/shutdown failures AND positive completion DIRECTLY
    # (100% independent of `logging.disable`, catching BaseException/CancelledError AND SDK internal
    # shutdown timeouts / unclosed transports — closes Astra Pass 7 H3 & Pass 8 H8.3!).
    observed_transport_errors: list[str] = []

    def _record_obs(exc_or_msg: BaseException | str) -> None:
        if isinstance(exc_or_msg, BaseException):
            detail = f"{type(exc_or_msg).__name__}: {redact_secrets(str(exc_or_msg))}"
        else:
            detail = redact_secrets(str(exc_or_msg))
        if detail not in observed_transport_errors:
            observed_transport_errors.append(detail)

    ds = getattr(sampler, "deployment_sampler", None)
    captured_async_client = getattr(ds, "_async_client", None) if ds is not None else None
    captured_sync_client = getattr(ds, "_sync_client", None) if ds is not None else None

    shutdown_state = [False, False]  # [entered, completed]
    aclose_state = [False, False]    # [entered, completed]
    ds_close_state = [False, False]  # [entered, completed]

    orig_shutdown = getattr(sampler, "_shutdown", None)
    patched_shutdown = False
    if callable(orig_shutdown):
        async def _observed_shutdown(*args: Any, **kwargs: Any) -> Any:
            shutdown_state[0] = True
            try:
                res = await orig_shutdown(*args, **kwargs)
                shutdown_state[1] = True
                return res
            except BaseException as exc:
                _record_obs(exc)
                raise

        try:
            setattr(sampler, "_shutdown", _observed_shutdown)
            patched_shutdown = True
        except Exception:
            patched_shutdown = False

    orig_aclose = getattr(sampler, "_aclose_sampler", None)
    patched_aclose = False
    if callable(orig_aclose):
        async def _observed_aclose(*args: Any, **kwargs: Any) -> Any:
            aclose_state[0] = True
            try:
                res = await orig_aclose(*args, **kwargs)
                aclose_state[1] = True
                return res
            except BaseException as exc:
                _record_obs(exc)
                raise

        try:
            setattr(sampler, "_aclose_sampler", _observed_aclose)
            patched_aclose = True
        except Exception:
            patched_aclose = False

    orig_ds_close = getattr(ds, "close", None) if ds is not None else None
    patched_ds_close = False
    if callable(orig_ds_close):
        def _observed_ds_close(*args: Any, **kwargs: Any) -> Any:
            ds_close_state[0] = True
            try:
                res = orig_ds_close(*args, **kwargs)
                ds_close_state[1] = True
                return res
            except BaseException as exc:
                _record_obs(exc)
                raise

        try:
            setattr(ds, "close", _observed_ds_close)
            patched_ds_close = True
        except Exception:
            patched_ds_close = False

    sdk_logger = logging.getLogger("fireworks.training.sdk.client")
    capture_handler = _SdkCloseErrorHandler()
    prev_level = sdk_logger.level
    sdk_logger.addHandler(capture_handler)
    if sdk_logger.level == logging.NOTSET or sdk_logger.level > logging.DEBUG:
        sdk_logger.setLevel(logging.DEBUG)

    # Silence ONLY genuine SDK `SamplingClientClosedError` raised by `FiretitanSamplingClient._run_until_closed`
    # tasks during teardown — NEVER suppress unrelated exceptions sharing the class name (Astra Pass 10 L10.3)!
    sdk_closed_err_cls: type[BaseException] | None = None
    try:
        from fireworks.training.sdk.client import SamplingClientClosedError as _SdkClosedErr
        sdk_closed_err_cls = _SdkClosedErr
    except Exception:
        sdk_closed_err_cls = None

    pre_loop = getattr(sampler, "_loop", None)
    prev_loop_exc_handler = None
    installed_loop_handler = False
    if (
        sdk_closed_err_cls is not None
        and pre_loop is not None
        and hasattr(pre_loop, "get_exception_handler")
        and hasattr(pre_loop, "set_exception_handler")
    ):
        try:
            if not pre_loop.is_closed():
                prev_loop_exc_handler = pre_loop.get_exception_handler()

                def _shutdown_loop_exc_handler(loop_obj: Any, context: dict[str, Any]) -> None:
                    exc_obj = context.get("exception")
                    fut_obj = context.get("future")
                    coro_obj = fut_obj.get_coro() if hasattr(fut_obj, "get_coro") else None
                    coro_qual = getattr(coro_obj, "__qualname__", "") if coro_obj is not None else ""
                    if (
                        exc_obj is not None
                        and type(exc_obj) is sdk_closed_err_cls
                        and coro_qual == "FiretitanSamplingClient._run_until_closed"
                    ):
                        return
                    if prev_loop_exc_handler is not None:
                        prev_loop_exc_handler(loop_obj, context)
                    else:
                        loop_obj.default_exception_handler(context)

                pre_loop.set_exception_handler(_shutdown_loop_exc_handler)
                installed_loop_handler = True
        except Exception:
            installed_loop_handler = False

    close_exc: BaseException | None = None
    close_timed_out = False
    accepts_drain = False
    try:
        sig = inspect.signature(close_fn)
        params = sig.parameters
        accepts_drain = "drain_timeout_s" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_drain = False

    def _invoke_close() -> None:
        try:
            if accepts_drain:
                close_fn(drain_timeout_s=0.0)
            else:
                close_fn()
        except BaseException as exc:
            close_exc_box[0] = exc
        finally:
            close_done_ev.set()

    # Use a DAEMON thread (NOT ThreadPoolExecutor, whose atexit hook joins non-daemon workers
    # and stalls Python interpreter exit when close() is permanently blocked — Astra Pass 13 H13.3!).
    close_done_ev = threading.Event()
    close_exc_box: list[BaseException | None] = [None]
    close_thread = threading.Thread(target=_invoke_close, name=f"cosci-sampler-close-{sid}", daemon=True)
    with _CAPTURED_SAMPLER_LOCK:
        _CAPTURED_SAMPLER_CLOSE_WORKERS[sid] = (close_done_ev, close_thread, close_exc_box)
    close_thread.start()
    try:
        rem_close = max(0.001, deadline - _time.monotonic())
        if not close_done_ev.wait(timeout=rem_close):
            close_timed_out = True
            with _CAPTURED_SAMPLER_LOCK:
                _CAPTURED_SAMPLER_INCOMPLETE.add(sid)
            _record_obs(f"sampler.close() exceeded cleanup timeout ({join_timeout_s:.3f}s)")
        else:
            close_thread.join(timeout=max(0.001, min(0.05, deadline - _time.monotonic())))
            with _CAPTURED_SAMPLER_LOCK:
                _CAPTURED_SAMPLER_CLOSE_WORKERS.pop(sid, None)
            if close_exc_box[0] is not None:
                # Catch BaseException (including synchronous asyncio.CancelledError — Astra Pass 9 H9.2!)
                # so incomplete-shutdown accounting ALWAYS runs before raising!
                close_exc = close_exc_box[0]
                _record_obs(close_exc)
    finally:
        sdk_logger.removeHandler(capture_handler)
        sdk_logger.setLevel(prev_level)
        if not close_timed_out:
            if installed_loop_handler and pre_loop is not None:
                try:
                    if not pre_loop.is_closed():
                        pre_loop.set_exception_handler(prev_loop_exc_handler)
                except Exception:
                    pass
            if patched_shutdown:
                try:
                    setattr(sampler, "_shutdown", orig_shutdown)
                except Exception:
                    pass
            if patched_aclose:
                try:
                    setattr(sampler, "_aclose_sampler", orig_aclose)
                except Exception:
                    pass
            if patched_ds_close and ds is not None:
                try:
                    setattr(ds, "close", orig_ds_close)
                except Exception:
                    pass

    if close_timed_out:
        raise DeadlineExceededError(f"Sampler close exceeded cleanup timeout ({join_timeout_s:.3f}s).")

    # Re-capture any thread/loop created during close as well.
    all_threads, all_loops = _record_sampler_internals(sampler)

    # Wait for EVERY captured background thread to terminate before returning.
    for th in all_threads:
        if th.is_alive():
            rem = max(0.005, deadline - _time.monotonic())
            th.join(timeout=rem)

    # Require positive completion confirmation for every entered shutdown/close hook AND transport/sampler closedness
    # (closes Astra Pass 8 H8.3, Pass 9 H9.2 & Pass 12 H12.1)!
    shutdown_incomplete = close_exc is not None and not isinstance(close_exc, Exception)
    if shutdown_state[0] and not shutdown_state[1]:
        shutdown_incomplete = True
        _record_obs("SDK _shutdown() did not complete cleanly (timed out or cancelled before finishing).")
    if aclose_state[0] and not aclose_state[1]:
        shutdown_incomplete = True
        _record_obs("SDK _aclose_sampler() did not complete cleanly (timed out or cancelled before finishing).")
    if ds_close_state[0] and not ds_close_state[1]:
        shutdown_incomplete = True
        _record_obs("SDK deployment_sampler.close() did not complete cleanly.")
    if _obj_reports_open(sampler):
        shutdown_incomplete = True
        _record_obs("Sampler still reports open (_closed/is_closed=False) after sampler.close().")
    if _obj_reports_open(captured_async_client):
        shutdown_incomplete = True
        _record_obs("Underlying async HTTP transport remained open (is_closed=False) after sampler close.")
    if _obj_reports_open(captured_sync_client):
        shutdown_incomplete = True
        _record_obs("Underlying sync HTTP transport remained open (is_closed=False) after sampler close.")
    if _obj_reports_open(ds):
        shutdown_incomplete = True
        _record_obs("Underlying deployment_sampler remained open (_closed/is_closed=False) after sampler close.")

    if shutdown_incomplete:
        with _CAPTURED_SAMPLER_LOCK:
            _CAPTURED_SAMPLER_INCOMPLETE.add(sid)

    suppressed_errs = list(observed_transport_errors) + [
        m for m in capture_handler.messages if not any(oe in m for oe in observed_transport_errors)
    ]
    if suppressed_errs:
        with _CAPTURED_SAMPLER_LOCK:
            _CAPTURED_SAMPLER_ERRORS.setdefault(sid, []).extend(suppressed_errs)

    if isinstance(close_exc, (KeyboardInterrupt, SystemExit)):
        raise close_exc
    if close_exc is not None:
        if isinstance(close_exc, Exception):
            raise close_exc
        raise RuntimeError(
            f"Sampler close aborted ({type(close_exc).__name__}): {redact_secrets(str(close_exc))}"
        )

    if sampler_has_pending_work(sampler):
        raise RuntimeError(
            "Sampler shutdown incomplete: pending futures, live SDK background thread, unclosed loop, or open transport remains."
        )

    if suppressed_errs:
        raise RuntimeError(f"SDK sampler reported suppressed shutdown error: {'; '.join(suppressed_errs)}")

    # All threads dead, all loops closed, transports closed, zero errors -> clean up registry entry
    # and mark this exact instance cleanly closed so sequential calls stay idempotent (Astra Pass 13 H13.3).
    with _CAPTURED_SAMPLER_LOCK:
        _CAPTURED_SAMPLER_THREADS.pop(sid, None)
        _CAPTURED_SAMPLER_LOOPS.pop(sid, None)
        _CAPTURED_SAMPLER_ERRORS.pop(sid, None)
        _CAPTURED_SAMPLER_INCOMPLETE.discard(sid)
        _CAPTURED_SAMPLER_CLOSE_WORKERS.pop(sid, None)
    _mark_sampler_cleanly_closed(sampler)


def sampler_has_pending_work(sampler: Any) -> bool:
    """
    Return True if a sampler still has unfinished pending futures, live background threads
    (including threads whose SDK attributes were nulled after a failed join — Astra Pass 6 H3!),
    or an unclosed event loop.
    """
    if sampler is None:
        return False
    pending_lock = getattr(sampler, "_pending_lock", None)
    pending_set = getattr(sampler, "_pending", None)
    if pending_lock is not None and pending_set is not None:
        acq_fn = getattr(pending_lock, "acquire", None)
        rel_fn = getattr(pending_lock, "release", None)
        if callable(acq_fn) and callable(rel_fn):
            acquired = False
            try:
                acquired = bool(acq_fn(False))
                if not acquired:
                    # Lock is actively held by another operation -> work is definitely still active!
                    return True
                if any(not is_sdk_future_done(f) for f in pending_set):
                    return True
            except Exception:
                return True
            finally:
                if acquired:
                    try:
                        rel_fn()
                    except Exception:
                        pass
        else:
            try:
                with pending_lock:
                    if any(not is_sdk_future_done(f) for f in pending_set):
                        return True
            except Exception:
                return True

    for attr in ("_drain_thread", "_loop_thread"):
        th = getattr(sampler, attr, None)
        if th is not None and getattr(th, "is_alive", lambda: False)():
            return True

    cur_loop = getattr(sampler, "_loop", None)
    if cur_loop is not None:
        is_closed = getattr(cur_loop, "is_closed", None)
        is_running = getattr(cur_loop, "is_running", None)
        if (callable(is_running) and is_running()) or (callable(is_closed) and not is_closed()):
            return True

    sid = id(sampler)
    with _CAPTURED_SAMPLER_LOCK:
        captured_threads = list(_CAPTURED_SAMPLER_THREADS.get(sid, ()))
        captured_loops = list(_CAPTURED_SAMPLER_LOOPS.get(sid, ()))
        incomplete_shutdown = sid in _CAPTURED_SAMPLER_INCOMPLETE
        active_close_worker = _CAPTURED_SAMPLER_CLOSE_WORKERS.get(sid)
    if incomplete_shutdown or (
        active_close_worker is not None and (not active_close_worker[0].is_set() or active_close_worker[1].is_alive())
    ):
        return True
    for th in captured_threads:
        if th.is_alive():
            return True
    for lp in captured_loops:
        is_closed = getattr(lp, "is_closed", None)
        is_running = getattr(lp, "is_running", None)
        if (callable(is_running) and is_running()) or (callable(is_closed) and not is_closed()):
            return True
    return False


class BillingGuardError(RuntimeError):
    """Fail-closed exception raised whenever an action would risk unintended paid Fireworks billing."""


class FireworksRunConfig(BaseModel):
    """
    Immutable, fail-closed configuration for Fireworks Serverless Training runs.
    Defaults strictly to `training_tier="free"` on `accounts/fireworks/models/inkling-2-small`.
    """

    model_config = ConfigDict(frozen=True)

    account_id: str = Field(..., pattern=r"^(?:[a-z0-9]|[a-z0-9][a-z0-9-]{0,61}[a-z0-9])$")
    base_model: str = Field(default=INKLING_BASE_MODEL)
    tokenizer_model: str = Field(default=INKLING_TOKENIZER_MODEL)
    renderer_name: str = Field(default=INKLING_RENDERER)
    training_tier: Literal["free", "paid"] = "free"
    lora_rank: int = Field(default=16, ge=4, le=64)
    lora_alpha: int = Field(default=32, ge=1)
    train_unembed: bool = False
    max_seq_len: int = Field(default=8192, ge=512, le=INKLING_SERVERLESS_MAX_CTX)
    emit_grad_norm_metrics: bool = True
    output_model_id: str | None = None
    allow_paid_override: bool = False
    paid_approval_receipt: str | None = None

    @field_validator("base_model")
    @classmethod
    def _validate_base_model(cls, v: str) -> str:
        if not v.startswith("accounts/fireworks/models/"):
            raise ValueError(
                f"Base model must be a full Fireworks path 'accounts/fireworks/models/<id>', got {v!r}"
            )
        return v

    @field_validator("output_model_id")
    @classmethod
    def _validate_output_model_id(cls, v: str | None) -> str | None:
        if v is not None and not OUTPUT_MODEL_ID_RE.fullmatch(v):
            raise ValueError(
                f"Invalid output_model_id {v!r}: must be a lowercase DNS label (1..63 chars, [a-z0-9-], no leading/trailing hyphen or newline)."
            )
        return v

    def assert_fail_closed_billing(self, *, require_free_only: bool = False) -> None:
        """
        Fail-closed check executed BEFORE creating OR resuming ANY Fireworks training session.
        Prevents silent fallback from `free` to `paid` (e.g. on restart or env drift).
        """
        if not self.emit_grad_norm_metrics:
            raise BillingGuardError("emit_grad_norm_metrics=True is mandatory for all Training API runs.")

        if self.base_model == INKLING_BASE_MODEL and self.tokenizer_model != INKLING_TOKENIZER_MODEL:
            raise BillingGuardError(
                f"Inkling 2 Small requires explicit tokenizer_model={INKLING_TOKENIZER_MODEL!r}."
            )

        if require_free_only and self.training_tier != "free":
            raise BillingGuardError(
                f"Refusing non-free configuration (training_tier={self.training_tier!r}) on a free-only entry point."
            )

        if self.training_tier == "free":
            if self.base_model not in FREE_SERVERLESS_MODELS:
                raise BillingGuardError(
                    f"Model {self.base_model!r} is NOT eligible for Fireworks Free Serverless Training. "
                    f"Eligible models: {sorted(FREE_SERVERLESS_MODELS)}."
                )
            env_tier = os.environ.get("FIREWORKS_TRAINING_TIER")
            if env_tier is not None and env_tier.strip().lower() != "free":
                raise BillingGuardError(
                    f"Environment FIREWORKS_TRAINING_TIER={env_tier!r} conflicts with fail-closed free tier."
                )
        else:
            receipt = (self.paid_approval_receipt or "").strip()
            if not (self.allow_paid_override and receipt):
                raise BillingGuardError(
                    "Refusing paid Fireworks training tier without explicit allow_paid_override=True "
                    "and a non-blank paid_approval_receipt."
                )


def validate_checkpoint_name(name: str, *, max_len: int = MAX_SERVERLESS_CKPT_NAME_LEN) -> str:
    """
    Validate a serverless checkpoint name against Fireworks SDK DNS-label rules
    and length cap (`<= 17` chars for promotable serverless checkpoints).
    """
    if not name or len(name) > max_len or not CHECKPOINT_NAME_RE.fullmatch(name):
        raise BillingGuardError(
            f"Checkpoint name {name!r} invalid: must be a lowercase DNS label of 1..{max_len} chars."
        )
    return name


def qualify_sampler_name(logical_name: str, client_session_id: str) -> str:
    """
    Match `fireworks.training.sdk.client.qualify_snapshot_name(session_id, name)`:
    appends `-{8-char hex client_session_id}` and enforces total length `<= 17` chars
    so the resulting sampler snapshot stays promotable on serverless!
    """
    if not CLIENT_SESSION_ID_RE.fullmatch(client_session_id):
        raise BillingGuardError(
            f"Invalid client_session_id {client_session_id!r}: expected 8 lowercase hex chars from tc.session_id."
        )
    validate_checkpoint_name(logical_name, max_len=MAX_SERVERLESS_CKPT_NAME_LEN - len(client_session_id) - 1)
    qualified = f"{logical_name}-{client_session_id}"
    validate_checkpoint_name(qualified, max_len=MAX_SERVERLESS_CKPT_NAME_LEN)
    return qualified


def _matches_free_tier_value(val: Any) -> bool:
    return str(val or "").strip().upper() in ("FREE", "TRAINING_TIER_FREE")


def _collect_populated(obj: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    """Collect EVERY populated alias value preserving raw whitespace so padded IDs are caught downstream (Astra Pass 10 L10.1)."""
    vals: list[str] = []
    for k in keys:
        if k in obj and obj[k] is not None:
            raw_s = str(obj[k])
            if raw_s.strip():
                vals.append(raw_s)
    return vals


def _matches_run_identity(raw: Any, expected_run_id: str, *, account_id: str) -> bool:
    """
    Match ONLY exact unpadded bare `expected_run_id` OR the exact unpadded canonical training-run
    resource path `accounts/<account_id>/trainingRuns/<expected_run_id>` (rejects whitespace padding,
    cross-account paths, and wrong resource collections — Astra Pass 4 C1, Pass 9 C9.1 & Pass 10 L10.1!).
    """
    if not isinstance(raw, str) or not raw or raw != raw.strip():
        return False
    if "/" not in raw:
        return raw == expected_run_id
    return raw == f"accounts/{account_id}/trainingRuns/{expected_run_id}"


def verify_sampler_session_route(sampler: Any, *, session_name: str, model_path: str) -> None:
    """
    STRICT FAIL-CLOSED verification that a sampling client exposes explicit routing metadata
    pointing to our active free training session (`accounts/<acct>/trainingSessions/<ts>/checkpoints/<model_path>`)
    and NEVER to a paid standalone `trainingSamplers` route or opaque unverified wrapper
    (closes Astra Pass 7 C2 & Pass 10 H10.5!).
    """
    if sampler is None:
        raise BillingGuardError("BLOCKED: Cannot verify route on None sampler.")
    ds = getattr(sampler, "deployment_sampler", None)
    routed_model = getattr(ds, "model", None) if ds is not None else getattr(sampler, "model", None)
    if not isinstance(routed_model, str) or not routed_model or routed_model != routed_model.strip():
        raise BillingGuardError(
            f"BLOCKED: Sampler exposes no verifiable active-session route (`deployment_sampler.model` / `model` missing or invalid; "
            f"expected {session_name}/checkpoints/{model_path})."
        )
    if "/trainingSamplers/" in routed_model:
        raise BillingGuardError(
            f"BLOCKED: Sampler bound to paid standalone route {routed_model!r} instead of active free session {session_name!r}."
        )
    expected_route = f"{session_name}/checkpoints/{model_path}"
    if routed_model != expected_route:
        raise BillingGuardError(
            f"BLOCKED: Sampler route mismatch: expected active free session route {expected_route!r}, got {routed_model!r}."
        )


def build_active_free_session_probe(
    *,
    cfg: FireworksRunConfig,
    fw: Any,
    service: Any,
    tc: Any,
    session_name: str,
    run_id: str,
    client_session_id: str,
    run_bounded: Callable[[Callable[[], Any], str], Any] | None = None,
) -> Callable[[], bool]:
    """
    Shared, strictly fail-closed active-free-session admission probe used by BOTH
    Gate 2 and Gate 3 (closes Astra CRITICAL C1 & Pass 7 C2: validates local ownership,
    free_tier, and session identity BOTH before AND immediately after remote lookups!).
    """

    def _call(fn: Callable[[], Any], label: str) -> Any:
        if run_bounded is not None:
            return run_bounded(fn, label)
        return fn()

    def _check_local_invariants() -> bool:
        cfg.assert_fail_closed_billing(require_free_only=True)
        # Reject unloading or closing/closed training client / service / holder immediately (closes Astra Pass 8 C8.1 & Pass 9 C9.1)!
        if getattr(tc, "_unloading", False) is not False:
            return False
        if getattr(tc, "_unload_future", None) is not None:
            return False
        if getattr(tc, "_closed", False) is not False:
            return False
        if getattr(service, "_closed", False) is not False:
            return False
        if getattr(service, "_service_closed", False) is not False:
            return False
        svc_holder = getattr(service, "holder", None)
        if svc_holder is not None and (
            getattr(svc_holder, "_closed", False) is not False
            or getattr(svc_holder, "_transport_closed", False) is not False
        ):
            return False
        tc_holder = getattr(tc, "holder", None)
        if tc_holder is not None and (
            getattr(tc_holder, "_closed", False) is not False
            or getattr(tc_holder, "_transport_closed", False) is not False
        ):
            return False
        if getattr(tc, "run_id", None) != run_id:
            return False
        if getattr(tc, "session_id", None) != client_session_id:
            return False
        tc_run_name = getattr(tc, "run_name", None)
        if tc_run_name is not None and tc_run_name != f"accounts/{cfg.account_id}/trainingRuns/{run_id}":
            return False
        if getattr(service, "training_session_name", None) != session_name:
            return False
        expected_sid = session_name.rsplit("/", 1)[-1]
        # Unconditionally require exact `training_session_id` match (missing attribute fails CLOSED — Astra Pass 9 C9.1)!
        if getattr(service, "training_session_id", None) != expected_sid:
            return False
        owns_fn = getattr(service, "_owns_serverless_run", None)
        if not callable(owns_fn) or owns_fn(run_id) is not True:
            return False
        svc_tcs = getattr(service, "_training_clients", None)
        if isinstance(svc_tcs, (list, tuple, set)):
            if tc not in svc_tcs:
                return False
            for owned_tc in svc_tcs:
                if getattr(owned_tc, "run_id", None) == run_id and (
                    getattr(owned_tc, "_unloading", False) is not False
                    or getattr(owned_tc, "_unload_future", None) is not None
                ):
                    return False
        q_logger = getattr(tc, "_queue_state_logger", None)
        if q_logger is None or getattr(q_logger, "free_tier", None) is not True:
            return False
        return True

    def _probe() -> bool:
        if not _check_local_invariants():
            return False

        # Live control-plane session lookup (missing method or None/404 fails CLOSED!).
        get_sess = getattr(fw, "get_training_session", None)
        if not callable(get_sess):
            return False
        sess_obj = _call(lambda: get_sess(session_name), "get_training_session")
        if not isinstance(sess_obj, dict) or sess_obj.get("name") != session_name:
            return False
        state = str(sess_obj.get("state") or "").strip().upper()
        if state not in ("READY", "ACTIVE", "RUNNING"):
            return False

        # Reject ANY contradictory metadata across ALL populated camelCase + snake_case aliases!
        for tier_val in _collect_populated(sess_obj, ("trainingTier", "training_tier")):
            if not _matches_free_tier_value(tier_val):
                return False
        for model_val in _collect_populated(sess_obj, ("baseModel", "base_model")):
            if model_val != cfg.base_model:
                return False
        for rid_val in _collect_populated(sess_obj, ("runId", "run_id")):
            if not _matches_run_identity(rid_val, run_id, account_id=cfg.account_id):
                return False

        # MANDATORY authoritative control-plane run reconciliation (closes Astra Pass 8 CRITICAL C8.1!):
        # Never skip run verification! Uses `fw.get_training_run(run_id)` when exposed OR falls back
        # directly to Fireworks Control Plane `GET /v1/accounts/<acct>/trainingRuns/<run_id>` via `fw._get(...)`,
        # failing CLOSED if authoritative active FREE-run confirmation is unavailable.
        run_obj: Any = None
        get_run = getattr(fw, "get_training_run", None)
        if callable(get_run):
            run_obj = _call(lambda: get_run(run_id), "get_training_run")
        else:
            raw_get = getattr(fw, "_get", None)
            if not callable(raw_get):
                return False
            run_path = f"/v1/accounts/{cfg.account_id}/trainingRuns/{run_id}"
            resp = _call(lambda: raw_get(run_path, timeout=30), "get_training_run_rest")
            if resp is None or getattr(resp, "is_success", False) is not True:
                return False
            try:
                run_obj = resp.json()
            except Exception:
                return False

        if not isinstance(run_obj, dict):
            return False
        id_fields = _collect_populated(run_obj, ("name", "runId", "run_id", "id"))
        if not id_fields or not all(
            _matches_run_identity(v, run_id, account_id=cfg.account_id) for v in id_fields
        ):
            return False
        expected_sid = session_name.rsplit("/", 1)[-1]
        for sess_ref in _collect_populated(
            run_obj, ("sourceSession", "source_session", "trainingSession", "training_session")
        ):
            if sess_ref != session_name and sess_ref != expected_sid:
                return False
        r_state = str(run_obj.get("state") or "").strip().upper()
        if r_state not in ("ACTIVE", "RUNNING", "READY"):
            return False
        tier_fields = _collect_populated(run_obj, ("trainingTier", "training_tier"))
        if not tier_fields or not all(_matches_free_tier_value(v) for v in tier_fields):
            return False
        for model_val in _collect_populated(run_obj, ("baseModel", "base_model")):
            if model_val != cfg.base_model:
                return False

        # Revalidate local SDK ownership, unloading state, free_tier, and session identity AFTER remote lookups!
        if not _check_local_invariants():
            return False

        return True

    return _probe


@dataclass
class FreeSessionGuard:
    """
    Synchronized, immutable-binding guard for active Free Serverless Training sessions.
    Enforces:
      - Complete validated `training_session_name` (`accounts/<acct>/trainingSessions/ts-<dns>`),
        canonical `run_id` (`run-<32 hex>`), and independent 8-hex `client_session_id` (`tc.session_id`).
      - Private, empty-at-construction checkpoint registries (cannot be pre-populated externally — Astra M3).
      - Exact SDK-qualified `<acct>/<run_id>/<name>-<client_session_id>` binding for sampler
        checkpoints and unsuffixed `<acct>/<run_id>/<name>` for DCP checkpoints (Astra C3).
      - Mandatory live liveness probe reconciled under lock immediately before EVERY sampling call (Astra C1).
      - Secret redaction on all raised error messages (Astra M2).
    """

    config: FireworksRunConfig
    training_session_name: str
    run_id: str
    client_session_id: str
    session_active_probe: Callable[[], bool]
    created_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    _session_active: bool = field(default=True, init=False)
    _owned_sampler_checkpoints: set[str] = field(default_factory=set, init=False, repr=False)
    _owned_dcp_checkpoints: set[str] = field(default_factory=set, init=False, repr=False)
    _used_logical_names: set[str] = field(default_factory=set, init=False, repr=False)
    _sampler_qualified_by_logical: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.config.assert_fail_closed_billing(require_free_only=True)
        m = TRAINING_SESSION_NAME_RE.fullmatch(self.training_session_name or "")
        if m is None or m.group(1) != self.config.account_id:
            raise BillingGuardError(
                f"Invalid training_session_name {self.training_session_name!r}: expected "
                f"'accounts/{self.config.account_id}/trainingSessions/ts-<lowercase-dns-label>' (<=63 chars)."
            )
        if not self.run_id or not SERVERLESS_RUN_ID_RE.fullmatch(self.run_id):
            raise BillingGuardError(
                f"Invalid serverless run_id {self.run_id!r}: must match ^run-[0-9a-f]{{32}}$."
            )
        if not self.client_session_id or not CLIENT_SESSION_ID_RE.fullmatch(self.client_session_id):
            raise BillingGuardError(
                f"Invalid client_session_id {self.client_session_id!r}: must match ^[0-9a-f]{{8}}$."
            )
        if not callable(self.session_active_probe):
            raise BillingGuardError("session_active_probe must be a callable returning bool.")

    @property
    def session_active(self) -> bool:
        with self._lock:
            return self._session_active

    def qualified_sampler_name(self, logical_name: str) -> str:
        with self._lock:
            if logical_name not in self._sampler_qualified_by_logical:
                raise BillingGuardError(f"Sampler checkpoint {logical_name!r} has not been registered.")
            return self._sampler_qualified_by_logical[logical_name]

    def register_sampler_checkpoint(self, logical_name: str, returned_path: str) -> str:
        """
        Register a sampler snapshot returned by `tc.save_weights_for_sampler(logical_name)`.
        Matches the SDK's exact `qualify_snapshot_name(tc.session_id, logical_name)` path:
        `<account_id>/<run_id>/<logical_name>-<client_session_id>`.
        """
        with self._lock:
            qualified = qualify_sampler_name(logical_name, self.client_session_id)
            expected = f"{self.config.account_id}/{self.run_id}/{qualified}"
            if logical_name in self._used_logical_names:
                raise BillingGuardError(
                    f"Duplicate checkpoint logical name {logical_name!r} within run {self.run_id!r}."
                )
            if returned_path != expected:
                raise BillingGuardError(
                    f"Sampler checkpoint path mismatch: expected exact {expected!r}, got {returned_path!r}."
                )
            if returned_path in self._owned_dcp_checkpoints:
                raise BillingGuardError(f"Snapshot type confusion: {returned_path!r} is a DCP path.")
            self._used_logical_names.add(logical_name)
            self._owned_sampler_checkpoints.add(returned_path)
            self._sampler_qualified_by_logical[logical_name] = qualified
            return returned_path

    def register_dcp_checkpoint(self, logical_name: str, returned_path: str) -> str:
        """
        Register an unsuffixed resumable DCP checkpoint returned by `tc.save_state(logical_name)`:
        `<account_id>/<run_id>/<logical_name>`.
        """
        with self._lock:
            validate_checkpoint_name(logical_name)
            expected = f"{self.config.account_id}/{self.run_id}/{logical_name}"
            if logical_name in self._used_logical_names:
                raise BillingGuardError(
                    f"Duplicate checkpoint logical name {logical_name!r} within run {self.run_id!r}."
                )
            if returned_path != expected:
                raise BillingGuardError(
                    f"DCP checkpoint path mismatch: expected exact {expected!r}, got {returned_path!r}."
                )
            if returned_path in self._owned_sampler_checkpoints:
                raise BillingGuardError(f"Snapshot type confusion: {returned_path!r} is a sampler path.")
            self._used_logical_names.add(logical_name)
            self._owned_dcp_checkpoints.add(returned_path)
            return returned_path

    def assert_free_sampling_allowed(self, model_path: str) -> None:
        """
        Fail-closed admission check executed immediately before EVERY
        `create_sampling_client` AND EVERY `sampler.sample(...)` call.
        Runs `session_active_probe()` OUTSIDE `_lock` so `mark_session_closed()` is never
        blocked by slow network probes (closes Astra Pass 7 H4).
        """
        with self._lock:
            self.config.assert_fail_closed_billing(require_free_only=True)
            if not self._session_active:
                raise BillingGuardError(
                    "BLOCKED: Free training session is closed locally. Sampling now would incur paid sampler rates."
                )
            if model_path.startswith("accounts/fireworks/models/"):
                raise BillingGuardError(
                    "BLOCKED: Direct base-model sampling incurs paid sampler rates. "
                    "Snapshot a step-0 adapter checkpoint (`b0`) inside the active free run instead."
                )
            expected_prefix = f"{self.config.account_id}/{self.run_id}/"
            if not model_path.startswith(expected_prefix):
                raise BillingGuardError(
                    f"BLOCKED: Checkpoint {model_path!r} does not belong to bound run prefix {expected_prefix!r}."
                )
            if model_path in self._owned_dcp_checkpoints:
                raise BillingGuardError(
                    f"BLOCKED: {model_path!r} is a DCP resumable checkpoint, not a sampler snapshot."
                )
            if model_path not in self._owned_sampler_checkpoints:
                raise BillingGuardError(
                    f"BLOCKED: Checkpoint {model_path!r} is not an owned sampler checkpoint of active free run {self.run_id!r}."
                )

        # Execute live control-plane reconciliation OUTSIDE `_lock`!
        try:
            is_live = bool(self.session_active_probe())
        except Exception as exc:
            raise BillingGuardError(
                f"BLOCKED: Unable to reconcile active free training run status "
                f"({type(exc).__name__}: {redact_secrets(str(exc))}); refusing sampling fail-closed."
            ) from None

        with self._lock:
            if not self._session_active:
                raise BillingGuardError(
                    "BLOCKED: Free training session closed concurrently during liveness check."
                )
            if not is_live:
                self._session_active = False
                raise BillingGuardError(
                    "BLOCKED: Active free run liveness probe returned False; refusing sampling to prevent paid fallback."
                )

    def mark_session_closed(self) -> None:
        with self._lock:
            self._session_active = False
