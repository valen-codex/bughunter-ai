"""Bounded execution for registered tools."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Any

from .actions import Action, ObserveTarget
from .errors import ToolExecutionError
from .tools import ToolRegistry


class RateLimitExceeded(ToolExecutionError):
    pass


class RateLimiter:
    def __init__(self, minimum_interval_seconds: float = 0.5) -> None:
        self.minimum_interval_seconds = max(0.0, minimum_interval_seconds)
        self._next_allowed = 0.0
        self._lock = threading.Lock()

    def acquire(self, max_wait_seconds: float) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_allowed - now)
            if wait > max_wait_seconds:
                raise RateLimitExceeded("tool rate limit would exceed the action timeout")
            self._next_allowed = now + wait + self.minimum_interval_seconds
        if wait:
            time.sleep(wait)


@dataclass(frozen=True)
class ToolExecutionResult:
    success: bool
    output: dict[str, Any]
    error: str | None
    elapsed_ms: int


class SafeExecutor:
    def __init__(self, registry: ToolRegistry, max_concurrency: int = 2, rate_limiter: RateLimiter | None = None) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        self.registry = registry
        self.rate_limiter = rate_limiter or RateLimiter()
        self._pool = ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="bughunter-tool")
        self._slots = threading.BoundedSemaphore(max_concurrency)

    def execute(self, action: Action) -> ToolExecutionResult:
        if not isinstance(action, ObserveTarget):
            raise ToolExecutionError("only observe_target actions can be executed")
        tool = self.registry.get(action.tool)
        if action.timeout_seconds > tool.max_timeout_seconds:
            raise ToolExecutionError("action timeout exceeds the tool limit")
        started = time.monotonic()
        acquired = self._slots.acquire(timeout=action.timeout_seconds)
        if not acquired:
            raise ToolExecutionError("executor concurrency limit reached")
        try:
            self.rate_limiter.acquire(action.timeout_seconds)
            future = self._pool.submit(tool.handler, action)
            try:
                output = future.result(timeout=action.timeout_seconds)
            except TimeoutError:
                future.cancel()
                return ToolExecutionResult(False, {}, "tool timed out", _elapsed_ms(started))
            except Exception as exc:  # Tool failures become evidence, not uncontrolled crashes.
                return ToolExecutionResult(False, {}, str(exc), _elapsed_ms(started))
            if not isinstance(output, dict):
                output = dict(output)
            return ToolExecutionResult(True, output, None, _elapsed_ms(started))
        finally:
            self._slots.release()

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)
