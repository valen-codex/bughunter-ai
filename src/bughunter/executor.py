"""Bounded execution for registered tools."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Any

from .actions import Action, ObserveTarget
from .errors import ToolExecutionError
from .policy import ActiveScanPolicy
from .tools import ToolCapability, ToolRegistry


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
    def __init__(
        self,
        registry: ToolRegistry,
        max_concurrency: int = 2,
        rate_limiter: RateLimiter | None = None,
        dry_run: bool = False,
        active_policy: ActiveScanPolicy | None = None,
        scope_validator: Any | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        self.registry = registry
        self.rate_limiter = rate_limiter
        self.dry_run = dry_run
        self.active_policy = active_policy
        self.scope_validator = scope_validator
        self._pool = ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="bughunter-tool")
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._metadata_lock = threading.Lock()
        self._tool_slots: dict[str, threading.BoundedSemaphore] = {}
        self._tool_rate_limiters: dict[str, RateLimiter] = {}

    def execute(self, action: Action) -> ToolExecutionResult:
        if not isinstance(action, ObserveTarget):
            raise ToolExecutionError("only observe_target actions can be executed")
        tool = self.registry.validate_action(action)
        if (
            self.active_policy is not None
            and (tool.capability.is_active or tool.execution_mode.value == "active")
        ):
            self.active_policy.validate_action(action, tool, self.scope_validator)
        if self.dry_run:
            return ToolExecutionResult(
                True,
                {
                    "dry_run": True,
                    "tool": tool.name,
                    "target": action.target,
                    "timeout_seconds": action.timeout_seconds,
                },
                None,
                0,
            )
        started = time.monotonic()
        deadline = started + action.timeout_seconds
        acquired = self._slots.acquire(timeout=action.timeout_seconds)
        if not acquired:
            raise ToolExecutionError("executor concurrency limit reached")
        tool_slot = self._get_tool_slot(tool.name, tool.concurrency.max_in_flight)
        tool_acquired = tool_slot.acquire(timeout=_remaining_seconds(deadline))
        if not tool_acquired:
            self._slots.release()
            raise ToolExecutionError("tool concurrency limit reached")
        try:
            limiter = self.rate_limiter or self._get_tool_rate_limiter(tool.name, tool.rate_limit.minimum_interval_seconds)
            limiter.acquire(_remaining_seconds(deadline))
            future = self._pool.submit(tool.handler, action)
            try:
                output = future.result(timeout=_remaining_seconds(deadline))
            except TimeoutError:
                future.cancel()
                return ToolExecutionResult(False, {}, "tool timed out", _elapsed_ms(started))
            except ToolExecutionError as exc:
                return ToolExecutionResult(False, exc.evidence, str(exc), _elapsed_ms(started))
            except Exception as exc:  # Tool failures become evidence, not uncontrolled crashes.
                return ToolExecutionResult(False, {}, str(exc), _elapsed_ms(started))
            if not isinstance(output, dict):
                output = dict(output)
            try:
                tool.output_schema.validate(output)
            except ToolExecutionError as exc:
                return ToolExecutionResult(False, {}, str(exc), _elapsed_ms(started))
            return ToolExecutionResult(True, output, None, _elapsed_ms(started))
        finally:
            tool_slot.release()
            self._slots.release()

    def _get_tool_slot(self, name: str, max_in_flight: int) -> threading.BoundedSemaphore:
        with self._metadata_lock:
            slot = self._tool_slots.get(name)
            if slot is None:
                slot = threading.BoundedSemaphore(max_in_flight)
                self._tool_slots[name] = slot
            return slot

    def _get_tool_rate_limiter(self, name: str, minimum_interval_seconds: float) -> RateLimiter:
        with self._metadata_lock:
            limiter = self._tool_rate_limiters.get(name)
            if limiter is None:
                limiter = RateLimiter(minimum_interval_seconds)
                self._tool_rate_limiters[name] = limiter
            return limiter

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _remaining_seconds(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())
