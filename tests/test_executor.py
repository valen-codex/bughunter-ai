import time

from bughunter.actions import ObserveTarget
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.tools import ToolDefinition, ToolRegistry


def test_executor_runs_only_registered_tool() -> None:
    registry = ToolRegistry()
    registry.register(ToolDefinition("fixture", "test-only", lambda action: {"ok": True}, max_timeout_seconds=2))
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(ObserveTarget("https://example.com", tool="fixture", timeout_seconds=1))
    finally:
        executor.close()
    assert result.success is True
    assert result.output == {"ok": True}


def test_executor_enforces_timeout() -> None:
    registry = ToolRegistry()
    registry.register(ToolDefinition("slow", "test-only", lambda action: time.sleep(0.1) or {}, max_timeout_seconds=2))
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(ObserveTarget("https://example.com", tool="slow", timeout_seconds=0.01))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "tool timed out"
