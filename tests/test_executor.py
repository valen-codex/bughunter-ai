import time

import pytest

from bughunter.actions import ObserveTarget
from bughunter.errors import ToolExecutionError
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.tools import ToolDefinition, ToolRegistry, default_registry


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


def test_executor_returns_registered_tool_error() -> None:
    registry = ToolRegistry()
    registry.register(ToolDefinition("target_metadata", "test-only", lambda action: (_ for _ in ()).throw(RuntimeError("fixture failure")), max_timeout_seconds=2))
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(ObserveTarget("https://example.com", tool="target_metadata", timeout_seconds=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "fixture failure"


def test_registry_rejects_curl_and_exposes_only_registered_tools() -> None:
    registry = default_registry()
    assert registry.names() == {"target_metadata"}
    with pytest.raises(ToolExecutionError):
        registry.get("curl")


def test_target_metadata_reaches_registered_executor(monkeypatch) -> None:
    calls = []

    class FakeResponse:
        status = 200
        headers = {"Content-Type": "text/plain", "Server": "fixture"}

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def geturl(self):
            return "http://127.0.0.1:8000"

    def fake_urlopen(request, timeout):
        calls.append((request.full_url, request.method, timeout))
        return FakeResponse()

    monkeypatch.setattr("bughunter.tools.urlopen", fake_urlopen)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(ObserveTarget("http://127.0.0.1:8000", tool="target_metadata", timeout_seconds=1))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["status"] == 200
    assert calls == [("http://127.0.0.1:8000", "HEAD", 1)]
