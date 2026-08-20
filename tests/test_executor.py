import time

import pytest

from bughunter.actions import ObserveTarget
from bughunter.errors import ToolExecutionError
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.tools import (
    ConcurrencyMode,
    ExecutionMode,
    RiskLevel,
    ToolDefinition,
    ToolRegistry,
    default_registry,
)


def test_registry_lookup_exposes_typed_tool_metadata() -> None:
    registry = default_registry()
    tool = registry.get("target_metadata")
    assert tool.category == "observation"
    assert tool.risk_level is RiskLevel.LOW
    assert tool.execution_mode is ExecutionMode.PASSIVE
    assert tool.timeout_seconds == 10.0
    assert tool.concurrency.mode is ConcurrencyMode.SERIAL
    assert tool.concurrency.max_in_flight == 1
    assert tool.rate_limit.minimum_interval_seconds == 0.5
    assert tool.explicit_approval_required is False
    catalog_entry = next(entry for entry in registry.catalog() if entry["name"] == "target_metadata")
    assert catalog_entry["input_schema"]["fields"]["target"]["type"] == "http_url"
    assert catalog_entry["output_schema"]["fields"]["status"]["type"] == "integer"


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


@pytest.mark.parametrize("action", [
    ObserveTarget("ftp://example.com", tool="target_metadata", timeout_seconds=1),
    ObserveTarget("https://example.com", tool="target_metadata", timeout_seconds=11),
])
def test_registry_rejects_invalid_registered_tool_arguments(action: ObserveTarget) -> None:
    with pytest.raises(ToolExecutionError):
        default_registry().validate_action(action)


def test_dry_run_validates_without_invoking_tool(monkeypatch) -> None:
    def fail_if_called(request, timeout):
        raise AssertionError("dry-run invoked the registered handler")

    monkeypatch.setattr("bughunter.tools.urlopen", fail_if_called)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0), dry_run=True)
    try:
        result = executor.execute(ObserveTarget("https://example.com", tool="target_metadata", timeout_seconds=1))
    finally:
        executor.close()
    assert result.success is True
    assert result.output == {
        "dry_run": True,
        "tool": "target_metadata",
        "target": "https://example.com",
        "timeout_seconds": 1,
    }


def test_registry_rejects_curl_and_exposes_only_registered_tools() -> None:
    registry = default_registry()
    assert registry.names() == {
        "target_metadata",
        "subfinder",
        "httpx",
        "dnsx",
        "dig",
        "katana",
        "gau",
        "naabu",
        "nuclei",
        "arjun",
        "ffuf",
        "dalfox",
    }
    with pytest.raises(ToolExecutionError):
        registry.get("curl")


def test_reconnaissance_registry_metadata_is_typed_and_safe() -> None:
    registry = default_registry()
    for name in ("httpx", "dnsx", "dig", "katana", "gau"):
        tool = registry.get(name)
        assert tool.category == "reconnaissance"
        assert tool.risk_level is RiskLevel.LOW
        assert tool.execution_mode is ExecutionMode.PASSIVE
        assert tool.explicit_approval_required is False
        assert tool.input_schema.allow_extra_fields is False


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
