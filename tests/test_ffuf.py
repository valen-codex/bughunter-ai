import json
import subprocess

import pytest

from bughunter.actions import ActionValidationError, ObserveTarget, parse_action
from bughunter.errors import ActiveScanPolicyViolation, ScopeViolation, ToolExecutionError
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.policy import ActiveScanPolicy, ActiveScanRequest
from bughunter.scope import ScopePolicy, ScopeValidator
from bughunter.tools import default_registry


def _policy(**extra) -> ScopePolicy:
    data = {
        "authorized": True,
        "authorization_reference": "ffuf-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["ffuf"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
        "allow_active_tools": True,
        "approved_tools": ["ffuf"],
        "max_risk_level": "high",
        "max_timeout_seconds": 15,
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _action(target="https://example.com", timeout=5, options=None) -> ObserveTarget:
    return ObserveTarget(target, tool="ffuf", timeout_seconds=timeout, options=options or {})


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_ffuf_registry_and_valid_authorized_action() -> None:
    registry = default_registry()
    tool = registry.get("ffuf")
    action = _action(options={"max_requests": 3, "max_discovered_urls": 3})
    registry.validate_action(action)
    ScopeValidator(_policy()).validate_action(action, tool)
    assert tool.category == "active_content_discovery"
    assert tool.capability.value == "active_content_discovery"


def test_ffuf_rejects_unauthorized_excluded_private_and_unsupported_targets() -> None:
    registry = default_registry()
    tool = registry.get("ffuf")
    validator = ScopeValidator(_policy(excluded_domains=["blocked.example.com"]))
    with pytest.raises(ScopeViolation):
        validator.validate_action(_action("https://other.example"), tool)
    with pytest.raises(ScopeViolation, match="excluded"):
        validator.validate_action(_action("https://blocked.example.com"), tool)
    with pytest.raises(ActiveScanPolicyViolation, match="private"):
        ActiveScanPolicy.from_scope(validator).validate_action(_action("http://127.0.0.1:8000"), tool, validator)
    with pytest.raises(ToolExecutionError):
        registry.validate_action(_action("ftp://example.com"))


@pytest.mark.parametrize("options", [
    {"wordlist": "/tmp/words.txt"},
    {"headers": {"X-Test": "unsafe"}},
    {"method": "POST"},
    {"command": "ffuf -w /tmp/words"},
    {"flags": ["-mc", "200"]},
    {"max_requests": 101},
    {"rate_limit_seconds": 0.01},
])
def test_ffuf_rejects_custom_or_excessive_options(options) -> None:
    with pytest.raises((ActionValidationError, ToolExecutionError)):
        default_registry().validate_action(_action(options=options))


def test_ffuf_uses_only_built_in_profile_and_filters_duplicates_and_scope(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            '{"url":"https://example.com/admin"}\n'
            '{"url":"https://example.com/admin"}\n'
            '{"url":"https://example.com/api"}\n'
            '{"url":"https://outside.test/admin"}\n'
            'malformed\n'
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action(options={"max_requests": 3, "max_discovered_urls": 2}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["discovered_urls"] == ["https://example.com/admin", "https://example.com/api"]
    assert result.output["count"] == 2
    assert calls[0][0] == ["ffuf", "-u", "https://example.com/FUZZ", "-w", "-", "-json", "-s"]
    assert calls[0][1]["shell"] is False
    assert calls[0][1]["input"] == "admin\napi\nhealth\n"


@pytest.mark.parametrize("exception, message", [
    (subprocess.TimeoutExpired(["ffuf"], 1), "ffuf timed out"),
    (FileNotFoundError(), "ffuf executable is not installed"),
])
def test_ffuf_timeout_and_missing_executable(monkeypatch, exception, message) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(exception))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == message
    assert result.output["execution"]["timed_out"] is ("timed out" in message)


def test_ffuf_nonzero_exit_returns_error_evidence(monkeypatch) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed("{bad}\n", "ffuf failed", 2))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action())
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "ffuf exited with status 2"
    assert result.output["discovered_urls"] == []
    assert result.output["errors"] == ["ffuf failed"]


def test_ffuf_active_policy_enforces_request_concurrency_and_discovery_budgets(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: calls.append(command))
    validator = ScopeValidator(_policy())
    active_policy = ActiveScanPolicy.from_scope(validator)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0), active_policy=active_policy, scope_validator=validator)
    try:
        with pytest.raises(ActiveScanPolicyViolation, match="concurrency"):
            executor.execute(_action(options={"max_concurrency": 2}))
    finally:
        executor.close()
    assert calls == []
    with pytest.raises(ActiveScanPolicyViolation, match="discovered URL"):
        active_policy.validate_request(ActiveScanRequest("https://example.com", "ffuf", 5, max_discovered_urls=1001))


def test_ffuf_llm_schema_accepts_only_bounded_structured_options() -> None:
    action = parse_action({
        "action": "observe_target",
        "args": {"target": "https://example.com", "tool": "ffuf", "timeout_seconds": 5, "options": {"max_requests": 2}},
        "rationale": "bounded content discovery",
    }, {"ffuf"})
    assert action.args.options["max_requests"] == 2
    with pytest.raises(ActionValidationError):
        parse_action({
            "action": "observe_target",
            "args": {"target": "https://example.com", "tool": "ffuf", "timeout_seconds": 5, "options": {"shell": "id"}},
            "rationale": "unsafe",
        }, {"ffuf"})
