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
        "authorization_reference": "dalfox-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["dalfox"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
        "allow_active_tools": True,
        "approved_tools": ["dalfox"],
        "max_risk_level": "high",
        "max_timeout_seconds": 15,
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _action(target="https://example.com", timeout=5, options=None) -> ObserveTarget:
    return ObserveTarget(target, tool="dalfox", timeout_seconds=timeout, options=options or {})


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_dalfox_registry_and_valid_authorized_action() -> None:
    registry = default_registry()
    tool = registry.get("dalfox")
    action = _action(options={"max_findings": 5, "max_requests": 10})
    registry.validate_action(action)
    ScopeValidator(_policy()).validate_action(action, tool)
    assert tool.category == "active_xss_analysis"
    assert tool.capability.value == "active_xss_analysis"


def test_dalfox_rejects_unauthorized_excluded_private_and_unsupported_targets() -> None:
    registry = default_registry()
    tool = registry.get("dalfox")
    validator = ScopeValidator(_policy(excluded_domains=["blocked.example.com"]))
    with pytest.raises(ScopeViolation):
        validator.validate_action(_action("https://other.example"), tool)
    with pytest.raises(ScopeViolation, match="excluded"):
        validator.validate_action(_action("https://blocked.example.com"), tool)
    with pytest.raises(ActiveScanPolicyViolation, match="private"):
        ActiveScanPolicy.from_scope(validator).validate_action(_action("http://localhost:8000"), tool, validator)
    with pytest.raises(ToolExecutionError):
        registry.validate_action(_action("ftp://example.com"))


@pytest.mark.parametrize("options", [
    {"payload": "<script>alert(1)</script>"},
    {"command": "dalfox url https://example.com"},
    {"headers": {"X-Test": "unsafe"}},
    {"proxy": "http://127.0.0.1:8080"},
    {"max_findings": 101},
    {"rate_limit_seconds": 0.01},
])
def test_dalfox_rejects_payloads_commands_and_excessive_options(options) -> None:
    with pytest.raises((ActionValidationError, ToolExecutionError)):
        default_registry().validate_action(_action(options=options))


def test_dalfox_constructs_analysis_only_command_and_deduplicates_findings(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            '{"url":"https://example.com/?q=1","param":"q","type":"reflected","severity":"low","evidence":"analysis"}\n'
            '{"url":"https://example.com/?q=1","param":"q","type":"reflected"}\n'
            '{"url":"https://outside.test/?q=1","param":"q","type":"reflected"}\n'
            'malformed\n'
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action(options={"max_findings": 5}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["findings"] == [{
        "url": "https://example.com/?q=1",
        "parameter": "q",
        "type": "reflected",
        "severity": "low",
        "evidence": "analysis",
    }]
    assert result.output["count"] == 1
    assert calls[0][0] == ["dalfox", "url", "https://example.com", "--silence", "--format", "json", "--skip-bav"]
    assert calls[0][1]["shell"] is False


@pytest.mark.parametrize("exception, message", [
    (subprocess.TimeoutExpired(["dalfox"], 1), "dalfox timed out"),
    (FileNotFoundError(), "dalfox executable is not installed"),
])
def test_dalfox_timeout_and_missing_executable(monkeypatch, exception, message) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(exception))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == message
    assert result.output["execution"]["timed_out"] is ("timed out" in message)


def test_dalfox_nonzero_exit_returns_structured_error(monkeypatch) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed("{bad}\n", "dalfox failed", 2))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action())
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "dalfox exited with status 2"
    assert result.output["findings"] == []
    assert result.output["errors"] == ["dalfox failed"]


def test_dalfox_active_policy_enforces_timeout_and_request_budget(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: calls.append(command))
    validator = ScopeValidator(_policy())
    active_policy = ActiveScanPolicy.from_scope(validator)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0), active_policy=active_policy, scope_validator=validator)
    try:
        with pytest.raises(ActiveScanPolicyViolation, match="timeout"):
            executor.execute(_action(timeout=16))
    finally:
        executor.close()
    assert calls == []
    with pytest.raises(ActiveScanPolicyViolation, match="request budget"):
        active_policy.validate_request(ActiveScanRequest("https://example.com", "dalfox", 5, max_requests=101))


def test_dalfox_llm_schema_has_no_exploitation_controls() -> None:
    action = parse_action({
        "action": "observe_target",
        "args": {"target": "https://example.com", "tool": "dalfox", "timeout_seconds": 5, "options": {"max_findings": 3}},
        "rationale": "bounded analysis",
    }, {"dalfox"})
    assert action.args.options["max_findings"] == 3
    with pytest.raises(ActionValidationError):
        parse_action({
            "action": "observe_target",
            "args": {"target": "https://example.com", "tool": "dalfox", "timeout_seconds": 5, "options": {"payload": "<script>"}},
            "rationale": "unsafe",
        }, {"dalfox"})
