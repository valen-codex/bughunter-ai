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
        "authorization_reference": "nuclei-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["nuclei"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
        "allow_active_tools": True,
        "approved_tools": ["nuclei"],
        "max_risk_level": "high",
        "max_timeout_seconds": 15,
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _action(target="https://example.com", timeout=5, options=None) -> ObserveTarget:
    return ObserveTarget(target, tool="nuclei", timeout_seconds=timeout, options=options or {})


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_nuclei_registry_and_safe_categories() -> None:
    tool = default_registry().get("nuclei")
    assert tool.category == "active_security_scan"
    assert tool.capability.value == "active_security_scan"
    assert tool.execution_mode.value == "active"
    action = _action(options={"template_category": "misconfiguration", "max_findings": 5})
    tool.input_schema.validate(action)
    ScopeValidator(_policy()).validate_action(action, tool)


def test_nuclei_rejects_unauthorized_excluded_private_and_unsupported_targets() -> None:
    registry = default_registry()
    tool = registry.get("nuclei")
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
    {"template_category": "known-vulnerability"},
    {"template_path": "/tmp/custom.yaml"},
    {"command": "nuclei -t unsafe"},
    {"flags": ["-t", "/tmp/unsafe"]},
    {"rate_limit_seconds": 0.01},
])
def test_nuclei_rejects_unsafe_or_invalid_options(options) -> None:
    with pytest.raises((ActionValidationError, ToolExecutionError)):
        action = _action(options=options)
        default_registry().validate_action(action)


def test_nuclei_constructs_fixed_safe_command_and_filters_findings(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            '{"template-id":"tech-server","matched-at":"https://example.com/","info":{"name":"Server"},"severity":"info"}\n'
            '{"template-id":"tech-server","matched-at":"https://example.com/","severity":"info"}\n'
            '{"template-id":"outside","matched-at":"https://outside.test/","severity":"high"}\n'
            'not json\n'
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action(options={"template_category": "technology", "max_findings": 5}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["count"] == 1
    assert result.output["findings"] == [{
        "template_id": "tech-server",
        "matched_at": "https://example.com/",
        "severity": "info",
        "name": "Server",
    }]
    assert calls[0][0] == [
        "nuclei", "-u", "https://example.com", "-silent", "-jsonl", "-tags", "technology",
        "-c", "1", "-rl", "1",
    ]
    assert calls[0][1]["shell"] is False


@pytest.mark.parametrize("exception, message", [
    (subprocess.TimeoutExpired(["nuclei"], 1), "nuclei timed out"),
    (FileNotFoundError(), "nuclei executable is not installed"),
])
def test_nuclei_timeout_and_missing_executable(monkeypatch, exception, message) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(exception))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == message
    assert result.output["execution"]["timed_out"] is ("timed out" in message)


def test_nuclei_nonzero_exit_and_malformed_output_are_safe(monkeypatch) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed("{bad json}\n", "template failure\n", 3))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action())
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "nuclei exited with status 3"
    assert result.output["findings"] == []
    assert result.output["errors"] == ["template failure"]


def test_nuclei_active_budgets_block_before_subprocess(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: calls.append(command))
    validator = ScopeValidator(_policy())
    active_policy = ActiveScanPolicy.from_scope(validator)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0), active_policy=active_policy, scope_validator=validator)
    try:
        with pytest.raises(ActiveScanPolicyViolation, match="rate"):
            executor.execute(_action(options={"rate_limit_seconds": 0.1}))
    finally:
        executor.close()
    assert calls == []
    with pytest.raises(ActiveScanPolicyViolation, match="request budget"):
        active_policy.validate_request(ActiveScanRequest("https://example.com", "nuclei", 5, max_requests=101))


def test_nuclei_llm_schema_rejects_arbitrary_template_fields() -> None:
    with pytest.raises(ActionValidationError):
        parse_action({
            "action": "observe_target",
            "args": {"target": "https://example.com", "tool": "nuclei", "timeout_seconds": 5, "options": {"template": "/tmp/exploit.yaml"}},
            "rationale": "unsafe",
        }, {"nuclei"})
