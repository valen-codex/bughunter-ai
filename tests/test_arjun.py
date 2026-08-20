import subprocess

import pytest

from bughunter.actions import ActionValidationError, ObserveTarget, parse_action
from bughunter.errors import ActiveScanPolicyViolation, ScopeViolation, ToolExecutionError
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.policy import ActiveScanPolicy
from bughunter.scope import ScopePolicy, ScopeValidator
from bughunter.tools import default_registry


def _policy(**extra) -> ScopePolicy:
    data = {
        "authorized": True,
        "authorization_reference": "arjun-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["arjun"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
        "allow_active_tools": True,
        "approved_tools": ["arjun"],
        "max_risk_level": "high",
        "max_timeout_seconds": 15,
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _action(target="https://example.com", timeout=5, options=None) -> ObserveTarget:
    return ObserveTarget(target, tool="arjun", timeout_seconds=timeout, options=options or {})


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_arjun_registry_and_valid_authorized_action() -> None:
    registry = default_registry()
    tool = registry.get("arjun")
    action = _action(options={"method": "POST", "threads": 2, "max_requests": 10})
    registry.validate_action(action)
    ScopeValidator(_policy()).validate_action(action, tool)
    assert tool.category == "active_http_recon"
    assert tool.capability.value == "active_http_recon"


def test_arjun_rejects_unauthorized_excluded_private_and_unsupported_targets() -> None:
    registry = default_registry()
    tool = registry.get("arjun")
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
    {"method": "PUT"},
    {"threads": 5},
    {"wordlist": "/tmp/params.txt"},
    {"command": "arjun -u https://example.com"},
    {"headers": {"X-Test": "unsafe"}},
    {"rate_limit_seconds": 0.01},
])
def test_arjun_rejects_unsupported_or_unsafe_options(options) -> None:
    with pytest.raises((ActionValidationError, ToolExecutionError)):
        default_registry().validate_action(_action(options=options))


def test_arjun_constructs_fixed_command_and_deduplicates_parameters(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            '{"parameters":["id","page","id"]}\n'
            '{"parameter":"sort"}\n'
            'not a valid parameter!\n'
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action(options={"method": "POST", "threads": 2, "max_requests": 10}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["parameters"] == [
        {"name": "id", "method": "POST"},
        {"name": "page", "method": "POST"},
        {"name": "sort", "method": "POST"},
    ]
    assert calls[0][0] == ["arjun", "-u", "https://example.com", "-m", "POST", "-t", "2", "--stable"]
    assert calls[0][1]["shell"] is False


@pytest.mark.parametrize("exception, message", [
    (subprocess.TimeoutExpired(["arjun"], 1), "arjun timed out"),
    (FileNotFoundError(), "arjun executable is not installed"),
])
def test_arjun_timeout_and_missing_executable(monkeypatch, exception, message) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(exception))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == message
    assert result.output["execution"]["timed_out"] is ("timed out" in message)


def test_arjun_nonzero_exit_returns_structured_error(monkeypatch) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed("id\n", "arjun failed", 2))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(_action())
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "arjun exited with status 2"
    assert result.output["parameters"] == [{"name": "id", "method": "GET"}]
    assert result.output["errors"] == ["arjun failed"]


def test_arjun_active_timeout_and_concurrency_policy_block_execution(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: calls.append(command))
    validator = ScopeValidator(_policy())
    active_policy = ActiveScanPolicy.from_scope(validator)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0), active_policy=active_policy, scope_validator=validator)
    try:
        with pytest.raises(ActiveScanPolicyViolation, match="concurrency"):
            executor.execute(_action(options={"threads": 2}))
    finally:
        executor.close()
    assert calls == []
    with pytest.raises(ActiveScanPolicyViolation, match="timeout"):
        active_policy.validate_request(
            __import__("bughunter.policy", fromlist=["ActiveScanRequest"]).ActiveScanRequest("https://example.com", "arjun", 16)
        )


def test_arjun_llm_protocol_rejects_arbitrary_command_and_accepts_safe_options() -> None:
    action = parse_action({
        "action": "observe_target",
        "args": {"target": "https://example.com", "tool": "arjun", "timeout_seconds": 5, "options": {"method": "GET", "threads": 2}},
        "rationale": "bounded parameter analysis",
    }, {"arjun"})
    assert action.args.options["threads"] == 2
    with pytest.raises(ActionValidationError):
        parse_action({
            "action": "observe_target",
            "args": {"target": "https://example.com", "tool": "arjun", "timeout_seconds": 5, "options": {"command": "sh -c id"}},
            "rationale": "unsafe",
        }, {"arjun"})
