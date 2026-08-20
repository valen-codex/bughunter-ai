import json
import subprocess

import pytest

from bughunter.actions import ActionValidationError, ObserveTarget, parse_action
from bughunter.audit import AuditLogger
from bughunter.errors import ActiveScanPolicyViolation, ScopeViolation, ToolExecutionError
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.policy import ActiveScanPolicy, ActiveScanRequest
from bughunter.scope import ScopePolicy, ScopeValidator
from bughunter.tools import default_registry


def _policy(**extra) -> ScopePolicy:
    data = {
        "authorized": True,
        "authorization_reference": "naabu-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["naabu"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
        "allow_active_tools": True,
        "approved_tools": ["naabu"],
        "max_risk_level": "high",
        "max_timeout_seconds": 15,
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _action(target="https://example.com", timeout=5, options=None) -> ObserveTarget:
    return ObserveTarget(target, tool="naabu", timeout_seconds=timeout, options=options or {})


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def _executor(validator=None, policy=None):
    return SafeExecutor(
        default_registry(),
        rate_limiter=RateLimiter(0),
        active_policy=policy,
        scope_validator=validator,
    )


def test_naabu_is_registered_with_active_metadata() -> None:
    tool = default_registry().get("naabu")
    assert tool.name == "naabu"
    assert tool.execution_mode.value == "active"
    assert tool.capability.value == "active_network_recon"
    assert tool.explicit_approval_required is True


def test_valid_authorized_action_passes_scope_and_active_policy() -> None:
    validator = ScopeValidator(_policy())
    tool = default_registry().get("naabu")
    action = _action(options={"top_ports": "100"})
    validator.validate_action(action, tool)
    ActiveScanPolicy.from_scope(validator).validate_action(action, tool, validator)


def test_naabu_rejects_unauthorized_excluded_private_and_unsupported_targets() -> None:
    validator = ScopeValidator(_policy(excluded_domains=["blocked.example.com"]))
    tool = default_registry().get("naabu")
    with pytest.raises(ScopeViolation):
        validator.validate_action(_action("https://other.example"), tool)
    with pytest.raises(ScopeViolation, match="excluded"):
        validator.validate_action(_action("https://blocked.example.com"), tool)
    with pytest.raises(ActiveScanPolicyViolation, match="private"):
        ActiveScanPolicy.from_scope(validator).validate_action(_action("http://127.0.0.1:8000"), tool, validator)
    with pytest.raises(ToolExecutionError):
        default_registry().validate_action(_action("ftp://example.com"))


def test_naabu_rejects_invalid_and_arbitrary_options() -> None:
    registry = default_registry()
    with pytest.raises(ToolExecutionError):
        registry.validate_action(_action(options={"top_ports": "all"}))
    with pytest.raises(ToolExecutionError):
        registry.validate_action(_action(options={"command": "naabu -p 1-65535"}))
    with pytest.raises(ActionValidationError):
        parse_action({
            "action": "observe_target",
            "args": {"target": "https://example.com", "tool": "naabu", "timeout_seconds": 5, "options": {"flags": ["-p", "1-65535"]}},
            "rationale": "unsafe",
        }, {"naabu"})


def test_naabu_constructs_fixed_command_and_parses_deduplicated_ports(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            '{"host":"example.com","port":443,"protocol":"tcp","status":"open"}\n'
            '{"host":"example.com","port":443,"protocol":"tcp","status":"open"}\n'
            '{"host":"outside.test","port":22,"status":"open"}\n'
            'example.com:80\n'
            'example.com:bad\n'
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = _executor()
    try:
        result = executor.execute(_action(options={"top_ports": "1000"}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["ports"] == [
        {"host": "example.com", "port": 80},
        {"host": "example.com", "port": 443, "protocol": "tcp", "state": "open"},
    ]
    assert result.output["count"] == 2
    assert calls[0][0] == ["naabu", "-host", "example.com", "-top-ports", "1000", "-silent", "-json", "-rate", "50"]
    assert calls[0][1]["shell"] is False


@pytest.mark.parametrize("exception, message", [
    (subprocess.TimeoutExpired(["naabu"], 1), "naabu timed out"),
    (FileNotFoundError(), "naabu executable is not installed"),
])
def test_naabu_timeout_and_missing_executable(monkeypatch, exception, message) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(exception))
    executor = _executor()
    try:
        result = executor.execute(_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == message
    assert result.output["execution"]["timed_out"] is ("timed out" in message)


def test_naabu_nonzero_exit_and_stderr_are_structured(monkeypatch) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed(stderr="failed\n" * 30, returncode=2))
    executor = _executor()
    try:
        result = executor.execute(_action())
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "naabu exited with status 2"
    assert len(result.output["errors"]) == 20


def test_naabu_active_budgets_are_enforced_before_subprocess(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: calls.append(command))
    validator = ScopeValidator(_policy())
    active_policy = ActiveScanPolicy.from_scope(validator)
    executor = _executor(validator, active_policy)
    try:
        with pytest.raises(ActiveScanPolicyViolation, match="concurrency"):
            executor.execute(_action(options={"max_concurrency": 2}))
    finally:
        executor.close()
    assert calls == []
    with pytest.raises(ActiveScanPolicyViolation, match="request budget"):
        active_policy.validate_request(ActiveScanRequest("https://example.com", "naabu", 5, max_requests=101))


def test_naabu_audit_lifecycle_and_evidence(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed('{"host":"example.com","port":443}\n'))
    audit_path = tmp_path / "naabu.jsonl"
    audit = AuditLogger(audit_path)
    events = [
        parse_action({"action": "observe_target", "args": {"target": "https://example.com", "tool": "naabu", "timeout_seconds": 5}, "rationale": "approved port observation"}, {"naabu"}),
        parse_action({"action": "finish", "args": {}, "rationale": "done"}, {"naabu"}),
    ]

    class Provider:
        def propose(self, target, observations):
            return events.pop(0)

    validator = ScopeValidator(_policy())
    registry = default_registry()
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0), active_policy=ActiveScanPolicy.from_scope(validator), scope_validator=validator)
    try:
        from bughunter.agent import Agent
        result = Agent(Provider(), validator, registry, executor, audit, active_policy=ActiveScanPolicy.from_scope(validator)).run("https://example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert result.status == "finished"
    assert [record["event"] for record in records] == [
        "run_started", "action_proposed", "action_accepted", "tool_started", "tool_finished",
        "tool_result", "action_proposed", "action_accepted", "run_finished",
    ]
    assert records[4]["evidence"]["ports"][0]["port"] == 443
