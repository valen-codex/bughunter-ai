import json
import subprocess

import pytest

from bughunter.actions import ObserveTarget, parse_action
from bughunter.agent import Agent
from bughunter.audit import AuditLogger
from bughunter.errors import ScopeViolation, ToolExecutionError
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.scope import ScopePolicy, ScopeValidator
from bughunter.tools import default_registry


def dnsx_action(target="example.com", timeout=5, options=None):
    return ObserveTarget(target, tool="dnsx", timeout_seconds=timeout, options=options or {})


def dnsx_policy(**extra):
    data = {
        "authorized": True,
        "authorization_reference": "dnsx-test-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["dnsx"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_dnsx_validates_authorization_and_options() -> None:
    registry = default_registry()
    action = dnsx_action(options={"record_types": ["A", "AAAA"]})
    tool = registry.validate_action(action)
    ScopeValidator(dnsx_policy()).validate_action(action, tool)
    with pytest.raises(ToolExecutionError):
        registry.validate_action(dnsx_action(options={"record_types": ["ANY"]}))
    with pytest.raises(ToolExecutionError):
        registry.validate_action(dnsx_action(options={"command": "dnsx -d other.test"}))


def test_dnsx_rejects_out_of_scope_and_excluded_domains() -> None:
    registry = default_registry()
    tool = registry.get("dnsx")
    with pytest.raises(ScopeViolation, match="explicitly authorized"):
        ScopeValidator(dnsx_policy()).validate_action(dnsx_action("other.example"), tool)
    policy = dnsx_policy(excluded_domains=["private.example.com"])
    with pytest.raises(ScopeViolation, match="excluded"):
        ScopeValidator(policy).validate_action(dnsx_action("private.example.com"), tool)


def test_dnsx_constructs_safe_command_parses_and_deduplicates(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            '{"host":"example.com","a":["1.2.3.4","1.2.3.4"],"aaaa":["2001:db8::1"]}\n'
            '{"host":"outside.test","a":["9.9.9.9"]}\n'
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(dnsx_action(options={"record_types": ["A", "AAAA"]}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["records"] == [
        {"name": "example.com", "record_type": "A", "values": ["1.2.3.4"]},
        {"name": "example.com", "record_type": "AAAA", "values": ["2001:db8::1"]},
    ]
    assert calls[0][0] == ["dnsx", "-d", "example.com", "-silent", "-json", "-a", "-aaaa"]
    assert calls[0][1]["shell"] is False


@pytest.mark.parametrize("exception", [subprocess.TimeoutExpired(["dnsx"], 1), FileNotFoundError()])
def test_dnsx_handles_timeout_and_missing_executable(monkeypatch, exception) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(exception))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(dnsx_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.output["execution"]["executable"] == "dnsx"
    assert result.output["errors"]


def test_dnsx_audit_and_evidence(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed('{"host":"example.com","mx":["mail.example.com"]}\n'))
    actions = [
        parse_action({
            "action": "observe_target",
            "args": {"target": "example.com", "tool": "dnsx", "timeout_seconds": 5, "options": {"record_types": ["MX"]}},
            "rationale": "safe observation",
        }, {"dnsx"}),
        parse_action({"action": "finish", "args": {}, "rationale": "done"}, {"dnsx"}),
    ]

    class Provider:
        def propose(self, target, observations):
            return actions.pop(0)

    registry = default_registry()
    audit_path = tmp_path / "dnsx-audit.jsonl"
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = Agent(Provider(), ScopeValidator(dnsx_policy()), registry, executor, AuditLogger(audit_path)).run("example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert result.status == "finished"
    assert [record["event"] for record in records] == [
        "run_started", "action_proposed", "action_accepted", "tool_started", "tool_finished",
        "tool_result", "action_proposed", "action_accepted", "run_finished",
    ]
    assert records[4]["evidence"]["records"][0]["record_type"] == "MX"

