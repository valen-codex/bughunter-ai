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


def dig_action(target="example.com", timeout=5, options=None):
    return ObserveTarget(target, tool="dig", timeout_seconds=timeout, options=options or {})


def dig_policy(**extra):
    data = {
        "authorized": True,
        "authorization_reference": "dig-test-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["dig"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_dig_validates_allowlisted_record_type_and_scope() -> None:
    registry = default_registry()
    action = dig_action(options={"record_type": "MX"})
    tool = registry.validate_action(action)
    ScopeValidator(dig_policy()).validate_action(action, tool)
    with pytest.raises(ToolExecutionError):
        registry.validate_action(dig_action(options={"record_type": "ANY"}))
    with pytest.raises(ToolExecutionError):
        registry.validate_action(dig_action(options={"flags": "+trace"}))
    with pytest.raises(ScopeViolation):
        ScopeValidator(dig_policy()).validate_action(dig_action("other.example"), tool)


@pytest.mark.parametrize("target", ["http://example.com", "127.0.0.1", "example.com/path", "bad domain"])
def test_dig_rejects_non_domain_targets(target: str) -> None:
    with pytest.raises(ToolExecutionError):
        default_registry().validate_action(dig_action(target))


def test_dig_accepts_strict_action_protocol() -> None:
    action = parse_action({
        "action": "observe_target",
        "args": {"target": "example.com", "tool": "dig", "timeout_seconds": 5, "options": {"record_type": "A"}},
        "rationale": "Query the authorized A record.",
    }, {"dig"})
    assert action.to_internal_action().tool == "dig"


def test_dig_constructs_fixed_command_and_deduplicates_answers(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed("mail.example.com.\nmail.example.com.\n; comment\n")

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(dig_action(options={"record_type": "MX"}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["answers"] == ["mail.example.com"]
    assert calls[0][0] == ["dig", "+short", "example.com", "MX"]
    assert calls[0][1]["shell"] is False


def test_dig_timeout_and_nonzero_exit_create_evidence(monkeypatch) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(subprocess.TimeoutExpired(command, 1)))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        timeout_result = executor.execute(dig_action(timeout=1))
    finally:
        executor.close()
    assert timeout_result.success is False
    assert timeout_result.error == "dig timed out"
    assert timeout_result.output["execution"]["timed_out"] is True

    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed(stderr="resolver failure", returncode=9))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        failed_result = executor.execute(dig_action())
    finally:
        executor.close()
    assert failed_result.success is False
    assert failed_result.error == "dig exited with status 9"
    assert failed_result.output["errors"] == ["resolver failure"]


def test_dig_audit_evidence(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed("1.2.3.4\n"))
    actions = [
        parse_action({
            "action": "observe_target",
            "args": {"target": "example.com", "tool": "dig", "timeout_seconds": 5},
            "rationale": "safe observation",
        }, {"dig"}),
        parse_action({"action": "finish", "args": {}, "rationale": "done"}, {"dig"}),
    ]

    class Provider:
        def propose(self, target, observations):
            return actions.pop(0)

    registry = default_registry()
    audit_path = tmp_path / "dig-audit.jsonl"
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = Agent(Provider(), ScopeValidator(dig_policy()), registry, executor, AuditLogger(audit_path)).run("example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert result.status == "finished"
    assert records[4]["event"] == "tool_finished"
    assert records[4]["evidence"] == {
        "answers": ["1.2.3.4"],
        "count": 1,
        "errors": [],
        "execution": {"executable": "dig", "options": {"record_type": "A"}, "return_code": 0, "timed_out": False},
        "record_type": "A",
        "target": "example.com",
    }

