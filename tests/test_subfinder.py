import json
import subprocess

import pytest

from bughunter.actions import ActionValidationError, ObserveTarget, parse_action
from bughunter.agent import Agent
from bughunter.audit import AuditLogger
from bughunter.errors import ScopeViolation, ToolExecutionError
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.scope import ScopePolicy, ScopeValidator
from bughunter.tools import ToolRegistry, default_registry


def subfinder_policy(**extra):
    data = {
        "authorized": True,
        "authorization_reference": "subfinder-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["subfinder"],
        "max_actions": 3,
        "max_timeout_seconds": 10,
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def subfinder_action(target="example.com", timeout=5, options=None):
    return ObserveTarget(
        target,
        tool="subfinder",
        timeout_seconds=timeout,
        options=options or {},
    )


def test_valid_authorized_domain_passes_scope_and_registry_validation() -> None:
    registry = default_registry()
    policy = subfinder_policy()
    action = subfinder_action(options={"recursive": True})
    tool = registry.validate_action(action)
    assert tool.name == "subfinder"
    assert ScopeValidator(policy).validate_action(action, tool) is None


@pytest.mark.parametrize("domain", ["other.com", "http://example.com", "127.0.0.1", "bad domain"])
def test_subfinder_rejects_out_of_scope_or_malformed_domains(domain: str) -> None:
    registry = default_registry()
    validator = ScopeValidator(subfinder_policy())
    action = subfinder_action(domain)
    if domain == "other.com":
        with pytest.raises(ScopeViolation, match="not explicitly authorized"):
            validator.validate_action(action, registry.get("subfinder"))
    else:
        with pytest.raises(ToolExecutionError):
            registry.validate_action(action)


def test_subfinder_rejects_excluded_domain() -> None:
    registry = default_registry()
    policy = subfinder_policy(excluded_domains=["private.example.com"])
    action = subfinder_action("private.example.com")
    with pytest.raises(ScopeViolation, match="excluded"):
        ScopeValidator(policy).validate_action(action, registry.get("subfinder"))


def test_subfinder_action_rejects_unsupported_options() -> None:
    with pytest.raises(ActionValidationError):
        parse_action({
            "action": "observe_target",
            "args": {
                "target": "example.com",
                "tool": "subfinder",
                "timeout_seconds": 5,
                "options": {"command": "--config /tmp/unsafe"},
            },
            "rationale": "enumerate",
        }, {"subfinder"})


def test_subfinder_parses_normalizes_and_deduplicates_output(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return type("Completed", (), {
            "returncode": 0,
            "stdout": "WWW.Example.com\napi.example.com\napi.example.com\noutside.test\nnot a domain\n",
            "stderr": "",
        })()

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(subfinder_action(options={"recursive": True}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["discovered_domains"] == ["api.example.com", "www.example.com"]
    assert result.output["count"] == 2
    assert result.output["errors"] == []
    assert calls[0][0] == ["subfinder", "-d", "example.com", "-silent", "-recursive"]
    assert calls[0][1]["shell"] is False
    assert calls[0][1]["timeout"] == 5


def test_subfinder_timeout_returns_structured_error_evidence(monkeypatch) -> None:
    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(subfinder_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "subfinder timed out"
    assert result.output["execution"]["timed_out"] is True
    assert result.output["errors"] == ["subfinder timed out"]


def test_subfinder_failure_returns_error_evidence(monkeypatch) -> None:
    def fake_run(command, **kwargs):
        return type("Completed", (), {
            "returncode": 2,
            "stdout": "api.example.com\n",
            "stderr": "provider unavailable",
        })()

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(subfinder_action())
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "subfinder exited with status 2"
    assert result.output["discovered_domains"] == ["api.example.com"]
    assert result.output["errors"] == ["provider unavailable"]


def test_subfinder_audits_execution_and_evidence(monkeypatch, tmp_path) -> None:
    def fake_run(command, **kwargs):
        return type("Completed", (), {
            "returncode": 0,
            "stdout": "api.example.com\napi.example.com\n",
            "stderr": "",
        })()

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    actions = [
        parse_action({
            "action": "observe_target",
            "args": {
                "target": "example.com",
                "tool": "subfinder",
                "timeout_seconds": 5,
                "options": {"all_sources": False},
            },
            "rationale": "Enumerate the explicitly authorized root domain.",
        }, {"subfinder"}),
        parse_action({
            "action": "finish",
            "args": {},
            "rationale": "No further safe observations are required.",
        }, {"subfinder"}),
    ]

    class Provider:
        def propose(self, target, observations):
            return actions.pop(0)

    registry = default_registry()
    policy = subfinder_policy()
    audit_path = tmp_path / "subfinder-audit.jsonl"
    audit = AuditLogger(audit_path)
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = Agent(Provider(), ScopeValidator(policy), registry, executor, audit).run("example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    events = [record["event"] for record in records]
    finished = next(record for record in records if record["event"] == "tool_finished")
    assert result.status == "finished"
    assert events == [
        "run_started",
        "action_proposed",
        "action_accepted",
        "tool_started",
        "tool_finished",
        "tool_result",
        "action_proposed",
        "action_accepted",
        "run_finished",
    ]
    assert finished["evidence"]["discovered_domains"] == ["api.example.com"]
    assert finished["evidence"]["count"] == 1

