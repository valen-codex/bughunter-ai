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


def gau_action(target="example.com", timeout=5, options=None):
    return ObserveTarget(target, tool="gau", timeout_seconds=timeout, options=options or {})


def gau_policy(**extra):
    data = {
        "authorized": True,
        "authorization_reference": "gau-test-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["gau"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_gau_validates_domain_scope_and_exclusions() -> None:
    registry = default_registry()
    action = gau_action(options={"subs": True})
    tool = registry.validate_action(action)
    ScopeValidator(gau_policy()).validate_action(action, tool)
    with pytest.raises(ScopeViolation, match="explicitly authorized"):
        ScopeValidator(gau_policy()).validate_action(gau_action("other.example"), tool)
    with pytest.raises(ScopeViolation, match="excluded"):
        ScopeValidator(gau_policy(excluded_domains=["private.example.com"])).validate_action(
            gau_action("private.example.com"), tool
        )
    with pytest.raises(ToolExecutionError):
        registry.validate_action(gau_action(options={"command": "--subs | sh"}))


@pytest.mark.parametrize("target", ["https://example.com", "127.0.0.1", "bad domain", "example.com/path"])
def test_gau_rejects_non_domain_targets(target: str) -> None:
    with pytest.raises(ToolExecutionError):
        default_registry().validate_action(gau_action(target))


def test_gau_constructs_safe_command_normalizes_and_deduplicates(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            "https://example.com/path#fragment\n"
            "https://example.com/path#fragment\n"
            "https://api.example.com/v1\n"
            "https://outside.test/secret\n"
            "not-a-url\n"
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(gau_action(options={"subs": True}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["discovered_urls"] == ["https://api.example.com/v1", "https://example.com/path"]
    assert calls[0][0] == ["gau", "example.com", "--subs"]
    assert calls[0][1]["shell"] is False


def test_gau_scope_filter_removes_excluded_discovered_subdomains(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "bughunter.tools.subprocess.run",
        lambda command, **kwargs: _completed("https://private.example.com/secret\nhttps://example.com/public\n"),
    )
    actions = [
        parse_action({
            "action": "observe_target",
            "args": {"target": "example.com", "tool": "gau", "timeout_seconds": 5},
            "rationale": "safe observation",
        }, {"gau"}),
        parse_action({"action": "finish", "args": {}, "rationale": "done"}, {"gau"}),
    ]

    class Provider:
        def propose(self, target, observations):
            return actions.pop(0)

    policy = gau_policy(excluded_domains=["private.example.com"])
    audit_path = tmp_path / "gau-audit.jsonl"
    registry = default_registry()
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = Agent(Provider(), ScopeValidator(policy), registry, executor, AuditLogger(audit_path)).run("example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert result.status == "finished"
    assert records[4]["event"] == "tool_finished"
    assert records[4]["evidence"]["discovered_urls"] == ["https://example.com/public"]
    assert records[4]["evidence"]["count"] == 1


@pytest.mark.parametrize("exception", [subprocess.TimeoutExpired(["gau"], 1), FileNotFoundError()])
def test_gau_timeout_and_missing_executable(monkeypatch, exception) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(exception))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(gau_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.output["execution"]["executable"] == "gau"
    assert result.output["errors"]


def test_gau_nonzero_exit_preserves_structured_error(monkeypatch) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed(stderr="gau failed", returncode=4))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(gau_action())
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "gau exited with status 4"
    assert result.output["errors"] == ["gau failed"]

