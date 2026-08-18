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


def katana_action(target="https://example.com", timeout=5, options=None):
    return ObserveTarget(target, tool="katana", timeout_seconds=timeout, options=options or {})


def katana_policy(**extra):
    data = {
        "authorized": True,
        "authorization_reference": "katana-test-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["katana"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_katana_scope_and_bounded_depth() -> None:
    registry = default_registry()
    action = katana_action(options={"depth": 3, "js_crawl": True})
    tool = registry.validate_action(action)
    ScopeValidator(katana_policy()).validate_action(action, tool)
    with pytest.raises(ToolExecutionError):
        registry.validate_action(katana_action(options={"depth": 4}))
    with pytest.raises(ToolExecutionError):
        registry.validate_action(katana_action(options={"headers": {"X-Test": "unsafe"}}))
    with pytest.raises(ScopeViolation):
        ScopeValidator(katana_policy()).validate_action(katana_action("https://other.example"), tool)


@pytest.mark.parametrize("target", ["example.com", "ftp://example.com", "https://user:pass@example.com"])
def test_katana_rejects_invalid_http_target(target: str) -> None:
    with pytest.raises(ToolExecutionError):
        default_registry().validate_action(katana_action(target))


def test_katana_constructs_safe_command_filters_scope_and_deduplicates(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            "https://example.com/\n"
            "https://example.com/login\n"
            "https://example.com/login\n"
            "https://outside.test/secret\n"
            "not-a-url\n"
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(katana_action(options={"depth": 2, "js_crawl": True}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["discovered_urls"] == ["https://example.com/", "https://example.com/login"]
    assert calls[0][0] == ["katana", "-u", "https://example.com", "-silent", "-depth", "2", "-jc"]
    assert calls[0][1]["shell"] is False


@pytest.mark.parametrize("exception", [subprocess.TimeoutExpired(["katana"], 1), FileNotFoundError()])
def test_katana_timeout_and_missing_executable(monkeypatch, exception) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: (_ for _ in ()).throw(exception))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(katana_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.output["execution"]["executable"] == "katana"
    assert result.output["errors"]


def test_katana_nonzero_exit_and_audit_evidence(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed(stderr="crawl failed", returncode=3))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        failed = executor.execute(katana_action())
    finally:
        executor.close()
    assert failed.success is False
    assert failed.error == "katana exited with status 3"

    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed("https://example.com/a\n"))
    actions = [
        parse_action({
            "action": "observe_target",
            "args": {"target": "https://example.com", "tool": "katana", "timeout_seconds": 5},
            "rationale": "safe observation",
        }, {"katana"}),
        parse_action({"action": "finish", "args": {}, "rationale": "done"}, {"katana"}),
    ]

    class Provider:
        def propose(self, target, observations):
            return actions.pop(0)

    audit_path = tmp_path / "katana-audit.jsonl"
    registry = default_registry()
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = Agent(Provider(), ScopeValidator(katana_policy()), registry, executor, AuditLogger(audit_path)).run("https://example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert result.status == "finished"
    assert records[4]["event"] == "tool_finished"
    assert records[4]["evidence"]["discovered_urls"] == ["https://example.com/a"]

