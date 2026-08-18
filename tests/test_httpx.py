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


def httpx_action(target="https://example.com", timeout=5, options=None):
    return ObserveTarget(target, tool="httpx", timeout_seconds=timeout, options=options or {})


def httpx_policy(**extra):
    data = {
        "authorized": True,
        "authorization_reference": "httpx-test-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["httpx"],
        "authorized_domains": ["example.com"],
        "excluded_domains": [],
    }
    data.update(extra)
    return ScopePolicy.from_mapping(data)


def _completed(stdout="", stderr="", returncode=0):
    return type("Completed", (), {"stdout": stdout, "stderr": stderr, "returncode": returncode})()


def test_httpx_valid_action_and_scope() -> None:
    registry = default_registry()
    action = httpx_action(options={"status_code": True, "title": True, "tech_detect": True})
    tool = registry.validate_action(action)
    assert tool.name == "httpx"
    ScopeValidator(httpx_policy()).validate_action(action, tool)


@pytest.mark.parametrize("target", ["ftp://example.com", "https://", "https://user:pass@example.com"])
def test_httpx_rejects_invalid_target(target: str) -> None:
    with pytest.raises(ToolExecutionError):
        default_registry().validate_action(httpx_action(target))


def test_httpx_rejects_out_of_scope_and_excluded_target() -> None:
    registry = default_registry()
    tool = registry.get("httpx")
    with pytest.raises(ScopeViolation, match="approved scope"):
        ScopeValidator(httpx_policy()).validate_action(httpx_action("https://other.example"), tool)
    excluded_policy = httpx_policy(
        targets=["https://private.example.com"],
        authorized_domains=["example.com"],
        excluded_domains=["private.example.com"],
    )
    with pytest.raises(ScopeViolation, match="excluded"):
        ScopeValidator(excluded_policy).validate_action(httpx_action("https://private.example.com"), tool)


def test_httpx_rejects_unsupported_option() -> None:
    action = httpx_action(options={"command": "curl https://evil.test"})
    with pytest.raises(ToolExecutionError):
        default_registry().validate_action(action)


def test_httpx_constructs_fixed_command_and_parses_deduplicated_output(monkeypatch) -> None:
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _completed(
            '{"url":"https://example.com/","status-code":200,"title":"Example", "tech":["nginx"]}\n'
            '{"url":"https://example.com/","status-code":200}\n'
            '{"url":"https://outside.test/","status-code":200}\n'
        )

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(httpx_action(options={"status_code": True, "title": True, "tech_detect": True}))
    finally:
        executor.close()
    assert result.success is True
    assert result.output["count"] == 1
    assert result.output["results"] == [{
        "url": "https://example.com/",
        "status_code": 200,
        "title": "Example",
        "technologies": ["nginx"],
    }]
    assert calls[0][0] == ["httpx", "-u", "https://example.com", "-silent", "-json", "-status-code", "-title", "-tech-detect"]
    assert calls[0][1]["shell"] is False


@pytest.mark.parametrize(
    ("exception", "message"),
    [
        (subprocess.TimeoutExpired(["httpx"], 1), "httpx timed out"),
        (FileNotFoundError(), "httpx executable is not installed"),
    ],
)
def test_httpx_timeout_and_missing_executable(monkeypatch, exception, message) -> None:
    def fake_run(command, **kwargs):
        raise exception

    monkeypatch.setattr("bughunter.tools.subprocess.run", fake_run)
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(httpx_action(timeout=1))
    finally:
        executor.close()
    assert result.success is False
    assert result.error == message
    assert result.output["execution"]["timed_out"] is ("timed out" in message)


def test_httpx_nonzero_exit_preserves_error_evidence(monkeypatch) -> None:
    monkeypatch.setattr("bughunter.tools.subprocess.run", lambda command, **kwargs: _completed(stderr="httpx failed\n" * 30, returncode=2))
    executor = SafeExecutor(default_registry(), rate_limiter=RateLimiter(0))
    try:
        result = executor.execute(httpx_action())
    finally:
        executor.close()
    assert result.success is False
    assert result.error == "httpx exited with status 2"
    assert len(result.output["errors"]) == 20


def test_httpx_audit_and_evidence_generation(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        "bughunter.tools.subprocess.run",
        lambda command, **kwargs: _completed('{"url":"https://example.com/","status-code":204}\n'),
    )
    actions = [
        parse_action({
            "action": "observe_target",
            "args": {"target": "https://example.com", "tool": "httpx", "timeout_seconds": 5},
            "rationale": "safe observation",
        }, {"httpx"}),
        parse_action({"action": "finish", "args": {}, "rationale": "done"}, {"httpx"}),
    ]

    class Provider:
        def propose(self, target, observations):
            return actions.pop(0)

    registry = default_registry()
    audit_path = tmp_path / "httpx-audit.jsonl"
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = Agent(Provider(), ScopeValidator(httpx_policy()), registry, executor, AuditLogger(audit_path)).run("https://example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert result.status == "finished"
    assert [record["event"] for record in records] == [
        "run_started", "action_proposed", "action_accepted", "tool_started", "tool_finished",
        "tool_result", "action_proposed", "action_accepted", "run_finished",
    ]
    assert records[4]["evidence"]["count"] == 1

