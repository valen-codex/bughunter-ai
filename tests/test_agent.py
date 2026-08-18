import json
import sys
from types import SimpleNamespace

from bughunter.actions import parse_action
from bughunter.agent import Agent
from bughunter.audit import AuditLogger
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.llm import LiteLLMProvider
from bughunter.scope import ScopePolicy, ScopeValidator
from bughunter.tools import ToolDefinition, ToolRegistry


class FakeProvider:
    def __init__(self) -> None:
        self.actions = [
            parse_action({
                "action": "observe_target",
                "args": {"target": "https://example.com", "tool": "target_metadata", "timeout_seconds": 1},
                "rationale": "Collect safe fixture evidence.",
            }, {"target_metadata"}),
            parse_action({"action": "finish", "args": {}, "rationale": "assessment complete"}, {"target_metadata"}),
        ]

    def propose(self, target, observations):
        return self.actions.pop(0)


def test_agent_validates_then_logs_execution(tmp_path) -> None:
    policy = ScopePolicy.from_mapping({
        "authorized": True,
        "authorization_reference": "approval-1",
        "targets": ["https://example.com"],
        "allowed_tools": ["target_metadata"],
        "max_actions": 3,
    })
    registry = ToolRegistry()
    registry.register(ToolDefinition("target_metadata", "test-only", lambda action: {"evidence": "safe"}, max_timeout_seconds=2))
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    audit_path = tmp_path / "audit.jsonl"
    try:
        result = Agent(FakeProvider(), ScopeValidator(policy), registry, executor, AuditLogger(audit_path)).run("https://example.com")
    finally:
        executor.close()
    assert result.status == "finished"
    records = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [record["event"] for record in records] == [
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
    assert records[4]["evidence"] == {"evidence": "safe"}


class ErrorProvider:
    def propose(self, target, observations):
        return parse_action({
            "action": "observe_target",
            "args": {"target": "https://example.com", "tool": "target_metadata", "timeout_seconds": 1},
            "rationale": "Collect safe fixture evidence.",
        }, {"target_metadata"})


def test_agent_logs_tool_error_for_executor_failure(tmp_path) -> None:
    policy = ScopePolicy.from_mapping({
        "authorized": True,
        "authorization_reference": "approval-2",
        "targets": ["https://example.com"],
        "allowed_tools": ["target_metadata"],
        "max_actions": 1,
    })
    registry = ToolRegistry()
    registry.register(ToolDefinition("target_metadata", "test-only", lambda action: (_ for _ in ()).throw(RuntimeError("fixture failure")), max_timeout_seconds=2))
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    audit_path = tmp_path / "error-audit.jsonl"
    try:
        result = Agent(ErrorProvider(), ScopeValidator(policy), registry, executor, AuditLogger(audit_path)).run("https://example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert result.status == "limited"
    assert [record["event"] for record in records] == [
        "run_started",
        "action_proposed",
        "action_accepted",
        "tool_started",
        "tool_error",
        "tool_result",
        "run_finished",
    ]
    assert records[4]["error"] == "fixture failure"


def test_llm_retry_does_not_duplicate_tool_execution(monkeypatch, tmp_path) -> None:
    completion_calls = []
    tool_calls = []

    class ServiceUnavailableError(Exception):
        pass

    def observe_response():
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"action":"observe_target","args":{"target":"https://example.com",'
            '"tool":"target_metadata","timeout_seconds":1},"rationale":"initial observation"}'
        )))])

    def finish_response():
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=(
            '{"action":"finish","args":{},"rationale":"done"}'
        )))])

    def completion(**kwargs):
        completion_calls.append(kwargs)
        if len(completion_calls) == 1:
            raise ServiceUnavailableError("503")
        if len(completion_calls) == 2:
            return observe_response()
        return finish_response()

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    policy = ScopePolicy.from_mapping({
        "authorized": True,
        "authorization_reference": "approval-retry",
        "targets": ["https://example.com"],
        "allowed_tools": ["target_metadata"],
        "max_actions": 3,
    })
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        "target_metadata",
        "test-only",
        lambda action: tool_calls.append(action) or {"evidence": "safe"},
        max_timeout_seconds=2,
    ))
    audit_path = tmp_path / "retry-audit.jsonl"
    audit = AuditLogger(audit_path)
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        registry,
        sleeper=lambda delay: None,
        jitter_seconds=0,
        audit=audit,
    )
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = Agent(provider, ScopeValidator(policy), registry, executor, audit).run("https://example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    events = [record["event"] for record in records]
    assert result.status == "finished"
    assert len(completion_calls) == 3
    assert len(tool_calls) == 1
    assert events.count("llm_retry") == 1
    assert events.count("tool_started") == 1
    assert events.count("tool_finished") == 1

