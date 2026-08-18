import json

from bughunter.actions import parse_action
from bughunter.agent import Agent
from bughunter.audit import AuditLogger
from bughunter.executor import RateLimiter, SafeExecutor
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
