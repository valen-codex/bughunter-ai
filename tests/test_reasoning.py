import json
import sys
from types import SimpleNamespace

import pytest

from bughunter.audit import AuditLogger
from bughunter.errors import ActionValidationError, ActiveScanPolicyViolation
from bughunter.evidence import Evidence, EvidenceGraph, EvidenceType
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.llm import LiteLLMProvider
from bughunter.policy import ActiveScanPolicy
from bughunter.reasoning import (
    BoundedOrchestrator,
    OrchestrationLimits,
    PlannerDecisionType,
    ReasoningContext,
    ReasoningEngine,
    parse_reasoning_decision,
)
from bughunter.scope import ScopePolicy, ScopeValidator
from bughunter.tools import (
    ExecutionMode,
    RiskLevel,
    ToolCapability,
    ToolDefinition,
    ToolRegistry,
)


def _scope(*, tools=("target_metadata",), allow_active=False, approved=()) -> ScopeValidator:
    return ScopeValidator(ScopePolicy.from_mapping({
        "authorized": True,
        "authorization_reference": "reasoning-approval",
        "targets": ["https://example.com"],
        "allowed_tools": list(tools),
        "allow_active_tools": allow_active,
        "approved_tools": list(approved),
        "max_actions": 10,
        "max_timeout_seconds": 20,
    }))


def _registry(handler=None, *, active=False, name=None) -> ToolRegistry:
    registry = ToolRegistry()
    tool_name = name or ("target_metadata" if not active else "future_active")
    registry.register(ToolDefinition(
        tool_name,
        "bounded fixture tool",
        handler or (lambda action: {"url": action.target, "status": 200}),
        max_timeout_seconds=20,
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.ACTIVE if active else ExecutionMode.PASSIVE,
        capability=ToolCapability.ACTIVE if active else ToolCapability.PASSIVE,
        explicit_approval_required=active,
    ))
    return registry


def _context(registry: ToolRegistry | None = None, *, evidence_ids=("ev-one",)) -> ReasoningContext:
    return ReasoningContext(
        target="https://example.com",
        authorization_context={"authorized": True, "allowed_tools": ["target_metadata"]},
        evidence=tuple({
            "evidence_id": evidence_id,
            "source_tool": "httpx",
            "evidence_type": "http_service",
            "target": "example.com",
            "normalized_value": "example.com",
            "confidence": 0.8,
            "metadata": {},
        } for evidence_id in evidence_ids),
        evidence_ids=tuple(evidence_ids),
        available_tools=(registry or _registry()).catalog(),
        remaining_policy_budget={"max_actions": 3},
    )


def _proposal(**overrides):
    value = {
        "decision": "propose_tool_action",
        "tool": "target_metadata",
        "target": "https://example.com",
        "timeout_seconds": 5,
        "options": {},
        "rationale": "Collect one bounded observation.",
        "expected_evidence": ["http_service"],
    }
    value.update(overrides)
    return value


def test_valid_planner_action_is_strictly_converted() -> None:
    decision = parse_reasoning_decision(_proposal(evidence_ids=["ev-one"]), _context(), _registry())
    assert decision.decision is PlannerDecisionType.PROPOSE_TOOL_ACTION
    assert decision.proposed_action is not None
    assert decision.proposed_action.to_internal_action(_registry()).tool == "target_metadata"
    assert decision.proposed_action.expected_evidence == ("http_service",)


@pytest.mark.parametrize(
    "payload",
    [
        _proposal(command="curl https://example.com"),
        _proposal(tool="curl"),
        _proposal(options={"shell": "id"}),
        _proposal(expected_evidence=["not-a-real-evidence-type"]),
        _proposal(timeout_seconds=0),
    ],
)
def test_planner_rejects_unsafe_or_invalid_action_fields(payload) -> None:
    with pytest.raises(ActionValidationError):
        parse_reasoning_decision(payload, _context(), _registry())


def test_planner_rejects_unknown_evidence_ids_and_hallucinated_analysis() -> None:
    with pytest.raises(ActionValidationError, match="unknown evidence"):
        parse_reasoning_decision(_proposal(evidence_ids=["ev-hallucinated"]), _context(), _registry())
    with pytest.raises(ActionValidationError, match="require evidence"):
        parse_reasoning_decision({"decision": "analyze", "rationale": "claim", "analysis": "A vulnerability is verified."}, _context(evidence_ids=()), _registry())
    with pytest.raises(ActionValidationError, match="valid JSON"):
        parse_reasoning_decision("not-json", _context(), _registry())


def test_non_action_decisions_are_supported_without_execution_fields() -> None:
    finish = parse_reasoning_decision({"decision": "finish", "rationale": "No safe next action."}, _context(), _registry())
    inspect = parse_reasoning_decision({"decision": "inspect", "rationale": "Review existing evidence."}, _context(), _registry())
    analysis = parse_reasoning_decision({
        "decision": "analyze",
        "rationale": "Correlate supplied evidence.",
        "analysis": "The service evidence needs verification.",
        "evidence_ids": ["ev-one"],
    }, _context(), _registry())
    assert finish.decision is PlannerDecisionType.FINISH
    assert inspect.decision is PlannerDecisionType.INSPECT
    assert analysis.analysis == "The service evidence needs verification."


class SequenceProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.contexts = []
        self.run_id = None

    def set_run_id(self, run_id):
        self.run_id = run_id

    def propose_reasoning(self, context):
        self.contexts.append(context)
        return self.responses.pop(0)


def _run_orchestrator(tmp_path, provider, *, registry=None, scope=None, active_policy=None, limits=None, handler=None):
    registry = registry or _registry(handler)
    scope = scope or _scope(tools=(next(iter(registry.names())),))
    audit = AuditLogger(tmp_path / "reasoning.jsonl")
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0), active_policy=active_policy, scope_validator=scope)
    try:
        result = BoundedOrchestrator(
            provider,
            scope,
            registry,
            executor,
            audit,
            active_policy=active_policy,
            limits=limits,
        ).run("https://example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in (tmp_path / "reasoning.jsonl").read_text(encoding="utf-8").splitlines()]
    return result, records


def test_end_to_end_orchestration_executes_once_and_correlates_evidence(tmp_path) -> None:
    provider = SequenceProvider([_proposal(), {"decision": "finish", "rationale": "Evidence collected."}])
    calls = []
    result, records = _run_orchestrator(tmp_path, provider, handler=lambda action: calls.append(action) or {"url": action.target, "status": 200})
    events = [record["event"] for record in records]
    assert result.status == "finished"
    assert result.termination_reason == "planner_finish"
    assert len(calls) == 1
    assert result.evidence
    assert "reasoning_cycle" in events
    assert events.count("tool_started") == 1
    assert events.count("tool_finished") == 1
    assert events.count("tool_result") == 1
    assert events[-2:] == ["orchestration_terminated", "run_finished"]
    assert provider.contexts[0].available_tools


def test_orchestration_updates_findings_from_structured_tool_output(tmp_path) -> None:
    registry = _registry(
        active=True,
        name="nuclei",
        handler=lambda action: {
            "findings": [{
                "template_id": "safe-informational",
                "matched_at": "https://example.com",
                "severity": "info",
            }],
        },
    )
    scope = _scope(tools=("nuclei",), allow_active=True, approved=("nuclei",))
    active_policy = ActiveScanPolicy.from_scope(scope)
    provider = SequenceProvider([_proposal(
        tool="nuclei",
        options={"template_category": "informational", "max_findings": 1},
        expected_evidence=["vulnerability_signal"],
    )])
    result, _ = _run_orchestrator(
        tmp_path,
        provider,
        registry=registry,
        scope=scope,
        active_policy=active_policy,
        limits=OrchestrationLimits(max_iterations=1),
    )
    assert result.termination_reason == "iteration_limit"
    assert result.findings
    assert result.findings[0]["vulnerability_type"] == "vulnerability_signal"


def test_policy_rejects_out_of_scope_planner_target_before_executor(tmp_path) -> None:
    calls = []
    provider = SequenceProvider([_proposal(target="https://outside.example")])
    result, records = _run_orchestrator(tmp_path, provider, handler=lambda action: calls.append(action) or {})
    assert result.status == "blocked"
    assert result.termination_reason == "policy_rejected"
    assert calls == []
    rejection = next(record for record in records if record["event"] == "action_rejected")
    assert rejection["evidence"] == {}


def test_active_policy_is_required_and_remains_before_execution(tmp_path) -> None:
    registry = _registry(active=True, name="naabu")
    scope = _scope(tools=("naabu",), allow_active=True, approved=("naabu",))
    policy = ActiveScanPolicy.from_scope(scope, max_requests=1)
    provider = SequenceProvider([_proposal(tool="naabu", options={"max_requests": 2})])
    calls = []
    result, records = _run_orchestrator(
        tmp_path,
        provider,
        registry=registry,
        scope=scope,
        active_policy=policy,
        handler=lambda action: calls.append(action) or {"ok": True},
    )
    assert result.status == "blocked"
    assert result.termination_reason == "policy_rejected"
    assert calls == []
    assert next(record for record in records if record["event"] == "action_rejected")["evidence"]["reason"] == "request_budget_exceeded"


def test_duplicate_action_limit_prevents_repeated_execution(tmp_path) -> None:
    provider = SequenceProvider([_proposal(), _proposal(), _proposal()])
    calls = []
    result, records = _run_orchestrator(
        tmp_path,
        provider,
        handler=lambda action: calls.append(action) or {"url": action.target, "status": 200},
        limits=OrchestrationLimits(max_iterations=5, max_actions=5, max_repeated_action_count=1),
    )
    assert result.termination_reason == "repeated_action_limit"
    assert len(calls) == 1
    assert any(record.get("reason") == "repeated_action_limit" for record in records if record["event"] == "reasoning_rejected")


def test_iteration_action_and_runtime_limits_terminate_safely(tmp_path) -> None:
    provider = SequenceProvider([_proposal()])
    result, _ = _run_orchestrator(
        tmp_path,
        provider,
        limits=OrchestrationLimits(max_iterations=1, max_actions=5),
    )
    assert result.termination_reason == "iteration_limit"

    clock_values = iter([0.0, 0.0, 1.0, 1.0, 1.0])
    provider = SequenceProvider([_proposal()])
    registry = _registry()
    scope = _scope()
    audit = AuditLogger(tmp_path / "runtime.jsonl")
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = BoundedOrchestrator(
            provider,
            scope,
            registry,
            executor,
            audit,
            limits=OrchestrationLimits(max_runtime_seconds=0.5),
            clock=lambda: next(clock_values),
        ).run("https://example.com")
    finally:
        executor.close()
    assert result.termination_reason == "runtime_limit"


def test_consecutive_execution_failures_stop_the_loop(tmp_path) -> None:
    provider = SequenceProvider([_proposal(), _proposal()])
    result, records = _run_orchestrator(
        tmp_path,
        provider,
        handler=lambda action: (_ for _ in ()).throw(RuntimeError("fixture failure")),
        limits=OrchestrationLimits(max_consecutive_failures=2),
    )
    assert result.termination_reason == "consecutive_failure_limit"
    assert sum(record["event"] == "tool_error" for record in records) == 2


def test_finish_is_audited_without_invoking_executor(tmp_path) -> None:
    calls = []
    provider = SequenceProvider([{"decision": "finish", "rationale": "No action is required."}])
    result, records = _run_orchestrator(tmp_path, provider, handler=lambda action: calls.append(action) or {})
    assert result.status == "finished"
    assert result.actions == 0
    assert calls == []
    assert not any(record["event"] == "tool_started" for record in records)


def test_invalid_planner_command_cannot_reach_executor(tmp_path) -> None:
    calls = []
    provider = SequenceProvider([_proposal(command="sh -c id")])
    result, records = _run_orchestrator(tmp_path, provider, handler=lambda action: calls.append(action) or {})
    assert result.status == "blocked"
    assert result.termination_reason == "invalid_planner_decision"
    assert calls == []
    assert any(record["event"] == "reasoning_rejected" for record in records)


def test_provider_reasoning_uses_structured_json_and_catalog(monkeypatch) -> None:
    calls = []
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
        "decision": "finish",
        "rationale": "No safe next action.",
    })))])

    def completion(**kwargs):
        calls.append(kwargs)
        return response

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    provider = LiteLLMProvider("gemini/gemini-3.6-flash", _registry())
    result = provider.propose_reasoning(_context())
    assert result["decision"] == "finish"
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "propose_tool_action" in calls[0]["messages"][0]["content"]
    assert "target_metadata" in calls[0]["messages"][0]["content"]
    assert "command" in calls[0]["messages"][0]["content"]


def test_reasoning_context_rejects_forbidden_command_fields() -> None:
    with pytest.raises(ActionValidationError, match="forbidden field"):
        ReasoningContext(
            target="https://example.com",
            authorization_context={"authorized": True},
            previous_results=({"command": "curl"},),
        )


def test_engine_strips_sensitive_result_fields_before_next_context() -> None:
    engine = ReasoningEngine(SequenceProvider([]), _registry(), _scope())
    context = engine.build_context(
        "https://example.com",
        EvidenceGraph(),
        previous_results=({"output": {"headers": {"Authorization": "secret"}, "status": 200}},),
    )
    assert "headers" not in json.dumps(context.to_dict())
    assert "Authorization" not in json.dumps(context.to_dict())


def test_active_policy_violation_type_remains_structured() -> None:
    policy = ActiveScanPolicy(
        authorized_targets=frozenset({"https://example.com"}),
        allowed_tools=frozenset({"future_active"}),
    )
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        policy.validate_request(
            __import__("bughunter.policy", fromlist=["ActiveScanRequest"]).ActiveScanRequest(
                target="https://outside.example",
                tool="future_active",
                timeout_seconds=10,
            )
        )
    assert failure.value.evidence["status"] == "rejected"
