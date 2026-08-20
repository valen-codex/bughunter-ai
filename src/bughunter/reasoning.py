"""Evidence-aware planning and bounded orchestration.

This module keeps the model on the planning side of the trust boundary.  A
planner response becomes an internal action only after strict parsing,
registry validation, scope validation, and active-policy validation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import json
import math
import time
from typing import Any, Protocol

from .actions import (
    Action,
    ObserveTarget,
    action_to_dict,
    parse_action,
    validate_domain_syntax,
)
from .audit import AuditLogger
from .errors import ActionValidationError, ActiveScanPolicyViolation, BugHunterError
from .evidence import EvidenceGraph, EvidenceStore, EvidenceType, EvidenceCorrelator
from .findings import Finding, FindingCandidateEngine
from .executor import SafeExecutor, ToolExecutionResult
from .llm import LLMProviderError, build_evidence_analysis_context, validate_evidence_references
from .policy import ActiveScanPolicy
from .scope import ScopeValidator, normalize_target
from .tools import ToolCapability, ToolDefinition, ToolRegistry


_FORBIDDEN_CONTEXT_KEYS = frozenset({
    "api_key", "argv", "command", "cmd", "executable", "flags", "headers",
    "password", "payload", "proxy", "secret", "shell", "token",
})
_PLANNER_FIELDS = frozenset({
    "decision", "tool", "target", "timeout_seconds", "options", "rationale",
    "expected_evidence", "evidence_ids", "analysis",
})
_EXPECTED_EVIDENCE_TYPES = frozenset(item.value for item in EvidenceType)


class PlannerDecisionType(str, Enum):
    OBSERVE = "observe"
    INSPECT = "inspect"
    PROPOSE_TOOL_ACTION = "propose_tool_action"
    ANALYZE = "analyze"
    FINISH = "finish"


@dataclass(frozen=True)
class ReasoningContext:
    """Bounded, structured context that may cross into the LLM provider."""

    target: str
    authorization_context: Mapping[str, Any] = field(default_factory=dict)
    evidence: tuple[Mapping[str, Any], ...] = ()
    evidence_ids: tuple[str, ...] = ()
    findings: tuple[Mapping[str, Any], ...] = ()
    available_tools: tuple[Mapping[str, Any], ...] = ()
    previous_actions: tuple[Mapping[str, Any], ...] = ()
    previous_results: tuple[Mapping[str, Any], ...] = ()
    remaining_policy_budget: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ActionValidationError("reasoning context target is required")
        for name in (
            "authorization_context", "remaining_policy_budget",
        ):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise ActionValidationError(f"reasoning context {name} must be an object")
        for name in ("evidence", "findings", "available_tools", "previous_actions", "previous_results"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or any(not isinstance(item, Mapping) for item in value):
                raise ActionValidationError(f"reasoning context {name} must contain objects")
        if not isinstance(self.evidence_ids, tuple) or any(
            not isinstance(item, str) or not item.strip() for item in self.evidence_ids
        ):
            raise ActionValidationError("reasoning context evidence_ids must contain strings")
        object.__setattr__(self, "evidence_ids", tuple(sorted(set(self.evidence_ids))))
        _validate_safe_tree(self.to_dict(include_context=False))

    @property
    def available_evidence_ids(self) -> frozenset[str]:
        ids = set(self.evidence_ids)
        ids.update(
            item["evidence_id"]
            for item in self.evidence
            if isinstance(item.get("evidence_id"), str)
        )
        return frozenset(ids)

    def to_dict(self, *, include_context: bool = True) -> dict[str, Any]:
        result = {
            "target": self.target,
            "authorization_context": dict(self.authorization_context),
            "evidence_ids": list(self.evidence_ids),
            "findings": [dict(item) for item in self.findings],
            "available_tools": [dict(item) for item in self.available_tools],
            "previous_actions": [dict(item) for item in self.previous_actions],
            "previous_results": [dict(item) for item in self.previous_results],
            "remaining_policy_budget": dict(self.remaining_policy_budget),
        }
        if include_context:
            result["evidence"] = [dict(item) for item in self.evidence]
        return result


@dataclass(frozen=True)
class ProposedAction:
    """Strict planner action; it is not executable until policy gates accept it."""

    tool: str
    target: str
    timeout_seconds: float
    options: Mapping[str, Any]
    rationale: str
    expected_evidence: tuple[str, ...]
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.tool, str) or not self.tool.strip():
            raise ActionValidationError("planner tool is required")
        if not isinstance(self.target, str) or not self.target.strip():
            raise ActionValidationError("planner target is required")
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)):
            raise ActionValidationError("planner timeout_seconds must be numeric")
        if not math.isfinite(float(self.timeout_seconds)) or float(self.timeout_seconds) <= 0:
            raise ActionValidationError("planner timeout_seconds must be positive")
        if not isinstance(self.options, Mapping):
            raise ActionValidationError("planner options must be an object")
        if not isinstance(self.rationale, str) or not self.rationale.strip():
            raise ActionValidationError("planner rationale is required")
        _validate_expected_evidence(self.expected_evidence)
        if any(not isinstance(item, str) or not item.strip() for item in self.evidence_ids):
            raise ActionValidationError("planner evidence_ids must contain strings")
        _validate_safe_tree(dict(self.options))
        object.__setattr__(self, "options", dict(self.options))
        object.__setattr__(self, "expected_evidence", tuple(self.expected_evidence))
        object.__setattr__(self, "evidence_ids", tuple(sorted(set(self.evidence_ids))))

    def to_internal_action(self, registry: ToolRegistry) -> ObserveTarget:
        action = ObserveTarget(
            target=self.target,
            tool=self.tool,
            timeout_seconds=float(self.timeout_seconds),
            options=dict(self.options),
        )
        registry.validate_action(action)
        return action

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "target": self.target,
            "timeout_seconds": float(self.timeout_seconds),
            "options": dict(self.options),
            "rationale": self.rationale,
            "expected_evidence": list(self.expected_evidence),
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class ReasoningDecision:
    decision: PlannerDecisionType
    rationale: str
    proposed_action: ProposedAction | None = None
    analysis: str | None = None
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        decision = self.decision if isinstance(self.decision, PlannerDecisionType) else PlannerDecisionType(self.decision)
        object.__setattr__(self, "decision", decision)
        if not isinstance(self.rationale, str) or not self.rationale.strip():
            raise ActionValidationError("planner rationale is required")
        if self.analysis is not None and not isinstance(self.analysis, str):
            raise ActionValidationError("planner analysis must be a string")
        if any(not isinstance(item, str) or not item.strip() for item in self.evidence_ids):
            raise ActionValidationError("planner evidence_ids must contain strings")
        object.__setattr__(self, "evidence_ids", tuple(sorted(set(self.evidence_ids))))
        if decision is PlannerDecisionType.PROPOSE_TOOL_ACTION and self.proposed_action is None:
            raise ActionValidationError("propose_tool_action requires a proposed action")
        if decision is not PlannerDecisionType.PROPOSE_TOOL_ACTION and self.proposed_action is not None:
            raise ActionValidationError("only propose_tool_action may contain a tool action")
        if decision is PlannerDecisionType.ANALYZE and not (self.analysis and self.analysis.strip()):
            raise ActionValidationError("analyze requires analysis text")

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "decision": self.decision.value,
            "rationale": self.rationale,
            "evidence_ids": list(self.evidence_ids),
        }
        if self.proposed_action is not None:
            result.update(self.proposed_action.to_dict())
        if self.analysis is not None:
            result["analysis"] = self.analysis
        return result


def parse_reasoning_decision(
    data: Any,
    context: ReasoningContext,
    registry: ToolRegistry,
) -> ReasoningDecision:
    """Strictly parse a provider response and convert only valid actions."""

    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ActionValidationError("planner response is not valid JSON") from exc
    if not isinstance(data, dict):
        raise ActionValidationError("planner response must be a JSON object")
    unknown = set(data) - _PLANNER_FIELDS
    if unknown:
        raise ActionValidationError(f"unknown planner fields: {sorted(unknown)}")
    raw_decision = data.get("decision")
    if not isinstance(raw_decision, str):
        raise ActionValidationError("planner decision must be a string")
    try:
        decision = PlannerDecisionType(raw_decision)
    except ValueError as exc:
        raise ActionValidationError(f"unknown planner decision: {raw_decision}") from exc
    rationale = data.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ActionValidationError("planner rationale must be a non-empty string")
    evidence_ids = _parse_evidence_ids(data.get("evidence_ids", []), context)
    analysis = data.get("analysis")
    if analysis is not None and (not isinstance(analysis, str) or not analysis.strip()):
        raise ActionValidationError("planner analysis must be a non-empty string when supplied")

    if decision is PlannerDecisionType.PROPOSE_TOOL_ACTION:
        required = ("tool", "target", "timeout_seconds", "options", "expected_evidence")
        missing = [name for name in required if name not in data]
        if missing:
            raise ActionValidationError(f"propose_tool_action is missing required fields: {missing}")
        expected = _parse_expected_evidence(data["expected_evidence"])
        tool = data["tool"]
        target = data["target"]
        timeout = data["timeout_seconds"]
        options = data["options"]
        if not isinstance(tool, str) or not tool.strip():
            raise ActionValidationError("planner tool must be a non-empty string")
        if not isinstance(options, dict):
            raise ActionValidationError("planner options must be an object")
        if "analysis" in data:
            raise ActionValidationError("propose_tool_action cannot contain analysis")
        action_envelope = {
            "action": "observe_target",
            "args": {
                "target": target,
                "tool": tool,
                "timeout_seconds": timeout,
                "options": options,
            },
            "rationale": rationale,
        }
        try:
            parsed = parse_action(action_envelope, registry.names())
            internal = parsed.to_internal_action()
            registry.validate_action(internal)
        except BugHunterError as exc:
            raise ActionValidationError(f"invalid planner tool action: {exc}") from exc
        proposed = ProposedAction(
            tool=internal.tool,
            target=internal.target,
            timeout_seconds=internal.timeout_seconds,
            options=internal.options,
            rationale=rationale.strip(),
            expected_evidence=expected,
            evidence_ids=evidence_ids,
        )
        return ReasoningDecision(decision, rationale.strip(), proposed_action=proposed, evidence_ids=evidence_ids)

    forbidden_for_non_action = {"tool", "target", "timeout_seconds", "options", "expected_evidence"}
    present_forbidden = forbidden_for_non_action.intersection(data)
    if present_forbidden:
        raise ActionValidationError(
            f"planner decision {decision.value} cannot contain action fields: {sorted(present_forbidden)}"
        )
    if decision is PlannerDecisionType.ANALYZE:
        if not evidence_ids:
            raise ActionValidationError("analysis decisions require evidence IDs")
        return ReasoningDecision(decision, rationale.strip(), analysis=analysis, evidence_ids=evidence_ids)
    if analysis is not None:
        raise ActionValidationError(f"planner decision {decision.value} cannot contain analysis")
    return ReasoningDecision(decision, rationale.strip(), evidence_ids=evidence_ids)


parse_planner_response = parse_reasoning_decision
parse_planner_output = parse_reasoning_decision


class ReasoningProvider(Protocol):
    def propose_reasoning(self, context: ReasoningContext) -> Mapping[str, Any] | str:
        ...


class ReasoningEngine:
    """Provider adapter that validates planner output and never executes it."""

    def __init__(
        self,
        provider: Any,
        registry: ToolRegistry,
        scope: ScopeValidator,
        *,
        active_policy: ActiveScanPolicy | None = None,
        max_context_evidence: int = 200,
        max_context_findings: int = 100,
    ) -> None:
        if isinstance(max_context_evidence, bool) or not isinstance(max_context_evidence, int) or max_context_evidence < 1:
            raise ValueError("max_context_evidence must be positive")
        if isinstance(max_context_findings, bool) or not isinstance(max_context_findings, int) or max_context_findings < 1:
            raise ValueError("max_context_findings must be positive")
        self.provider = provider
        self.registry = registry
        self.scope = scope
        self.active_policy = active_policy
        self.max_context_evidence = max_context_evidence
        self.max_context_findings = max_context_findings

    def build_context(
        self,
        target: str,
        graph: EvidenceGraph | EvidenceStore,
        findings: Sequence[Finding] = (),
        *,
        previous_actions: Sequence[Mapping[str, Any]] = (),
        previous_results: Sequence[Mapping[str, Any]] = (),
        remaining_policy_budget: Mapping[str, Any] | None = None,
    ) -> ReasoningContext:
        self.scope.validate_run_target(target)
        evidence_items = _evidence_items(graph)
        evidence_dicts = [item.to_dict() for item in evidence_items[: self.max_context_evidence]]
        evidence_context = json.loads(build_evidence_analysis_context(evidence_dicts))
        finding_dicts = [item.to_dict() for item in sorted(findings, key=lambda value: value.finding_id)[: self.max_context_findings]]
        scope_policy = self.scope.policy
        authorization = {
            "authorized": scope_policy.authorized,
            "authorization_reference": scope_policy.authorization_reference,
            "allowed_tools": sorted(scope_policy.allowed_tools),
            "allow_active_tools": scope_policy.allow_active_tools,
            "approved_tools": sorted(scope_policy.approved_tools),
            "excluded_domains": sorted(scope_policy.excluded_domains),
        }
        budget = dict(remaining_policy_budget or {})
        budget.setdefault("scope_max_actions", scope_policy.max_actions)
        budget.setdefault("scope_max_timeout_seconds", scope_policy.max_timeout_seconds)
        budget.setdefault("scope_max_risk_level", scope_policy.max_risk_level.value)
        if self.active_policy is not None:
            budget.setdefault("active_policy", self.active_policy.metadata())
        return ReasoningContext(
            target=target,
            authorization_context=authorization,
            evidence=tuple(evidence_context),
            evidence_ids=tuple(item.evidence_id for item in evidence_items),
            findings=tuple(finding_dicts),
            available_tools=self.registry.catalog(),
            previous_actions=tuple(_sanitize_context_tree(dict(item)) for item in previous_actions[-20:]),
            previous_results=tuple(_sanitize_context_tree(dict(item)) for item in previous_results[-20:]),
            remaining_policy_budget=budget,
        )

    def decide(self, context: ReasoningContext) -> ReasoningDecision:
        method = getattr(self.provider, "propose_reasoning", None)
        if not callable(method):
            method = getattr(self.provider, "reason", None)
        if not callable(method):
            legacy = getattr(self.provider, "propose", None)
            if callable(legacy):
                raw = legacy(context.target, [{"reasoning_context": context.to_dict()}])
            else:
                raise LLMProviderError("LLM provider does not implement the reasoning interface")
        else:
            raw = method(context)
        if isinstance(raw, ReasoningDecision):
            if raw.proposed_action is not None:
                raw.proposed_action.to_internal_action(self.registry)
            referenced_ids = set(raw.evidence_ids)
            if raw.proposed_action is not None:
                referenced_ids.update(raw.proposed_action.evidence_ids)
            if referenced_ids:
                validate_evidence_references(tuple(referenced_ids), context.available_evidence_ids)
            return raw
        return parse_reasoning_decision(raw, context, self.registry)


@dataclass(frozen=True)
class ActionPriority:
    score: int
    factors: tuple[str, ...]


class ActionPrioritizer:
    """Score proposals deterministically without overriding policy decisions."""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def evaluate(self, proposal: ProposedAction, context: ReasoningContext) -> ActionPriority:
        tool = self.registry.get(proposal.tool)
        score = 0
        factors: list[str] = []
        allowed_tools = context.authorization_context.get("allowed_tools", ())
        if proposal.tool in allowed_tools:
            score += 30
            factors.append("allowlisted")
        if tool.capability in {ToolCapability.PASSIVE, ToolCapability.HTTP_METADATA}:
            score += 20
            factors.append("minimal_privilege")
        else:
            score -= 10
            factors.append("active_tool")
        evidence_types = {item.get("evidence_type") for item in context.evidence}
        useful_types = set(proposal.expected_evidence).intersection(evidence_types)
        if useful_types:
            score += 20
            factors.append("reduces_uncertainty")
        if proposal.evidence_ids:
            score += 15
            factors.append("evidence_referenced")
        candidate_ids = {
            evidence_id
            for finding in context.findings
            for evidence_id in finding.get("evidence_ids", [])
            if isinstance(evidence_id, str)
        }
        if candidate_ids.intersection(proposal.evidence_ids):
            score += 25
            factors.append("supports_candidate_verification")
        return ActionPriority(score=score, factors=tuple(factors))

    rank = evaluate

    def prioritize(
        self,
        proposals: Sequence[ProposedAction],
        context: ReasoningContext,
    ) -> tuple[ProposedAction, ...]:
        """Return proposals in deterministic priority order for future multi-plan providers."""

        return tuple(sorted(
            proposals,
            key=lambda item: (
                -self.evaluate(item, context).score,
                item.tool,
                item.target.lower(),
                json.dumps(dict(item.options), sort_keys=True, default=str),
            ),
        ))


@dataclass(frozen=True)
class OrchestrationLimits:
    max_iterations: int = 5
    max_actions: int = 5
    max_repeated_action_count: int = 2
    max_runtime_seconds: float = 120.0
    max_evidence: int = 500
    max_findings: int = 100
    max_consecutive_failures: int = 2

    def __post_init__(self) -> None:
        for name in (
            "max_iterations", "max_actions", "max_repeated_action_count",
            "max_evidence", "max_findings", "max_consecutive_failures",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        maximums = {
            "max_iterations": 100,
            "max_actions": 100,
            "max_repeated_action_count": 10,
            "max_evidence": 10_000,
            "max_findings": 1_000,
            "max_consecutive_failures": 10,
        }
        for name, maximum in maximums.items():
            if getattr(self, name) > maximum:
                raise ValueError(f"{name} must not exceed {maximum}")
        if isinstance(self.max_runtime_seconds, bool) or not isinstance(self.max_runtime_seconds, (int, float)):
            raise ValueError("max_runtime_seconds must be numeric")
        if not math.isfinite(float(self.max_runtime_seconds)) or not 0 < self.max_runtime_seconds <= 3600:
            raise ValueError("max_runtime_seconds must be between 0 and 3600 seconds")


@dataclass(frozen=True)
class OrchestrationResult:
    run_id: str
    target: str
    status: str
    termination_reason: str
    iterations: int
    actions: int
    evidence: tuple[Mapping[str, Any], ...]
    findings: tuple[Mapping[str, Any], ...]
    analysis: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "target": self.target,
            "status": self.status,
            "termination_reason": self.termination_reason,
            "iterations": self.iterations,
            "actions": self.actions,
            "evidence": [dict(item) for item in self.evidence],
            "findings": [dict(item) for item in self.findings],
            "analysis": self.analysis,
        }


class BoundedOrchestrator:
    """Run planner proposals through the existing deterministic safety gates."""

    def __init__(
        self,
        provider: Any,
        scope: ScopeValidator,
        registry: ToolRegistry,
        executor: SafeExecutor,
        audit: AuditLogger,
        *,
        active_policy: ActiveScanPolicy | None = None,
        limits: OrchestrationLimits | None = None,
        engine: ReasoningEngine | None = None,
        prioritizer: ActionPrioritizer | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        self.provider = provider
        self.scope = scope
        self.registry = registry
        self.executor = executor
        self.audit = audit
        self.active_policy = active_policy
        self.limits = limits or OrchestrationLimits()
        self.engine = engine or ReasoningEngine(
            provider,
            registry,
            scope,
            active_policy=active_policy,
        )
        self.prioritizer = prioritizer or ActionPrioritizer(registry)
        self.clock = clock

    def run(
        self,
        target: str,
        *,
        graph: EvidenceGraph | None = None,
        initial_findings: Sequence[Finding] = (),
    ) -> OrchestrationResult:
        run_id = self.audit.new_run_id()
        canonical = self.scope.validate_run_target(target)
        set_run_id = getattr(self.provider, "set_run_id", None)
        if callable(set_run_id):
            set_run_id(run_id)
        evidence_graph = graph or EvidenceGraph()
        correlator = EvidenceCorrelator(
            evidence_graph,
            audit=self.audit,
            run_id=run_id,
            scope_validator=self.scope,
        )
        self.audit.log(
            run_id,
            "run_started",
            target=canonical,
            authorization_reference=self.scope.policy.authorization_reference,
            orchestration=True,
        )
        started = self.clock()
        findings: dict[str, Finding] = {item.finding_id: item for item in initial_findings}
        previous_actions: list[dict[str, Any]] = []
        previous_results: list[dict[str, Any]] = []
        action_counts: Counter[str] = Counter()
        action_count = 0
        consecutive_failures = 0
        last_analysis: str | None = None

        for iteration in range(1, self.limits.max_iterations + 1):
            if self._runtime_exceeded(started):
                return self._finish(run_id, canonical, "limited", "runtime_limit", iteration - 1, action_count, evidence_graph, findings, last_analysis)
            if action_count >= min(self.limits.max_actions, self.scope.policy.max_actions):
                return self._finish(run_id, canonical, "limited", "action_limit", iteration - 1, action_count, evidence_graph, findings, last_analysis)
            if len(evidence_graph.evidence()) > self.limits.max_evidence:
                return self._finish(run_id, canonical, "limited", "evidence_limit", iteration - 1, action_count, evidence_graph, findings, last_analysis)

            context = self.engine.build_context(
                canonical,
                evidence_graph,
                tuple(findings.values()),
                previous_actions=previous_actions,
                previous_results=previous_results,
                remaining_policy_budget=self._remaining_budget(action_count, iteration, started),
            )
            try:
                decision = self.engine.decide(context)
            except ActionValidationError as exc:
                self.audit.log(
                    run_id,
                    "reasoning_rejected",
                    reasoning_iteration=iteration,
                    evidence_ids=list(context.evidence_ids),
                    reason=str(exc),
                )
                return self._finish(run_id, canonical, "blocked", "invalid_planner_decision", iteration, action_count, evidence_graph, findings, last_analysis)
            except Exception as exc:
                consecutive_failures += 1
                self.audit.log(
                    run_id,
                    "reasoning_error",
                    reasoning_iteration=iteration,
                    evidence_ids=list(context.evidence_ids),
                    error=_safe_error_message(exc),
                )
                if consecutive_failures >= self.limits.max_consecutive_failures:
                    return self._finish(run_id, canonical, "failed", "consecutive_failure_limit", iteration, action_count, evidence_graph, findings, last_analysis)
                continue

            self.audit.log(
                run_id,
                "reasoning_cycle",
                reasoning_iteration=iteration,
                evidence_ids=list(context.evidence_ids),
                finding_ids=sorted(findings),
                planner_decision=decision.to_dict(),
                validation_result="valid",
            )
            consecutive_failures = 0

            if decision.decision is PlannerDecisionType.FINISH:
                self._log_cycle_completed(run_id, iteration, decision, None, ())
                return self._finish(run_id, canonical, "finished", "planner_finish", iteration, action_count, evidence_graph, findings, last_analysis)
            if decision.decision is PlannerDecisionType.ANALYZE:
                last_analysis = decision.analysis
                self._log_cycle_completed(run_id, iteration, decision, None, ())
                return self._finish(run_id, canonical, "finished", "analysis_complete", iteration, action_count, evidence_graph, findings, last_analysis)
            if decision.decision is not PlannerDecisionType.PROPOSE_TOOL_ACTION:
                self._log_cycle_completed(run_id, iteration, decision, None, ())
                return self._finish(run_id, canonical, "limited", "no_executable_action", iteration, action_count, evidence_graph, findings, last_analysis)

            proposed = decision.proposed_action
            if proposed is None:
                return self._finish(run_id, canonical, "blocked", "invalid_planner_decision", iteration, action_count, evidence_graph, findings, last_analysis)
            action = proposed.to_internal_action(self.registry)
            priority = self.prioritizer.evaluate(proposed, context)
            key = _action_key(action)
            action_counts[key] += 1
            self.audit.log(
                run_id,
                "action_proposed",
                reasoning_iteration=iteration,
                action=action_to_dict(action),
                expected_evidence=list(proposed.expected_evidence),
                referenced_evidence_ids=list(proposed.evidence_ids),
                priority_score=priority.score,
                priority_factors=list(priority.factors),
            )
            if action_counts[key] > self.limits.max_repeated_action_count:
                self.audit.log(
                    run_id,
                    "reasoning_rejected",
                    reasoning_iteration=iteration,
                    reason="repeated_action_limit",
                    action_key=key,
                )
                return self._finish(run_id, canonical, "limited", "repeated_action_limit", iteration, action_count, evidence_graph, findings, last_analysis)

            try:
                tool = self.registry.validate_action(action)
                self._validate_policy(action, tool)
            except BugHunterError as exc:
                self.audit.log(
                    run_id,
                    "action_rejected",
                    reasoning_iteration=iteration,
                    error=str(exc),
                    evidence=getattr(exc, "evidence", {}),
                )
                self._log_cycle_completed(run_id, iteration, decision, None, ())
                return self._finish(run_id, canonical, "blocked", "policy_rejected", iteration, action_count, evidence_graph, findings, last_analysis)

            self.audit.log(run_id, "action_accepted", reasoning_iteration=iteration, action=action_to_dict(action))
            action_count += 1
            self.audit.log(
                run_id,
                "tool_started",
                action_number=action_count,
                tool=action.tool,
                target=action.target,
                timeout_seconds=action.timeout_seconds,
            )
            result = self.executor.execute(action)
            output = result.output
            if output:
                output = self.scope.filter_tool_output(action, output)
            previous_actions.append(action_to_dict(action))
            previous_results.append(_result_to_dict(result, output=output))
            self._log_tool_result(run_id, action, result, output, action_count)
            if not result.success:
                self._log_cycle_completed(
                    run_id,
                    iteration,
                    decision,
                    f"{run_id}:tool_result:{action_count}",
                    (),
                )
                consecutive_failures += 1
                if consecutive_failures >= self.limits.max_consecutive_failures:
                    return self._finish(run_id, canonical, "failed", "consecutive_failure_limit", iteration, action_count, evidence_graph, findings, last_analysis)
                continue
            consecutive_failures = 0
            before_evidence_ids = {item.evidence_id for item in evidence_graph.evidence()}
            try:
                correlated = correlator.ingest_tool_output(
                    action.tool,
                    action.target,
                    output,
                    raw_reference=f"{run_id}:tool_result:{action_count}",
                )
            except BugHunterError as exc:
                self.audit.log(
                    run_id,
                    "reasoning_error",
                    reasoning_iteration=iteration,
                    error=str(exc),
                    reason="evidence_correlation_rejected",
                )
                self._log_cycle_completed(
                    run_id,
                    iteration,
                    decision,
                    f"{run_id}:tool_result:{action_count}",
                    (),
                )
                return self._finish(run_id, canonical, "blocked", "evidence_correlation_rejected", iteration, action_count, evidence_graph, findings, last_analysis)
            generated = FindingCandidateEngine(
                evidence_graph,
                audit=self.audit,
                run_id=run_id,
            ).generate()
            findings.update({item.finding_id: item for item in generated})
            if len(findings) > self.limits.max_findings:
                self._log_cycle_completed(
                    run_id,
                    iteration,
                    decision,
                    f"{run_id}:tool_result:{action_count}",
                    tuple(item.evidence_id for item in correlated),
                )
                return self._finish(run_id, canonical, "limited", "finding_limit", iteration, action_count, evidence_graph, findings, last_analysis)
            new_evidence_ids = tuple(
                item.evidence_id
                for item in correlated
                if item.evidence_id not in before_evidence_ids
            )
            self._log_cycle_completed(
                run_id,
                iteration,
                decision,
                f"{run_id}:tool_result:{action_count}",
                new_evidence_ids,
            )
            if self._runtime_exceeded(started):
                return self._finish(run_id, canonical, "limited", "runtime_limit", iteration, action_count, evidence_graph, findings, last_analysis)

        return self._finish(run_id, canonical, "limited", "iteration_limit", self.limits.max_iterations, action_count, evidence_graph, findings, last_analysis)

    def _log_cycle_completed(
        self,
        run_id: str,
        iteration: int,
        decision: ReasoningDecision,
        execution_reference: str | None,
        new_evidence_ids: Sequence[str],
    ) -> None:
        self.audit.log(
            run_id,
            "reasoning_cycle_completed",
            reasoning_iteration=iteration,
            planner_decision=decision.decision.value,
            execution_result_reference=execution_reference,
            newly_generated_evidence_ids=list(new_evidence_ids),
        )

    def _validate_policy(self, action: ObserveTarget, tool: ToolDefinition) -> None:
        is_active = tool.capability.is_active or tool.execution_mode.value == "active"
        if is_active:
            if self.active_policy is None:
                raise ActiveScanPolicyViolation(
                    "active_policy_required",
                    "active tools require an ActiveScanPolicy",
                    tool=tool.name,
                    target=action.target,
                )
            self.active_policy.validate_action(action, tool, self.scope)
        else:
            self.scope.validate_action(action, tool)

    def _remaining_budget(self, actions: int, iteration: int, started: float) -> dict[str, Any]:
        remaining = {
            "max_actions": max(0, min(self.limits.max_actions, self.scope.policy.max_actions) - actions),
            "max_iterations": max(0, self.limits.max_iterations - iteration + 1),
            "max_runtime_seconds": max(0.0, self.limits.max_runtime_seconds - (self.clock() - started)),
            "max_evidence": self.limits.max_evidence,
            "max_findings": self.limits.max_findings,
            "max_consecutive_failures": self.limits.max_consecutive_failures,
        }
        return remaining

    def _runtime_exceeded(self, started: float) -> bool:
        return self.clock() - started >= self.limits.max_runtime_seconds

    def _log_tool_result(
        self,
        run_id: str,
        action: ObserveTarget,
        result: ToolExecutionResult,
        output: Mapping[str, Any],
        action_number: int,
    ) -> None:
        if result.success:
            self.audit.log(
                run_id,
                "tool_finished",
                action_number=action_number,
                tool=action.tool,
                target=action.target,
                elapsed_ms=result.elapsed_ms,
                evidence=dict(output),
            )
        else:
            self.audit.log(
                run_id,
                "tool_error",
                action_number=action_number,
                tool=action.tool,
                target=action.target,
                elapsed_ms=result.elapsed_ms,
                error=result.error,
                evidence=dict(output),
            )
        self.audit.log(
            run_id,
            "tool_result",
            action_number=action_number,
            result=_result_to_dict(result, output=output),
        )

    def _finish(
        self,
        run_id: str,
        target: str,
        status: str,
        reason: str,
        iterations: int,
        actions: int,
        graph: EvidenceGraph,
        findings: Mapping[str, Finding],
        analysis: str | None,
    ) -> OrchestrationResult:
        evidence = tuple(item.to_dict() for item in graph.evidence())
        finding_dicts = tuple(item.to_dict() for item in sorted(findings.values(), key=lambda item: item.finding_id))
        self.audit.log(
            run_id,
            "orchestration_terminated",
            termination_reason=reason,
            status=status,
            reasoning_iterations=iterations,
            actions=actions,
            evidence_ids=[item["evidence_id"] for item in evidence],
            finding_ids=[item["finding_id"] for item in finding_dicts],
        )
        self.audit.log(run_id, "run_finished", summary=reason, actions=actions, status=status)
        return OrchestrationResult(
            run_id=run_id,
            target=target,
            status=status,
            termination_reason=reason,
            iterations=iterations,
            actions=actions,
            evidence=evidence,
            findings=finding_dicts,
            analysis=analysis,
        )


ReasoningOrchestrator = BoundedOrchestrator
AgentOrchestrator = BoundedOrchestrator


def _parse_evidence_ids(value: Any, context: ReasoningContext) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ActionValidationError("planner evidence_ids must be an array")
    if not value:
        return ()
    return validate_evidence_references(value, context.available_evidence_ids)


def _parse_expected_evidence(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ActionValidationError("expected_evidence must be an array of evidence types")
    normalized = tuple(dict.fromkeys(value))
    _validate_expected_evidence(normalized)
    return normalized


def _validate_expected_evidence(value: Sequence[str]) -> None:
    if any(item not in _EXPECTED_EVIDENCE_TYPES for item in value):
        raise ActionValidationError("expected_evidence contains an unsupported evidence type")


def _validate_safe_tree(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in _FORBIDDEN_CONTEXT_KEYS:
                raise ActionValidationError(f"planner context contains forbidden field: {key}")
            _validate_safe_tree(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate_safe_tree(item)
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ActionValidationError("planner context contains a non-finite number")
    if value is not None and not isinstance(value, (str, int, float, bool)):
        raise ActionValidationError("planner context contains a non-serializable value")


def _sanitize_context_tree(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _sanitize_context_tree(item)
            for key, item in value.items()
            if str(key).lower() not in _FORBIDDEN_CONTEXT_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_context_tree(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _action_key(action: Action) -> str:
    if not isinstance(action, ObserveTarget):
        return action.kind
    target = action.target.strip().lower()
    try:
        if action.tool in {"subfinder", "dnsx", "dig", "gau"}:
            target = validate_domain_syntax(target)
        else:
            target = normalize_target(target)
    except BugHunterError:
        pass
    return json.dumps(
        {"tool": action.tool, "target": target, "options": action.options},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _result_to_dict(result: ToolExecutionResult, *, output: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {
        "success": result.success,
        "output": dict(output if output is not None else result.output),
        "error": result.error,
        "elapsed_ms": result.elapsed_ms,
    }


def _safe_error_message(error: BaseException) -> str:
    return type(error).__name__


def _evidence_items(graph: EvidenceGraph | EvidenceStore) -> tuple[Any, ...]:
    if isinstance(graph, EvidenceGraph):
        return graph.evidence()
    if isinstance(graph, EvidenceStore):
        return graph.all()
    if hasattr(graph, "evidence") and callable(graph.evidence):
        return tuple(graph.evidence())
    if hasattr(graph, "all") and callable(graph.all):
        return tuple(graph.all())
    raise TypeError("reasoning graph must provide evidence() or all()")
