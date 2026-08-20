"""Small bounded agent loop with policy checks before execution."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import Any

from .actions import Finish, LLMAction, ObserveTarget, action_to_dict, llm_action_to_dict
from .audit import AuditLogger
from .errors import BugHunterError
from .executor import SafeExecutor, ToolExecutionResult
from .llm import LLMProvider
from .policy import ActiveScanPolicy
from .scope import ScopeValidator
from .tools import ToolCapability, ToolRegistry


@dataclass(frozen=True)
class AgentResult:
    run_id: str
    target: str
    status: str
    summary: str
    actions: int


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        scope: ScopeValidator,
        registry: ToolRegistry,
        executor: SafeExecutor,
        audit: AuditLogger,
        active_policy: ActiveScanPolicy | None = None,
    ) -> None:
        self.provider = provider
        self.scope = scope
        self.registry = registry
        self.executor = executor
        self.audit = audit
        self.active_policy = active_policy

    def run(self, target: str) -> AgentResult:
        canonical = self.scope.validate_run_target(target)
        run_id = self.audit.new_run_id()
        set_run_id = getattr(self.provider, "set_run_id", None)
        if callable(set_run_id):
            set_run_id(run_id)
        self.audit.log(run_id, "run_started", target=canonical, authorization_reference=self.scope.policy.authorization_reference)
        observations: list[dict[str, Any]] = []
        for action_number in range(1, self.scope.policy.max_actions + 1):
            try:
                proposal = self.provider.propose(canonical, observations)
                if not isinstance(proposal, LLMAction):
                    raise BugHunterError("LLM provider returned an invalid action envelope")
                self.audit.log(run_id, "action_proposed", action_number=action_number, action=llm_action_to_dict(proposal))
                action = proposal.to_internal_action()
                tool_definition = None
                if isinstance(action, ObserveTarget):
                    tool_definition = self.registry.validate_action(action)
                if (
                    self.active_policy is not None
                    and tool_definition is not None
                    and (tool_definition.capability.is_active or tool_definition.execution_mode.value == "active")
                ):
                    self.active_policy.validate_action(action, tool_definition, self.scope)
                else:
                    self.scope.validate_action(action, tool_definition)
                self.audit.log(
                    run_id,
                    "action_accepted",
                    action_number=action_number,
                    action=action_to_dict(action),
                )
            except BugHunterError as exc:
                details = {"error": str(exc)}
                evidence = getattr(exc, "evidence", None)
                if evidence:
                    details["evidence"] = evidence
                self.audit.log(run_id, "action_rejected", action_number=action_number, **details)
                return AgentResult(run_id, canonical, "blocked", str(exc), action_number)
            except Exception as exc:
                self.audit.log(run_id, "agent_error", action_number=action_number, error=str(exc))
                return AgentResult(run_id, canonical, "failed", "agent provider failed", action_number)
            if isinstance(action, Finish):
                self.audit.log(run_id, "run_finished", summary=action.summary, actions=action_number)
                return AgentResult(run_id, canonical, "finished", action.summary, action_number)
            self.audit.log(
                run_id,
                "tool_started",
                action_number=action_number,
                tool=action.tool,
                target=action.target,
                timeout_seconds=action.timeout_seconds,
            )
            try:
                result = self.executor.execute(action)
            except BugHunterError as exc:
                self.audit.log(
                    run_id,
                    "tool_error",
                    action_number=action_number,
                    tool=action.tool,
                    target=action.target,
                    error=str(exc),
                )
                return AgentResult(run_id, canonical, "failed", str(exc), action_number)
            if result.output:
                result = replace(result, output=self.scope.filter_tool_output(action, result.output))
            if result.success:
                self.audit.log(
                    run_id,
                    "tool_finished",
                    action_number=action_number,
                    tool=action.tool,
                    target=action.target,
                    elapsed_ms=result.elapsed_ms,
                    evidence=result.output,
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
                    evidence=result.output,
                )
            observations.append({"action": action_to_dict(action), "result": _result_to_dict(result)})
            self.audit.log(run_id, "tool_result", action_number=action_number, result=_result_to_dict(result))
        summary = "maximum action limit reached"
        self.audit.log(run_id, "run_finished", summary=summary, actions=self.scope.policy.max_actions)
        return AgentResult(run_id, canonical, "limited", summary, self.scope.policy.max_actions)


def _result_to_dict(result: ToolExecutionResult) -> dict[str, Any]:
    return {"success": result.success, "output": result.output, "error": result.error, "elapsed_ms": result.elapsed_ms}
