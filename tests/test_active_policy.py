import json

import pytest

from bughunter.actions import ActionName, LLMAction, ObserveTarget, ObserveTargetArgs, parse_action
from bughunter.agent import Agent
from bughunter.audit import AuditLogger
from bughunter.errors import ActiveScanPolicyViolation
from bughunter.executor import RateLimiter, SafeExecutor
from bughunter.policy import ActiveScanPolicy, ActiveScanRequest
from bughunter.scope import ScopePolicy, ScopeValidator
from bughunter.tools import (
    ExecutionMode,
    RiskLevel,
    ToolCapability,
    ToolDefinition,
    ToolRegistry,
)


def _scope(
    *,
    targets=("https://example.com",),
    excluded_domains=(),
    allow_active_tools=True,
    approved_tools=("future_active",),
) -> ScopeValidator:
    return ScopeValidator(ScopePolicy.from_mapping({
        "authorized": True,
        "authorization_reference": "active-approval-1",
        "targets": list(targets),
        "allowed_tools": ["future_active"],
        "excluded_domains": list(excluded_domains),
        "allow_active_tools": allow_active_tools,
        "approved_tools": list(approved_tools),
        "max_timeout_seconds": 20,
    }))


def _tool(handler=lambda action: {"ok": True}) -> ToolDefinition:
    return ToolDefinition(
        "future_active",
        "bounded active fixture",
        handler,
        max_timeout_seconds=20,
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.ACTIVE,
        capability=ToolCapability.ACTIVE,
    )


def _policy(validator: ScopeValidator | None = None, **overrides) -> ActiveScanPolicy:
    if validator is not None:
        return ActiveScanPolicy.from_scope(validator, **overrides)
    return ActiveScanPolicy(
        authorized_targets=frozenset({"https://example.com"}),
        authorized_domains=frozenset({"example.com"}),
        allowed_tools=frozenset({"future_active"}),
        **overrides,
    )


def _request(**overrides) -> ActiveScanRequest:
    values = {
        "target": "https://example.com",
        "tool": "future_active",
        "timeout_seconds": 10,
    }
    values.update(overrides)
    return ActiveScanRequest(**values)


def test_authorized_active_target_is_accepted() -> None:
    validator = _scope()
    _policy(validator).validate_request(_request(), _tool(), validator)


def test_active_policy_rejects_unallowlisted_tools() -> None:
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy().validate_request(_request(tool="not_registered"))
    assert failure.value.reason == "tool_not_allowed"


def test_unauthorized_target_is_rejected_with_reason() -> None:
    validator = _scope()
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy(validator).validate_request(_request(target="https://other.example"), _tool(), validator)
    assert failure.value.reason == "target_not_authorized"
    assert failure.value.evidence["status"] == "rejected"


def test_excluded_target_is_rejected() -> None:
    validator = _scope(targets=("https://blocked.example.com",), excluded_domains=("blocked.example.com",))
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy(validator).validate_request(
            _request(target="https://blocked.example.com"), _tool(), validator
        )
    assert failure.value.reason == "target_excluded"


def test_exact_excluded_target_is_rejected() -> None:
    target = "https://example.com/private"
    policy = ActiveScanPolicy(
        authorized_targets=frozenset({target}),
        allowed_tools=frozenset({"future_active"}),
        excluded_targets=frozenset({target}),
    )
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        policy.validate_request(_request(target=target))
    assert failure.value.reason == "target_excluded"


@pytest.mark.parametrize("target", ["http://127.0.0.1:8000", "http://localhost:8000", "http://169.254.1.1"])
def test_private_localhost_and_link_local_targets_are_rejected_without_explicit_authorization(target: str) -> None:
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy().validate_request(_request(target=target))
    assert failure.value.reason == "private_target_rejected"


def test_explicitly_authorized_private_target_can_be_allowed() -> None:
    target = "http://127.0.0.1:8000"
    policy = ActiveScanPolicy(
        authorized_targets=frozenset({target}),
        allowed_tools=frozenset({"future_active"}),
    )
    policy.validate_request(_request(target=target))


def test_unsupported_protocol_is_rejected() -> None:
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy().validate_request(_request(target="ftp://example.com"))
    assert failure.value.reason == "unsupported_protocol"


def test_malformed_target_is_rejected() -> None:
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy().validate_request(_request(target="https://"))
    assert failure.value.reason == "invalid_target"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("timeout_seconds", 16, "timeout_budget_exceeded"),
        ("max_requests", 101, "request_budget_exceeded"),
        ("max_concurrency", 2, "concurrency_budget_exceeded"),
        ("max_discovered_urls", 1001, "discovered_url_budget_exceeded"),
        ("depth", 4, "depth_budget_exceeded"),
        ("rate_limit_seconds", 0.5, "rate_limit_exceeded"),
        ("rate_limit_seconds", -1, "invalid_rate_limit"),
    ],
)
def test_execution_budgets_are_enforced(field: str, value: object, reason: str) -> None:
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy().validate_request(_request(**{field: value}))
    assert failure.value.reason == reason


def test_arbitrary_command_is_rejected() -> None:
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy().validate_request(_request(options={"command": "id"}))
    assert failure.value.reason == "arbitrary_command_rejected"


def test_shell_metacharacters_are_rejected() -> None:
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy().validate_request(_request(options={"safe_option": "value; sh"}))
    assert failure.value.reason == "shell_metacharacter_rejected"


def test_unsupported_options_are_rejected() -> None:
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy().validate_request(_request(options={"headers": {"X-Test": "value"}}))
    assert failure.value.reason == "unsupported_option"


def test_result_budget_is_enforced() -> None:
    policy = _policy(max_discovered_urls=2)
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        policy.validate_result_count(3, _request(max_discovered_urls=2))
    assert failure.value.reason == "discovered_url_budget_exceeded"


def test_scope_risk_policy_rejection_is_structured() -> None:
    validator = ScopeValidator(ScopePolicy.from_mapping({
        "authorized": True,
        "authorization_reference": "active-approval-risk",
        "targets": ["https://example.com"],
        "allowed_tools": ["future_active"],
        "allow_active_tools": True,
        "approved_tools": ["future_active"],
        "max_risk_level": "low",
    }))
    high_risk = ToolDefinition(
        "future_active",
        "high-risk fixture",
        lambda action: {"ok": True},
        max_timeout_seconds=20,
        risk_level=RiskLevel.HIGH,
        execution_mode=ExecutionMode.ACTIVE,
        capability=ToolCapability.ACTIVE,
    )
    with pytest.raises(ActiveScanPolicyViolation) as failure:
        _policy(validator).validate_request(_request(), high_risk, validator)
    assert failure.value.reason == "risk_policy_rejected"


def test_llm_action_protocol_remains_structured_for_active_tools() -> None:
    action = parse_action({
        "action": "observe_target",
        "args": {"target": "https://example.com", "tool": "future_active", "timeout_seconds": 10},
        "rationale": "Use the explicitly approved bounded active tool.",
    }, {"future_active"})
    assert isinstance(action, LLMAction)
    assert action.to_internal_action().tool == "future_active"


class ActiveProvider:
    def propose(self, target, observations):
        return LLMAction(
            ActionName.OBSERVE_TARGET,
            ObserveTargetArgs(
                target=target,
                tool="future_active",
                timeout_seconds=10,
                options={"max_requests": 101},
            ),
            "Propose one bounded active observation.",
        )


def test_policy_rejection_is_audited_and_handler_is_not_called(tmp_path) -> None:
    calls = []
    validator = _scope()
    registry = ToolRegistry()
    registry.register(_tool(lambda action: calls.append(action) or {"ok": True}))
    audit_path = tmp_path / "active-rejection.jsonl"
    audit = AuditLogger(audit_path)
    executor = SafeExecutor(registry, rate_limiter=RateLimiter(0))
    try:
        result = Agent(
            ActiveProvider(),
            validator,
            registry,
            executor,
            audit,
            active_policy=_policy(validator),
        ).run("https://example.com")
    finally:
        executor.close()
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    rejected = next(record for record in records if record["event"] == "action_rejected")
    assert result.status == "blocked"
    assert calls == []
    assert rejected["evidence"]["status"] == "rejected"
    assert rejected["evidence"]["reason"] == "request_budget_exceeded"


def test_executor_policy_preflight_prevents_handler_invocation() -> None:
    calls = []
    validator = _scope()
    registry = ToolRegistry()
    registry.register(_tool(lambda action: calls.append(action) or {"ok": True}))
    policy = _policy(validator)
    executor = SafeExecutor(
        registry,
        rate_limiter=RateLimiter(0),
        active_policy=policy,
        scope_validator=validator,
    )
    try:
        with pytest.raises(ActiveScanPolicyViolation) as failure:
            executor.execute(ObserveTarget(
                "https://example.com",
                tool="future_active",
                timeout_seconds=10,
                options={"max_requests": 101},
            ))
    finally:
        executor.close()
    assert failure.value.reason == "request_budget_exceeded"
    assert calls == []


def test_active_tool_capability_is_distinct_from_legacy_execution_mode() -> None:
    from bughunter.tools import default_registry

    registry = default_registry()
    assert registry.get("katana").capability is ToolCapability.ACTIVE
    assert registry.get("katana").execution_mode is ExecutionMode.PASSIVE
    assert registry.get("httpx").capability.value == "http_metadata"
    assert registry.get("subfinder").capability is ToolCapability.PASSIVE


def test_llm_catalog_exposes_capability_without_command_controls() -> None:
    from bughunter.tools import default_registry

    catalog = {entry["name"]: entry for entry in default_registry().catalog()}
    assert catalog["katana"]["capability"] == "active"
    assert catalog["httpx"]["capability"] == "http_metadata"
    option_fields = catalog["katana"]["input_schema"]["fields"]["options"]["properties"]
    assert "command" not in option_fields
    assert "shell" not in option_fields
