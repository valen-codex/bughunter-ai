"""Reusable safety policy for future active reconnaissance tools."""

from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import math
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .actions import ObserveTarget, validate_domain_syntax, validate_target_syntax
from .errors import ActiveScanPolicyViolation, BugHunterError, ScopeViolation
from .tools import ExecutionMode, ToolCapability, ToolDefinition


_FORBIDDEN_OPTION_NAMES = frozenset({
    "args",
    "command",
    "cmd",
    "executable",
    "flags",
    "headers",
    "output",
    "output_path",
    "path",
    "proxy",
    "shell",
})
_SHELL_METACHARACTERS = frozenset(";&|$><`\n\r")
_INTERNAL_HOST_SUFFIXES = (".internal", ".localhost", ".local", ".lan")


@dataclass(frozen=True)
class ActiveScanRequest:
    """Structured execution request used by active-tool policy checks."""

    target: str
    tool: str
    timeout_seconds: float
    max_requests: int = 1
    max_concurrency: int = 1
    max_discovered_urls: int = 0
    depth: int = 1
    rate_limit_seconds: float | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActiveScanPolicy:
    """Bounded policy that must approve an active-tool request before execution."""

    authorized_targets: frozenset[str] = frozenset()
    authorized_domains: frozenset[str] = frozenset()
    allowed_tools: frozenset[str] = frozenset()
    excluded_domains: frozenset[str] = frozenset()
    excluded_targets: frozenset[str] = frozenset()
    max_timeout_seconds: float = 15.0
    max_requests: int = 100
    max_concurrency: int = 1
    max_discovered_urls: int = 1000
    max_depth: int = 3
    rate_limit_seconds: float | None = 1.0
    allowed_protocols: frozenset[str] = frozenset({"http", "https"})
    allow_private_targets: bool = False

    def __post_init__(self) -> None:
        if not self.allowed_protocols:
            raise ValueError("allowed_protocols must not be empty")
        protocols = frozenset(protocol.lower() for protocol in self.allowed_protocols)
        if not protocols.issubset({"http", "https"}):
            raise ValueError("allowed_protocols may only contain http and https")
        object.__setattr__(self, "allowed_protocols", protocols)
        if isinstance(self.max_timeout_seconds, bool) or not isinstance(self.max_timeout_seconds, (int, float)):
            raise ValueError("max_timeout_seconds must be numeric")
        if not math.isfinite(float(self.max_timeout_seconds)) or self.max_timeout_seconds <= 0:
            raise ValueError("max_timeout_seconds must be positive")
        for name in ("max_requests", "max_concurrency", "max_discovered_urls", "max_depth"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.rate_limit_seconds is not None:
            if isinstance(self.rate_limit_seconds, bool) or not isinstance(self.rate_limit_seconds, (int, float)):
                raise ValueError("rate_limit_seconds must be numeric or None")
            if not math.isfinite(float(self.rate_limit_seconds)) or self.rate_limit_seconds < 0:
                raise ValueError("rate_limit_seconds must be non-negative")
        if not isinstance(self.allow_private_targets, bool):
            raise ValueError("allow_private_targets must be boolean")
        object.__setattr__(self, "authorized_targets", frozenset(self.authorized_targets))
        object.__setattr__(self, "authorized_domains", frozenset(
            _normalize_domain(value) for value in self.authorized_domains
        ))
        object.__setattr__(self, "allowed_tools", frozenset(self.allowed_tools))
        object.__setattr__(self, "excluded_domains", frozenset(
            _normalize_domain(value) for value in self.excluded_domains
        ))
        object.__setattr__(self, "excluded_targets", frozenset(self.excluded_targets))

    @classmethod
    def from_scope(
        cls,
        scope_validator: Any,
        **overrides: Any,
    ) -> "ActiveScanPolicy":
        """Create an active policy from the existing scope without duplicating it."""

        scope = scope_validator.policy
        authorized_domains = set(scope.authorized_domains)
        for target in scope.targets:
            parsed = urlsplit(target)
            if parsed.hostname:
                authorized_domains.add(parsed.hostname)
        values: dict[str, Any] = {
            "authorized_targets": frozenset(scope.targets),
            "authorized_domains": frozenset(authorized_domains),
            "allowed_tools": frozenset(scope.allowed_tools),
            "excluded_domains": frozenset(scope.excluded_domains),
        }
        values.update(overrides)
        return cls(**values)

    def metadata(self) -> dict[str, Any]:
        return {
            "max_timeout_seconds": float(self.max_timeout_seconds),
            "max_requests": int(self.max_requests),
            "max_concurrency": int(self.max_concurrency),
            "max_discovered_urls": int(self.max_discovered_urls),
            "max_depth": int(self.max_depth),
            "rate_limit_seconds": self.rate_limit_seconds,
            "allowed_protocols": sorted(self.allowed_protocols),
            "allow_private_targets": self.allow_private_targets,
            "allowed_tools": sorted(self.allowed_tools),
            "excluded_domains": sorted(self.excluded_domains),
            "excluded_targets": sorted(self.excluded_targets),
        }

    def validate_action(
        self,
        action: ObserveTarget,
        tool: ToolDefinition,
        scope_validator: Any | None = None,
    ) -> None:
        """Validate an action and its bounded options before any handler runs."""

        options = dict(action.options or {})
        request = ActiveScanRequest(
            target=action.target,
            tool=action.tool,
            timeout_seconds=action.timeout_seconds,
            max_requests=options.get("max_requests", 1),
            max_concurrency=options.get(
                "max_concurrency",
                options.get("threads", tool.concurrency.max_in_flight),
            ),
            max_discovered_urls=options.get("max_discovered_urls", 0),
            depth=options.get("depth", 1),
            rate_limit_seconds=options.get("rate_limit_seconds"),
            options=options,
        )
        self.validate_request(request, tool, scope_validator)

    def validate_request(
        self,
        request: ActiveScanRequest,
        tool: ToolDefinition | None = None,
        scope_validator: Any | None = None,
    ) -> None:
        tool_name = request.tool
        if tool_name not in self.allowed_tools:
            self._reject("tool_not_allowed", request, "tool is not allowed by the active scan policy")
        if tool is not None and tool.name != tool_name:
            self._reject("tool_mismatch", request, "request tool does not match the registered tool")
        if tool is not None and not tool.capability.is_active and tool.execution_mode is not ExecutionMode.ACTIVE:
            self._reject("active_capability_required", request, "active policy requires an active-capable tool")

        self._validate_options(request)
        host, is_url = self._validate_target(request)
        explicitly_authorized = self._is_explicitly_authorized(request.target, host, is_url, scope_validator)
        if self._is_excluded(host, request.target):
            self._reject("target_excluded", request, "target is excluded by the active scan policy")
        if _is_private_or_internal(host) and not (explicitly_authorized or self.allow_private_targets):
            self._reject("private_target_rejected", request, "private, internal, or link-local targets require explicit authorization")

        if scope_validator is not None:
            try:
                scope_validator.validate_action(
                    ObserveTarget(
                        target=request.target,
                        tool=request.tool,
                        timeout_seconds=float(request.timeout_seconds),
                        options=dict(request.options),
                    ),
                    tool,
                )
            except ScopeViolation as exc:
                self._reject(_scope_reason(str(exc)), request, str(exc))
        elif not explicitly_authorized:
            self._reject("target_not_authorized", request, "target is not explicitly authorized")

        self._validate_number(request.timeout_seconds, "timeout_seconds", request, positive=True)
        if float(request.timeout_seconds) > float(self.max_timeout_seconds):
            self._reject("timeout_budget_exceeded", request, "requested timeout exceeds active scan policy")
        if tool is not None and float(request.timeout_seconds) > tool.timeout_seconds:
            self._reject("timeout_budget_exceeded", request, "requested timeout exceeds tool timeout")
        self._validate_budget_number(request.max_requests, "max_requests", request, minimum=1)
        self._validate_budget_number(request.max_concurrency, "max_concurrency", request, minimum=1)
        self._validate_budget_number(request.max_discovered_urls, "max_discovered_urls", request, minimum=0)
        self._validate_budget_number(request.depth, "depth", request, minimum=1)
        if request.max_requests > self.max_requests:
            self._reject("request_budget_exceeded", request, "request budget exceeds active scan policy")
        configured_concurrency = tool.concurrency.max_in_flight if tool is not None else 1
        if max(request.max_concurrency, configured_concurrency) > self.max_concurrency:
            self._reject("concurrency_budget_exceeded", request, "concurrency exceeds active scan policy")
        if request.max_discovered_urls > self.max_discovered_urls:
            self._reject("discovered_url_budget_exceeded", request, "discovered URL budget exceeds active scan policy")
        if request.depth > self.max_depth:
            self._reject("depth_budget_exceeded", request, "depth exceeds active scan policy")
        if request.rate_limit_seconds is not None:
            self._validate_number(request.rate_limit_seconds, "rate_limit_seconds", request, positive=False)
            if self.rate_limit_seconds is not None and request.rate_limit_seconds < self.rate_limit_seconds:
                self._reject("rate_limit_exceeded", request, "requested rate is faster than the active scan policy")

    def validate_result_count(self, count: int, request: ActiveScanRequest) -> None:
        """Enforce the result budget when a future active tool returns URLs."""

        self._validate_budget_number(count, "result_count", request, minimum=0)
        if count > self.max_discovered_urls:
            self._reject("discovered_url_budget_exceeded", request, "result count exceeds active scan policy")

    def _validate_options(self, request: ActiveScanRequest) -> None:
        if not isinstance(request.options, Mapping):
            self._reject("invalid_options", request, "active options must be an object")
        for key, value in request.options.items():
            normalized_key = str(key).lower()
            if normalized_key in _FORBIDDEN_OPTION_NAMES:
                reason = "arbitrary_command_rejected" if normalized_key in {"args", "command", "cmd", "executable", "shell"} else "unsupported_option"
                self._reject(reason, request, f"unsupported active option: {key}")
            if _contains_shell_metacharacters(value):
                self._reject("shell_metacharacter_rejected", request, "shell metacharacters are not accepted")

    def _validate_target(self, request: ActiveScanRequest) -> tuple[str, bool]:
        target = request.target.strip() if isinstance(request.target, str) else ""
        if not target:
            self._reject("invalid_target", request, "target must be a non-empty string")
        if "://" in target:
            parts = urlsplit(target)
            if parts.scheme.lower() not in self.allowed_protocols:
                self._reject("unsupported_protocol", request, "target protocol is not allowed")
            try:
                validate_target_syntax(target)
            except BugHunterError as exc:
                self._reject("invalid_target", request, str(exc))
            if not parts.hostname:
                self._reject("invalid_target", request, "target hostname is missing")
            return parts.hostname.lower().rstrip("."), True
        try:
            validate_domain_syntax(target)
        except BugHunterError as exc:
            self._reject("invalid_target", request, str(exc))
        return _normalize_domain(target), False

    def _is_explicitly_authorized(
        self,
        target: str,
        host: str,
        is_url: bool,
        scope_validator: Any | None,
    ) -> bool:
        authorized_targets = set(self.authorized_targets)
        authorized_domains = set(self.authorized_domains)
        if scope_validator is not None:
            scope = scope_validator.policy
            authorized_targets.update(scope.targets)
            authorized_domains.update(_normalize_domain(value) for value in scope.authorized_domains)
        if is_url:
            normalized_target = _normalize_url(target)
            return normalized_target in {_normalize_url(value) for value in authorized_targets}
        return host in authorized_domains

    def _is_excluded(self, host: str, target: str) -> bool:
        normalized_target = _normalize_url(target) if "://" in target else _normalize_domain(target)
        if normalized_target in {_normalize_url(value) if "://" in value else _normalize_domain(value) for value in self.excluded_targets}:
            return True
        return any(host == excluded or host.endswith("." + excluded) for excluded in self.excluded_domains)

    def _validate_number(self, value: Any, name: str, request: ActiveScanRequest, *, positive: bool) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            self._reject("invalid_budget", request, f"{name} must be numeric")
        if positive and float(value) <= 0:
            self._reject("invalid_budget", request, f"{name} must be positive")
        if not positive and float(value) < 0:
            self._reject("invalid_rate_limit", request, f"{name} must be non-negative")

    def _validate_budget_number(self, value: Any, name: str, request: ActiveScanRequest, *, minimum: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            self._reject("invalid_budget", request, f"{name} must be an integer >= {minimum}")

    def _reject(self, reason: str, request: ActiveScanRequest, message: str) -> None:
        raise ActiveScanPolicyViolation(
            reason,
            message,
            tool=request.tool,
            target=request.target,
            policy=self.metadata(),
        )


def _normalize_domain(value: str) -> str:
    return value.strip().lower().rstrip(".")


def _normalize_url(value: str) -> str:
    parts = urlsplit(value.strip())
    host = (parts.hostname or "").lower().rstrip(".")
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = host if port is None else f"{host}:{port}"
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), netloc, path, parts.query, ""))


def _is_private_or_internal(host: str) -> bool:
    normalized = host.lower().rstrip(".")
    if normalized == "localhost" or normalized.endswith(_INTERNAL_HOST_SUFFIXES):
        return True
    try:
        address = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return bool(
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_unspecified
        or address.is_reserved
        or address.is_multicast
    )


def _contains_shell_metacharacters(value: Any) -> bool:
    if isinstance(value, str):
        return any(character in value for character in _SHELL_METACHARACTERS)
    if isinstance(value, Mapping):
        return any(_contains_shell_metacharacters(key) or _contains_shell_metacharacters(item) for key, item in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_shell_metacharacters(item) for item in value)
    return False


def _scope_reason(message: str) -> str:
    lowered = message.lower()
    if "excluded" in lowered:
        return "target_excluded"
    if "tool is not allowed" in lowered:
        return "tool_not_allowed"
    if "timeout" in lowered:
        return "timeout_budget_exceeded"
    if "risk level" in lowered:
        return "risk_policy_rejected"
    if "active tools" in lowered:
        return "active_tool_not_authorized"
    if "approval" in lowered:
        return "explicit_approval_required"
    return "target_not_authorized"
