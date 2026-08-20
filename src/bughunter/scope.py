"""Authorization and scope policy enforced outside the LLM."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .actions import Action, Finish, ObserveTarget, validate_domain_syntax, validate_target_syntax
from .errors import ConfigurationError, ScopeViolation
from .tools import ExecutionMode, RiskLevel, SchemaValueType, ToolDefinition


def normalize_target(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ScopeViolation("target must be a non-empty string")
    raw = value.strip()
    parsed = urlsplit(raw if "://" in raw else f"https://{raw}")
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ScopeViolation("target must be an HTTP(S) host or URL")
    if parsed.username or parsed.password or parsed.fragment:
        raise ScopeViolation("target cannot contain credentials or fragments")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ScopeViolation("target has an invalid port") from exc
    hostname = parsed.hostname.rstrip(".").lower()
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    netloc = hostname if port is None else f"{hostname}:{port}"
    return urlunsplit((parsed.scheme, netloc, "", "", ""))


@dataclass(frozen=True)
class ScopePolicy:
    authorized: bool
    targets: frozenset[str]
    allowed_tools: frozenset[str]
    authorization_reference: str
    max_actions: int = 8
    max_timeout_seconds: float = 15.0
    max_risk_level: RiskLevel = RiskLevel.LOW
    allow_active_tools: bool = False
    approved_tools: frozenset[str] = frozenset()
    authorized_domains: frozenset[str] = frozenset()
    excluded_domains: frozenset[str] = frozenset()

    @classmethod
    def from_mapping(cls, data: object) -> "ScopePolicy":
        if not isinstance(data, dict):
            raise ConfigurationError("scope file must contain a JSON object")
        if data.get("authorized") is not True:
            raise ConfigurationError("scope file must explicitly set authorized to true")
        raw_targets = data.get("targets")
        raw_tools = data.get("allowed_tools")
        reference = data.get("authorization_reference")
        if not isinstance(raw_targets, list) or not raw_targets:
            raise ConfigurationError("scope.targets must be a non-empty list")
        if not isinstance(raw_tools, list) or not raw_tools:
            raise ConfigurationError("scope.allowed_tools must be a non-empty list")
        if not isinstance(reference, str) or not reference.strip():
            raise ConfigurationError("scope.authorization_reference is required")
        try:
            targets = frozenset(normalize_target(item) for item in raw_targets)
        except ScopeViolation as exc:
            raise ConfigurationError(str(exc)) from exc
        tools = frozenset(item.strip() for item in raw_tools if isinstance(item, str) and item.strip())
        if not tools:
            raise ConfigurationError("scope.allowed_tools must contain tool names")
        max_actions = data.get("max_actions", 8)
        max_timeout = data.get("max_timeout_seconds", 15.0)
        if isinstance(max_actions, bool) or not isinstance(max_actions, int) or not 1 <= max_actions <= 100:
            raise ConfigurationError("scope.max_actions must be an integer between 1 and 100")
        if isinstance(max_timeout, bool) or not isinstance(max_timeout, (int, float)) or not 0 < float(max_timeout) <= 60:
            raise ConfigurationError("scope.max_timeout_seconds must be between 0 and 60")
        raw_risk = data.get("max_risk_level", RiskLevel.LOW.value)
        try:
            max_risk_level = RiskLevel(raw_risk)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("scope.max_risk_level must be low, medium, high, or critical") from exc
        allow_active_tools = data.get("allow_active_tools", False)
        if not isinstance(allow_active_tools, bool):
            raise ConfigurationError("scope.allow_active_tools must be boolean")
        raw_approved_tools = data.get("approved_tools", [])
        if not isinstance(raw_approved_tools, list):
            raise ConfigurationError("scope.approved_tools must be a list")
        approved_tools = frozenset(
            item.strip() for item in raw_approved_tools if isinstance(item, str) and item.strip()
        )
        raw_authorized_domains = data.get("authorized_domains", [])
        raw_excluded_domains = data.get("excluded_domains", [])
        if not isinstance(raw_authorized_domains, list) or not isinstance(raw_excluded_domains, list):
            raise ConfigurationError("scope.authorized_domains and scope.excluded_domains must be lists")
        try:
            authorized_domains = frozenset(validate_domain_syntax(item) for item in raw_authorized_domains)
            excluded_domains = frozenset(validate_domain_syntax(item) for item in raw_excluded_domains)
        except Exception as exc:
            raise ConfigurationError("scope domain entries must be valid DNS names") from exc
        return cls(
            authorized=True,
            targets=targets,
            allowed_tools=tools,
            authorization_reference=reference.strip(),
            max_actions=max_actions,
            max_timeout_seconds=float(max_timeout),
            max_risk_level=max_risk_level,
            allow_active_tools=allow_active_tools,
            approved_tools=approved_tools,
            authorized_domains=authorized_domains,
            excluded_domains=excluded_domains,
        )


class ScopeValidator:
    def __init__(self, policy: ScopePolicy) -> None:
        self.policy = policy

    def validate_target(self, target: str) -> str:
        canonical = normalize_target(target)
        hostname = (urlsplit(canonical).hostname or "").rstrip(".").lower()
        if self._is_excluded(hostname):
            raise ScopeViolation(f"domain is excluded by the scope policy: {hostname}")
        if canonical not in self.policy.targets:
            raise ScopeViolation(f"target is not in the approved scope: {canonical}")
        return canonical

    def validate_run_target(self, target: str) -> str:
        if isinstance(target, str) and "://" not in target:
            return self.validate_domain(target)
        return self.validate_target(target)

    def validate_domain(self, domain: str) -> str:
        try:
            canonical = validate_domain_syntax(domain)
        except Exception as exc:
            raise ScopeViolation("subfinder target must be a valid root DNS domain") from exc
        if canonical in self.policy.excluded_domains or any(
            canonical.endswith(f".{excluded}") for excluded in self.policy.excluded_domains
        ):
            raise ScopeViolation(f"domain is excluded by the scope policy: {canonical}")
        authorized_domains = set(self.policy.authorized_domains)
        authorized_domains.update(
            urlsplit(target).hostname.rstrip(".").lower()
            for target in self.policy.targets
            if urlsplit(target).hostname
        )
        if canonical not in authorized_domains:
            raise ScopeViolation(f"domain is not explicitly authorized: {canonical}")
        return canonical

    def validate_action(self, action: Action, tool: ToolDefinition | None = None) -> None:
        if isinstance(action, Finish):
            return
        if not isinstance(action, ObserveTarget):
            raise ScopeViolation("unsupported action type")
        target_is_domain = action.tool == "subfinder" or (
            tool is not None
            and tool.input_schema.fields.get("target") is not None
            and tool.input_schema.fields["target"].value_type is SchemaValueType.DOMAIN
        )
        if target_is_domain:
            self.validate_domain(action.target)
        else:
            self.validate_target(action.target)
        if action.tool not in self.policy.allowed_tools:
            raise ScopeViolation(f"tool is not allowed by the scope policy: {action.tool}")
        if action.timeout_seconds > self.policy.max_timeout_seconds:
            raise ScopeViolation("action timeout exceeds the scope policy")
        if tool is None:
            return
        if tool.name != action.tool:
            raise ScopeViolation("tool metadata does not match the selected tool")
        if tool.risk_level.rank > self.policy.max_risk_level.rank:
            raise ScopeViolation(
                f"tool risk level is not allowed by the scope policy: {tool.risk_level.value}"
            )
        if tool.execution_mode is ExecutionMode.ACTIVE and not self.policy.allow_active_tools:
            raise ScopeViolation("active tools are not allowed by the scope policy")
        if tool.explicit_approval_required and tool.name not in self.policy.approved_tools:
            raise ScopeViolation(f"tool requires explicit approval: {tool.name}")

    def filter_tool_output(self, action: ObserveTarget, output: Mapping[str, Any]) -> dict[str, Any]:
        """Remove evidence that falls outside the input target or exclusions."""

        sanitized = dict(output)
        if action.tool in {"subfinder", "dnsx", "dig", "gau"}:
            root = validate_domain_syntax(action.target)
            if isinstance(sanitized.get("discovered_domains"), list):
                sanitized["discovered_domains"] = [
                    domain
                    for domain in sanitized["discovered_domains"]
                    if isinstance(domain, str) and self._domain_result_allowed(domain, root)
                ]
            if isinstance(sanitized.get("records"), list):
                sanitized["records"] = [
                    record
                    for record in sanitized["records"]
                    if isinstance(record, Mapping)
                    and isinstance(record.get("name"), str)
                    and self._domain_result_allowed(record["name"], root)
                ]
            if isinstance(sanitized.get("discovered_urls"), list):
                allow_subdomains = action.tool == "gau"
                sanitized["discovered_urls"] = [
                    url
                    for url in sanitized["discovered_urls"]
                    if isinstance(url, str) and self._url_result_allowed(url, root, allow_subdomains)
                ]
        elif action.tool == "httpx" and isinstance(sanitized.get("results"), list):
            approved_origin = normalize_target(action.target)
            sanitized["results"] = [
                result
                for result in sanitized["results"]
                if isinstance(result, Mapping)
                and isinstance(result.get("url"), str)
                and self._same_origin_result(result["url"], approved_origin)
            ]
        elif action.tool == "katana" and isinstance(sanitized.get("discovered_urls"), list):
            approved_origin = normalize_target(action.target)
            sanitized["discovered_urls"] = [
                url
                for url in sanitized["discovered_urls"]
                if isinstance(url, str) and self._same_origin_result(url, approved_origin)
            ]
        elif action.tool in {"ffuf"} and isinstance(sanitized.get("discovered_urls"), list):
            approved_origin = normalize_target(action.target)
            sanitized["discovered_urls"] = [
                url
                for url in sanitized["discovered_urls"]
                if isinstance(url, str) and self._same_origin_result(url, approved_origin)
            ]
        elif action.tool in {"nuclei", "dalfox"}:
            approved_origin = normalize_target(action.target)
            result_key = "findings"
            if isinstance(sanitized.get(result_key), list):
                filtered = []
                for finding in sanitized[result_key]:
                    if not isinstance(finding, Mapping):
                        continue
                    url_key = "matched_at" if action.tool == "nuclei" else "url"
                    url = finding.get(url_key)
                    if isinstance(url, str) and self._same_origin_result(url, approved_origin):
                        filtered.append(finding)
                sanitized[result_key] = filtered
        elif action.tool == "naabu" and isinstance(sanitized.get("ports"), list):
            target_host = (urlsplit(normalize_target(action.target)).hostname or "").rstrip(".").lower()
            sanitized["ports"] = [
                port
                for port in sanitized["ports"]
                if isinstance(port, Mapping)
                and isinstance(port.get("host"), str)
                and port["host"].rstrip(".").lower() == target_host
            ]
        for result_key in (
            "discovered_domains",
            "records",
            "discovered_urls",
            "results",
            "answers",
            "ports",
            "findings",
            "parameters",
        ):
            if result_key in sanitized and isinstance(sanitized[result_key], list):
                sanitized["count"] = len(sanitized[result_key])
                break
        return sanitized

    def _is_excluded(self, domain: str) -> bool:
        return domain in self.policy.excluded_domains or any(
            domain.endswith(f".{excluded}") for excluded in self.policy.excluded_domains
        )

    def _domain_result_allowed(self, domain: str, root: str) -> bool:
        try:
            canonical = validate_domain_syntax(domain)
        except Exception:
            return False
        return canonical == root or canonical.endswith(f".{root}") and not self._is_excluded(canonical)

    def _url_result_allowed(self, url: str, root: str, allow_subdomains: bool) -> bool:
        try:
            validate_target_syntax(url)
            hostname = (urlsplit(url).hostname or "").rstrip(".").lower()
        except Exception:
            return False
        if self._is_excluded(hostname):
            return False
        return hostname == root or allow_subdomains and hostname.endswith(f".{root}")

    @staticmethod
    def _same_origin_result(url: str, approved_origin: str) -> bool:
        try:
            candidate = normalize_target(url)
        except ScopeViolation:
            return False
        return candidate == approved_origin


def load_scope(path: Path) -> ScopePolicy:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigurationError(f"cannot read scope file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"scope file is not valid JSON: {path}") from exc
    return ScopePolicy.from_mapping(data)
