"""Typed actions that can cross the LLM-to-executor boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import ipaddress
import math
import re
from collections.abc import Collection
from typing import Any, TypeAlias
from urllib.parse import urlsplit

from .errors import ActionValidationError


@dataclass(frozen=True)
class ObserveTarget:
    target: str
    tool: str = "target_metadata"
    timeout_seconds: float = 10.0
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        return "observe_target"


@dataclass(frozen=True)
class Finish:
    summary: str

    @property
    def kind(self) -> str:
        return "finish"


Action: TypeAlias = ObserveTarget | Finish


class ActionName(str, Enum):
    OBSERVE_TARGET = "observe_target"
    FINISH = "finish"


_DOMAIN_TOOLS = frozenset({"subfinder", "dnsx", "dig", "gau"})
_URL_TOOLS = frozenset({
    "target_metadata",
    "httpx",
    "katana",
    "naabu",
    "nuclei",
    "arjun",
    "ffuf",
    "dalfox",
})


@dataclass(frozen=True)
class ObserveTargetArgs:
    target: str
    tool: str
    timeout_seconds: float
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FinishArgs:
    pass


@dataclass(frozen=True)
class LLMAction:
    action: ActionName
    args: ObserveTargetArgs | FinishArgs
    rationale: str

    def to_internal_action(self) -> Action:
        if self.action is ActionName.OBSERVE_TARGET:
            if not isinstance(self.args, ObserveTargetArgs):
                raise ActionValidationError("observe_target requires observe_target args")
            return ObserveTarget(
                target=self.args.target,
                tool=self.args.tool,
                timeout_seconds=self.args.timeout_seconds,
                options=dict(self.args.options),
            )
        if not isinstance(self.args, FinishArgs):
            raise ActionValidationError("finish requires empty args")
        return Finish(summary=self.rationale)


def action_to_dict(action: Action) -> dict[str, Any]:
    data = asdict(action)
    data["kind"] = action.kind
    return data


def llm_action_to_dict(action: LLMAction) -> dict[str, Any]:
    if isinstance(action.args, ObserveTargetArgs):
        args = asdict(action.args)
    else:
        args = {}
    return {"action": action.action.value, "args": args, "rationale": action.rationale}


def _strict_keys(data: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ActionValidationError(f"unknown action fields: {sorted(unknown)}")


def validate_target_syntax(target: str) -> None:
    if any(ord(character) < 0x20 for character in target):
        raise ActionValidationError("observe_target.args.target contains control characters")
    parsed = urlsplit(target)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ActionValidationError("observe_target.args.target must be an HTTP(S) URL")
    if parsed.username or parsed.password or parsed.fragment:
        raise ActionValidationError("observe_target.args.target cannot contain credentials or fragments")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ActionValidationError("observe_target.args.target has an invalid port") from exc
    if port is not None and not 1 <= port <= 65535:
        raise ActionValidationError("observe_target.args.target has an invalid port")
    hostname = parsed.hostname.rstrip(".")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        label = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
        if not re.fullmatch(rf"{label}(?:\.{label})*", hostname):
            raise ActionValidationError("observe_target.args.target has an invalid hostname")


def validate_domain_syntax(domain: str) -> str:
    if not isinstance(domain, str) or not domain.strip():
        raise ActionValidationError("domain must be a non-empty string")
    raw = domain.strip().lower().rstrip(".")
    if any(ord(character) < 0x21 for character in raw):
        raise ActionValidationError("domain contains whitespace or control characters")
    if "://" in raw or any(character in raw for character in "/:@?#"):
        raise ActionValidationError("domain must not be a URL, IP address, or host with a port")
    try:
        ipaddress.ip_address(raw)
    except ValueError:
        pass
    else:
        raise ActionValidationError("domain must be a DNS name, not an IP address")
    label = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    if "." not in raw or not re.fullmatch(rf"{label}(?:\.{label})+", raw):
        raise ActionValidationError("domain must be a valid fully qualified DNS name")
    return raw


def parse_action(data: Any, registered_tools: Collection[str]) -> LLMAction:
    """Parse the strict JSON envelope returned by the LLM."""

    if not isinstance(data, dict):
        raise ActionValidationError("LLM action must be a JSON object")
    registered_tool_names = frozenset(registered_tools)
    _strict_keys(data, {"action", "args", "rationale"})
    raw_action = data.get("action")
    if not isinstance(raw_action, str):
        raise ActionValidationError("action must be a string")
    try:
        action_name = ActionName(raw_action)
    except ValueError as exc:
        raise ActionValidationError(f"unknown action: {raw_action}") from exc
    args = data.get("args")
    rationale = data.get("rationale")
    if not isinstance(args, dict):
        raise ActionValidationError("args must be an object")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ActionValidationError("rationale must be a non-empty string")
    if action_name is ActionName.OBSERVE_TARGET:
        _strict_keys(args, {"target", "tool", "timeout_seconds", "options"})
        target = args.get("target")
        tool = args.get("tool")
        timeout = args.get("timeout_seconds")
        options = args.get("options", {})
        if not isinstance(target, str) or not target.strip():
            raise ActionValidationError("observe_target.args.target must be a non-empty string")
        if not isinstance(tool, str) or not tool.strip():
            raise ActionValidationError("observe_target.args.tool must be a non-empty string")
        if tool not in registered_tool_names:
            raise ActionValidationError(f"tool is not registered: {tool}")
        if not isinstance(options, dict):
            raise ActionValidationError("observe_target.args.options must be an object")
        if tool == "subfinder":
            _strict_keys(options, {"recursive", "all_sources"})
            for option_name in ("recursive", "all_sources"):
                if option_name in options and not isinstance(options[option_name], bool):
                    raise ActionValidationError(f"observe_target.args.options.{option_name} must be boolean")
        elif tool == "httpx":
            _strict_keys(options, {"status_code", "title", "tech_detect", "follow_redirects"})
            for option_name in ("status_code", "title", "tech_detect", "follow_redirects"):
                if option_name in options and not isinstance(options[option_name], bool):
                    raise ActionValidationError(f"observe_target.args.options.{option_name} must be boolean")
        elif tool == "dnsx":
            _strict_keys(options, {"record_types"})
            if "record_types" in options:
                record_types = options["record_types"]
                if not isinstance(record_types, list) or not record_types:
                    raise ActionValidationError("observe_target.args.options.record_types must be a non-empty array")
                if any(not isinstance(record_type, str) for record_type in record_types):
                    raise ActionValidationError("observe_target.args.options.record_types must contain strings")
                if any(record_type not in {"A", "AAAA", "CNAME", "MX", "TXT"} for record_type in record_types):
                    raise ActionValidationError("observe_target.args.options.record_types contains an unsupported type")
        elif tool == "dig":
            _strict_keys(options, {"record_type"})
            record_type = options.get("record_type", "A")
            if not isinstance(record_type, str):
                raise ActionValidationError("observe_target.args.options.record_type must be a string")
            if record_type not in {"A", "AAAA", "CNAME", "MX", "NS", "TXT"}:
                raise ActionValidationError("observe_target.args.options.record_type is unsupported")
        elif tool == "katana":
            _strict_keys(options, {"depth", "js_crawl"})
            depth = options.get("depth", 1)
            if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= 3:
                raise ActionValidationError("observe_target.args.options.depth must be an integer from 1 to 3")
            if "js_crawl" in options and not isinstance(options["js_crawl"], bool):
                raise ActionValidationError("observe_target.args.options.js_crawl must be boolean")
        elif tool == "gau":
            _strict_keys(options, {"subs"})
            if "subs" in options and not isinstance(options["subs"], bool):
                raise ActionValidationError("observe_target.args.options.subs must be boolean")
        elif tool == "naabu":
            _strict_keys(options, {"top_ports", "max_requests", "max_concurrency", "rate_limit_seconds"})
            if options.get("top_ports", "100") not in {"100", "1000"}:
                raise ActionValidationError("observe_target.args.options.top_ports is unsupported")
            _validate_active_budget_options(options)
        elif tool == "nuclei":
            _strict_keys(options, {"template_category", "max_findings", "max_requests", "max_concurrency", "rate_limit_seconds"})
            if options.get("template_category", "informational") not in {
                "exposure", "misconfiguration", "informational", "technology",
            }:
                raise ActionValidationError("observe_target.args.options.template_category is unsupported")
            _validate_active_budget_options(options, allow_max_findings=True)
        elif tool == "arjun":
            _strict_keys(options, {"method", "threads", "max_requests", "rate_limit_seconds"})
            if options.get("method", "GET") not in {"GET", "POST"}:
                raise ActionValidationError("observe_target.args.options.method is unsupported")
            _validate_integer_option(options, "threads", 1, 4)
            _validate_active_budget_options(options, allow_max_concurrency=False)
        elif tool == "ffuf":
            _strict_keys(options, {"max_requests", "max_concurrency", "max_discovered_urls", "rate_limit_seconds"})
            _validate_active_budget_options(options, allow_discovered_urls=True)
        elif tool == "dalfox":
            _strict_keys(options, {"max_findings", "max_requests", "max_concurrency", "rate_limit_seconds"})
            _validate_active_budget_options(options, allow_max_findings=True)
        else:
            if options:
                raise ActionValidationError(f"tool does not accept options: {tool}")
        if tool in _DOMAIN_TOOLS:
            validate_domain_syntax(target)
        elif tool in _URL_TOOLS or tool not in _DOMAIN_TOOLS:
            validate_target_syntax(target)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ActionValidationError("observe_target.args.timeout_seconds must be numeric")
        if not math.isfinite(float(timeout)) or not 0 < float(timeout) <= 60:
            raise ActionValidationError("observe_target.args.timeout_seconds must be between 0 and 60")
        return LLMAction(
            action=action_name,
            args=ObserveTargetArgs(
                target=target,
                tool=tool,
                timeout_seconds=float(timeout),
                options=dict(options),
            ),
            rationale=rationale.strip(),
        )
    _strict_keys(args, set())
    return LLMAction(action=action_name, args=FinishArgs(), rationale=rationale.strip())


parse_llm_action = parse_action


def _validate_integer_option(options: dict[str, Any], name: str, minimum: int, maximum: int) -> None:
    if name not in options:
        return
    value = options[name]
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ActionValidationError(
            f"observe_target.args.options.{name} must be an integer from {minimum} to {maximum}"
        )


def _validate_active_budget_options(
    options: dict[str, Any],
    *,
    allow_max_findings: bool = False,
    allow_max_concurrency: bool = True,
    allow_discovered_urls: bool = False,
) -> None:
    _validate_integer_option(options, "max_requests", 1, 100)
    if allow_max_concurrency:
        _validate_integer_option(options, "max_concurrency", 1, 4)
    if allow_max_findings:
        _validate_integer_option(options, "max_findings", 1, 100)
    if allow_discovered_urls:
        _validate_integer_option(options, "max_discovered_urls", 1, 100)
    if "rate_limit_seconds" in options:
        value = options["rate_limit_seconds"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.1 <= float(value) <= 60:
            raise ActionValidationError(
                "observe_target.args.options.rate_limit_seconds must be between 0.1 and 60"
            )
