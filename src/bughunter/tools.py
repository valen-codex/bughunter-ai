"""Typed, explicit tool registry. No arbitrary shell execution exists here."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields as dataclass_fields
from enum import Enum
import json
import math
import re
import subprocess
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

from .actions import Action, ObserveTarget, validate_domain_syntax, validate_target_syntax
from .errors import ActionValidationError, ToolExecutionError

ToolHandler = Callable[[Action], Mapping[str, Any]]


class SchemaValueType(str, Enum):
    HTTP_URL = "http_url"
    DOMAIN = "domain"
    TOOL_NAME = "tool_name"
    TIMEOUT_SECONDS = "timeout_seconds"
    STRING = "string"
    BOOLEAN = "boolean"
    INTEGER = "integer"
    NUMBER = "number"
    OBJECT = "object"
    ARRAY = "array"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return list(type(self)).index(self)


class ExecutionMode(str, Enum):
    PASSIVE = "passive"
    ACTIVE = "active"


class ToolCapability(str, Enum):
    PASSIVE = "passive"
    HTTP_METADATA = "http_metadata"
    ACTIVE = "active"
    ACTIVE_NETWORK_RECON = "active_network_recon"
    ACTIVE_SECURITY_SCAN = "active_security_scan"
    ACTIVE_HTTP_RECON = "active_http_recon"
    ACTIVE_CONTENT_DISCOVERY = "active_content_discovery"
    ACTIVE_XSS_ANALYSIS = "active_xss_analysis"

    @property
    def is_active(self) -> bool:
        return self not in {ToolCapability.PASSIVE, ToolCapability.HTTP_METADATA}


class ConcurrencyMode(str, Enum):
    SERIAL = "serial"
    PARALLEL = "parallel"


@dataclass(frozen=True)
class SchemaField:
    value_type: SchemaValueType
    required: bool = True
    minimum: float | None = None
    maximum: float | None = None
    object_fields: Mapping[str, "SchemaField"] | None = None
    allow_extra_object_fields: bool = False
    allowed_values: frozenset[Any] | None = None
    item_field: "SchemaField" | None = None

    def __post_init__(self) -> None:
        if self.object_fields is not None:
            object.__setattr__(self, "object_fields", MappingProxyType(dict(self.object_fields)))
        if self.allowed_values is not None:
            object.__setattr__(self, "allowed_values", frozenset(self.allowed_values))

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "type": self.value_type.value,
            "required": self.required,
        }
        if self.minimum is not None:
            result["minimum"] = self.minimum
        if self.maximum is not None:
            result["maximum"] = self.maximum
        if self.object_fields is not None:
            result["properties"] = {
                name: field.to_dict() for name, field in self.object_fields.items()
            }
            result["allow_extra_fields"] = self.allow_extra_object_fields
        if self.allowed_values is not None:
            result["allowed_values"] = sorted(self.allowed_values)
        if self.item_field is not None:
            result["items"] = self.item_field.to_dict()
        return result


@dataclass(frozen=True)
class ToolInputSchema:
    action_kind: str
    fields: Mapping[str, SchemaField]
    allow_extra_fields: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action_kind,
            "fields": {name: field.to_dict() for name, field in self.fields.items()},
            "allow_extra_fields": self.allow_extra_fields,
        }

    def validate(self, action: Action) -> None:
        if getattr(action, "kind", None) != self.action_kind:
            raise ToolExecutionError(f"tool requires {self.action_kind} action")
        values = {item.name: getattr(action, item.name) for item in dataclass_fields(action)}
        unknown = set(values) - set(self.fields)
        if unknown and not self.allow_extra_fields:
            raise ToolExecutionError(f"tool input contains unknown fields: {sorted(unknown)}")
        for name, field_definition in self.fields.items():
            if name not in values:
                if field_definition.required:
                    raise ToolExecutionError(f"tool input is missing required field: {name}")
                continue
            _validate_field_value(name, field_definition, values[name])


@dataclass(frozen=True)
class ToolOutputSchema:
    fields: Mapping[str, SchemaField] = field(default_factory=dict)
    allow_extra_fields: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "fields": {name: field.to_dict() for name, field in self.fields.items()},
            "allow_extra_fields": self.allow_extra_fields,
        }

    def validate(self, output: Mapping[str, Any]) -> None:
        if not isinstance(output, Mapping):
            raise ToolExecutionError("tool output must be an object")
        unknown = set(output) - set(self.fields)
        if unknown and not self.allow_extra_fields:
            raise ToolExecutionError(f"tool output contains unknown fields: {sorted(unknown)}")
        for name, field_definition in self.fields.items():
            if name not in output:
                if field_definition.required:
                    raise ToolExecutionError(f"tool output is missing required field: {name}")
                continue
            _validate_field_value(name, field_definition, output[name])


@dataclass(frozen=True)
class ConcurrencyPolicy:
    mode: ConcurrencyMode = ConcurrencyMode.SERIAL
    max_in_flight: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.mode, ConcurrencyMode):
            raise ValueError("concurrency mode must be a ConcurrencyMode")
        if isinstance(self.max_in_flight, bool) or not isinstance(self.max_in_flight, int) or self.max_in_flight < 1:
            raise ValueError("concurrency max_in_flight must be a positive integer")
        if self.mode is ConcurrencyMode.SERIAL and self.max_in_flight != 1:
            raise ValueError("serial tools must have max_in_flight=1")

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode.value, "max_in_flight": self.max_in_flight}


@dataclass(frozen=True)
class RateLimitPolicy:
    minimum_interval_seconds: float = 0.5

    def __post_init__(self) -> None:
        if isinstance(self.minimum_interval_seconds, bool) or not isinstance(self.minimum_interval_seconds, (int, float)):
            raise ValueError("rate limit interval must be numeric")
        if not math.isfinite(float(self.minimum_interval_seconds)) or self.minimum_interval_seconds < 0:
            raise ValueError("rate limit interval must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {"minimum_interval_seconds": float(self.minimum_interval_seconds)}


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    handler: ToolHandler
    max_timeout_seconds: float = 15.0
    category: str = "assessment"
    input_schema: ToolInputSchema = field(default_factory=lambda: ToolInputSchema(
        action_kind="observe_target",
        fields={
            "target": SchemaField(SchemaValueType.HTTP_URL),
            "tool": SchemaField(SchemaValueType.TOOL_NAME),
            "timeout_seconds": SchemaField(SchemaValueType.TIMEOUT_SECONDS, minimum=0.001, maximum=60.0),
            "options": SchemaField(SchemaValueType.OBJECT, required=False),
        },
    ))
    output_schema: ToolOutputSchema = field(default_factory=ToolOutputSchema)
    risk_level: RiskLevel = RiskLevel.LOW
    execution_mode: ExecutionMode = ExecutionMode.PASSIVE
    capability: ToolCapability = ToolCapability.PASSIVE
    concurrency: ConcurrencyPolicy = field(default_factory=ConcurrencyPolicy)
    rate_limit: RateLimitPolicy = field(default_factory=RateLimitPolicy)
    explicit_approval_required: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("tool name must be a non-empty string")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("tool description must be a non-empty string")
        if not callable(self.handler):
            raise ValueError("tool handler must be callable")
        if isinstance(self.max_timeout_seconds, bool) or not isinstance(self.max_timeout_seconds, (int, float)):
            raise ValueError("tool timeout must be numeric")
        if not math.isfinite(float(self.max_timeout_seconds)) or not 0 < self.max_timeout_seconds <= 60:
            raise ValueError("tool timeout must be between 0 and 60 seconds")
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("tool category must be a non-empty string")
        if not isinstance(self.input_schema, ToolInputSchema):
            raise ValueError("tool input_schema must be a ToolInputSchema")
        if not isinstance(self.output_schema, ToolOutputSchema):
            raise ValueError("tool output_schema must be a ToolOutputSchema")
        if not isinstance(self.risk_level, RiskLevel):
            raise ValueError("tool risk_level must be a RiskLevel")
        if not isinstance(self.execution_mode, ExecutionMode):
            raise ValueError("tool execution_mode must be an ExecutionMode")
        if not isinstance(self.capability, ToolCapability):
            raise ValueError("tool capability must be a ToolCapability")
        if not isinstance(self.concurrency, ConcurrencyPolicy):
            raise ValueError("tool concurrency must be a ConcurrencyPolicy")
        if not isinstance(self.rate_limit, RateLimitPolicy):
            raise ValueError("tool rate_limit must be a RateLimitPolicy")
        if not isinstance(self.explicit_approval_required, bool):
            raise ValueError("tool explicit_approval_required must be boolean")

    @property
    def timeout_seconds(self) -> float:
        return float(self.max_timeout_seconds)

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "input_schema": self.input_schema.to_dict(),
            "output_schema": self.output_schema.to_dict(),
            "risk_level": self.risk_level.value,
            "execution_mode": self.execution_mode.value,
            "capability": self.capability.value,
            "timeout_seconds": self.timeout_seconds,
            "concurrency": self.concurrency.to_dict(),
            "rate_limit": self.rate_limit.to_dict(),
            "explicit_approval_required": self.explicit_approval_required,
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolExecutionError(f"tool is not registered: {name}") from exc

    def validate_action(self, action: Action) -> ToolDefinition:
        if not isinstance(action, ObserveTarget):
            raise ToolExecutionError("only observe_target actions can select a tool")
        tool = self.get(action.tool)
        tool.input_schema.validate(action)
        if action.timeout_seconds > tool.timeout_seconds:
            raise ToolExecutionError("action timeout exceeds the tool metadata limit")
        return tool

    def names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def catalog(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            tool.metadata()
            for tool in sorted(self._tools.values(), key=lambda item: item.name)
        )


def _validate_field_value(name: str, field_definition: SchemaField, value: Any) -> None:
    value_type = field_definition.value_type
    if value_type is SchemaValueType.HTTP_URL:
        if not isinstance(value, str) or not value.strip():
            raise ToolExecutionError(f"tool input field {name} must be a non-empty HTTP(S) URL")
        try:
            validate_target_syntax(value)
        except ActionValidationError as exc:
            raise ToolExecutionError(f"tool input field {name} is invalid: {exc}") from exc
    elif value_type is SchemaValueType.DOMAIN:
        if not isinstance(value, str) or not value.strip():
            raise ToolExecutionError(f"tool input field {name} must be a non-empty domain")
        try:
            validate_domain_syntax(value)
        except ActionValidationError as exc:
            raise ToolExecutionError(f"tool input field {name} is invalid: {exc}") from exc
    elif value_type is SchemaValueType.TOOL_NAME:
        if not isinstance(value, str) or not value.strip():
            raise ToolExecutionError(f"tool input field {name} must be a non-empty tool name")
    elif value_type is SchemaValueType.TIMEOUT_SECONDS:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ToolExecutionError(f"tool input field {name} must be a finite number")
    elif value_type is SchemaValueType.STRING:
        if not isinstance(value, str):
            raise ToolExecutionError(f"tool input field {name} must be a string")
    elif value_type is SchemaValueType.BOOLEAN:
        if not isinstance(value, bool):
            raise ToolExecutionError(f"tool field {name} must be a boolean")
    elif value_type is SchemaValueType.INTEGER:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ToolExecutionError(f"tool field {name} must be an integer")
    elif value_type is SchemaValueType.NUMBER:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ToolExecutionError(f"tool field {name} must be a finite number")
    elif value_type is SchemaValueType.OBJECT:
        if not isinstance(value, Mapping):
            raise ToolExecutionError(f"tool field {name} must be an object")
        if field_definition.object_fields is not None:
            unknown = set(value) - set(field_definition.object_fields)
            if unknown and not field_definition.allow_extra_object_fields:
                raise ToolExecutionError(f"tool field {name} contains unknown fields: {sorted(unknown)}")
            for object_name, object_definition in field_definition.object_fields.items():
                if object_name not in value:
                    if object_definition.required:
                        raise ToolExecutionError(f"tool field {name} is missing required field: {object_name}")
                    continue
                _validate_field_value(f"{name}.{object_name}", object_definition, value[object_name])
    elif value_type is SchemaValueType.ARRAY:
        if not isinstance(value, list):
            raise ToolExecutionError(f"tool field {name} must be an array")
        if field_definition.minimum is not None and len(value) < field_definition.minimum:
            raise ToolExecutionError(f"tool field {name} has too few items")
        if field_definition.maximum is not None and len(value) > field_definition.maximum:
            raise ToolExecutionError(f"tool field {name} has too many items")
        if field_definition.item_field is not None:
            for index, item in enumerate(value):
                _validate_field_value(f"{name}[{index}]", field_definition.item_field, item)
    else:
        raise ToolExecutionError(f"tool schema has unsupported type for field {name}")
    if field_definition.allowed_values is not None and value not in field_definition.allowed_values:
        raise ToolExecutionError(f"tool field {name} contains an unsupported value")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if field_definition.minimum is not None and value < field_definition.minimum:
            raise ToolExecutionError(f"tool field {name} is below its minimum")
        if field_definition.maximum is not None and value > field_definition.maximum:
            raise ToolExecutionError(f"tool field {name} exceeds its maximum")


def _target_metadata(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("target_metadata requires observe_target")
    request = Request(action.target, method="HEAD", headers={"User-Agent": "bughunter-ai/0.1"})
    try:
        with urlopen(request, timeout=action.timeout_seconds) as response:
            headers = {
                key.lower(): value
                for key, value in response.headers.items()
                if key.lower() in {"content-type", "server", "content-length"}
            }
            return {"url": response.geturl(), "status": response.status, "headers": headers}
    except OSError as exc:
        raise ToolExecutionError(f"target metadata request failed: {exc}") from exc


_DEFAULT_DNS_RECORD_TYPES = ("A", "AAAA", "CNAME", "MX", "TXT")
_DIG_RECORD_TYPES = ("A", "AAAA", "CNAME", "MX", "NS", "TXT")
_FIXED_EXECUTABLES = frozenset({
    "subfinder",
    "httpx",
    "dnsx",
    "dig",
    "katana",
    "gau",
    "naabu",
    "nuclei",
    "arjun",
    "ffuf",
    "dalfox",
})


def _stderr_lines(stderr: str) -> list[str]:
    return [line.strip()[:500] for line in stderr.splitlines() if line.strip()][:20]


def _domain_within_root(candidate: str, root: str) -> bool:
    return candidate == root or candidate.endswith(f".{root}")


def _normalize_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    candidate_without_fragment = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, ""))
    validate_target_syntax(candidate_without_fragment)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ActionValidationError("URL has an invalid port") from exc
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    netloc = hostname if port is None else f"{hostname}:{port}"
    return urlunsplit((parsed.scheme.lower(), netloc, parsed.path or "", parsed.query, ""))


def _effective_port(parsed: Any) -> int | None:
    if parsed.port is not None:
        return parsed.port
    return {"http": 80, "https": 443}.get(parsed.scheme.lower())


def _same_authorized_origin(candidate: str, target: str) -> bool:
    candidate_parts = urlsplit(candidate)
    target_parts = urlsplit(_normalize_url(target))
    return (
        candidate_parts.scheme.lower() == target_parts.scheme.lower()
        and (candidate_parts.hostname or "").lower().rstrip(".") == (target_parts.hostname or "").lower().rstrip(".")
        and _effective_port(candidate_parts) == _effective_port(target_parts)
    )


def _execute_fixed_command(
    executable: str,
    command: list[str],
    timeout: float,
    evidence_builder: Callable[[int | None, bool, list[str]], dict[str, Any]],
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    if executable not in _FIXED_EXECUTABLES or not command or command[0] != executable:
        raise ToolExecutionError("internal command construction rejected")
    if any(not isinstance(argument, str) for argument in command):
        raise ToolExecutionError("internal command arguments must be strings")
    try:
        run_options: dict[str, Any] = {
            "shell": False,
            "check": False,
            "capture_output": True,
            "text": True,
            "timeout": timeout,
        }
        if input_text is not None:
            run_options["input"] = input_text
        return subprocess.run(command, **run_options)
    except subprocess.TimeoutExpired as exc:
        raise ToolExecutionError(
            f"{executable} timed out",
            evidence=evidence_builder(None, True, [f"{executable} timed out"]),
        ) from exc
    except FileNotFoundError as exc:
        raise ToolExecutionError(
            f"{executable} executable is not installed",
            evidence=evidence_builder(None, False, [f"{executable} executable is not installed"]),
        ) from exc
    except OSError as exc:
        raise ToolExecutionError(
            f"{executable} could not be started",
            evidence=evidence_builder(None, False, [f"{executable} could not be started"]),
        ) from exc


def _execution(executable: str, return_code: int | None, timed_out: bool, options: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "executable": executable,
        "return_code": return_code,
        "timed_out": timed_out,
        "options": dict(options),
    }


def _subfinder_evidence(target: str, options: Mapping[str, Any], discovered: list[str], return_code: int | None, timed_out: bool, errors: list[str]) -> dict[str, Any]:
    return {
        "target": target,
        "discovered_domains": discovered,
        "count": len(discovered),
        "execution": _execution("subfinder", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_subfinder_output(stdout: str, root_domain: str) -> list[str]:
    discovered: set[str] = set()
    for line in stdout.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        try:
            normalized = validate_domain_syntax(candidate)
        except ActionValidationError:
            continue
        if _domain_within_root(normalized, root_domain):
            discovered.add(normalized)
    return sorted(discovered)


def _subfinder(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("subfinder requires observe_target")
    root_domain = validate_domain_syntax(action.target)
    options = action.options or {}
    command = ["subfinder", "-d", root_domain, "-silent"]
    if options.get("recursive", False):
        command.append("-recursive")
    if options.get("all_sources", False):
        command.append("-all")
    completed = _execute_fixed_command(
        "subfinder",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _subfinder_evidence(root_domain, options, [], return_code, timed_out, errors),
    )
    discovered = _parse_subfinder_output(completed.stdout or "", root_domain)
    evidence = _subfinder_evidence(
        root_domain,
        options,
        discovered,
        completed.returncode,
        False,
        _stderr_lines(completed.stderr or ""),
    )
    if completed.returncode != 0:
        raise ToolExecutionError(f"subfinder exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _httpx_evidence(target: str, options: Mapping[str, Any], results: list[dict[str, Any]], return_code: int | None, timed_out: bool, errors: list[str]) -> dict[str, Any]:
    return {
        "target": target,
        "results": results,
        "count": len(results),
        "execution": _execution("httpx", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_httpx_output(stdout: str, target: str) -> list[dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"url": raw}
        if not isinstance(payload, dict):
            continue
        raw_url = payload.get("url") or payload.get("input")
        if not isinstance(raw_url, str):
            continue
        try:
            normalized_url = _normalize_url(raw_url)
        except ActionValidationError:
            continue
        if not _same_authorized_origin(normalized_url, target):
            continue
        result: dict[str, Any] = {"url": normalized_url}
        status_code = payload.get("status-code", payload.get("status_code"))
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            result["status_code"] = status_code
        title = payload.get("title")
        if isinstance(title, str) and title:
            result["title"] = title[:500]
        technologies = payload.get("tech", payload.get("technologies", []))
        if isinstance(technologies, str):
            technologies = [technologies]
        if isinstance(technologies, list):
            result["technologies"] = sorted({item.strip()[:200] for item in technologies if isinstance(item, str) and item.strip()})
        previous = results.get(normalized_url)
        if previous is None or len(result) > len(previous):
            results[normalized_url] = result
    return [results[url] for url in sorted(results)]


def _httpx(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("httpx requires observe_target")
    target = _normalize_url(action.target)
    options = action.options or {}
    command = ["httpx", "-u", target, "-silent", "-json"]
    flags = {
        "status_code": "-status-code",
        "title": "-title",
        "tech_detect": "-tech-detect",
        "follow_redirects": "-follow-redirects",
    }
    for option_name, flag in flags.items():
        if options.get(option_name, False):
            command.append(flag)
    completed = _execute_fixed_command(
        "httpx",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _httpx_evidence(target, options, [], return_code, timed_out, errors),
    )
    results = _parse_httpx_output(completed.stdout or "", target)
    evidence = _httpx_evidence(target, options, results, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"httpx exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _dnsx_evidence(target: str, options: Mapping[str, Any], records: list[dict[str, Any]], return_code: int | None, timed_out: bool, errors: list[str]) -> dict[str, Any]:
    return {
        "target": target,
        "records": records,
        "count": len(records),
        "execution": _execution("dnsx", return_code, timed_out, options),
        "errors": errors,
    }


def _record_values(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    return sorted({str(item).strip()[:500] for item in values if isinstance(item, (str, int, float)) and str(item).strip()})


def _parse_dnsx_output(stdout: str, root_domain: str, record_types: tuple[str, ...]) -> list[dict[str, Any]]:
    records: set[tuple[str, str, tuple[str, ...]]] = set()
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            tokens = raw.split(maxsplit=2)
            if len(tokens) == 3 and tokens[1].upper() in record_types:
                payload = {"host": tokens[0], "type": tokens[1].upper(), "value": tokens[2]}
            else:
                continue
        if not isinstance(payload, dict):
            continue
        raw_name = payload.get("host") or payload.get("name") or payload.get("input") or root_domain
        if not isinstance(raw_name, str):
            continue
        try:
            name = validate_domain_syntax(raw_name)
        except ActionValidationError:
            continue
        if not _domain_within_root(name, root_domain):
            continue
        direct_type = payload.get("type")
        types = (direct_type.upper(),) if isinstance(direct_type, str) and direct_type.upper() in record_types else record_types
        for record_type in types:
            raw_values = payload.get(record_type.lower(), payload.get(record_type))
            if raw_values is None and direct_type == record_type:
                raw_values = payload.get("value")
            values = tuple(_record_values(raw_values))
            if values:
                records.add((name, record_type, values))
    return [
        {"name": name, "record_type": record_type, "values": list(values)}
        for name, record_type, values in sorted(records)
    ]


def _dnsx(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("dnsx requires observe_target")
    root_domain = validate_domain_syntax(action.target)
    raw_options = action.options or {}
    selected = tuple(raw_options.get("record_types", _DEFAULT_DNS_RECORD_TYPES))
    options = {"record_types": list(selected)}
    command = ["dnsx", "-d", root_domain, "-silent", "-json"]
    flags = {"A": "-a", "AAAA": "-aaaa", "CNAME": "-cname", "MX": "-mx", "TXT": "-txt"}
    command.extend(flags[record_type] for record_type in selected)
    completed = _execute_fixed_command(
        "dnsx",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _dnsx_evidence(root_domain, options, [], return_code, timed_out, errors),
    )
    records = _parse_dnsx_output(completed.stdout or "", root_domain, selected)
    evidence = _dnsx_evidence(root_domain, options, records, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"dnsx exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _dig_evidence(target: str, record_type: str, answers: list[str], return_code: int | None, timed_out: bool, errors: list[str]) -> dict[str, Any]:
    return {
        "target": target,
        "record_type": record_type,
        "answers": answers,
        "count": len(answers),
        "execution": _execution("dig", return_code, timed_out, {"record_type": record_type}),
        "errors": errors,
    }


def _parse_dig_output(stdout: str, record_type: str) -> list[str]:
    answers: set[str] = set()
    for line in stdout.splitlines():
        answer = line.strip()
        if not answer or answer.startswith(";"):
            continue
        if record_type in {"CNAME", "MX", "NS"}:
            answer = answer.rstrip(".")
        answers.add(answer)
    return sorted(answers)


def _dig(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("dig requires observe_target")
    root_domain = validate_domain_syntax(action.target)
    options = action.options or {}
    record_type = options.get("record_type", "A")
    command = ["dig", "+short", root_domain, record_type]
    completed = _execute_fixed_command(
        "dig",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _dig_evidence(root_domain, record_type, [], return_code, timed_out, errors),
    )
    answers = _parse_dig_output(completed.stdout or "", record_type)
    evidence = _dig_evidence(root_domain, record_type, answers, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"dig exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _katana_evidence(target: str, options: Mapping[str, Any], discovered_urls: list[str], return_code: int | None, timed_out: bool, errors: list[str]) -> dict[str, Any]:
    return {
        "target": target,
        "discovered_urls": discovered_urls,
        "count": len(discovered_urls),
        "execution": _execution("katana", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_katana_output(stdout: str, target: str) -> list[str]:
    discovered: set[str] = set()
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"url": raw}
        if not isinstance(payload, dict) or not isinstance(payload.get("url"), str):
            continue
        try:
            normalized = _normalize_url(payload["url"])
        except ActionValidationError:
            continue
        if _same_authorized_origin(normalized, target):
            discovered.add(normalized)
    return sorted(discovered)


def _katana(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("katana requires observe_target")
    target = _normalize_url(action.target)
    raw_options = action.options or {}
    options = {"depth": int(raw_options.get("depth", 1)), "js_crawl": bool(raw_options.get("js_crawl", False))}
    command = ["katana", "-u", target, "-silent", "-depth", str(options["depth"])]
    if options["js_crawl"]:
        command.append("-jc")
    completed = _execute_fixed_command(
        "katana",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _katana_evidence(target, options, [], return_code, timed_out, errors),
    )
    discovered = _parse_katana_output(completed.stdout or "", target)
    evidence = _katana_evidence(target, options, discovered, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"katana exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _gau_evidence(target: str, options: Mapping[str, Any], discovered_urls: list[str], return_code: int | None, timed_out: bool, errors: list[str]) -> dict[str, Any]:
    return {
        "target": target,
        "discovered_urls": discovered_urls,
        "count": len(discovered_urls),
        "execution": _execution("gau", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_gau_output(stdout: str, root_domain: str) -> list[str]:
    discovered: set[str] = set()
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            normalized = _normalize_url(raw)
        except ActionValidationError:
            continue
        hostname = (urlsplit(normalized).hostname or "").lower().rstrip(".")
        if hostname == root_domain or hostname.endswith(f".{root_domain}"):
            discovered.add(normalized)
    return sorted(discovered)


def _gau(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("gau requires observe_target")
    root_domain = validate_domain_syntax(action.target)
    raw_options = action.options or {}
    options = {"subs": bool(raw_options.get("subs", False))}
    command = ["gau", root_domain]
    if options["subs"]:
        command.append("--subs")
    completed = _execute_fixed_command(
        "gau",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _gau_evidence(root_domain, options, [], return_code, timed_out, errors),
    )
    discovered = _parse_gau_output(completed.stdout or "", root_domain)
    evidence = _gau_evidence(root_domain, options, discovered, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"gau exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _active_target_host(target: str) -> str:
    normalized = _normalize_url(target)
    hostname = (urlsplit(normalized).hostname or "").lower().rstrip(".")
    if not hostname:
        raise ToolExecutionError("active target has no hostname")
    return hostname


def _naabu_evidence(
    target: str,
    options: Mapping[str, Any],
    ports: list[dict[str, Any]],
    return_code: int | None,
    timed_out: bool,
    errors: list[str],
) -> dict[str, Any]:
    return {
        "target": target,
        "ports": ports,
        "count": len(ports),
        "execution": _execution("naabu", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_naabu_output(stdout: str, target: str) -> list[dict[str, Any]]:
    target_host = _active_target_host(target)
    ports: dict[tuple[str, int], dict[str, Any]] = {}
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        payload: Any
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            host = payload.get("host") or payload.get("hostname")
            port = payload.get("port")
            protocol = payload.get("protocol")
            state = payload.get("status") or payload.get("state")
        else:
            host, port, protocol, state = _parse_host_port_line(raw)
        if not isinstance(host, str) or host.lower().rstrip(".") != target_host:
            continue
        if isinstance(port, str) and port.isdigit():
            port = int(port)
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            continue
        result: dict[str, Any] = {"host": target_host, "port": port}
        if isinstance(protocol, str) and protocol.strip():
            result["protocol"] = protocol.strip()[:32]
        if isinstance(state, str) and state.strip():
            result["state"] = state.strip()[:32]
        ports[(target_host, port)] = result
    return [ports[key] for key in sorted(ports)]


def _parse_host_port_line(value: str) -> tuple[str | None, int | None, str | None, str | None]:
    if value.count(":") != 1:
        return None, None, None, None
    host, raw_port = value.rsplit(":", 1)
    return host.strip(), int(raw_port) if raw_port.strip().isdigit() else None, None, None


def _naabu(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("naabu requires observe_target")
    target = _normalize_url(action.target)
    host = _active_target_host(target)
    raw_options = action.options or {}
    options = {
        "top_ports": str(raw_options.get("top_ports", "100")),
        "max_requests": int(raw_options.get("max_requests", 1)),
        "max_concurrency": int(raw_options.get("max_concurrency", 1)),
        "rate_limit_seconds": float(raw_options.get("rate_limit_seconds", 1.0)),
    }
    command = ["naabu", "-host", host, "-top-ports", options["top_ports"], "-silent", "-json", "-rate", "50"]
    completed = _execute_fixed_command(
        "naabu",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _naabu_evidence(target, options, [], return_code, timed_out, errors),
    )
    ports = _parse_naabu_output(completed.stdout or "", target)
    evidence = _naabu_evidence(target, options, ports, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"naabu exited with status {completed.returncode}", evidence=evidence)
    return evidence


_SAFE_NUCLEI_CATEGORIES = frozenset({"exposure", "misconfiguration", "informational", "technology"})


def _nuclei_evidence(
    target: str,
    options: Mapping[str, Any],
    findings: list[dict[str, Any]],
    return_code: int | None,
    timed_out: bool,
    errors: list[str],
) -> dict[str, Any]:
    return {
        "target": target,
        "findings": findings,
        "count": len(findings),
        "execution": _execution("nuclei", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_nuclei_output(stdout: str, target: str, maximum: int) -> list[dict[str, Any]]:
    findings: dict[tuple[str, str], dict[str, Any]] = {}
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        matched = payload.get("matched-at") or payload.get("matched_at") or payload.get("url") or target
        if not isinstance(matched, str):
            continue
        try:
            matched = _normalize_url(matched)
        except ActionValidationError:
            continue
        if not _same_authorized_origin(matched, target):
            continue
        template_id = payload.get("template-id") or payload.get("template_id") or "unknown"
        if not isinstance(template_id, str) or not template_id.strip():
            continue
        info = payload.get("info")
        result: dict[str, Any] = {"template_id": template_id.strip()[:200], "matched_at": matched}
        if isinstance(payload.get("severity"), str):
            result["severity"] = payload["severity"][:32]
        if isinstance(info, dict):
            if isinstance(info.get("name"), str):
                result["name"] = info["name"][:200]
            if isinstance(info.get("description"), str):
                result["description"] = info["description"][:500]
        elif isinstance(info, str):
            result["description"] = info[:500]
        key = (result["template_id"], matched)
        previous = findings.get(key)
        if previous is None or len(result) > len(previous):
            findings[key] = result
    return [findings[key] for key in sorted(findings)[:maximum]]


def _nuclei(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("nuclei requires observe_target")
    target = _normalize_url(action.target)
    raw_options = action.options or {}
    options = {
        "template_category": raw_options.get("template_category", "informational"),
        "max_findings": int(raw_options.get("max_findings", 20)),
        "max_requests": int(raw_options.get("max_requests", 20)),
        "max_concurrency": int(raw_options.get("max_concurrency", 1)),
        "rate_limit_seconds": float(raw_options.get("rate_limit_seconds", 1.0)),
    }
    category = options["template_category"]
    if category not in _SAFE_NUCLEI_CATEGORIES:
        raise ToolExecutionError("nuclei template category is not in the safe allowlist")
    rate = max(1, min(10, int(1 / options["rate_limit_seconds"])))
    command = [
        "nuclei", "-u", target, "-silent", "-jsonl", "-tags", category,
        "-c", str(options["max_concurrency"]), "-rl", str(rate),
    ]
    completed = _execute_fixed_command(
        "nuclei",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _nuclei_evidence(target, options, [], return_code, timed_out, errors),
    )
    findings = _parse_nuclei_output(completed.stdout or "", target, options["max_findings"])
    evidence = _nuclei_evidence(target, options, findings, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"nuclei exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _arjun_evidence(
    target: str,
    options: Mapping[str, Any],
    parameters: list[dict[str, Any]],
    return_code: int | None,
    timed_out: bool,
    errors: list[str],
) -> dict[str, Any]:
    return {
        "target": target,
        "parameters": parameters,
        "count": len(parameters),
        "execution": _execution("arjun", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_arjun_output(stdout: str, method: str) -> list[dict[str, Any]]:
    names: set[str] = set()
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        candidates: list[Any] = []
        if isinstance(payload, dict):
            values = payload.get("parameters") or payload.get("params") or payload.get("parameter")
            candidates.extend(values if isinstance(values, list) else [values])
        else:
            candidates.append(raw)
        for candidate in candidates:
            if not isinstance(candidate, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", candidate.strip()):
                continue
            names.add(candidate.strip())
    return [{"name": name, "method": method} for name in sorted(names)]


def _arjun(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("arjun requires observe_target")
    target = _normalize_url(action.target)
    raw_options = action.options or {}
    options = {
        "method": raw_options.get("method", "GET"),
        "threads": int(raw_options.get("threads", 1)),
        "max_requests": int(raw_options.get("max_requests", 20)),
        "rate_limit_seconds": float(raw_options.get("rate_limit_seconds", 1.0)),
    }
    command = ["arjun", "-u", target, "-m", options["method"], "-t", str(options["threads"]), "--stable"]
    completed = _execute_fixed_command(
        "arjun",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _arjun_evidence(target, options, [], return_code, timed_out, errors),
    )
    parameters = _parse_arjun_output(completed.stdout or "", options["method"])
    parameters = parameters[:options["max_requests"]]
    evidence = _arjun_evidence(target, options, parameters, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"arjun exited with status {completed.returncode}", evidence=evidence)
    return evidence


_SAFE_FFUF_WORDS = ("admin", "api", "health", "login", "robots.txt", "status", "version")


def _ffuf_evidence(
    target: str,
    options: Mapping[str, Any],
    discovered_urls: list[str],
    return_code: int | None,
    timed_out: bool,
    errors: list[str],
) -> dict[str, Any]:
    return {
        "target": target,
        "discovered_urls": discovered_urls,
        "count": len(discovered_urls),
        "execution": _execution("ffuf", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_ffuf_output(stdout: str, target: str, maximum: int) -> list[str]:
    discovered: set[str] = set()
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        candidate = payload.get("url")
        if not isinstance(candidate, str):
            continue
        try:
            normalized = _normalize_url(candidate)
        except ActionValidationError:
            continue
        if _same_authorized_origin(normalized, target):
            discovered.add(normalized)
    return sorted(discovered)[:maximum]


def _ffuf(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("ffuf requires observe_target")
    target = _normalize_url(action.target)
    raw_options = action.options or {}
    options = {
        "max_requests": int(raw_options.get("max_requests", len(_SAFE_FFUF_WORDS))),
        "max_concurrency": int(raw_options.get("max_concurrency", 1)),
        "max_discovered_urls": int(raw_options.get("max_discovered_urls", len(_SAFE_FFUF_WORDS))),
        "rate_limit_seconds": float(raw_options.get("rate_limit_seconds", 1.0)),
    }
    word_profile = _SAFE_FFUF_WORDS[:options["max_requests"]]
    command = ["ffuf", "-u", target.rstrip("/") + "/FUZZ", "-w", "-", "-json", "-s"]
    completed = _execute_fixed_command(
        "ffuf",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _ffuf_evidence(target, options, [], return_code, timed_out, errors),
        input_text="\n".join(word_profile) + "\n",
    )
    discovered = _parse_ffuf_output(completed.stdout or "", target, options["max_discovered_urls"])
    evidence = _ffuf_evidence(target, options, discovered, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"ffuf exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _dalfox_evidence(
    target: str,
    options: Mapping[str, Any],
    findings: list[dict[str, Any]],
    return_code: int | None,
    timed_out: bool,
    errors: list[str],
) -> dict[str, Any]:
    return {
        "target": target,
        "findings": findings,
        "count": len(findings),
        "execution": _execution("dalfox", return_code, timed_out, options),
        "errors": errors,
    }


def _parse_dalfox_output(stdout: str, target: str, maximum: int) -> list[dict[str, Any]]:
    findings: dict[tuple[str, str], dict[str, Any]] = {}
    for line in stdout.splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        candidate = payload.get("url") or payload.get("poc-url") or target
        if not isinstance(candidate, str):
            continue
        try:
            normalized = _normalize_url(candidate)
        except ActionValidationError:
            continue
        if not _same_authorized_origin(normalized, target):
            continue
        parameter = payload.get("param") or payload.get("parameter") or "unknown"
        if not isinstance(parameter, str):
            parameter = "unknown"
        result: dict[str, Any] = {"url": normalized, "parameter": parameter[:128]}
        for source, destination, limit in (("type", "type", 64), ("severity", "severity", 32), ("evidence", "evidence", 500)):
            if isinstance(payload.get(source), str) and payload[source].strip():
                result[destination] = payload[source].strip()[:limit]
        key = (normalized, result["parameter"])
        previous = findings.get(key)
        if previous is None or len(result) > len(previous):
            findings[key] = result
    return [findings[key] for key in sorted(findings)[:maximum]]


def _dalfox(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("dalfox requires observe_target")
    target = _normalize_url(action.target)
    raw_options = action.options or {}
    options = {
        "max_findings": int(raw_options.get("max_findings", 20)),
        "max_requests": int(raw_options.get("max_requests", 20)),
        "max_concurrency": int(raw_options.get("max_concurrency", 1)),
        "rate_limit_seconds": float(raw_options.get("rate_limit_seconds", 1.0)),
    }
    command = ["dalfox", "url", target, "--silence", "--format", "json", "--skip-bav"]
    completed = _execute_fixed_command(
        "dalfox",
        command,
        action.timeout_seconds,
        lambda return_code, timed_out, errors: _dalfox_evidence(target, options, [], return_code, timed_out, errors),
    )
    findings = _parse_dalfox_output(completed.stdout or "", target, options["max_findings"])
    evidence = _dalfox_evidence(target, options, findings, completed.returncode, False, _stderr_lines(completed.stderr or ""))
    if completed.returncode != 0:
        raise ToolExecutionError(f"dalfox exited with status {completed.returncode}", evidence=evidence)
    return evidence


def _options_field(fields: Mapping[str, SchemaField]) -> SchemaField:
    return SchemaField(
        SchemaValueType.OBJECT,
        required=False,
        object_fields=fields,
        allow_extra_object_fields=False,
    )


def _observe_schema(target_type: SchemaValueType, timeout: float, options: Mapping[str, SchemaField]) -> ToolInputSchema:
    return ToolInputSchema(
        action_kind="observe_target",
        fields={
            "target": SchemaField(target_type),
            "tool": SchemaField(SchemaValueType.TOOL_NAME),
            "timeout_seconds": SchemaField(SchemaValueType.TIMEOUT_SECONDS, minimum=0.1, maximum=timeout),
            "options": _options_field(options),
        },
    )


def _common_output_schema(target_type: SchemaValueType, result_field: SchemaField, result_name: str = "results") -> ToolOutputSchema:
    return ToolOutputSchema(
        fields={
            "target": SchemaField(target_type),
            result_name: result_field,
            "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
            "execution": SchemaField(SchemaValueType.OBJECT),
            "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
        },
        allow_extra_fields=False,
    )


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        name="target_metadata",
        category="observation",
        description="Perform one scoped HTTP HEAD request and return limited response metadata.",
        handler=_target_metadata,
        max_timeout_seconds=10.0,
        input_schema=_observe_schema(SchemaValueType.HTTP_URL, 10.0, {}),
        output_schema=ToolOutputSchema(
            fields={
                "url": SchemaField(SchemaValueType.HTTP_URL),
                "status": SchemaField(SchemaValueType.INTEGER),
                "headers": SchemaField(SchemaValueType.OBJECT),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.PASSIVE,
        capability=ToolCapability.PASSIVE,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=0.5),
        explicit_approval_required=False,
    ))
    registry.register(ToolDefinition(
        name="subfinder",
        category="reconnaissance",
        description="Enumerate subdomains for one explicitly authorized root domain using subfinder.",
        handler=_subfinder,
        max_timeout_seconds=30.0,
        input_schema=_observe_schema(
            SchemaValueType.DOMAIN,
            30.0,
            {
                "recursive": SchemaField(SchemaValueType.BOOLEAN, required=False),
                "all_sources": SchemaField(SchemaValueType.BOOLEAN, required=False),
            },
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.DOMAIN),
                "discovered_domains": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.DOMAIN)),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.PASSIVE,
        capability=ToolCapability.PASSIVE,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=1.0),
        explicit_approval_required=False,
    ))
    registry.register(ToolDefinition(
        name="httpx",
        category="reconnaissance",
        description="Probe one explicitly authorized HTTP(S) origin for basic web metadata using fixed httpx flags.",
        handler=_httpx,
        max_timeout_seconds=30.0,
        input_schema=_observe_schema(
            SchemaValueType.HTTP_URL,
            30.0,
            {name: SchemaField(SchemaValueType.BOOLEAN, required=False) for name in ("status_code", "title", "tech_detect", "follow_redirects")},
        ),
        output_schema=_common_output_schema(
            SchemaValueType.HTTP_URL,
            SchemaField(
                SchemaValueType.ARRAY,
                item_field=SchemaField(
                    SchemaValueType.OBJECT,
                    object_fields={
                        "url": SchemaField(SchemaValueType.HTTP_URL),
                        "status_code": SchemaField(SchemaValueType.INTEGER, required=False),
                        "title": SchemaField(SchemaValueType.STRING, required=False),
                        "technologies": SchemaField(SchemaValueType.ARRAY, required=False, item_field=SchemaField(SchemaValueType.STRING)),
                    },
                    allow_extra_object_fields=False,
                ),
            ),
        ),
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.PASSIVE,
        capability=ToolCapability.HTTP_METADATA,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=1.0),
        explicit_approval_required=False,
    ))
    dns_record_field = SchemaField(
        SchemaValueType.ARRAY,
        item_field=SchemaField(
            SchemaValueType.OBJECT,
            object_fields={
                "name": SchemaField(SchemaValueType.DOMAIN),
                "record_type": SchemaField(SchemaValueType.STRING, allowed_values=frozenset(_DEFAULT_DNS_RECORD_TYPES)),
                "values": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_object_fields=False,
        ),
    )
    registry.register(ToolDefinition(
        name="dnsx",
        category="reconnaissance",
        description="Resolve records for an explicitly authorized domain using a fixed dnsx record allowlist.",
        handler=_dnsx,
        max_timeout_seconds=20.0,
        input_schema=_observe_schema(
            SchemaValueType.DOMAIN,
            20.0,
            {
                "record_types": SchemaField(
                    SchemaValueType.ARRAY,
                    required=False,
                    minimum=1,
                    item_field=SchemaField(SchemaValueType.STRING, allowed_values=frozenset(_DEFAULT_DNS_RECORD_TYPES)),
                ),
            },
        ),
        output_schema=_common_output_schema(SchemaValueType.DOMAIN, dns_record_field, "records"),
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.PASSIVE,
        capability=ToolCapability.PASSIVE,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=0.75),
        explicit_approval_required=False,
    ))
    registry.register(ToolDefinition(
        name="dig",
        category="reconnaissance",
        description="Query one allowlisted DNS record type for an explicitly authorized domain using dig.",
        handler=_dig,
        max_timeout_seconds=10.0,
        input_schema=_observe_schema(
            SchemaValueType.DOMAIN,
            10.0,
            {"record_type": SchemaField(SchemaValueType.STRING, required=False, allowed_values=frozenset(_DIG_RECORD_TYPES))},
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.DOMAIN),
                "record_type": SchemaField(SchemaValueType.STRING, allowed_values=frozenset(_DIG_RECORD_TYPES)),
                "answers": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.PASSIVE,
        capability=ToolCapability.PASSIVE,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=0.5),
        explicit_approval_required=False,
    ))
    registry.register(ToolDefinition(
        name="katana",
        category="reconnaissance",
        description="Crawl one explicitly authorized HTTP(S) origin with bounded depth and optional JavaScript crawling.",
        handler=_katana,
        max_timeout_seconds=30.0,
        input_schema=_observe_schema(
            SchemaValueType.HTTP_URL,
            30.0,
            {
                "depth": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=3),
                "js_crawl": SchemaField(SchemaValueType.BOOLEAN, required=False),
            },
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.HTTP_URL),
                "discovered_urls": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.HTTP_URL)),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.PASSIVE,
        capability=ToolCapability.ACTIVE,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=2.0),
        explicit_approval_required=False,
    ))
    registry.register(ToolDefinition(
        name="gau",
        category="reconnaissance",
        description="Retrieve historical URLs for one explicitly authorized domain using gau.",
        handler=_gau,
        max_timeout_seconds=30.0,
        input_schema=_observe_schema(
            SchemaValueType.DOMAIN,
            30.0,
            {"subs": SchemaField(SchemaValueType.BOOLEAN, required=False)},
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.DOMAIN),
                "discovered_urls": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.HTTP_URL)),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.PASSIVE,
        capability=ToolCapability.PASSIVE,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=1.0),
        explicit_approval_required=False,
    ))
    registry.register(ToolDefinition(
        name="naabu",
        category="active_network_recon",
        description="Perform bounded port discovery against one explicitly authorized HTTP(S) target using a fixed top-port profile.",
        handler=_naabu,
        max_timeout_seconds=20.0,
        input_schema=_observe_schema(
            SchemaValueType.HTTP_URL,
            20.0,
            {
                "top_ports": SchemaField(SchemaValueType.STRING, required=False, allowed_values=frozenset({"100", "1000"})),
                "max_requests": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=100),
                "max_concurrency": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=4),
                "rate_limit_seconds": SchemaField(SchemaValueType.NUMBER, required=False, minimum=0.1, maximum=60),
            },
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.HTTP_URL),
                "ports": SchemaField(
                    SchemaValueType.ARRAY,
                    item_field=SchemaField(
                        SchemaValueType.OBJECT,
                        object_fields={
                            "host": SchemaField(SchemaValueType.STRING),
                            "port": SchemaField(SchemaValueType.INTEGER, minimum=1, maximum=65535),
                            "protocol": SchemaField(SchemaValueType.STRING, required=False),
                            "state": SchemaField(SchemaValueType.STRING, required=False),
                        },
                        allow_extra_object_fields=False,
                    ),
                ),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.MEDIUM,
        execution_mode=ExecutionMode.ACTIVE,
        capability=ToolCapability.ACTIVE_NETWORK_RECON,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=2.0),
        explicit_approval_required=True,
    ))
    registry.register(ToolDefinition(
        name="nuclei",
        category="active_security_scan",
        description="Run a bounded non-destructive Nuclei scan using only safe informational, technology, exposure, or misconfiguration tags.",
        handler=_nuclei,
        max_timeout_seconds=30.0,
        input_schema=_observe_schema(
            SchemaValueType.HTTP_URL,
            30.0,
            {
                "template_category": SchemaField(
                    SchemaValueType.STRING,
                    required=False,
                    allowed_values=_SAFE_NUCLEI_CATEGORIES,
                ),
                "max_findings": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=100),
                "max_requests": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=100),
                "max_concurrency": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=4),
                "rate_limit_seconds": SchemaField(SchemaValueType.NUMBER, required=False, minimum=0.1, maximum=60),
            },
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.HTTP_URL),
                "findings": SchemaField(
                    SchemaValueType.ARRAY,
                    item_field=SchemaField(
                        SchemaValueType.OBJECT,
                        object_fields={
                            "template_id": SchemaField(SchemaValueType.STRING),
                            "matched_at": SchemaField(SchemaValueType.HTTP_URL),
                            "severity": SchemaField(SchemaValueType.STRING, required=False),
                            "name": SchemaField(SchemaValueType.STRING, required=False),
                            "description": SchemaField(SchemaValueType.STRING, required=False),
                        },
                        allow_extra_object_fields=False,
                    ),
                ),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.HIGH,
        execution_mode=ExecutionMode.ACTIVE,
        capability=ToolCapability.ACTIVE_SECURITY_SCAN,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=2.0),
        explicit_approval_required=True,
    ))
    registry.register(ToolDefinition(
        name="arjun",
        category="active_http_recon",
        description="Discover a bounded set of HTTP parameters using only fixed GET or POST analysis modes and no user wordlist.",
        handler=_arjun,
        max_timeout_seconds=30.0,
        input_schema=_observe_schema(
            SchemaValueType.HTTP_URL,
            30.0,
            {
                "method": SchemaField(SchemaValueType.STRING, required=False, allowed_values=frozenset({"GET", "POST"})),
                "threads": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=4),
                "max_requests": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=100),
                "rate_limit_seconds": SchemaField(SchemaValueType.NUMBER, required=False, minimum=0.1, maximum=60),
            },
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.HTTP_URL),
                "parameters": SchemaField(
                    SchemaValueType.ARRAY,
                    item_field=SchemaField(
                        SchemaValueType.OBJECT,
                        object_fields={
                            "name": SchemaField(SchemaValueType.STRING),
                            "method": SchemaField(SchemaValueType.STRING, allowed_values=frozenset({"GET", "POST"})),
                        },
                        allow_extra_object_fields=False,
                    ),
                ),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.MEDIUM,
        execution_mode=ExecutionMode.ACTIVE,
        capability=ToolCapability.ACTIVE_HTTP_RECON,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=2.0),
        explicit_approval_required=True,
    ))
    registry.register(ToolDefinition(
        name="ffuf",
        category="active_content_discovery",
        description="Discover a small built-in set of common paths on one authorized HTTP origin; no custom wordlist or headers are accepted.",
        handler=_ffuf,
        max_timeout_seconds=30.0,
        input_schema=_observe_schema(
            SchemaValueType.HTTP_URL,
            30.0,
            {
                "max_requests": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=100),
                "max_concurrency": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=4),
                "max_discovered_urls": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=100),
                "rate_limit_seconds": SchemaField(SchemaValueType.NUMBER, required=False, minimum=0.1, maximum=60),
            },
        ),
        output_schema=_common_output_schema(
            SchemaValueType.HTTP_URL,
            SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.HTTP_URL)),
            "discovered_urls",
        ),
        risk_level=RiskLevel.HIGH,
        execution_mode=ExecutionMode.ACTIVE,
        capability=ToolCapability.ACTIVE_CONTENT_DISCOVERY,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=2.0),
        explicit_approval_required=True,
    ))
    registry.register(ToolDefinition(
        name="dalfox",
        category="active_xss_analysis",
        description="Run bounded non-destructive XSS analysis on one authorized HTTP target without custom payloads or exploitation options.",
        handler=_dalfox,
        max_timeout_seconds=30.0,
        input_schema=_observe_schema(
            SchemaValueType.HTTP_URL,
            30.0,
            {
                "max_findings": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=100),
                "max_requests": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=100),
                "max_concurrency": SchemaField(SchemaValueType.INTEGER, required=False, minimum=1, maximum=4),
                "rate_limit_seconds": SchemaField(SchemaValueType.NUMBER, required=False, minimum=0.1, maximum=60),
            },
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.HTTP_URL),
                "findings": SchemaField(
                    SchemaValueType.ARRAY,
                    item_field=SchemaField(
                        SchemaValueType.OBJECT,
                        object_fields={
                            "url": SchemaField(SchemaValueType.HTTP_URL),
                            "parameter": SchemaField(SchemaValueType.STRING),
                            "type": SchemaField(SchemaValueType.STRING, required=False),
                            "severity": SchemaField(SchemaValueType.STRING, required=False),
                            "evidence": SchemaField(SchemaValueType.STRING, required=False),
                        },
                        allow_extra_object_fields=False,
                    ),
                ),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY, item_field=SchemaField(SchemaValueType.STRING)),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.HIGH,
        execution_mode=ExecutionMode.ACTIVE,
        capability=ToolCapability.ACTIVE_XSS_ANALYSIS,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=2.0),
        explicit_approval_required=True,
    ))
    return registry
