"""Typed, explicit tool registry. No arbitrary shell execution exists here."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields as dataclass_fields
from enum import Enum
import math
import subprocess
from types import MappingProxyType
from typing import Any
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

    def __post_init__(self) -> None:
        if self.object_fields is not None:
            object.__setattr__(self, "object_fields", MappingProxyType(dict(self.object_fields)))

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
    else:
        raise ToolExecutionError(f"tool schema has unsupported type for field {name}")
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


def _subfinder_evidence(
    target: str,
    options: Mapping[str, Any],
    discovered_domains: list[str],
    return_code: int | None,
    timed_out: bool,
    errors: list[str],
) -> dict[str, Any]:
    return {
        "target": target,
        "discovered_domains": discovered_domains,
        "count": len(discovered_domains),
        "execution": {
            "executable": "subfinder",
            "return_code": return_code,
            "timed_out": timed_out,
            "options": dict(options),
        },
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
        if normalized == root_domain or normalized.endswith(f".{root_domain}"):
            discovered.add(normalized)
    return sorted(discovered)


def _subfinder_stderr(stderr: str) -> list[str]:
    return [line.strip()[:500] for line in stderr.splitlines() if line.strip()][:20]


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
    try:
        completed = subprocess.run(
            command,
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=action.timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        evidence = _subfinder_evidence(
            root_domain,
            options,
            [],
            None,
            True,
            ["subfinder timed out"],
        )
        raise ToolExecutionError("subfinder timed out", evidence=evidence) from exc
    except FileNotFoundError as exc:
        evidence = _subfinder_evidence(
            root_domain,
            options,
            [],
            None,
            False,
            ["subfinder executable is not installed"],
        )
        raise ToolExecutionError("subfinder executable is not installed", evidence=evidence) from exc
    except OSError as exc:
        evidence = _subfinder_evidence(root_domain, options, [], None, False, ["subfinder could not be started"])
        raise ToolExecutionError("subfinder could not be started", evidence=evidence) from exc

    discovered = _parse_subfinder_output(completed.stdout or "", root_domain)
    errors = _subfinder_stderr(completed.stderr or "")
    evidence = _subfinder_evidence(
        root_domain,
        options,
        discovered,
        completed.returncode,
        False,
        errors,
    )
    if completed.returncode != 0:
        raise ToolExecutionError(
            f"subfinder exited with status {completed.returncode}",
            evidence=evidence,
        )
    return evidence


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        name="target_metadata",
        category="observation",
        description="Perform one scoped HTTP HEAD request and return limited response metadata.",
        handler=_target_metadata,
        max_timeout_seconds=10.0,
        input_schema=ToolInputSchema(
            action_kind="observe_target",
            fields={
                "target": SchemaField(SchemaValueType.HTTP_URL),
                "tool": SchemaField(SchemaValueType.TOOL_NAME),
                "timeout_seconds": SchemaField(SchemaValueType.TIMEOUT_SECONDS, minimum=0.001, maximum=10.0),
                "options": SchemaField(
                    SchemaValueType.OBJECT,
                    required=False,
                    object_fields={},
                    allow_extra_object_fields=False,
                ),
            },
        ),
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
        input_schema=ToolInputSchema(
            action_kind="observe_target",
            fields={
                "target": SchemaField(SchemaValueType.DOMAIN),
                "tool": SchemaField(SchemaValueType.TOOL_NAME),
                "timeout_seconds": SchemaField(SchemaValueType.TIMEOUT_SECONDS, minimum=0.1, maximum=30.0),
                "options": SchemaField(
                    SchemaValueType.OBJECT,
                    required=False,
                    object_fields={
                        "recursive": SchemaField(SchemaValueType.BOOLEAN, required=False),
                        "all_sources": SchemaField(SchemaValueType.BOOLEAN, required=False),
                    },
                    allow_extra_object_fields=False,
                ),
            },
        ),
        output_schema=ToolOutputSchema(
            fields={
                "target": SchemaField(SchemaValueType.DOMAIN),
                "discovered_domains": SchemaField(SchemaValueType.ARRAY),
                "count": SchemaField(SchemaValueType.INTEGER, minimum=0),
                "execution": SchemaField(SchemaValueType.OBJECT),
                "errors": SchemaField(SchemaValueType.ARRAY),
            },
            allow_extra_fields=False,
        ),
        risk_level=RiskLevel.LOW,
        execution_mode=ExecutionMode.PASSIVE,
        concurrency=ConcurrencyPolicy(ConcurrencyMode.SERIAL, 1),
        rate_limit=RateLimitPolicy(minimum_interval_seconds=1.0),
        explicit_approval_required=False,
    ))
    return registry

