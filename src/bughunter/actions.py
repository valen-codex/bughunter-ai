"""Typed actions that can cross the LLM-to-executor boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, TypeAlias

from .errors import ActionValidationError


@dataclass(frozen=True)
class ObserveTarget:
    target: str
    tool: str = "target_metadata"
    timeout_seconds: float = 10.0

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


def action_to_dict(action: Action) -> dict[str, Any]:
    data = asdict(action)
    data["kind"] = action.kind
    return data


def _strict_keys(data: dict[str, Any], allowed: set[str]) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ActionValidationError(f"unknown action fields: {sorted(unknown)}")


def parse_action(data: Any) -> Action:
    """Parse one strict JSON-compatible action object."""

    if not isinstance(data, dict):
        raise ActionValidationError("action must be a JSON object")
    if "action" in data:
        if set(data) != {"action"} or not isinstance(data["action"], dict):
            raise ActionValidationError("wrapped action must contain only an action object")
        data = data["action"]
    kind = data.get("kind")
    if kind == "observe_target":
        _strict_keys(data, {"kind", "target", "tool", "timeout_seconds"})
        target = data.get("target")
        tool = data.get("tool", "target_metadata")
        timeout = data.get("timeout_seconds", 10.0)
        if not isinstance(target, str) or not target.strip():
            raise ActionValidationError("observe_target.target must be a non-empty string")
        if not isinstance(tool, str) or not tool.strip():
            raise ActionValidationError("observe_target.tool must be a non-empty string")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ActionValidationError("observe_target.timeout_seconds must be numeric")
        if not 0 < float(timeout) <= 60:
            raise ActionValidationError("observe_target.timeout_seconds must be between 0 and 60")
        return ObserveTarget(target=target, tool=tool, timeout_seconds=float(timeout))
    if kind == "finish":
        _strict_keys(data, {"kind", "summary"})
        summary = data.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ActionValidationError("finish.summary must be a non-empty string")
        return Finish(summary=summary.strip())
    raise ActionValidationError("action.kind must be observe_target or finish")
