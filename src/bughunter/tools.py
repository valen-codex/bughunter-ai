"""Explicit allowlisted tools. No arbitrary shell execution exists here."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any, Mapping
from urllib.request import Request, urlopen

from .actions import Action, ObserveTarget
from .errors import ToolExecutionError

ToolHandler = Callable[[Action], Mapping[str, Any]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    handler: ToolHandler
    max_timeout_seconds: float = 15.0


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

    def names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def catalog(self) -> tuple[dict[str, str], ...]:
        return tuple(
            {"name": tool.name, "description": tool.description}
            for tool in sorted(self._tools.values(), key=lambda item: item.name)
        )


def _target_metadata(action: Action) -> Mapping[str, Any]:
    if not isinstance(action, ObserveTarget):
        raise ToolExecutionError("target_metadata requires observe_target")
    request = Request(action.target, method="HEAD", headers={"User-Agent": "bughunter-ai/0.1"})
    try:
        with urlopen(request, timeout=action.timeout_seconds) as response:
            headers = {key.lower(): value for key, value in response.headers.items() if key.lower() in {"content-type", "server", "content-length"}}
            return {"url": response.geturl(), "status": response.status, "headers": headers}
    except OSError as exc:
        raise ToolExecutionError(f"target metadata request failed: {exc}") from exc


def default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        name="target_metadata",
        description="Perform one scoped HTTP HEAD request and return limited response metadata.",
        handler=_target_metadata,
    ))
    return registry
