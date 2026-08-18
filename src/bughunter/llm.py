"""LLM provider boundary. Gemini is reached through LiteLLM only."""

from __future__ import annotations

import json
from typing import Any, Mapping, Protocol, Sequence

from .actions import LLMAction, parse_action
from .errors import ActionValidationError, BugHunterError
from .tools import ToolRegistry


class LLMProvider(Protocol):
    def propose(self, target: str, observations: Sequence[Mapping[str, Any]]) -> LLMAction:
        ...


class LLMProviderError(BugHunterError):
    pass


class LiteLLMProvider:
    def __init__(self, model: str, registry: ToolRegistry) -> None:
        self.model = model
        self.registry = registry

    def propose(self, target: str, observations: Sequence[Mapping[str, Any]]) -> LLMAction:
        try:
            from litellm import completion
        except ImportError as exc:
            raise LLMProviderError("LiteLLM is not installed; install the package dependencies first") from exc
        catalog = "\n".join(
            f'- {tool["name"]}: {tool["description"]}'
            for tool in self.registry.catalog()
        )
        system = (
            "You are a security assessment planning assistant. Return exactly one JSON object with "
            "the fields action, args, and rationale. "
            "For observe_target, args must contain target, tool, and timeout_seconds. "
            "For finish, args must be an empty object. "
            f"For observe_target, args.tool must be exactly one registered tool from this catalog:\n{catalog}\n"
            "You do not decide authorization, scope, tool allowlists, or safety policy. "
            "Only propose observe_target using an already allowlisted read-only tool, or finish. "
            "Use target_metadata for the initial observation. Never use curl, bash, sh, executable paths, "
            "command strings, exploitation, brute force, payload delivery, credential theft, phishing, "
            "persistence, or destructive actions. Never add extra fields."
        )
        user = json.dumps({"target": target, "observations": list(observations)}, sort_keys=True)
        try:
            response = completion(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
            if not isinstance(content, str):
                raise LLMProviderError("LiteLLM returned no text content")
            content = content.strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            return parse_action(json.loads(content), registered_tools=self.registry.names())
        except LLMProviderError:
            raise
        except ActionValidationError as exc:
            raise LLMProviderError(f"LiteLLM returned an invalid registered action: {exc}") from exc
        except (AttributeError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LLMProviderError(f"LiteLLM returned an invalid structured action: {exc}") from exc
