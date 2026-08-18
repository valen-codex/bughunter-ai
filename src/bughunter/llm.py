"""LLM provider boundary. Gemini is reached through LiteLLM only."""

from __future__ import annotations

import json
from typing import Any, Mapping, Protocol, Sequence

from .actions import LLMAction, parse_action
from .errors import BugHunterError


class LLMProvider(Protocol):
    def propose(self, target: str, observations: Sequence[Mapping[str, Any]]) -> LLMAction:
        ...


class LLMProviderError(BugHunterError):
    pass


class LiteLLMProvider:
    def __init__(self, model: str) -> None:
        self.model = model

    def propose(self, target: str, observations: Sequence[Mapping[str, Any]]) -> LLMAction:
        try:
            from litellm import completion
        except ImportError as exc:
            raise LLMProviderError("LiteLLM is not installed; install the package dependencies first") from exc
        system = (
            "You are a security assessment planning assistant. Return exactly one JSON object with "
            "the fields action, args, and rationale. "
            "For observe_target, args must contain target, tool, and timeout_seconds. "
            "For finish, args must be an empty object. "
            "You do not decide authorization, scope, tool allowlists, or safety policy. "
            "Only propose observe_target using an already allowlisted read-only tool, or finish. "
            "Never add extra fields or propose exploitation, brute force, payload delivery, "
            "credential theft, phishing, persistence, destructive actions, or arbitrary commands."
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
            return parse_action(json.loads(content))
        except LLMProviderError:
            raise
        except (AttributeError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LLMProviderError(f"LiteLLM returned an invalid structured action: {exc}") from exc
