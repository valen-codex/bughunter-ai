"""LLM provider boundary with bounded transient retry handling."""

from __future__ import annotations

import json
import random
import socket
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .actions import LLMAction, parse_action
from .audit import AuditLogger
from .errors import ActionValidationError, BugHunterError
from .tools import ToolRegistry


class LLMProvider(Protocol):
    def propose(self, target: str, observations: Sequence[Mapping[str, Any]]) -> LLMAction:
        ...


class LLMProviderError(BugHunterError):
    pass


@dataclass(frozen=True)
class RetryDecision:
    category: str
    status_code: int | None = None


def classify_provider_error(error: BaseException) -> RetryDecision | None:
    """Return a retry decision only for known transient provider failures."""

    status_code = _status_code(error)
    if status_code in {429, 500, 502, 503, 504}:
        return RetryDecision(f"http_{status_code}", status_code)
    if status_code is not None:
        return None

    type_name = type(error).__name__.lower()
    if any(marker in type_name for marker in (
        "ratelimit",
        "serviceunavailable",
        "internalserver",
        "badgateway",
        "gatewaytimeout",
    )):
        return RetryDecision(_category_from_name(type_name))
    if isinstance(error, (ConnectionError, TimeoutError, socket.timeout)) or any(marker in type_name for marker in (
        "apiconnection",
        "connectionerror",
        "connecttimeout",
        "readtimeout",
    )):
        return RetryDecision("network")
    return None


class LiteLLMProvider:
    def __init__(
        self,
        model: str,
        registry: ToolRegistry,
        *,
        max_attempts: int = 5,
        initial_delay_seconds: float = 2.0,
        max_delay_seconds: float = 16.0,
        jitter_seconds: float = 0.25,
        sleeper: Callable[[float], None] = time.sleep,
        random_source: Callable[[], float] = random.random,
        audit: AuditLogger | None = None,
    ) -> None:
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or not 1 <= max_attempts <= 5:
            raise ValueError("max_attempts must be an integer between 1 and 5")
        if not _valid_delay(initial_delay_seconds) or not _valid_delay(max_delay_seconds):
            raise ValueError("retry delays must be finite and non-negative")
        if max_delay_seconds < initial_delay_seconds:
            raise ValueError("max_delay_seconds must not be less than initial_delay_seconds")
        if not _valid_delay(jitter_seconds):
            raise ValueError("jitter_seconds must be finite and non-negative")
        self.model = model
        self.registry = registry
        self.max_attempts = max_attempts
        self.initial_delay_seconds = float(initial_delay_seconds)
        self.max_delay_seconds = float(max_delay_seconds)
        self.jitter_seconds = float(jitter_seconds)
        self._sleep = sleeper
        self._random = random_source
        self.audit = audit
        self._run_id: str | None = None

    def set_run_id(self, run_id: str) -> None:
        """Attach the current agent run so provider retries can be audited."""

        self._run_id = run_id

    def propose(self, target: str, observations: Sequence[Mapping[str, Any]]) -> LLMAction:
        try:
            from litellm import completion
        except ImportError as exc:
            raise LLMProviderError("LiteLLM is not installed; install the package dependencies first") from exc
        catalog = json.dumps(self.registry.catalog(), sort_keys=True)
        system = (
            "You are a security assessment planning assistant. Return exactly one JSON object with "
            "the fields action, args, and rationale. "
            "For observe_target, args must contain target, tool, and timeout_seconds. "
            "For finish, args must be an empty object. "
            f"For observe_target, args.tool must be exactly one registered tool from this authoritative catalog:\n{catalog}\n"
            "You do not decide authorization, scope, tool allowlists, or safety policy. "
            "Only propose observe_target using an already allowlisted read-only tool, or finish. "
            "Use target_metadata for one HTTP metadata observation; subfinder for authorized root-domain subdomain discovery; "
            "httpx for authorized HTTP metadata probing; dnsx for allowlisted A, AAAA, CNAME, MX, or TXT DNS records; "
            "dig for one allowlisted A, AAAA, CNAME, MX, NS, or TXT query; katana for bounded same-origin URL discovery; "
            "and gau for passive historical URLs under an authorized root domain. Tool options must match the catalog exactly: "
            "subfinder accepts recursive/all_sources booleans, httpx accepts status_code/title/tech_detect/follow_redirects booleans, "
            "dnsx accepts record_types, dig accepts record_type, katana accepts depth 1-3 and js_crawl, and gau accepts subs. "
            "Never use curl, bash, sh, executable paths, "
            "command strings, exploitation, brute force, payload delivery, credential theft, phishing, "
            "persistence, or destructive actions. Never add extra fields."
        )
        user = json.dumps({"target": target, "observations": list(observations)}, sort_keys=True)
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = completion(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=0,
                    response_format={"type": "json_object"},
                )
            except Exception as exc:
                decision = classify_provider_error(exc)
                if decision is None:
                    raise LLMProviderError(
                        f"LiteLLM request failed with a non-retryable provider error ({_safe_error_category(exc)})"
                    ) from exc
                if attempt >= self.max_attempts:
                    raise LLMProviderError(
                        f"LiteLLM request failed after {attempt} attempts ({decision.category})"
                    ) from exc
                delay = self._retry_delay(attempt)
                self._log_retry(attempt, decision, delay)
                self._sleep(delay)
                continue
            return self._parse_response(response)
        raise LLMProviderError("LiteLLM request failed without a result")

    def _parse_response(self, response: Any) -> LLMAction:
        try:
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

    def _retry_delay(self, failed_attempt: int) -> float:
        base_delay = min(
            self.max_delay_seconds,
            self.initial_delay_seconds * (2 ** (failed_attempt - 1)),
        )
        return base_delay + (self.jitter_seconds * self._random())

    def _log_retry(self, failed_attempt: int, decision: RetryDecision, delay: float) -> None:
        if self.audit is None or self._run_id is None:
            return
        self.audit.log(
            self._run_id,
            "llm_retry",
            attempt=failed_attempt,
            next_attempt=failed_attempt + 1,
            max_attempts=self.max_attempts,
            error_category=decision.category,
            delay_seconds=delay,
            model=self.model,
        )


def _status_code(error: BaseException) -> int | None:
    for candidate in (
        getattr(error, "status_code", None),
        getattr(error, "status", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return candidate
    return None


def _category_from_name(type_name: str) -> str:
    if "ratelimit" in type_name:
        return "http_429"
    if "serviceunavailable" in type_name:
        return "http_503"
    if "internalserver" in type_name:
        return "http_500"
    if "badgateway" in type_name:
        return "http_502"
    if "gatewaytimeout" in type_name:
        return "http_504"
    return "provider_transient"


def _safe_error_category(error: BaseException) -> str:
    type_name = type(error).__name__.lower()
    if "auth" in type_name or "permission" in type_name or "forbidden" in type_name:
        return "authentication_or_permission"
    if "notfound" in type_name or "unsupported" in type_name or "model" in type_name:
        return "unsupported_model_or_resource"
    if "invalid" in type_name or "badrequest" in type_name:
        return "invalid_request"
    return "provider_error"


def _valid_delay(value: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 and value != float("inf") and value != float("-inf")

