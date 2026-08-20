"""LLM provider boundary with bounded transient retry handling."""

from __future__ import annotations

import json
import random
import socket
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .actions import LLMAction, parse_action
from .audit import AuditLogger
from .errors import ActionValidationError, BugHunterError
from .tools import ToolRegistry


_ANALYSIS_FORBIDDEN_KEYS = frozenset({
    "api_key", "argv", "command", "cmd", "executable", "flags", "headers",
    "password", "payload", "proxy", "secret", "shell", "token",
})


class LLMProvider(Protocol):
    def propose(self, target: str, observations: Sequence[Mapping[str, Any]]) -> LLMAction:
        ...


class LLMProviderError(BugHunterError):
    pass


def validate_evidence_references(
    evidence_ids: Sequence[str],
    available_ids: Collection[str],
) -> tuple[str, ...]:
    """Validate IDs cited by an LLM analysis against the trusted evidence set."""

    if not isinstance(evidence_ids, Sequence) or isinstance(evidence_ids, (str, bytes)):
        raise ActionValidationError("LLM evidence references must be an array")
    normalized = tuple(sorted(set(evidence_ids)))
    if not normalized or any(not isinstance(item, str) or not item.strip() for item in normalized):
        raise ActionValidationError("LLM security claims require evidence IDs")
    unknown = set(normalized) - set(available_ids)
    if unknown:
        raise ActionValidationError(f"LLM cited unknown evidence IDs: {sorted(unknown)}")
    return normalized


def build_evidence_analysis_context(evidence: Sequence[Mapping[str, Any]]) -> str:
    """Build a bounded, ID-preserving context without exposing raw tool commands."""

    safe_items = []
    for item in evidence:
        if not isinstance(item, Mapping) or not isinstance(item.get("evidence_id"), str):
            raise ActionValidationError("analysis evidence entries require evidence_id")
        metadata = item.get("metadata", {})
        if isinstance(metadata, Mapping):
            metadata = {
                str(key): value
                for key, value in metadata.items()
                if str(key).lower() not in _ANALYSIS_FORBIDDEN_KEYS
            }
        else:
            metadata = {}
        safe_items.append({
            "evidence_id": item["evidence_id"],
            "source_tool": item.get("source_tool"),
            "evidence_type": item.get("evidence_type"),
            "target": item.get("target"),
            "normalized_value": item.get("normalized_value"),
            "confidence": item.get("confidence"),
            "metadata": metadata,
        })
    return json.dumps(safe_items, sort_keys=True, default=str)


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
            "Only propose observe_target using an already allowlisted registered tool, or finish. "
            "The catalog capability field is authoritative: passive and HTTP_METADATA tools are bounded observations, "
            "while ACTIVE tools require explicit active-tool authorization and approval in the scope context. "
            "Never propose an ACTIVE tool unless that authorization is explicitly present. "
            "Active options must be enumerated schema fields with bounded values; do not invent options. "
            "Evidence supplied for analysis is authoritative and may be cited only by its supplied evidence_id. "
            "You may correlate evidence and explain candidate risks, but you may not invent evidence, tool output, "
            "or confidence, and you may never mark a finding verified. Verification is performed only by the "
            "policy-approved verification state machine using explicit verification evidence. "
            "Use target_metadata for one HTTP metadata observation; subfinder for authorized root-domain subdomain discovery; "
            "httpx for authorized HTTP metadata probing; dnsx for allowlisted A, AAAA, CNAME, MX, or TXT DNS records; "
            "dig for one allowlisted A, AAAA, CNAME, MX, NS, or TXT query; katana for bounded same-origin URL discovery; "
            "gau for passive historical URLs under an authorized root domain; naabu for bounded top-port discovery; "
            "nuclei only for safe exposure, misconfiguration, informational, or technology checks; arjun for bounded GET/POST "
            "parameter analysis; ffuf only with the built-in bounded path profile; and dalfox only for non-destructive XSS analysis. "
            "Tool options must match the catalog exactly: "
            "subfinder accepts recursive/all_sources booleans, httpx accepts status_code/title/tech_detect/follow_redirects booleans, "
            "dnsx accepts record_types, dig accepts record_type, katana accepts depth 1-3 and js_crawl, gau accepts subs, "
            "naabu accepts only top_ports 100 or 1000, nuclei accepts only the safe template categories, arjun accepts only "
            "GET or POST and bounded threads, ffuf accepts only bounded budgets, and dalfox accepts only bounded budgets. "
            "Active tools require explicit scope authorization, approval, rate, concurrency, timeout, and request budgets. "
            "Never invent template paths, wordlists, payloads, headers, proxies, or other active options. "
            "Never use command, shell, flags, executable paths, arbitrary headers, curl, bash, or sh; "
            "never generate arbitrary command strings or shell metacharacters. "
            "Never propose exploitation, brute force, payload delivery, credential theft, phishing, "
            "persistence, or destructive actions. Never add extra fields."
        )
        user = json.dumps({"target": target, "observations": list(observations)}, sort_keys=True)
        response = self._request_completion(completion, system, user)
        return self._parse_response(response)

    def propose_reasoning(self, context: Any) -> Mapping[str, Any]:
        """Request a strict planner object for the Stage 6 reasoning boundary."""

        try:
            from litellm import completion
        except ImportError as exc:
            raise LLMProviderError("LiteLLM is not installed; install the package dependencies first") from exc
        catalog = json.dumps(self.registry.catalog(), sort_keys=True)
        system = (
            "You are a bounded security assessment reasoning assistant. Return exactly one JSON object with no extra fields. "
            "The decision must be one of observe, inspect, propose_tool_action, analyze, or finish. "
            "For propose_tool_action, require exactly tool, target, timeout_seconds, options, rationale, expected_evidence, "
            "and optionally evidence_ids. expected_evidence is informational only and must contain evidence type names. "
            "For analyze, include analysis and evidence_ids. For finish, include rationale only plus optional evidence_ids. "
            f"Only registered tools from this authoritative catalog may be selected:\n{catalog}\n"
            "Every proposed target, timeout, option, and evidence reference is validated outside the model. "
            "Authorization, scope, excluded targets, risk policy, active-scan policy, budgets, and execution remain deterministic. "
            "Use only the structured options in the catalog. Never generate command, cmd, shell, executable, flags, headers, "
            "payload, proxy, wordlist, template path, arbitrary arguments, or shell metacharacters. "
            "Do not invent evidence, tool output, findings, confidence, or vulnerability verification. "
            "Expected evidence is not actual evidence. Reference only evidence_ids supplied in the context. "
            "You may correlate observations, explain candidate risks, prioritize safe verification, and propose one registered tool. "
            "Never execute a command or claim that you executed a tool. Never mark a finding verified."
        )
        if hasattr(context, "to_dict") and callable(context.to_dict):
            context_data = context.to_dict()
        elif isinstance(context, Mapping):
            context_data = dict(context)
        else:
            raise LLMProviderError("reasoning context is not serializable")
        user = json.dumps(context_data, sort_keys=True, default=str)
        response = self._request_completion(completion, system, user)
        try:
            return json.loads(self._response_content(response))
        except LLMProviderError:
            raise
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LLMProviderError(f"LiteLLM returned an invalid structured reasoning response: {exc}") from exc

    reason = propose_reasoning

    def _request_completion(self, completion: Callable[..., Any], system: str, user: str) -> Any:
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
            return response
        raise LLMProviderError("LiteLLM request failed without a result")

    def _parse_response(self, response: Any) -> LLMAction:
        try:
            content = self._response_content(response)
            return parse_action(json.loads(content), registered_tools=self.registry.names())
        except LLMProviderError:
            raise
        except ActionValidationError as exc:
            raise LLMProviderError(f"LiteLLM returned an invalid registered action: {exc}") from exc
        except (AttributeError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LLMProviderError(f"LiteLLM returned an invalid structured action: {exc}") from exc

    @staticmethod
    def _response_content(response: Any) -> str:
        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMProviderError("LiteLLM returned no text content") from exc
        if not isinstance(content, str):
            raise LLMProviderError("LiteLLM returned no text content")
        content = content.strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return content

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
