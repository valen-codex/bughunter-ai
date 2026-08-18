import sys
from types import SimpleNamespace

import pytest

from bughunter.actions import ActionName, ObserveTargetArgs
from bughunter.audit import AuditLogger
from bughunter.llm import LLMProviderError, LiteLLMProvider
from bughunter.tools import default_registry


def response(content: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def finish_response():
    return response('{"action":"finish","args":{},"rationale":"done"}')


class ServiceUnavailableError(Exception):
    pass


class RateLimitError(Exception):
    pass


class AuthenticationError(Exception):
    pass


class NotFoundError(Exception):
    status_code = 404


def test_litellm_provider_requests_json_and_parses_new_protocol(monkeypatch) -> None:
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"action":"finish","args":{},"rationale":"done"}'))])

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    action = LiteLLMProvider("gemini/gemini-3.6-flash", default_registry()).propose("http://127.0.0.1:8000", [])
    assert action.action is ActionName.FINISH
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert "action, args, and rationale" in calls[0]["messages"][0]["content"]
    assert "target_metadata" in calls[0]["messages"][0]["content"]
    assert "subfinder" in calls[0]["messages"][0]["content"]
    assert "recursive" in calls[0]["messages"][0]["content"]
    assert "Use target_metadata for one HTTP metadata observation" in calls[0]["messages"][0]["content"]
    for tool_name in ("httpx", "dnsx", "dig", "katana", "gau"):
        assert tool_name in calls[0]["messages"][0]["content"]


def test_litellm_provider_converts_observe_payload(monkeypatch) -> None:
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=(
        '{"action":"observe_target","args":{"target":"http://127.0.0.1:8000","tool":"target_metadata","timeout_seconds":10},'
        '"rationale":"initial observation"}'
    )))])
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: response))
    action = LiteLLMProvider("gemini/gemini-3.6-flash", default_registry()).propose("http://127.0.0.1:8000", [])
    assert isinstance(action.args, ObserveTargetArgs)
    assert action.to_internal_action().target == "http://127.0.0.1:8000"


def test_litellm_provider_retries_503_then_succeeds(monkeypatch) -> None:
    calls = []
    delays = []

    def completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ServiceUnavailableError("503")
        return finish_response()

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        default_registry(),
        sleeper=delays.append,
        jitter_seconds=0,
    )
    assert provider.propose("http://127.0.0.1:8000", []).action is ActionName.FINISH
    assert len(calls) == 2
    assert delays == [2.0]


def test_litellm_provider_retries_429_then_succeeds(monkeypatch) -> None:
    calls = []
    delays = []

    def completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RateLimitError("429")
        return finish_response()

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        default_registry(),
        sleeper=delays.append,
        jitter_seconds=0,
    )
    provider.propose("http://127.0.0.1:8000", [])
    assert len(calls) == 2
    assert delays == [2.0]


@pytest.mark.parametrize("error", [ConnectionError("connection reset"), TimeoutError("request timed out")])
def test_litellm_provider_retries_transient_network_errors(monkeypatch, error: Exception) -> None:
    calls = []
    delays = []

    def completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise error
        return finish_response()

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        default_registry(),
        sleeper=delays.append,
        jitter_seconds=0,
    )
    provider.propose("http://127.0.0.1:8000", [])
    assert len(calls) == 2
    assert delays == [2.0]


@pytest.mark.parametrize("status_code", [500, 502, 504])
def test_litellm_provider_retries_transient_http_status(monkeypatch, status_code: int) -> None:
    calls = []
    delays = []

    class HTTPFailure(Exception):
        pass

    error = HTTPFailure(str(status_code))
    error.status_code = status_code

    def completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise error
        return finish_response()

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        default_registry(),
        sleeper=delays.append,
        jitter_seconds=0,
    )
    provider.propose("http://127.0.0.1:8000", [])
    assert len(calls) == 2
    assert delays == [2.0]


def test_litellm_provider_uses_exponential_backoff_and_stops_at_five_attempts(monkeypatch) -> None:
    calls = []
    delays = []

    def completion(**kwargs):
        calls.append(kwargs)
        raise ServiceUnavailableError("503")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        default_registry(),
        sleeper=delays.append,
        jitter_seconds=0,
    )
    with pytest.raises(LLMProviderError, match="after 5 attempts"):
        provider.propose("http://127.0.0.1:8000", [])
    assert len(calls) == 5
    assert delays == [2.0, 4.0, 8.0, 16.0]


@pytest.mark.parametrize("error", [AuthenticationError("bad key"), NotFoundError("unsupported model")])
def test_litellm_provider_does_not_retry_permanent_provider_errors(monkeypatch, error: Exception) -> None:
    calls = []
    delays = []

    def completion(**kwargs):
        calls.append(kwargs)
        raise error

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        default_registry(),
        sleeper=delays.append,
        jitter_seconds=0,
    )
    with pytest.raises(LLMProviderError, match="non-retryable"):
        provider.propose("http://127.0.0.1:8000", [])
    assert len(calls) == 1
    assert delays == []


def test_litellm_provider_does_not_retry_malformed_response(monkeypatch) -> None:
    calls = []
    delays = []

    def completion(**kwargs):
        calls.append(kwargs)
        return response("not-json")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        default_registry(),
        sleeper=delays.append,
        jitter_seconds=0,
    )
    with pytest.raises(LLMProviderError, match="invalid structured action"):
        provider.propose("http://127.0.0.1:8000", [])
    assert len(calls) == 1
    assert delays == []


def test_litellm_provider_audits_retry_without_secrets(monkeypatch, tmp_path) -> None:
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ServiceUnavailableError("secret-api-key-must-not-be-logged")
        return finish_response()

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    audit_path = tmp_path / "audit.jsonl"
    provider = LiteLLMProvider(
        "gemini/gemini-3.6-flash",
        default_registry(),
        sleeper=lambda delay: None,
        jitter_seconds=0,
        audit=AuditLogger(audit_path),
    )
    provider.set_run_id("run-123")
    provider.propose("http://127.0.0.1:8000", [])
    record = audit_path.read_text(encoding="utf-8").strip()
    assert '"event": "llm_retry"' in record
    assert '"attempt": 1' in record
    assert '"model": "gemini/gemini-3.6-flash"' in record
    assert "secret-api-key-must-not-be-logged" not in record

