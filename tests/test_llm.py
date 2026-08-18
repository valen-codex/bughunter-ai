import sys
from types import SimpleNamespace

from bughunter.actions import ActionName, ObserveTargetArgs
from bughunter.llm import LiteLLMProvider
from bughunter.tools import default_registry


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
    assert "Use target_metadata for the initial observation" in calls[0]["messages"][0]["content"]


def test_litellm_provider_converts_observe_payload(monkeypatch) -> None:
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=(
        '{"action":"observe_target","args":{"target":"http://127.0.0.1:8000","tool":"target_metadata","timeout_seconds":10},'
        '"rationale":"initial observation"}'
    )))])
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=lambda **kwargs: response))
    action = LiteLLMProvider("gemini/gemini-3.6-flash", default_registry()).propose("http://127.0.0.1:8000", [])
    assert isinstance(action.args, ObserveTargetArgs)
    assert action.to_internal_action().target == "http://127.0.0.1:8000"
