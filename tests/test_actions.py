import pytest

from bughunter.actions import Finish, ObserveTarget, parse_action
from bughunter.errors import ActionValidationError


def test_parse_typed_observe_action() -> None:
    action = parse_action({"kind": "observe_target", "target": "https://example.com"})
    assert isinstance(action, ObserveTarget)
    assert action.tool == "target_metadata"


def test_parse_rejects_unknown_fields() -> None:
    with pytest.raises(ActionValidationError):
        parse_action({"kind": "finish", "summary": "done", "command": "id"})


def test_parse_finish() -> None:
    assert parse_action({"kind": "finish", "summary": "No further safe observations."}) == Finish("No further safe observations.")
