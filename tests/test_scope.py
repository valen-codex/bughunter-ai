import pytest

from bughunter.actions import ObserveTarget
from bughunter.errors import ConfigurationError, ScopeViolation
from bughunter.scope import ScopePolicy, ScopeValidator, normalize_target


def policy() -> ScopePolicy:
    return ScopePolicy.from_mapping({
        "authorized": True,
        "authorization_reference": "written-approval-123",
        "targets": ["https://Example.com/path"],
        "allowed_tools": ["target_metadata"],
    })


def test_normalize_target_uses_authorized_origin() -> None:
    assert normalize_target("Example.com/path") == "https://example.com"


def test_target_must_be_explicitly_in_scope() -> None:
    validator = ScopeValidator(policy())
    assert validator.validate_target("https://example.com/other") == "https://example.com"
    with pytest.raises(ScopeViolation):
        validator.validate_target("https://not-example.com")


def test_scope_requires_explicit_authorization() -> None:
    with pytest.raises(ConfigurationError):
        ScopePolicy.from_mapping({"authorized": False, "targets": ["https://example.com"], "allowed_tools": ["target_metadata"], "authorization_reference": "x"})


def test_action_scope_is_checked_outside_llm() -> None:
    validator = ScopeValidator(policy())
    with pytest.raises(ScopeViolation):
        validator.validate_action(ObserveTarget("https://example.com", tool="unregistered"))
