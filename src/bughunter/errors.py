class BugHunterError(Exception):
    """Base exception for expected application errors."""


class ConfigurationError(BugHunterError):
    """Configuration or scope data is invalid."""


class ScopeViolation(BugHunterError):
    """A target or action is outside the approved scope."""


class ActionValidationError(BugHunterError):
    """An LLM-proposed action is malformed or unsupported."""


class ToolExecutionError(BugHunterError):
    """A registered tool could not execute safely."""

    def __init__(self, message: str, evidence: object | None = None) -> None:
        super().__init__(message)
        self.evidence = dict(evidence) if isinstance(evidence, dict) else {}

