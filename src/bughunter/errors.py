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


class ActiveScanPolicyViolation(BugHunterError):
    """Structured rejection raised before an active tool can execute."""

    def __init__(
        self,
        reason: str,
        message: str | None = None,
        *,
        tool: str | None = None,
        target: str | None = None,
        policy: dict[str, object] | None = None,
    ) -> None:
        self.reason = reason
        self.evidence = {
            "status": "rejected",
            "reason": reason,
            "tool": tool,
            "target": target,
            "policy": policy or {},
        }
        super().__init__(message or f"active scan policy rejected request: {reason}")


class EvidenceValidationError(BugHunterError):
    """Evidence was malformed, unsafe, or outside the approved scope."""

    def __init__(self, message: str, *, reason: str = "invalid_evidence", evidence: object | None = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.evidence = dict(evidence) if isinstance(evidence, dict) else {
            "status": "rejected",
            "reason": reason,
        }
