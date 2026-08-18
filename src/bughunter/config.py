"""Environment-backed application configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigurationError


def _bounded_int(name: str, value: str | None, default: int, minimum: int, maximum: int) -> int:
    if value is None:
        return default
    try:
        result = int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc
    if not minimum <= result <= maximum:
        raise ConfigurationError(f"{name} must be between {minimum} and {maximum}")
    return result


def _bounded_float(name: str, value: str | None, default: float, minimum: float, maximum: float) -> float:
    if value is None:
        return default
    try:
        result = float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be numeric") from exc
    if not minimum <= result <= maximum:
        raise ConfigurationError(f"{name} must be between {minimum} and {maximum}")
    return result


@dataclass(frozen=True)
class AppConfig:
    model: str = "gemini/gemini-2.5-flash"
    scope_file: Path | None = None
    audit_file: Path = Path(".bughunter/audit.jsonl")
    max_concurrency: int = 2
    llm_max_attempts: int = 5
    llm_initial_delay_seconds: float = 2.0
    llm_max_delay_seconds: float = 16.0
    llm_retry_jitter_seconds: float = 0.25

    def __post_init__(self) -> None:
        if self.llm_max_delay_seconds < self.llm_initial_delay_seconds:
            raise ConfigurationError("BUGHUNTER_LLM_RETRY_MAX_DELAY must not be less than the initial delay")

    @classmethod
    def from_env(cls) -> "AppConfig":
        scope = os.environ.get("BUGHUNTER_SCOPE_FILE")
        audit = os.environ.get("BUGHUNTER_AUDIT_FILE", ".bughunter/audit.jsonl")
        model = os.environ.get("BUGHUNTER_LLM_MODEL", cls.model)
        if not model.strip():
            raise ConfigurationError("BUGHUNTER_LLM_MODEL cannot be empty")
        return cls(
            model=model,
            scope_file=Path(scope) if scope else None,
            audit_file=Path(audit),
            max_concurrency=_bounded_int("BUGHUNTER_MAX_CONCURRENCY", os.environ.get("BUGHUNTER_MAX_CONCURRENCY"), 2, 1, 8),
            llm_max_attempts=_bounded_int("BUGHUNTER_LLM_MAX_ATTEMPTS", os.environ.get("BUGHUNTER_LLM_MAX_ATTEMPTS"), 5, 1, 5),
            llm_initial_delay_seconds=_bounded_float("BUGHUNTER_LLM_RETRY_INITIAL_DELAY", os.environ.get("BUGHUNTER_LLM_RETRY_INITIAL_DELAY"), 2.0, 0.0, 60.0),
            llm_max_delay_seconds=_bounded_float("BUGHUNTER_LLM_RETRY_MAX_DELAY", os.environ.get("BUGHUNTER_LLM_RETRY_MAX_DELAY"), 16.0, 0.0, 120.0),
            llm_retry_jitter_seconds=_bounded_float("BUGHUNTER_LLM_RETRY_JITTER", os.environ.get("BUGHUNTER_LLM_RETRY_JITTER"), 0.25, 0.0, 10.0),
        )

