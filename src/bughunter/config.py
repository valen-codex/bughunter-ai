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


@dataclass(frozen=True)
class AppConfig:
    model: str = "gemini/gemini-2.5-flash"
    scope_file: Path | None = None
    audit_file: Path = Path(".bughunter/audit.jsonl")
    max_concurrency: int = 2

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
        )
