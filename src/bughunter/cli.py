"""Command-line interface for the foundation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import Agent
from .audit import AuditLogger
from .config import AppConfig
from .errors import BugHunterError
from .executor import SafeExecutor
from .llm import LiteLLMProvider
from .scope import ScopeValidator, load_scope
from .tools import default_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bughunter", description="Safety-first security assessment agent")
    parser.add_argument("--version", action="version", version="0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)
    test = commands.add_parser("test", help="run a scoped assessment")
    test.add_argument("target", help="authorized HTTP(S) target")
    test.add_argument("--scope-file", type=Path, help="explicit authorization and scope JSON file")
    test.add_argument("--audit-file", type=Path, help="JSONL audit/evidence output path")
    test.add_argument("--model", help="LiteLLM model name; defaults to a Gemini model")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "test":
        return 2
    try:
        config = AppConfig.from_env()
        scope_path = args.scope_file or config.scope_file
        if scope_path is None:
            raise BugHunterError("an authorization scope is required; use --scope-file or BUGHUNTER_SCOPE_FILE")
        policy = load_scope(scope_path)
        audit_path = args.audit_file or config.audit_file
        registry = default_registry()
        executor = SafeExecutor(registry, max_concurrency=config.max_concurrency)
        try:
            result = Agent(
                provider=LiteLLMProvider(args.model or config.model, registry),
                scope=ScopeValidator(policy),
                registry=registry,
                executor=executor,
                audit=AuditLogger(audit_path),
            ).run(args.target)
        finally:
            executor.close()
        print(f"{result.status}: {result.summary} ({result.actions} action(s), run {result.run_id})")
        return 0 if result.status == "finished" else 1
    except BugHunterError as exc:
        print(f"bughunter: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
