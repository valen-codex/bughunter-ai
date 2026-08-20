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
from .policy import ActiveScanPolicy
from .reasoning import BoundedOrchestrator, OrchestrationLimits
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
    test.add_argument("--dry-run", action="store_true", help="validate and audit actions without executing tools")
    test.add_argument("--orchestrate", action="store_true", help="run bounded evidence-aware orchestration")
    test.add_argument("--max-iterations", type=int, default=5, help="maximum reasoning iterations")
    test.add_argument("--max-actions", type=int, help="maximum orchestrator tool actions")
    test.add_argument("--max-runtime", type=float, default=120.0, help="maximum orchestration runtime in seconds")
    test.add_argument("--max-evidence", type=int, default=500, help="maximum correlated evidence items")
    test.add_argument("--max-findings", type=int, default=100, help="maximum candidate findings")
    test.add_argument("--max-consecutive-failures", type=int, default=2, help="maximum consecutive planner/tool failures")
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
        audit = AuditLogger(audit_path)
        registry = default_registry()
        scope_validator = ScopeValidator(policy)
        active_policy = ActiveScanPolicy.from_scope(scope_validator)
        executor = SafeExecutor(
            registry,
            max_concurrency=config.max_concurrency,
            dry_run=args.dry_run,
            active_policy=active_policy,
            scope_validator=scope_validator,
        )
        try:
            provider = LiteLLMProvider(
                args.model or config.model,
                registry,
                max_attempts=config.llm_max_attempts,
                initial_delay_seconds=config.llm_initial_delay_seconds,
                max_delay_seconds=config.llm_max_delay_seconds,
                jitter_seconds=config.llm_retry_jitter_seconds,
                audit=audit,
            )
            if args.orchestrate:
                limits = OrchestrationLimits(
                    max_iterations=args.max_iterations,
                    max_actions=args.max_actions if args.max_actions is not None else min(5, policy.max_actions),
                    max_runtime_seconds=args.max_runtime,
                    max_evidence=args.max_evidence,
                    max_findings=args.max_findings,
                    max_consecutive_failures=args.max_consecutive_failures,
                )
                result = BoundedOrchestrator(
                    provider=provider,
                    scope=scope_validator,
                    registry=registry,
                    executor=executor,
                    audit=audit,
                    active_policy=active_policy,
                    limits=limits,
                ).run(args.target)
            else:
                result = Agent(
                    provider=provider,
                    scope=scope_validator,
                    registry=registry,
                    executor=executor,
                    audit=audit,
                    active_policy=active_policy,
                ).run(args.target)
        finally:
            executor.close()
        print(f"{result.status}: {result.summary} ({result.actions} action(s), run {result.run_id})")
        return 0 if result.status == "finished" else 1
    except (BugHunterError, ValueError) as exc:
        print(f"bughunter: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
