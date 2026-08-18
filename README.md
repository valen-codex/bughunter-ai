# BugHunter AI

BugHunter AI is a safety-first foundation for authorized security assessments. The first milestone provides configuration, explicit scope validation, typed actions, an allowlisted read-only tool, a bounded executor, a LiteLLM/Gemini provider boundary, audit logging, and tests. It does not provide exploitation capabilities.

## Install without manual virtual-environment activation

On Kali or another Linux system, install the CLI with `pipx`:

```bash
pipx install .
```

Set the Gemini credential expected by LiteLLM and point BugHunter at an authorization file:

```bash
export GEMINI_API_KEY="..."
export BUGHUNTER_SCOPE_FILE="$PWD/scope.json"
```

Copy `scope.example.json` to `scope.json` and replace its values with written authorization and the exact approved target. A missing scope, a false authorization flag, or a target mismatch causes a refusal before the LLM is called.

Run the primary command:

```bash
bughunter test https://example.com
```

The scope policy controls allowed tools, action count, and timeouts. Audit and evidence events are written to `.bughunter/audit.jsonl` by default. Override paths with `--audit-file` or environment configuration.

## Safety boundaries

- Authorization and target scope are enforced by Python before and after every LLM proposal.
- The LLM returns one typed JSON action; it cannot authorize itself or select unregistered capabilities.
- Tools are registered Python callables with fixed names and bounded timeouts. There is no arbitrary shell execution.
- The initial registry contains only one read-only HTTP metadata action.
- Rate, concurrency, action-count, and timeout limits are enforced locally.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest
```
