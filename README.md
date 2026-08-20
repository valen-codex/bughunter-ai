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

Run the optional bounded reasoning/orchestration loop with explicit limits:

```bash
bughunter test https://example.com --orchestrate --max-iterations 5 --max-actions 5 --max-runtime 120
```

The orchestrator gives Gemini structured evidence and findings, validates its
planner response, and sends approved actions through the same registry, scope,
active-policy, and safe-executor gates. It stops on policy rejection, repeated
actions, budget exhaustion, provider failures, or a planner `finish` decision.

The scope policy controls allowed tools, action count, and timeouts. Audit and evidence events are written to `.bughunter/audit.jsonl` by default. Override paths with `--audit-file` or environment configuration.

## Tool catalog

Every tool requires explicit authorization and is checked by the scope policy before execution.

| Tool | Category | Risk | Purpose |
| --- | --- | --- | --- |
| `target_metadata` | observation | low | Bounded HTTP metadata request |
| `subfinder` | reconnaissance | low | Authorized root-domain subdomain discovery |
| `httpx` | reconnaissance | low | Basic metadata probing for one authorized HTTP origin |
| `dnsx` | reconnaissance | low | Allowlisted DNS record resolution |
| `dig` | reconnaissance | low | One allowlisted DNS record query |
| `katana` | reconnaissance | low | Bounded same-origin URL discovery |
| `gau` | reconnaissance | low | Passive historical URL retrieval for an authorized domain |

The registry is authoritative: the LLM can select only registered tools and cannot provide executables, shell commands, arbitrary flags, headers, proxies, output paths, or other command fragments. Reconnaissance results are evidence only and do not automatically trigger attacks or authorize newly discovered targets.

Transient LiteLLM failures are retried at the provider boundary, with five total attempts by default and bounded exponential backoff. Configure `BUGHUNTER_LLM_MAX_ATTEMPTS`, `BUGHUNTER_LLM_RETRY_INITIAL_DELAY`, `BUGHUNTER_LLM_RETRY_MAX_DELAY`, and `BUGHUNTER_LLM_RETRY_JITTER` when needed.

Use `--dry-run` to validate the planned actions and produce audit events without making the HTTP request:

```bash
bughunter test https://example.com --dry-run
```

## Safety boundaries

- Authorization and target scope are enforced by Python before and after every LLM proposal.
- The LLM returns one typed JSON action; it cannot authorize itself or select unregistered capabilities.
- Tools are registered Python callables with fixed names, typed input/output schemas, risk metadata, and bounded timeouts. There is no arbitrary shell execution.
- The registry contains only bounded read-only observation and reconnaissance tools; discovered domains and URLs are evidence only and are not automatically attacked or passed to other tools.
- Rate, concurrency, action-count, and timeout limits are enforced locally.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest
```
