# AGENTS.md

`llm-quota` is a Rust CLI (edition 2024) that inspects AI subscription usage quotas through official provider CLI binaries and their dotted wrapper names (such as `agy.agent001`, `claude.conao3`, `codex.agent001`).

## Architecture

- CLI grammar follows the AWS CLI style (`clap` derive + `src/grammar.rs` + `src/output.rs`): `llm-quota [global options] <command> <subcommand> [--parameter value ...]`.
- Output keys use PascalCase JSON (`--output json|text|table`, default `json`).
- Exit codes: `0` success, `252` parameter/grammar error, `254` target CLI/protocol error, `255` other failure (such as missing binary).
- Provider adapters (`src/providers/`):
  - `antigravity`: `<bin> usage --json`
  - `claude`: `<bin> --input-format stream-json --output-format stream-json --verbose --no-session-persistence --setting-sources ""` with `control_request` (`initialize`, `get_usage`)
  - `codex`: `<bin> app-server` with JSON-RPC (`initialize`, `initialized`, `account/rateLimits/read`)
  - `grok`: `<bin> agent stdio` with ACP (`initialize`, `_x.ai/billing`)
- Subprocesses (`src/process.rs`) set `PR_SET_PDEATHSIG` on Linux, enforce timeouts, and terminate children on completion or failure.

## Verification

Run checks inside the Nix devShell:

```bash
nix develop --command make check
./scripts/verify-package.sh
```
