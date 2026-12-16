<p align="center"><img src="docs/assets/banner.png" alt="llm-quota: Inspect AI subscription usage quotas through official CLI binaries" width="880"></p>
<p align="center"><strong>Inspect AI subscription usage quotas through official CLI binaries</strong></p>
<p align="center"><a href="https://github.com/conao3/rust-llm-quota/actions/workflows/ci.yml"><img src="https://github.com/conao3/rust-llm-quota/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a> <a href="https://github.com/conao3/rust-llm-quota/releases"><img src="https://img.shields.io/github/v/tag/conao3/rust-llm-quota" alt="Latest tag"></a> <a href="LICENSE"><img src="https://img.shields.io/github/license/conao3/rust-llm-quota" alt="License"></a> <a href="https://github.com/conao3/rust-llm-quota/stargazers"><img src="https://img.shields.io/github/stars/conao3/rust-llm-quota?style=flat" alt="GitHub stars"></a></p>
<p align="center"><a href="#quick-start">Quick start</a> | <a href="#providers">Providers</a> | <a href="#command-line">Command line</a> | <a href="#output">Output</a></p>
<h1>llm-quota</h1>

A Rust CLI tool that inspects AI subscription usage quotas by invoking official provider CLI binaries (including dotted profile wrappers such as `agy.agent001`, `claude.conao3`, and `codex.agent001`) rather than calling private HTTP endpoints directly.

## Providers

| Provider | Official CLI mechanism | Auto-discovered binary names |
|---|---|---|
| `antigravity` | `<bin> usage --json` | `agy`, `agy.*` |
| `claude` | `<bin> --input-format stream-json --output-format stream-json --verbose --no-session-persistence --setting-sources ""` (`control_request`: `initialize`, `get_usage`) | `claude`, `claude.*` |
| `codex` | `<bin> app-server` (JSON-RPC: `initialize`, `initialized`, `account/rateLimits/read`) | `codex`, `codex.*` |
| `grok` | `<bin> agent stdio` (ACP: `initialize`, `_x.ai/billing`) | `grok`, `grok.*` |

## Quick start

```bash
# List discovered official CLIs and wrappers in PATH
llm-quota provider list-binaries

# Fetch quota across all discovered CLIs in parallel
llm-quota usage list-usages

# Fetch a single provider (auto-selects `agy` or a single `agy.*` wrapper)
llm-quota usage get-antigravity-usage

# Specify any custom binary name or absolute path (e.g. agt.agent001)
llm-quota usage get-antigravity-usage --binary agt.agent001
llm-quota usage list-usages --binaries antigravity:agt.agent001 claude.conao3 codex.agent001

# Keep the batch report on stdout, but signal incomplete results to scripts
llm-quota usage list-usages --providers antigravity codex --strict

# Show only the normalized single-provider report
llm-quota usage get-codex-usage --no-include-raw
```

## Command line

Commands follow the AWS CLI grammar: `llm-quota [global options] <command> <subcommand> [--parameter value ...]`.

- Global options: `--output json|text|table` (default `json`), `--debug`, `--version`.
- `help` works at every level: `llm-quota help`, `llm-quota usage help`, `llm-quota usage get-antigravity-usage help`.
- Subcommands:
  - `provider list-binaries [--providers <provider> ...]`
  - `usage get-antigravity-usage [--binary <name-or-path>] [--timeout-secs <n>] [--no-include-raw]`
  - `usage get-claude-usage [--binary <name-or-path>] [--timeout-secs <n>] [--no-include-raw]`
  - `usage get-codex-usage [--binary <name-or-path>] [--timeout-secs <n>] [--no-include-raw]`
  - `usage get-grok-usage [--binary <name-or-path>] [--timeout-secs <n>] [--no-include-raw]`
  - `usage list-usages [--providers <provider> ...] [--binaries <spec> ...] [--timeout-secs <n>] [--include-raw | --no-include-raw] [--strict]`

### Binary resolution order

For `get-*-usage`:

1. `--binary <name-or-path>` (accepts any executable name in `PATH` or an explicit path)
2. Environment variable override:
   - `LLM_QUOTA_AGY_BIN`
   - `LLM_QUOTA_CLAUDE_BIN`
   - `LLM_QUOTA_CODEX_BIN`
   - `LLM_QUOTA_GROK_BIN`
3. Exact base binary in `PATH` (`agy`, `claude`, `codex`, `grok`)
4. A single dotted wrapper in `PATH` (`agy.*`, `claude.*`, `codex.*`, `grok.*`). If multiple wrappers exist without the base binary, `llm-quota` lists them and exits with code `255`.

For `list-usages --binaries`:

- Names matching `<base>` or `<base>.*` infer their provider automatically.
- Arbitrary names (such as `agt.agent001`) can be prefixed with `<provider>:<binary>`, e.g. `antigravity:agt.agent001`.

### Timeouts and diagnostics

The per-binary timeout defaults to 20 seconds and covers subprocess I/O, including
writing requests and waiting for output. The Antigravity JSON document is limited to
4 MiB; each line of a streaming provider response is limited to 1 MiB. Streaming
providers can emit startup noise or unrelated messages before the expected response.

Diagnostics, including those enabled by `--debug`, do not print provider stdout,
stderr, or protocol error bodies. Successful single-provider reports still include
the `Raw` payload by default; use `--no-include-raw` when sharing output. Batch reports
omit `Raw` by default; `--include-raw` explicitly enables it.

## Output

All JSON keys use PascalCase:

```json
{
  "Provider": "antigravity",
  "Binary": "agy.agent001",
  "BinaryPath": "/etc/profiles/per-user/conao/bin/agy.agent001",
  "ObservedAt": "2026-12-01T00:36:30Z",
  "Windows": [
    {
      "PeriodType": "gemini_weekly",
      "Label": "Gemini · Weekly",
      "UsedPercent": 8.0,
      "RemainingPercent": 92.0,
      "ResetsAt": "2026-12-06T15:25:30Z"
    }
  ],
  "Raw": {
    "Groups": []
  }
}
```

### Exit codes

- `0`: success
- `252`: invalid command grammar or parameter
- `254`: target CLI failed, timed out, or returned an error/unparseable response
- `255`: binary not found or other local failure

Batch queries return one row per target, with `Status` set to `ok` or `error`.
An explicitly requested binary that cannot be located still gets an error row
in the requested order; that row has no `BinaryPath`. Malformed binary specs
are rejected before any provider process starts.

By default, a batch can exit `0` with failed rows or no discovered targets; if
none of the explicitly requested binaries resolve, it exits `255`. With
`list-usages --strict`, the report is still printed before the command exits:
`255` for no matches or any local failure, `254` for a provider-only failure,
and `0` when every query succeeds.

## Development

```bash
nix develop --command make check
./scripts/verify-package.sh
```
