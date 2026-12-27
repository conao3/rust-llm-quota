<p align="center"><img src="docs/assets/banner.png" alt="llm-quota: Inspect AI subscription usage quotas through official CLI binaries" width="880"></p>
<p align="center"><strong>Inspect AI subscription usage quotas through official CLI binaries</strong></p>
<p align="center"><a href="https://github.com/conao3/rust-llm-quota/actions/workflows/ci.yml"><img src="https://github.com/conao3/rust-llm-quota/actions/workflows/ci.yml/badge.svg?branch=master" alt="CI"></a> <a href="https://crates.io/crates/llm-quota"><img src="https://img.shields.io/crates/v/llm-quota" alt="crates.io"></a> <a href="https://github.com/conao3/rust-llm-quota/releases"><img src="https://img.shields.io/github/v/tag/conao3/rust-llm-quota" alt="Latest tag"></a> <a href="LICENSE"><img src="https://img.shields.io/github/license/conao3/rust-llm-quota" alt="License"></a> <a href="https://github.com/conao3/rust-llm-quota/stargazers"><img src="https://img.shields.io/github/stars/conao3/rust-llm-quota?style=flat" alt="GitHub stars"></a></p>
<p align="center"><a href="#quick-start">Quick start</a> | <a href="#providers">Providers</a> | <a href="#documentation">Documentation</a> | <a href="#license">License</a></p>
<h1>llm-quota</h1>

Checking subscription limits across multiple AI coding assistants usually means opening separate web dashboards or running different CLI subcommands by hand. `llm-quota` discovers installed official CLI binaries on your `PATH`, queries them in parallel, and prints a unified usage report in `table`, `text`, or `json` format.

## Quick start

Install from crates.io (`v1.1.1`) and inspect all detected providers:

```bash
cargo install llm-quota

# Query all installed CLIs on PATH in parallel
llm-quota usage list-usages

# Forecast burn rate across a 24-hour window
llm-quota forecast --window-hours 24
```

Example output (`--output table`, `--output text`, or `--output json`):

```text
PROVIDER      ACCOUNT   WINDOW   USED   RESET
claude        default   5h       42%    2026-12-28T12:00:00Z
codex         work      5h       18%    2026-12-28T11:30:00Z
agy           default   daily    64%    2026-12-29T00:00:00Z
grok          default   monthly  11%    2027-01-01T00:00:00Z
```

Use global flags for scripts, CI checks, and trend tracking:

```bash
# Emit machine-readable JSON
llm-quota --output json usage list-usages

# Exit non-zero if any provider exceeds 80% utilization
llm-quota --fail-above 80 usage list-usages

# Record snapshots to local history for forecasting
llm-quota --history usage list-usages
```

## Providers

`llm-quota` talks directly to official provider CLIs found on `PATH` and preserves each tool's existing authentication. Dotted wrapper binaries (`agy.*`, `claude.*`, `codex.*`) are discovered automatically for multi-account setups.

| Provider | Binary pattern | Transport | Single-provider command |
| --- | --- | --- | --- |
| Antigravity | `agy`, `agy.*` | `agy usage --json` | `llm-quota usage get-antigravity-usage` |
| Claude Code | `claude`, `claude.*` | `claude` stream-json control | `llm-quota usage get-claude-usage` |
| Codex | `codex`, `codex.*` | `codex app-server` JSON-RPC | `llm-quota usage get-codex-usage` |
| Grok | `grok` | `grok agent stdio` ACP billing | `llm-quota usage get-grok-usage` |

## Documentation

See [docs/reference.md](docs/reference.md) for the full CLI reference, output schemas, multi-account wrapper conventions, history storage, and forecast calculations.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
Copyright (c) conao3.
