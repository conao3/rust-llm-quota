# llm-quota Reference

CLI command line flags, output formats, and exit codes. See [README.md](../README.md) for quick start.

## Command line

Commands follow the AWS CLI grammar: `llm-quota [global options] <command> <subcommand> [--parameter value ...]`.

- Global options include `--output json|text|table|prometheus` (alias `--format`, default `json`), `--debug`, `--version`, `--help`.
- `help` works at every level: `llm-quota help`, `llm-quota usage help`, `llm-quota usage get-antigravity-usage help`.
- Boolean flags accept symmetric `--flag` / `--no-flag` pairs with last-wins precedence (`--include-raw` / `--no-include-raw`, `--strict` / `--no-strict`).
- Parameter files: any option value starting with `file://` reads its UTF-8 content (up to 64 KiB, stripping one trailing `\n` or `\r\n`) from that path, such as `--binary file:///path/to/spec.txt` or `--timeout-secs=file://timeout.txt`. Pass `file:///dev/stdin` to read once from inherited standard input without reopening `/dev/stdin` (safe over SSH pipes). Tokens after `--` are never expanded.
- Subcommands:
  - `forecast [--window-hours <n>]`
  - `provider list-binaries [--providers <provider> ...]`
  - `usage get-antigravity-usage [--binary <name-or-path>] [--timeout-secs <n>] [--include-raw | --no-include-raw]`
  - `usage get-claude-usage [--binary <name-or-path>] [--timeout-secs <n>] [--include-raw | --no-include-raw]`
  - `usage get-codex-usage [--binary <name-or-path>] [--timeout-secs <n>] [--include-raw | --no-include-raw]`
  - `usage get-grok-usage [--binary <name-or-path>] [--timeout-secs <n>] [--include-raw | --no-include-raw]`
  - `usage list-usages [--providers <provider> ... | --binaries <spec> ...] [--timeout-secs <n>] [--include-raw | --no-include-raw] [--strict | --no-strict]`

### Binary resolution order

For `get-*-usage`:

1. `--binary <name-or-path>` (accepts any executable name in `PATH` or an explicit path)
2. Environment variable override:
   - `LLM_QUOTA_AGY_BIN`
   - `LLM_QUOTA_CLAUDE_BIN`
   - `LLM_QUOTA_CODEX_BIN`
   - `LLM_QUOTA_GROK_BIN`
3. Exact base binary in `PATH` (`agy`, `claude`, `codex`, `grok`)
4. A single dotted wrapper in `PATH` (`agy.<suffix>`, `claude.<suffix>`, `codex.<suffix>`, `grok.<suffix>` with a non-empty suffix). If multiple wrappers exist without the base binary, `llm-quota` lists them and exits with code `255`.

For `list-usages`:

- `--providers` narrows discovery and `--binaries` replaces it, so passing both is rejected with exit code `252`.
- Without `--binaries`, `list-usages` discovers all matching `<base>` and `<base>.<suffix>` executables in `PATH` and does not read `LLM_QUOTA_*_BIN` environment overrides.
- With `--binaries`, names or paths whose filename matches `<base>` or `<base>.<suffix>` infer their provider automatically (including paths containing colons such as `/opt/dir:1/agy.agent001`).
- Arbitrary binary names (such as `agt.agent001`) can be prefixed with `<provider>:<binary>`, where `agy:<binary>` is accepted as an alias for `antigravity:<binary>` (for example, `antigravity:agt.agent001` or `agy:agt.agent001`).

Automatic discovery searches only absolute `PATH` entries. Empty and relative entries, which refer to the current directory, are used only for a binary named through `--binary`, `--binaries`, or `LLM_QUOTA_*_BIN`.

### Timeouts, limits, and diagnostics

The per-binary timeout defaults to 20 seconds and covers subprocess I/O, including writing requests and waiting for output. Batch runs cap concurrency at 8 subprocesses at a time, isolate each child in its own Unix process group, and clean up the entire process group on completion, timeout, or `SIGINT` / `SIGTERM`. After a streaming provider answers, its standard input is closed and it has up to 500 ms (within the timeout) to exit on its own before the cleanup. Every provider CLI runs in the temporary directory (`TMPDIR` when it is an existing absolute path, otherwise `/tmp`) instead of the current directory. The Antigravity JSON output is limited to 4 MiB; streaming providers enforce 1 MiB per line, 16 MiB total stream output, and at most 4,096 skipped non-matching frames, failing immediately on `initialize` or JSON-RPC parse errors.

Diagnostics, including those enabled by `--debug`, report only resolved binary paths, exit statuses, byte counts, and skipped line counts on `stderr` and never echo provider `stdout`, `stderr` text, or protocol error bodies. Reports omit the `Raw` payload by default; `--include-raw` includes it.

### History and forecasts

Set `LLM_QUOTA_HISTORY` or pass `--history <path>` to enable recording. The flag takes precedence. Use an existing parent directory and schedule repeated usage queries to collect samples.

```sh
export LLM_QUOTA_HISTORY="$HOME/llm-quota.jsonl"
llm-quota usage list-usages --strict --format json --fail-above 85
llm-quota forecast --window-hours 6 --format json
llm-quota forecast --format prometheus
```

Each successful usage window appends one JSON line with `ObservedAt`, `Provider`, `Binary`, `PeriodType`, `UsedPercent` and available `PeriodStart` and `ResetsAt` timestamps. The binary name identifies the profile, including dotted wrappers. Raw payloads and error rows stay out of the ledger. New files use mode 0600 on Unix. The ledger grows until you rotate it.

`forecast` reads the ledger offline. Its JSON object contains `WindowHours` and a `Forecasts` array sorted by provider, binary and period type. Each projection is relative to that series' latest `ObservedAt`. Check this timestamp for stale data. Older out-of-order records are ignored. A decrease in usage, a change in period boundaries or crossing the reset starts a new series segment.

- `BurnPercentPerHour` divides the change in used percentage points by the elapsed hours between the first and last samples within the lookback (default 24 hours). It needs two distinct timestamps.
- `SecondsToExhaustion` assumes constant burn until 100%. It is zero at exhaustion and null for idle or unknown burn with quota remaining.
- `SecondsToReset` measures time to the next known reset. `SafePercentPerHour` divides the remaining percentage points by the hours to reset. `ExhaustsBeforeReset` indicates whether exhaustion comes strictly earlier. Missing or expired reset times leave all three fields null.

### Metrics and thresholds

Usage and forecast commands accept `--format prometheus` for OpenMetrics text ending in `# EOF`. Gauges carry `provider`, `binary` and `period_type` labels. Both commands emit `llm_quota_used_percent`. Forecasts also emit `llm_quota_burn_percent_per_hour`, `llm_quota_seconds_to_exhaustion`, `llm_quota_seconds_to_reset`, `llm_quota_safe_percent_per_hour` and `llm_quota_exhausts_before_reset` (1 or 0). Unknown values are omitted.

`--fail-above <pct>` accepts 0 through 100 and returns 1 after printing if any reported `UsedPercent` is strictly greater than the threshold. `--exit-code` alone checks for 100% usage. With both flags the explicit threshold applies. `--no-exit-code` disables threshold checks. Existing failure codes take precedence. Use `--strict` with `usage list-usages` to detect missing or failed targets.

## Output

All JSON keys use PascalCase, except inside `Raw`, which holds the provider payload with its original keys and values. Optional fields (`Plan`, `PeriodStart`, `ResetsAt`, `Raw`, `BinaryPath`, and `Error`) are included when present. With `--include-raw`:

```json
{
  "Provider": "antigravity",
  "Binary": "agy.agent001",
  "BinaryPath": "/usr/local/bin/agy.agent001",
  "ObservedAt": "2026-12-01T00:36:30Z",
  "Windows": [
    {
      "PeriodType": "gemini_weekly",
      "Label": "Gemini - Weekly",
      "UsedPercent": 8.0,
      "RemainingPercent": 92.0,
      "ResetsAt": "2026-12-06T15:25:30Z"
    }
  ],
  "Raw": {
    "groups": []
  }
}
```

Each entry of `Windows` follows the same rules for every provider:

- `PeriodType` is a lowercase ASCII slug (`a-z`, `0-9`, and `_`) that is unique within the report; a numeric suffix such as `_2` separates windows whose names share a slug.
- `Label` is the display name, with ` - ` between the model or limit name and the period.
- `PeriodStart` and `ResetsAt` are RFC 3339 UTC timestamps with second precision (`YYYY-MM-DDTHH:MM:SSZ`). A provider value that is not a valid timestamp is omitted.

`--output table` renders closed ASCII boxes with terminal control sequences sanitized:

```text
----------------------------------------------
|               GetCodexUsage                |
+------------+-------------------------------+
| Provider   | codex                         |
| Binary     | codex.agent001                |
| BinaryPath | /usr/local/bin/codex.agent001 |
| ObservedAt | 2026-12-01T00:36:30Z          |
| Plan       | pro                           |
+------------+-------------------------------+
-------------------------------------------
|                 Windows                 |
+------------------+----------------------+
| PeriodType       | primary_10080m       |
| Label            | Weekly               |
| UsedPercent      | 22.0                 |
| RemainingPercent | 78.0                 |
| ResetsAt         | 2026-12-06T15:35:30Z |
+------------------+----------------------+
```

`--output text` emits tab-separated lines with embedded tabs, newlines, and control characters sanitized. Rows have fixed columns, and an absent optional field is printed as `None`:

- Single report: `Provider`, `Binary`, `BinaryPath`, `ObservedAt`, `Plan`
- `RESULTS`: `Provider`, `Binary`, `BinaryPath`, `Status`, `Plan`, `Error`
- `WINDOWS`: `PeriodType`, `Label`, `UsedPercent`, `RemainingPercent`, `PeriodStart`, `ResetsAt`

```text
grok	grok	/usr/local/bin/grok	2026-12-01T00:36:30Z	SuperGrok
WINDOWS	weekly	Weekly	12.5	87.5	2026-11-30T00:00:00Z	2026-12-07T00:00:00Z
```

### Exit codes

- `0`: success
- `1`: usage threshold exceeded
- `252`: invalid command grammar or parameter
- `254`: target CLI failed, timed out, or returned an error or unparseable response
- `255`: binary not found or other local failure

Batch queries return one row per target with `Status` set to `ok` or `error`. An explicitly requested binary that cannot be located still produces an `error` row in the requested order without `BinaryPath`. Malformed binary specs are rejected with `252` before any provider process starts.

By default, `list-usages` exits `0` even when individual rows fail or discovery finds zero targets; if none of the explicitly requested `--binaries` resolve, it exits `255`. With `list-usages --strict` (overridable via `--no-strict`), the report is printed before exiting with `255` for no matches or any local failure, `254` for provider-only failures, and `0` when every target succeeds. Closing `stdout` early (such as piping into `head`) exits quietly without printing a broken-pipe error.
