# AGENTS.md

`llm-quota` is a Rust CLI (edition 2024, MSRV 1.88) that inspects AI subscription usage quotas through official provider CLI binaries and their dotted wrapper names (such as `agy.agent001`, `claude.conao3`, and `codex.agent001`).

## Architecture

- CLI grammar follows the AWS CLI style (`clap` derive + `src/grammar.rs` + `src/output.rs`): `llm-quota [global options] <command> <subcommand> [--parameter value ...]`, with symmetric boolean flags (`--include-raw` / `--no-include-raw`, `--strict` / `--no-strict`) and trailing `help` support at every command level.
- Output keys use PascalCase JSON (`--output json|text|table|prometheus`, default `json`). `text` and `table` renderers sanitize terminal control sequences and keep table borders closed. `Raw` holds the provider payload verbatim, without key conversion, and is omitted unless `--include-raw` is given.
- `text` output has fixed columns: `src/output.rs` fills absent optional fields of the report, `Results`, and `Windows` with `None`. JSON output omits those fields.
- `forecast` reads the JSON Lines ledger that `usage` commands append to when `--history` or `LLM_QUOTA_HISTORY` is set (`src/history.rs`). `--output prometheus` works only with `usage` and `forecast`.
- `UsageWindow` fields are normalized for every provider: `PeriodType` is a unique lowercase ASCII slug (`slug_or_unknown`, `unique_period_type`), `Label` joins its parts with ` - `, and `PeriodStart` / `ResetsAt` are RFC 3339 UTC seconds (`normalize_rfc3339`), or absent when the provider value is invalid.
- `usage list-usages` rejects `--providers` together with `--binaries` (`252`).
- Automatic discovery skips empty and relative `PATH` entries; explicitly named binaries still resolve through them.
- Exit codes:
  - `0`: success
  - `1`: usage threshold exceeded (`--fail-above`, `--exit-code`), only when the command would otherwise exit `0`
  - `252`: parameter or grammar error
  - `254`: target CLI, timeout, or protocol error
  - `255`: local failure (such as missing binary, unreadable environment override, or history I/O error; a failed history write still prints the report first)
  - `usage list-usages` exits `0` by default when at least one explicit target resolves (or when discovery finds zero or more targets), and `255` if every explicit `--binaries` target fails resolution. With `--strict`, it prints the full report first and exits `255` when no targets match or any local failure (`255`) occurred, `254` when only provider failures (`254`) occurred, and `0` when all targets succeed.
- Diagnostics privacy policy: `--debug` prints only resolved binary paths and numeric subprocess metadata (`exit`, `stdout_bytes`, `stderr_bytes`, `stderr_lines`, and skipped frame counts) to `stderr`. Never print raw provider `stdout`, `stderr` text, or protocol error bodies in diagnostics or error messages.
- Provider adapters (`src/providers/`):
  - `antigravity`: `<bin> usage --json`
  - `claude`: `<bin> --input-format stream-json --output-format stream-json --verbose --no-session-persistence --setting-sources ""` with `control_request` (`initialize`, `get_usage`)
  - `codex`: `<bin> app-server` with JSON-RPC (`initialize`, `initialized`, `account/rateLimits/read`)
  - `grok`: `<bin> agent stdio` with ACP (`initialize`, `_x.ai/billing`)
- Subprocesses (`src/process.rs`) run children in the temporary directory instead of the current one, isolate them in dedicated Unix process groups (`process_group(0)`), set `PR_SET_PDEATHSIG` with parent-PID verification on Linux, enforce stdout/line/stream limits, give a streaming child up to 500 ms to exit after its response once stdin is closed, and terminate the entire process group (`killpg`) on completion, timeout, or `SIGINT`/`SIGTERM`.

## Toolchains and Verification

- `rust-toolchain.toml` pins Rust `1.101.0` (`rustfmt`, `clippy`, `llvm-tools-preview`) for both `rustup`-based workflows and the Nix flake, which reads the file through `rust-overlay`. When the channel is newer than the locked `rust-overlay`, run `nix flake update rust-overlay`.
- `flake.nix` defines the Nix devShell (`rust-toolchain.toml` toolchain), `treefmt` formatter (`nixfmt` + `rustfmt`), `packages.default` (`fileset`-filtered source), and `checks` (`formatting`, `package`). The `nix` job in `ci.yml` runs all three commands below.
- Unit tests use `proptest` with `failure_persistence: None` for date conversion, percentage rounding, slugs, and stream framing.
- `release.yml` builds every target natively: `x86_64-unknown-linux-musl` with `musl-tools`, and `aarch64-unknown-linux-gnu` on `ubuntu-24.04-arm`.
- Nix flakes evaluate only git-tracked files: always `git add` newly created files under `src/` or `tests/` before running `nix build`, `nix flake check`, or `./scripts/verify-package.sh`.

Run checks inside the Nix devShell:

```bash
nix develop --command make check
nix flake check
./scripts/verify-package.sh
```

## Release Recovery Notes

In `.github/workflows/release.yml`, the `tag` job pushes the version bump commit and `v<VERSION>` tag before `publish` (crates.io) and `build-binaries` / `github-release` run. If `publish` or `github-release` fails after `tag` succeeds, re-run the failed job from that existing Actions run instead of dispatching `release.yml` again (re-dispatching would increment to a new version and leave the earlier tag unpublished).
