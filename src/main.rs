mod discovery;
mod error;
mod grammar;
mod history;
mod output;
mod process;
mod providers;
mod time;

use std::collections::HashMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Args, CommandFactory, Parser, Subcommand};
use serde::Serialize;
use serde_json::{Value, to_value};
use tokio::sync::Semaphore;
use tokio::task::{Id, JoinError, JoinSet};

use crate::discovery::{
    DiscoveredBinary, discover_binaries, parse_binary_spec, path_dirs, resolve_explicit_in_paths,
    resolve_single_binary,
};
use crate::error::{Error, Result, other, parameter};
use crate::output::{OutputFormat, Response};
use crate::providers::{Provider, UsageWindow, fetch_quota};
use crate::time::now_iso8601;

const DEFAULT_TIMEOUT_SECS: u64 = 20;
const MAX_CONCURRENT_FETCHES: usize = 8;

#[derive(Parser)]
#[command(
    name = "llm-quota",
    version,
    about = "Inspect AI subscription usage quotas through official CLI binaries"
)]
struct Cli {
    /// Output format
    #[arg(
        long,
        global = true,
        help_heading = "Global Options",
        visible_alias = "format",
        value_enum,
        default_value_t = OutputFormat::Json
    )]
    output: OutputFormat,
    /// Record usage or read forecasts here (overrides LLM_QUOTA_HISTORY)
    #[arg(long, global = true, help_heading = "Global Options")]
    history: Option<PathBuf>,
    /// Exit 1 after output if any used percentage exceeds this value
    #[arg(long, global = true, value_parser = parse_percent, help_heading = "Global Options")]
    fail_above: Option<f64>,
    /// Exit 1 for exhausted windows (or use the --fail-above threshold)
    #[arg(
        long,
        global = true,
        overrides_with = "no_exit_code",
        help_heading = "Global Options"
    )]
    exit_code: bool,
    /// Disable threshold exits
    #[arg(
        long,
        global = true,
        overrides_with = "exit_code",
        help_heading = "Global Options"
    )]
    no_exit_code: bool,
    /// Print subprocess diagnostics to stderr without provider payloads
    #[arg(long, global = true, help_heading = "Global Options")]
    debug: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Forecast each recorded quota window offline as of its latest observation
    Forecast {
        /// Rolling lookback in hours
        #[arg(long, default_value_t = 24, value_parser = clap::value_parser!(u32).range(1..))]
        window_hours: u32,
    },
    /// Inspect subscription usage quotas
    #[command(subcommand)]
    Usage(UsageCommand),
    /// Inspect discovered provider CLI binaries
    #[command(subcommand)]
    Provider(ProviderCommand),
}

#[derive(Subcommand)]
enum ProviderCommand {
    /// List official provider CLI binaries and dotted wrappers found in PATH
    #[command(name = "list-binaries")]
    ListBinaries {
        /// Filter by providers
        #[arg(long, num_args = 1.., value_enum)]
        providers: Vec<Provider>,
    },
}

#[derive(Subcommand)]
enum UsageCommand {
    /// Fetch Antigravity usage quota via `agy usage --json`
    #[command(
        name = "get-antigravity-usage",
        after_help = "\
Environment Variables:
  LLM_QUOTA_AGY_BIN  Binary name or path (overrides PATH discovery)"
    )]
    GetAntigravityUsage(SingleUsageArgs),
    /// Fetch Claude Code usage quota via `claude` stream-json control request
    #[command(
        name = "get-claude-usage",
        after_help = "\
Environment Variables:
  LLM_QUOTA_CLAUDE_BIN  Binary name or path (overrides PATH discovery)"
    )]
    GetClaudeUsage(SingleUsageArgs),
    /// Fetch Codex usage quota via `codex app-server` JSON-RPC
    #[command(
        name = "get-codex-usage",
        after_help = "\
Environment Variables:
  LLM_QUOTA_CODEX_BIN  Binary name or path (overrides PATH discovery)"
    )]
    GetCodexUsage(SingleUsageArgs),
    /// Fetch Grok usage quota via `grok agent stdio` ACP `_x.ai/billing`
    #[command(
        name = "get-grok-usage",
        after_help = "\
Environment Variables:
  LLM_QUOTA_GROK_BIN  Binary name or path (overrides PATH discovery)"
    )]
    GetGrokUsage(SingleUsageArgs),
    /// Fetch usage quotas across all discovered or specified CLI binaries in parallel
    #[command(name = "list-usages")]
    ListUsages {
        /// Filter discovered binaries by provider (cannot be combined with `--binaries`)
        #[arg(long, num_args = 1.., value_enum, conflicts_with = "binaries")]
        providers: Vec<Provider>,
        /// Explicit binary names or `<provider>:<binary>` specs (e.g. antigravity:agt.agent001)
        #[arg(long, num_args = 1..)]
        binaries: Vec<String>,
        /// Timeout in seconds per binary
        #[arg(long, default_value_t = DEFAULT_TIMEOUT_SECS)]
        timeout_secs: u64,
        /// Include raw provider payloads in each result entry
        #[arg(long, action = clap::ArgAction::SetTrue, overrides_with = "no_include_raw")]
        include_raw: bool,
        /// Exclude raw provider payloads in each result entry
        #[arg(long, action = clap::ArgAction::SetTrue, overrides_with = "include_raw")]
        no_include_raw: bool,
        /// Exit nonzero if any binary fails or no targets match, after printing the report
        #[arg(long, action = clap::ArgAction::SetTrue, overrides_with = "no_strict")]
        strict: bool,
        /// Exit zero even if individual binaries fail
        #[arg(long, action = clap::ArgAction::SetTrue, overrides_with = "strict")]
        no_strict: bool,
    },
}

#[derive(Args)]
struct SingleUsageArgs {
    /// Binary name in PATH or path to the executable
    #[arg(long)]
    binary: Option<String>,
    /// Timeout in seconds
    #[arg(long, default_value_t = DEFAULT_TIMEOUT_SECS)]
    timeout_secs: u64,
    /// Include raw provider payloads in the report
    #[arg(long, action = clap::ArgAction::SetTrue, overrides_with = "no_include_raw")]
    include_raw: bool,
    /// Exclude raw provider payloads from the report
    #[arg(long, action = clap::ArgAction::SetTrue, overrides_with = "include_raw")]
    no_include_raw: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct ListBinariesOutput {
    binaries: Vec<DiscoveredBinary>,
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct ListUsageEntry {
    provider: String,
    binary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    binary_path: Option<String>,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    plan: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    windows: Option<Vec<UsageWindow>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    raw: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip)]
    exit_code: i32,
}

impl ListUsageEntry {
    fn failed(provider: Provider, binary: String, path: Option<String>, error: &Error) -> Self {
        Self {
            provider: provider.as_str().to_string(),
            binary,
            binary_path: path,
            status: "error",
            plan: None,
            windows: None,
            raw: None,
            error: Some(error.to_string()),
            exit_code: error.exit_code(),
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "PascalCase")]
struct ListUsagesOutput {
    observed_at: String,
    results: Vec<ListUsageEntry>,
}

fn validate_timeout(timeout_secs: u64) -> Result<Duration> {
    if timeout_secs == 0 {
        return Err(parameter("--timeout-secs must be at least 1"));
    }
    let duration = Duration::from_secs(timeout_secs);
    if Instant::now().checked_add(duration).is_none() {
        return Err(parameter("--timeout-secs is too large"));
    }
    Ok(duration)
}

async fn run_single(provider: Provider, args: SingleUsageArgs, debug: bool) -> Result<Response> {
    let timeout = validate_timeout(args.timeout_secs)?;
    let resolved = resolve_single_binary(provider, args.binary.as_deref())?;
    if debug {
        let _ = writeln!(
            io::stderr(),
            "[debug] resolved provider={} binary={} path={}",
            resolved.provider,
            resolved.name,
            resolved.path.display()
        );
    }
    let report = fetch_quota(
        resolved.provider,
        &resolved.name,
        &resolved.path,
        timeout,
        debug,
        args.include_raw && !args.no_include_raw,
    )
    .await?;
    let value = to_value(report).map_err(|error| other(error.to_string()))?;
    Ok(Response::success(value))
}

fn resolve_joined_worker(
    joined: std::result::Result<(Id, (usize, ListUsageEntry)), JoinError>,
    task_meta: &mut HashMap<Id, (usize, DiscoveredBinary)>,
) -> Result<(usize, ListUsageEntry)> {
    match joined {
        Ok((id, item)) => {
            task_meta.remove(&id);
            Ok(item)
        }
        Err(join_error) => {
            let id = join_error.id();
            if let Some((index, target)) = task_meta.remove(&id) {
                let err = other("worker task failed");
                Ok((
                    index,
                    ListUsageEntry::failed(
                        target.provider,
                        target.name,
                        Some(target.path.display().to_string()),
                        &err,
                    ),
                ))
            } else {
                Err(other(format!("worker task failed: {join_error}")))
            }
        }
    }
}

async fn run_list_usages(
    providers: &[Provider],
    binaries: &[String],
    timeout_secs: u64,
    include_raw: bool,
    debug: bool,
    strict: bool,
) -> Result<Response> {
    let timeout = validate_timeout(timeout_secs)?;
    let mut indexed = Vec::new();
    let targets = if binaries.is_empty() {
        let selected = if providers.is_empty() {
            &Provider::ALL
        } else {
            providers
        };
        discover_binaries(selected)
            .into_iter()
            .enumerate()
            .collect::<Vec<_>>()
    } else {
        // Validate the complete list before starting any provider process.
        let specs = binaries
            .iter()
            .map(|spec| parse_binary_spec(spec))
            .collect::<Result<Vec<_>>>()?;
        let dirs = path_dirs();
        let mut resolved = Vec::with_capacity(specs.len());
        for (index, (provider, binary)) in specs.into_iter().enumerate() {
            match resolve_explicit_in_paths(provider, binary, &dirs) {
                Ok(target) => resolved.push((index, target)),
                Err(error) => {
                    let name = Path::new(binary)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(binary);
                    indexed.push((
                        index,
                        ListUsageEntry::failed(provider, name.to_string(), None, &error),
                    ));
                }
            }
        }
        resolved
    };

    let no_resolved_explicit_targets = !binaries.is_empty() && targets.is_empty();
    let semaphore = Arc::new(Semaphore::new(MAX_CONCURRENT_FETCHES));
    let mut join_set = JoinSet::new();
    let mut task_meta = HashMap::with_capacity(targets.len());
    for (index, target) in targets {
        if debug {
            let _ = writeln!(
                io::stderr(),
                "[debug] resolved provider={} binary={} path={}",
                target.provider,
                target.name,
                target.path.display()
            );
        }
        let sem = Arc::clone(&semaphore);
        let meta_target = target.clone();
        let abort_handle = join_set.spawn(async move {
            let _permit = sem.acquire_owned().await;
            let outcome = fetch_quota(
                target.provider,
                &target.name,
                &target.path,
                timeout,
                debug,
                include_raw,
            )
            .await;
            let entry = match outcome {
                Ok(report) => ListUsageEntry {
                    provider: report.provider,
                    binary: report.binary,
                    binary_path: Some(report.binary_path),
                    status: "ok",
                    plan: report.plan,
                    windows: Some(report.windows),
                    raw: report.raw,
                    error: None,
                    exit_code: 0,
                },
                Err(error) => ListUsageEntry::failed(
                    target.provider,
                    target.name,
                    Some(target.path.display().to_string()),
                    &error,
                ),
            };
            (index, entry)
        });
        task_meta.insert(abort_handle.id(), (index, meta_target));
    }

    while let Some(joined) = join_set.join_next_with_id().await {
        indexed.push(resolve_joined_worker(joined, &mut task_meta)?);
    }
    indexed.sort_by_key(|(index, _)| *index);
    let results: Vec<ListUsageEntry> = indexed.into_iter().map(|(_, entry)| entry).collect();

    let exit_code = if no_resolved_explicit_targets || (strict && results.is_empty()) {
        255
    } else if strict {
        results
            .iter()
            .map(|entry| entry.exit_code)
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    let payload = ListUsagesOutput {
        observed_at: now_iso8601(),
        results,
    };
    let value = to_value(payload).map_err(|error| other(error.to_string()))?;
    Ok(Response { value, exit_code })
}

fn parse_percent(input: &str) -> std::result::Result<f64, String> {
    input
        .parse::<f64>()
        .ok()
        .filter(|v| (0.0..=100.0).contains(v))
        .ok_or_else(|| "expected a percentage from 0 to 100".into())
}

/// The last element is the outcome of recording history, which must not discard the report.
async fn dispatch(mut cli: Cli) -> Result<(&'static str, Response, Result<()>)> {
    let path = cli.history.take().or_else(|| {
        std::env::var_os("LLM_QUOTA_HISTORY")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    });
    let record = matches!(cli.command, Command::Usage(_));
    let threshold = cli.fail_above;
    let gate = !cli.no_exit_code && (cli.exit_code || threshold.is_some());
    if matches!(cli.command, Command::Provider(_))
        && (gate || cli.output == OutputFormat::Prometheus)
    {
        return Err(parameter(
            "metrics and thresholds require usage or forecast",
        ));
    }
    let (title, mut response) = execute(cli, path.as_deref()).await?;
    let recorded = match path {
        Some(path) if record => history::append(&path, &response.value),
        _ => Ok(()),
    };
    if gate
        && response.exit_code == 0
        && output::windows(&response.value).any(|(_, w)| {
            w["UsedPercent"]
                .as_f64()
                .is_some_and(|used| threshold.map_or(used >= 100.0, |limit| used > limit))
        })
    {
        response.exit_code = 1;
    }
    Ok((title, response, recorded))
}

async fn execute(cli: Cli, path: Option<&Path>) -> Result<(&'static str, Response)> {
    match cli.command {
        Command::Forecast { window_hours } => {
            let path =
                path.ok_or_else(|| parameter("forecast requires --history or LLM_QUOTA_HISTORY"))?;
            Ok((
                "Forecast",
                Response::success(history::forecast(path, window_hours)?),
            ))
        }
        Command::Provider(ProviderCommand::ListBinaries { providers }) => {
            let selected = if providers.is_empty() {
                Provider::ALL.to_vec()
            } else {
                providers
            };
            let binaries = discover_binaries(&selected);
            let value = to_value(ListBinariesOutput { binaries })
                .map_err(|error| other(error.to_string()))?;
            Ok(("ListBinaries", Response::success(value)))
        }
        Command::Usage(UsageCommand::GetAntigravityUsage(args)) => Ok((
            "GetAntigravityUsage",
            run_single(Provider::Antigravity, args, cli.debug).await?,
        )),
        Command::Usage(UsageCommand::GetClaudeUsage(args)) => Ok((
            "GetClaudeUsage",
            run_single(Provider::Claude, args, cli.debug).await?,
        )),
        Command::Usage(UsageCommand::GetCodexUsage(args)) => Ok((
            "GetCodexUsage",
            run_single(Provider::Codex, args, cli.debug).await?,
        )),
        Command::Usage(UsageCommand::GetGrokUsage(args)) => Ok((
            "GetGrokUsage",
            run_single(Provider::Grok, args, cli.debug).await?,
        )),
        Command::Usage(UsageCommand::ListUsages {
            providers,
            binaries,
            timeout_secs,
            include_raw,
            no_include_raw,
            strict,
            no_strict,
        }) => Ok((
            "ListUsages",
            run_list_usages(
                &providers,
                &binaries,
                timeout_secs,
                include_raw && !no_include_raw,
                cli.debug,
                strict && !no_strict,
            )
            .await?,
        )),
    }
}

#[cfg(unix)]
async fn wait_for_shutdown_signal() -> i32 {
    use tokio::signal::unix::{SignalKind, signal};

    let mut sigterm = signal(SignalKind::terminate()).ok();
    let mut sigint = signal(SignalKind::interrupt()).ok();

    tokio::select! {
        () = async {
            match &mut sigterm {
                Some(stream) => {
                    stream.recv().await;
                }
                None => std::future::pending::<()>().await,
            }
        } => 128 + libc::SIGTERM,
        () = async {
            match &mut sigint {
                Some(stream) => {
                    stream.recv().await;
                }
                None => std::future::pending::<()>().await,
            }
        } => 128 + libc::SIGINT,
    }
}

#[cfg(not(unix))]
async fn wait_for_shutdown_signal() -> i32 {
    match tokio::signal::ctrl_c().await {
        Ok(()) => 130,
        Err(_) => std::future::pending::<i32>().await,
    }
}

#[tokio::main]
async fn run() -> i32 {
    let argv = match grammar::prepare(&Cli::command(), std::env::args_os().collect()) {
        Ok(argv) => argv,
        Err(error) => {
            let _ = writeln!(io::stderr(), "error: {error}");
            return error.exit_code();
        }
    };

    let cli = match Cli::try_parse_from(argv) {
        Ok(cli) => cli,
        Err(error) => {
            let exit_code = match error.kind() {
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion => 0,
                _ => 252,
            };
            let _ = error.print();
            return exit_code;
        }
    };

    let format = cli.output;
    let dispatched = tokio::select! {
        biased;
        signal_code = wait_for_shutdown_signal() => {
            process::kill_active_process_groups();
            return signal_code;
        }
        result = dispatch(cli) => result,
    };

    let outcome = match dispatched {
        Ok((title, response, recorded)) => {
            let exit_code = response.exit_code;
            output::render(title, response, format).map(|rendered| (rendered, exit_code, recorded))
        }
        Err(error) => Err(error),
    };

    match outcome {
        Ok((rendered, mut exit_code, recorded)) => {
            let mut stdout = io::stdout().lock();
            let written = stdout
                .write_all(rendered.as_bytes())
                .and_then(|()| stdout.flush());
            if let Err(error) = recorded {
                let _ = writeln!(io::stderr(), "error: {error}");
                exit_code = error.exit_code();
            }
            if let Err(error) = written {
                if error.kind() == io::ErrorKind::BrokenPipe {
                    return exit_code;
                }
                let _ = writeln!(io::stderr(), "error: failed writing output: {error}");
                return 255;
            }
            exit_code
        }
        Err(error) => {
            let _ = writeln!(io::stderr(), "error: {error}");
            error.exit_code()
        }
    }
}

fn main() {
    let exit_code = run();
    if exit_code != 0 {
        std::process::exit(exit_code);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_subcommands_with_aws_cli_grammar() {
        let cli = Cli::try_parse_from([
            "llm-quota",
            "--output",
            "table",
            "usage",
            "get-antigravity-usage",
            "--binary",
            "agt.agent001",
            "--timeout-secs",
            "10",
        ])
        .expect("should parse");
        assert_eq!(cli.output, OutputFormat::Table);
        match cli.command {
            Command::Usage(UsageCommand::GetAntigravityUsage(args)) => {
                assert_eq!(args.binary.as_deref(), Some("agt.agent001"));
                assert_eq!(args.timeout_secs, 10);
            }
            _ => panic!("unexpected command"),
        }
    }

    #[test]
    fn list_usages_accepts_multiple_providers_or_binaries_but_not_both() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(["llm-quota", "usage", "list-usages"].iter().chain(args))
        };
        let providers_args = ["--providers", "antigravity", "codex"];
        let binaries_args = ["--binaries", "antigravity:agt.agent001", "codex.agent001"];

        match parse(&providers_args).expect("providers only").command {
            Command::Usage(UsageCommand::ListUsages {
                providers,
                binaries,
                ..
            }) => {
                assert_eq!(providers, vec![Provider::Antigravity, Provider::Codex]);
                assert!(binaries.is_empty());
            }
            _ => panic!("unexpected command"),
        }
        match parse(&binaries_args).expect("binaries only").command {
            Command::Usage(UsageCommand::ListUsages {
                providers,
                binaries,
                ..
            }) => {
                assert!(providers.is_empty());
                assert_eq!(binaries, vec!["antigravity:agt.agent001", "codex.agent001"]);
            }
            _ => panic!("unexpected command"),
        }

        for both in [
            [providers_args, binaries_args].concat(),
            [binaries_args, providers_args].concat(),
        ] {
            let error = parse(&both).err().expect("conflicting options");
            assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
        }
    }

    #[test]
    fn symmetric_boolean_flags_follow_last_wins_precedence() {
        let single_on = Cli::try_parse_from([
            "llm-quota",
            "usage",
            "get-codex-usage",
            "--no-include-raw",
            "--include-raw",
        ])
        .expect("parse single");
        match single_on.command {
            Command::Usage(UsageCommand::GetCodexUsage(args)) => {
                assert!(args.include_raw && !args.no_include_raw);
            }
            _ => panic!("unexpected command"),
        }

        let single_off = Cli::try_parse_from([
            "llm-quota",
            "usage",
            "get-codex-usage",
            "--include-raw",
            "--no-include-raw",
        ])
        .expect("parse single");
        match single_off.command {
            Command::Usage(UsageCommand::GetCodexUsage(args)) => {
                assert!(!(args.include_raw && !args.no_include_raw));
            }
            _ => panic!("unexpected command"),
        }

        let batch = Cli::try_parse_from([
            "llm-quota",
            "usage",
            "list-usages",
            "--strict",
            "--no-strict",
        ])
        .expect("parse batch");
        match batch.command {
            Command::Usage(UsageCommand::ListUsages {
                strict, no_strict, ..
            }) => {
                assert!(!(strict && !no_strict));
            }
            _ => panic!("unexpected command"),
        }
    }

    #[tokio::test]
    async fn converts_panicking_worker_into_failed_row_without_losing_siblings() {
        let mut join_set: JoinSet<(usize, ListUsageEntry)> = JoinSet::new();
        let mut task_meta = HashMap::new();

        let ok_target = DiscoveredBinary {
            provider: Provider::Codex,
            name: "codex".to_string(),
            path: "/usr/local/bin/codex".into(),
        };
        let ok_handle = join_set.spawn(async {
            (
                0,
                ListUsageEntry {
                    provider: "codex".to_string(),
                    binary: "codex".to_string(),
                    binary_path: Some("/usr/local/bin/codex".to_string()),
                    status: "ok",
                    plan: None,
                    windows: Some(Vec::new()),
                    raw: None,
                    error: None,
                    exit_code: 0,
                },
            )
        });
        task_meta.insert(ok_handle.id(), (0, ok_target));

        let bad_target = DiscoveredBinary {
            provider: Provider::Grok,
            name: "grok".to_string(),
            path: "/usr/local/bin/grok".into(),
        };
        let bad_handle = join_set.spawn(async {
            panic!("simulated worker panic");
        });
        task_meta.insert(bad_handle.id(), (1, bad_target));

        let mut rows = Vec::new();
        while let Some(joined) = join_set.join_next_with_id().await {
            rows.push(resolve_joined_worker(joined, &mut task_meta).expect("recover panic"));
        }
        rows.sort_by_key(|(idx, _)| *idx);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].1.status, "ok");
        assert_eq!(rows[1].1.status, "error");
        assert_eq!(rows[1].1.exit_code, 255);
        assert_eq!(rows[1].1.error.as_deref(), Some("worker task failed"));
    }
}
