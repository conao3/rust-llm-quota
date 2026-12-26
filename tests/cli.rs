#![cfg(unix)]

use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};

use serde_json::Value;
use tempfile::TempDir;

const USAGE_JSON: &str = r#"{"status":"SUCCESS","command":{"data":{"groups":[{"name":"Gemini Models","buckets":[{"window":"weekly","remaining_fraction":0.75}]}],"fixture_key":{"kebab-key":"FAKE_PRIVATE"}}}}"#;

struct Sandbox {
    root: TempDir,
}

impl Sandbox {
    fn new() -> Self {
        let root = tempfile::tempdir().expect("create sandbox");
        fs::create_dir(root.path().join("tmp")).expect("create subprocess temp directory");
        Self { root }
    }

    fn stub(&self, name: &str, body: &str) {
        let path = self.root.path().join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}\n")).expect("write stub");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("make executable");
    }

    fn run(&self, args: &[&str]) -> Output {
        let cwd = self.root.path();
        Command::new(env!("CARGO_BIN_EXE_llm-quota"))
            .current_dir(cwd)
            .env_clear()
            .env("HOME", cwd)
            .env("TMPDIR", cwd.join("tmp"))
            .env("PATH", cwd)
            .args(args)
            .output()
            .expect("run llm-quota")
    }
}

fn json(result: &Output, code: i32) -> Value {
    assert_eq!(
        result.status.code(),
        Some(code),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).expect("valid JSON output")
}

fn error(result: &Output, code: i32, message: &str) {
    assert_eq!(result.status.code(), Some(code), "{result:?}");
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains(message), "{stderr}");
    assert!(!stderr.contains("FAKE_PRIVATE"), "{stderr}");
}

#[test]
fn single_query_omits_raw_by_default_and_can_include_it_verbatim() {
    let sandbox = Sandbox::new();
    sandbox.stub(
        "agy.demo",
        &format!(
            r#"[ "$1" = usage ] && [ "$2" = --json ] || exit 9
printf '%s\n' '{USAGE_JSON}'
printf '%s\n' 'FAKE_PRIVATE' >&2"#
        ),
    );
    let args = ["--debug", "usage", "get-antigravity-usage", "--include-raw"];
    let result = sandbox.run(&args);
    let value = json(&result, 0);
    assert_eq!(value["Binary"], "agy.demo");
    assert_eq!(value["Windows"][0]["RemainingPercent"], 75.0);
    let provider_payload: Value = serde_json::from_str(USAGE_JSON).expect("fixture JSON");
    assert_eq!(value["Raw"], provider_payload["command"]["data"]);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("stdout_bytes="));
    assert!(!stderr.contains("FAKE_PRIVATE"));

    for args in [&args[..3], &[&args[..], &["--no-include-raw"]].concat()] {
        let value = json(&sandbox.run(args), 0);
        assert!(value.get("Raw").is_none());
        assert_eq!(value["Windows"][0]["RemainingPercent"], 75.0);
    }
}

#[test]
fn partial_batch_preserves_input_order_and_prints_before_strict_exit() {
    let sandbox = Sandbox::new();
    sandbox.stub("agy.good", &format!("printf '%s\\n' '{USAGE_JSON}'"));
    sandbox.stub("agy.bad", "printf 'FAKE_PRIVATE' >&2; exit 9");
    let args = [
        "usage",
        "list-usages",
        "--binaries",
        "agy.missing",
        "agy.bad",
        "agy.good",
    ];
    let result = sandbox.run(&args);
    let value = json(&result, 0);
    let rows = value["Results"].as_array().expect("results array");
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["Binary"], "agy.missing");
    assert_eq!(rows[0]["Status"], "error");
    assert!(rows[0].get("BinaryPath").is_none());
    assert_eq!(rows[1]["Binary"], "agy.bad");
    assert_eq!(rows[1]["Status"], "error");
    assert!(
        rows[1]["Error"]
            .as_str()
            .unwrap()
            .contains("exit status: 9")
    );
    assert!(!String::from_utf8_lossy(&result.stdout).contains("FAKE_PRIVATE"));
    assert_eq!(rows[2]["Binary"], "agy.good");
    assert_eq!(rows[2]["Status"], "ok");
    assert_eq!(rows[2]["Windows"][0]["UsedPercent"], 25.0);

    let mut args = args.to_vec();
    args.push("--strict");
    let value = json(&sandbox.run(&args), 255);
    assert_eq!(&value["Results"], &serde_json::json!(rows));

    args.retain(|arg| *arg != "agy.missing");
    let value = json(&sandbox.run(&args), 254);
    assert_eq!(value["Results"].as_array().unwrap().len(), 2);
}

#[test]
fn empty_batch_and_malformed_explicit_specs_have_distinct_statuses() {
    let sandbox = Sandbox::new();
    let value = json(&sandbox.run(&["usage", "list-usages"]), 0);
    assert_eq!(value["Results"], serde_json::json!([]));
    let value = json(&sandbox.run(&["usage", "list-usages", "--strict"]), 255);
    assert_eq!(value["Results"], serde_json::json!([]));
    let value = json(
        &sandbox.run(&["usage", "list-usages", "--binaries", "agy.missing"]),
        255,
    );
    assert_eq!(value["Results"][0]["Status"], "error");
    sandbox.stub("agy", "printf invoked > \"$HOME/marker\"");
    error(
        &sandbox.run(&["usage", "list-usages", "--binaries", "agy", "grok:"]),
        252,
        "must include a binary",
    );
    error(
        &sandbox.run(&[
            "usage",
            "list-usages",
            "--providers",
            "antigravity",
            "--binaries",
            "agy",
        ]),
        252,
        "cannot be used with",
    );
    assert!(!sandbox.root.path().join("marker").exists());
    error(
        &sandbox.run(&["usage", "get-antigravity-usage", "--timeout-secs", "0"]),
        252,
        "must be at least 1",
    );
}

#[test]
fn jsonl_ignores_noisy_frames_and_does_not_log_payloads() {
    let sandbox = Sandbox::new();
    sandbox.stub(
        "codex",
        r#"[ "$1" = app-server ] || exit 9
IFS= read -r initialize && IFS= read -r ready && IFS= read -r request || exit 10
case "$request" in *account/rateLimits/read*) ;; *) exit 11 ;; esac
printf '\377FAKE_PRIVATE\n'
printf '%s\n' '{"id":1,"result":{}}' '{"id":2,"method":"unrelated"}'
printf '%s\n' '{"id":2,"result":{"rateLimits":{"primary":{"usedPercent":22,"windowDurationMins":300}},"ignored":"FAKE_PRIVATE"}}'
printf '%s\n' 'FAKE_PRIVATE' >&2"#,
    );
    let result = sandbox.run(&["--debug", "usage", "get-codex-usage", "--no-include-raw"]);
    let value = json(&result, 0);
    assert_eq!(value["Windows"][0]["UsedPercent"], 22.0);
    assert!(!String::from_utf8_lossy(&result.stdout).contains("FAKE_PRIVATE"));
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("skipped 3 lines"));
    assert!(!stderr.contains("FAKE_PRIVATE"));
}

#[test]
fn provider_protocol_errors_do_not_echo_untrusted_payloads() {
    let sandbox = Sandbox::new();
    sandbox.stub(
        "grok",
        r#"IFS= read -r initialize && IFS= read -r billing || exit 9
printf '%s\n' '{"id":2,"error":{"code":-1,"message":"FAKE_PRIVATE"}}'"#,
    );
    error(
        &sandbox.run(&["--debug", "usage", "get-grok-usage"]),
        254,
        "grok CLI rejected _x.ai/billing",
    );
    sandbox.stub("agy", "printf '\\377FAKE_PRIVATE\\n'");
    error(
        &sandbox.run(&["usage", "get-antigravity-usage"]),
        254,
        "stdout is not valid UTF-8",
    );
}

fn find_sleep() -> PathBuf {
    env::var_os("PATH")
        .into_iter()
        .flat_map(|paths| env::split_paths(&paths).collect::<Vec<_>>())
        .map(|dir| dir.join("sleep"))
        .find(|candidate| candidate.is_file())
        .expect("locate sleep in PATH")
}

#[test]
fn deadlines_cover_held_open_pipes_and_streams_without_responses() {
    let sandbox = Sandbox::new();
    let sleep = find_sleep();
    let sleep = sleep
        .to_str()
        .expect("UTF-8 sleep path")
        .replace('\'', "'\\''");
    sandbox.stub("agy", &format!("'{sleep}' 4 &\nprintf '{{}}\\n'"));
    error(
        &sandbox.run(&["usage", "get-antigravity-usage", "--timeout-secs", "1"]),
        254,
        "timed out after 1s",
    );
    sandbox.stub("codex", "while IFS= read -r line; do :; done");
    error(
        &sandbox.run(&["usage", "get-codex-usage", "--timeout-secs", "1"]),
        254,
        "timed out after 1s",
    );
}

#[test]
fn output_limits_reject_large_documents_and_unterminated_frames() {
    let sandbox = Sandbox::new();
    let large = r#"chunk=x
n=0
while [ "$n" -lt 21 ]; do
    chunk=$chunk$chunk
    n=$((n + 1))
done
printf '%s%sx' "$chunk" "$chunk""#;
    sandbox.stub("agy", large);
    error(
        &sandbox.run(&["usage", "get-antigravity-usage"]),
        254,
        "stdout exceeded 4194304 bytes",
    );
    sandbox.stub(
        "codex",
        &format!(
            "IFS= read -r init && IFS= read -r ready && IFS= read -r usage || exit 9\n{large}"
        ),
    );
    error(
        &sandbox.run(&["usage", "get-codex-usage"]),
        254,
        "stdout line exceeded 1048576 bytes",
    );
}

fn assert_pid_gone(pid: i32) {
    assert!(pid > 1, "unexpected pid {pid}");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        // SAFETY: signal 0 checks process existence without sending a signal.
        let rc = unsafe { libc::kill(pid, 0) };
        if rc != 0 {
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::ESRCH)
            );
            return;
        }
        if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some((_, rest)) = stat.rsplit_once(") ")
            && rest.starts_with('Z')
        {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "grandchild process {pid} is still alive"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

fn read_recorded_pid(path: &std::path::Path) -> i32 {
    fs::read_to_string(path)
        .expect("read recorded pid")
        .trim()
        .parse::<i32>()
        .expect("parse recorded pid")
}

#[test]
fn claude_accepts_a_relative_wrapper_with_a_separate_working_directory() {
    let sandbox = Sandbox::new();
    sandbox.stub(
        "claude",
        r#"IFS= read -r init && IFS= read -r usage || exit 9
printf '%s\n' '{"type":"control_response","response":{"subtype":"success","request_id":"2","response":{"rate_limits_available":true,"rate_limits":{"five_hour":{"utilization":20}}}}}'"#,
    );
    let value = json(
        &sandbox.run(&["usage", "get-claude-usage", "--binary", "./claude"]),
        0,
    );
    assert_eq!(value["Windows"][0]["UsedPercent"], 20.0);

    let cwd = sandbox.root.path();
    let missing_tmp = cwd.join("missing-tmpdir");
    let missing_tmp_out = Command::new(env!("CARGO_BIN_EXE_llm-quota"))
        .current_dir(cwd)
        .env_clear()
        .env("HOME", cwd)
        .env("TMPDIR", &missing_tmp)
        .env("PATH", cwd)
        .args(["usage", "get-claude-usage"])
        .output()
        .expect("run llm-quota with missing TMPDIR");
    let value = json(&missing_tmp_out, 0);
    assert_eq!(value["Windows"][0]["UsedPercent"], 20.0);
}

#[test]
fn reaps_grandchild_processes_on_completion_timeout_and_sigterm() {
    let sandbox = Sandbox::new();
    let sleep = find_sleep();
    let sleep = sleep
        .to_str()
        .expect("UTF-8 sleep path")
        .replace('\'', "'\\''");

    sandbox.stub(
        "agy",
        &format!(
            "'{sleep}' 30 </dev/null >/dev/null 2>&1 &\nprintf '%s\\n' \"$!\" > \"$HOME/ok.pid\"\nprintf '%s\\n' '{USAGE_JSON}'"
        ),
    );
    let _ = json(&sandbox.run(&["usage", "get-antigravity-usage"]), 0);
    assert_pid_gone(read_recorded_pid(&sandbox.root.path().join("ok.pid")));

    sandbox.stub(
        "agy",
        &format!("'{sleep}' 30 &\nprintf '%s\\n' \"$!\" > \"$HOME/timeout.pid\"\nwait"),
    );
    error(
        &sandbox.run(&["usage", "get-antigravity-usage", "--timeout-secs", "1"]),
        254,
        "timed out after 1s",
    );
    assert_pid_gone(read_recorded_pid(&sandbox.root.path().join("timeout.pid")));

    sandbox.stub(
        "codex",
        &format!("'{sleep}' 30 &\nprintf '%s\\n' \"$!\" > \"$HOME/sigterm.pid\"\nwait"),
    );
    let cwd = sandbox.root.path();
    let mut child = Command::new(env!("CARGO_BIN_EXE_llm-quota"))
        .current_dir(cwd)
        .env_clear()
        .env("HOME", cwd)
        .env("TMPDIR", cwd.join("tmp"))
        .env("PATH", cwd)
        .args(["usage", "get-codex-usage", "--timeout-secs", "30"])
        .spawn()
        .expect("spawn llm-quota");
    let pid_file = cwd.join("sigterm.pid");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !pid_file.is_file()
        || fs::read_to_string(&pid_file)
            .map(|s| s.trim().is_empty())
            .unwrap_or(true)
    {
        assert!(std::time::Instant::now() < deadline, "stub did not start");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let grandchild_pid = read_recorded_pid(&pid_file);
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    let status = child.wait().expect("wait llm-quota");
    assert_eq!(status.code(), Some(128 + libc::SIGTERM));
    assert_pid_gone(grandchild_pid);
}

#[test]
fn streaming_initialize_errors_fail_immediately_without_leaking_payloads() {
    let sandbox = Sandbox::new();
    sandbox.stub(
        "codex",
        r#"IFS= read -r init || exit 9
printf '%s\n' '{"id":1,"error":{"code":-32600,"message":"FAKE_PRIVATE"}}'
while IFS= read -r line; do :; done"#,
    );
    let started = std::time::Instant::now();
    error(
        &sandbox.run(&["usage", "get-codex-usage", "--timeout-secs", "10"]),
        254,
        "codex CLI rejected initialize",
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(5));

    sandbox.stub(
        "grok",
        r#"IFS= read -r init || exit 9
printf '%s\n' '{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"FAKE_PRIVATE"}}'
while IFS= read -r line; do :; done"#,
    );
    error(
        &sandbox.run(&["usage", "get-grok-usage", "--timeout-secs", "10"]),
        254,
        "grok CLI rejected request (JSON-RPC error)",
    );

    sandbox.stub(
        "claude",
        r#"IFS= read -r init || exit 9
printf '%s\n' '{"type":"control_response","response":{"subtype":"error","request_id":"1","error":"FAKE_PRIVATE"}}'
while IFS= read -r line; do :; done"#,
    );
    error(
        &sandbox.run(&["usage", "get-claude-usage", "--timeout-secs", "10"]),
        254,
        "claude CLI rejected initialize",
    );
}

#[test]
fn streaming_limits_and_early_exit_status_diagnostics() {
    let sandbox = Sandbox::new();
    sandbox.stub(
        "codex",
        r#"n=0
while [ "$n" -lt 4105 ]; do
    printf '%s\n' '{"method":"noise","secret":"FAKE_PRIVATE"}'
    n=$((n + 1))
done"#,
    );
    error(
        &sandbox.run(&["usage", "get-codex-usage", "--timeout-secs", "10"]),
        254,
        "exceeded 4096 ignored lines",
    );

    sandbox.stub("claude", "printf 'FAKE_PRIVATE\\n' >&2\nexit 2");
    let result = sandbox.run(&["--debug", "usage", "get-claude-usage"]);
    error(&result, 254, "exit status: 2");
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(stderr.contains("stderr_bytes=13"), "{stderr}");
    assert!(stderr.contains("stderr_lines=1"), "{stderr}");

    sandbox.stub(
        "codex",
        r#"chunk=x
n=0
while [ "$n" -lt 19 ]; do
    chunk=$chunk$chunk
    n=$((n + 1))
done
i=0
while [ "$i" -lt 34 ]; do
    printf '{"pad":"%s"}\n' "$chunk"
    i=$((i + 1))
done"#,
    );
    error(
        &sandbox.run(&["usage", "get-codex-usage", "--timeout-secs", "10"]),
        254,
        "stdout exceeded 16777216 bytes",
    );
}

#[test]
fn cli_grammar_stdin_paramfile_flags_and_colon_paths_work_end_to_end() {
    use std::io::Write;
    use std::process::Stdio;

    let sandbox = Sandbox::new();
    sandbox.stub("agy.", &format!("printf '%s\\n' '{USAGE_JSON}'"));
    error(
        &sandbox.run(&["usage", "get-antigravity-usage"]),
        255,
        "no antigravity CLI binary found",
    );

    let colon_dir = sandbox.root.path().join("dir:1");
    fs::create_dir(&colon_dir).expect("create colon dir");
    let colon_bin = colon_dir.join("agy.profile");
    fs::write(
        &colon_bin,
        format!("#!/bin/sh\nprintf '%s\\n' '{USAGE_JSON}'\n"),
    )
    .expect("write colon stub");
    fs::set_permissions(&colon_bin, fs::Permissions::from_mode(0o755)).expect("chmod");

    let timeout_file = sandbox.root.path().join("timeout.txt");
    fs::write(&timeout_file, "5\n").expect("write timeout paramfile");
    let timeout_uri = format!("{}{}", concat!("file:", "//"), timeout_file.display());
    let stdin_uri = concat!("file:", "//", "/dev/stdin");

    let cwd = sandbox.root.path();
    let mut child = Command::new(env!("CARGO_BIN_EXE_llm-quota"))
        .current_dir(cwd)
        .env_clear()
        .env("HOME", cwd)
        .env("TMPDIR", cwd.join("tmp"))
        .env("PATH", cwd)
        .args([
            "usage",
            "list-usages",
            "--binaries",
            stdin_uri,
            "--timeout-secs",
            &timeout_uri,
            "--strict",
            "--no-strict",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn llm-quota with stdin");
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(format!("{}\n", colon_bin.display()).as_bytes())
        .expect("write stdin");
    let output = child.wait_with_output().expect("wait output");
    let value = json(&output, 0);
    assert_eq!(value["Results"][0]["Status"], "ok");
    assert_eq!(value["Results"][0]["Binary"], "agy.profile");

    let help_out = sandbox.run(&["usage", "list-usages", "--providers", "antigravity", "help"]);
    assert_eq!(help_out.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help_out.stdout).contains("--no-strict"));

    error(
        &sandbox.run(&["usage", "get-antigravity-usage", "help", "extra"]),
        252,
        "unexpected argument",
    );
}

#[test]
fn broken_pipe_exits_quietly_and_batch_debug_logs_resolved_targets() {
    use std::process::Stdio;

    let sandbox = Sandbox::new();
    sandbox.stub("agy.demo", &format!("printf '%s\\n' '{USAGE_JSON}'"));

    let debug_result = sandbox.run(&["--debug", "usage", "list-usages"]);
    let _ = json(&debug_result, 0);
    let debug_stderr = String::from_utf8_lossy(&debug_result.stderr);
    assert!(
        debug_stderr.contains("[debug] resolved provider=antigravity binary=agy.demo path="),
        "{debug_stderr}"
    );
    assert!(!debug_stderr.contains("FAKE_PRIVATE"), "{debug_stderr}");

    let (reader, writer) = std::io::pipe().expect("create pipe");
    drop(reader);
    let cwd = sandbox.root.path();
    let broken_pipe_result = Command::new(env!("CARGO_BIN_EXE_llm-quota"))
        .current_dir(cwd)
        .env_clear()
        .env("HOME", cwd)
        .env("TMPDIR", cwd.join("tmp"))
        .env("PATH", cwd)
        .args(["usage", "get-antigravity-usage"])
        .stdout(Stdio::from(writer))
        .stderr(Stdio::piped())
        .output()
        .expect("run with closed stdout pipe");
    assert_eq!(broken_pipe_result.status.code(), Some(0));
    assert!(
        broken_pipe_result.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&broken_pipe_result.stderr)
    );
}

#[test]
fn list_binaries_and_text_table_outputs_work_end_to_end() {
    let sandbox = Sandbox::new();
    sandbox.stub("agy.agent001", &format!("printf '%s\\n' '{USAGE_JSON}'"));
    sandbox.stub(
        "codex",
        r#"IFS= read -r init && IFS= read -r ready && IFS= read -r req || exit 9
printf '%s\n' '{"id":2,"result":{"rateLimits":{"planType":"pro","primary":{"usedPercent":30,"windowDurationMins":300}}}}'"#,
    );

    let all = json(&sandbox.run(&["provider", "list-binaries"]), 0);
    let bins = all["Binaries"].as_array().expect("binaries array");
    assert_eq!(bins.len(), 2);
    assert_eq!(bins[0]["Provider"], "antigravity");
    assert_eq!(bins[0]["Name"], "agy.agent001");
    assert_eq!(bins[1]["Provider"], "codex");

    let filtered = json(
        &sandbox.run(&["provider", "list-binaries", "--providers", "codex"]),
        0,
    );
    assert_eq!(filtered["Binaries"].as_array().unwrap().len(), 1);

    let bins_table = sandbox.run(&["--output", "table", "provider", "list-binaries"]);
    assert_eq!(bins_table.status.code(), Some(0));
    let bins_table_str = String::from_utf8_lossy(&bins_table.stdout);
    assert!(bins_table_str.contains("ListBinaries"), "{bins_table_str}");
    assert!(bins_table_str.contains("agy.agent001"), "{bins_table_str}");

    let batch_text = sandbox.run(&["--output", "text", "usage", "list-usages"]);
    assert_eq!(batch_text.status.code(), Some(0));
    let batch_text_str = String::from_utf8_lossy(&batch_text.stdout);
    assert!(batch_text_str.contains("RESULTS\tantigravity\tagy.agent001"));
    assert!(batch_text_str.contains("WINDOWS\tprimary_300m\t5-hour\t30.0\t70.0\tNone\tNone\n"));

    let single_table = sandbox.run(&[
        "--output",
        "table",
        "usage",
        "get-codex-usage",
        "--no-include-raw",
    ]);
    assert_eq!(single_table.status.code(), Some(0));
    let single_table_str = String::from_utf8_lossy(&single_table.stdout);
    assert!(
        single_table_str.contains("GetCodexUsage"),
        "{single_table_str}"
    );
    assert!(single_table_str.contains("5-hour"), "{single_table_str}");
}

#[test]
fn relative_path_entries_are_not_discovered_and_children_run_in_the_temp_dir() {
    let sandbox = Sandbox::new();
    let cwd = sandbox.root.path();
    let record_cwd = r#"pwd > "$HOME/${0##*/}.cwd""#;
    sandbox.stub(
        "agy",
        &format!("{record_cwd}\nprintf '%s\\n' '{USAGE_JSON}'"),
    );
    for name in ["claude", "codex", "grok"] {
        sandbox.stub(name, record_cwd);
    }
    let run = |path: &str, args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_llm-quota"))
            .current_dir(cwd)
            .env_clear()
            .env("HOME", cwd)
            .env("TMPDIR", cwd.join("tmp"))
            .env("PATH", path)
            .args(args)
            .output()
            .expect("run llm-quota")
    };

    for path in ["", ":/nonexistent", ".", "./"] {
        let found = json(&run(path, &["provider", "list-binaries"]), 0);
        assert_eq!(found["Binaries"], serde_json::json!([]), "PATH={path:?}");
        error(
            &run(path, &["usage", "get-antigravity-usage"]),
            255,
            "no antigravity CLI binary found",
        );
    }
    let explicit = run(".", &["usage", "get-antigravity-usage", "--binary", "agy"]);
    assert_eq!(json(&explicit, 0)["Binary"], "agy");

    let batch = json(&sandbox.run(&["usage", "list-usages"]), 0);
    assert_eq!(batch["Results"].as_array().expect("results").len(), 4);
    let expected = fs::canonicalize(cwd.join("tmp")).expect("temp dir");
    for name in ["agy", "claude", "codex", "grok"] {
        let recorded = fs::read_to_string(cwd.join(format!("{name}.cwd"))).expect("recorded cwd");
        let recorded = fs::canonicalize(recorded.trim_end()).expect("recorded dir");
        assert_eq!(recorded, expected, "{name}");
    }
}

#[test]
fn streaming_children_can_shut_down_after_stdin_closes_but_not_linger() {
    let sandbox = Sandbox::new();
    let sleep = find_sleep();
    let sleep = sleep.to_str().expect("UTF-8 sleep path");
    let respond = r#"IFS= read -r init && IFS= read -r ready && IFS= read -r req || exit 9
printf '%s\n' '{"id":2,"result":{"rateLimits":{"primary":{"usedPercent":30,"windowDurationMins":300}}}}'"#;
    sandbox.stub(
        "codex",
        &format!(
            "{respond}\nwhile IFS= read -r line; do :; done\nprintf 'bye\\n'\nprintf 'bye\\n' >&2\n: > \"$HOME/clean-exit\""
        ),
    );
    json(&sandbox.run(&["usage", "get-codex-usage"]), 0);
    assert!(sandbox.root.path().join("clean-exit").exists());

    sandbox.stub(
        "codex",
        &format!("{respond}\nprintf '%s\\n' \"$$\" > \"$HOME/linger.pid\"\nexec '{sleep}' 30"),
    );
    let started = std::time::Instant::now();
    json(&sandbox.run(&["usage", "get-codex-usage"]), 0);
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
    assert_pid_gone(read_recorded_pid(&sandbox.root.path().join("linger.pid")));
}

#[test]
fn env_override_precedence_and_subprocess_env_scrubbing() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let sandbox = Sandbox::new();
    sandbox.stub(
        "agy",
        &format!(
            r#"[ "$AGY_CLI_DISABLE_AUTO_UPDATE" = "1" ] || exit 12
[ -z "${{GOOGLE_API_KEY:-}}" ] && [ -z "${{Google_Api_Key:-}}" ] || exit 13
printf '%s\n' '{USAGE_JSON}'"#
        ),
    );
    sandbox.stub("agt.env", &format!("printf '%s\\n' '{USAGE_JSON}'"));
    sandbox.stub("agt.flag", &format!("printf '%s\\n' '{USAGE_JSON}'"));
    sandbox.stub(
        "claude",
        r#"[ -z "${ELECTRON_RUN_AS_NODE:-}" ] || exit 14
IFS= read -r init && IFS= read -r usage || exit 9
printf '%s\n' '{"type":"control_response","response":{"subtype":"success","request_id":"2","response":{"rate_limits_available":true,"rate_limits":{"five_hour":{"utilization":10}}}}}'"#,
    );

    let cwd = sandbox.root.path();
    let run_with_env = |key: &str, val: &OsStr, args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_llm-quota"))
            .current_dir(cwd)
            .env_clear()
            .env("HOME", cwd)
            .env("TMPDIR", cwd.join("tmp"))
            .env("PATH", cwd)
            .env("Google_Api_Key", "FAKE_PRIVATE_KEY")
            .env("ELECTRON_RUN_AS_NODE", "1")
            .env(key, val)
            .args(args)
            .output()
            .expect("run llm-quota")
    };

    let scrubbed_agy = run_with_env(
        "UNUSED_VAR",
        OsStr::new("1"),
        &["usage", "get-antigravity-usage"],
    );
    assert_eq!(json(&scrubbed_agy, 0)["Binary"], "agy");

    let scrubbed_claude = run_with_env(
        "UNUSED_VAR",
        OsStr::new("1"),
        &["usage", "get-claude-usage"],
    );
    assert_eq!(json(&scrubbed_claude, 0)["Binary"], "claude");

    let env_pick = run_with_env(
        "LLM_QUOTA_AGY_BIN",
        OsStr::new("agt.env"),
        &["usage", "get-antigravity-usage"],
    );
    assert_eq!(json(&env_pick, 0)["Binary"], "agt.env");

    let flag_wins = run_with_env(
        "LLM_QUOTA_AGY_BIN",
        OsStr::new("agt.env"),
        &["usage", "get-antigravity-usage", "--binary", "agt.flag"],
    );
    assert_eq!(json(&flag_wins, 0)["Binary"], "agt.flag");

    let missing_env = run_with_env(
        "LLM_QUOTA_AGY_BIN",
        OsStr::new("agt.nonexistent"),
        &["usage", "get-antigravity-usage"],
    );
    error(&missing_env, 255, "binary not found in PATH");

    let bad_utf8_env = run_with_env(
        "LLM_QUOTA_AGY_BIN",
        OsStr::from_bytes(b"agt.\xff"),
        &["usage", "get-antigravity-usage"],
    );
    error(&bad_utf8_env, 255, "LLM_QUOTA_AGY_BIN is not valid UTF-8");
}

#[test]
fn history_appends_only_successful_normalized_windows_and_forecast_is_read_only() {
    let sandbox = Sandbox::new();
    for name in ["agy.one", "agy.two"] {
        sandbox.stub(name, &format!("printf '%s\\n' '{USAGE_JSON}'"));
    }
    let single = sandbox.run(&[
        "usage",
        "get-antigravity-usage",
        "--binary",
        "agy.one",
        "--include-raw",
        "--history",
        "ledger",
        "--format",
        "json",
        "--fail-above",
        "25",
    ]);
    assert!(json(&single, 0)["Raw"].is_object());
    let batch = sandbox.run(&[
        "usage",
        "list-usages",
        "--binaries",
        "agy.one",
        "agy.two",
        "agy.missing",
        "--history",
        "ledger",
        "--fail-above",
        "24.99",
        "--strict",
    ]);
    assert_eq!(json(&batch, 255)["Results"][2]["Status"], "error");
    let path = sandbox.root.path().join("ledger");
    let contents = fs::read_to_string(&path).unwrap();
    assert_eq!(contents.lines().count(), 3);
    assert!(!contents.contains("FAKE_PRIVATE"));
    assert!(!contents.contains("BinaryPath"));
    assert!(!contents.contains("missing"));
    let forecast = sandbox.run(&["forecast", "--history", "ledger", "--fail-above", "20"]);
    let data = json(&forecast, 1);
    assert_eq!(data["Forecasts"].as_array().unwrap().len(), 2);
    assert_eq!(data["Forecasts"][0]["Binary"], "agy.one");
    assert_eq!(data["Forecasts"][1]["Binary"], "agy.two");
    assert_eq!(contents, fs::read_to_string(path).unwrap());
}

#[test]
fn metrics_escape_labels_omit_unknowns_and_support_environment_history() {
    let sandbox = Sandbox::new();
    let path = sandbox.root.path().join("samples");
    let mut rows = String::new();
    for (hour, used) in [(0, 60), (1, 100)] {
        let row = serde_json::json!({
            "ObservedAt": format!("2026-01-01T0{hour}:00:00Z"),
            "Provider":"claude", "Binary":"claude.a\"b\\c\nd", "PeriodType":"weekly",
            "UsedPercent":used
        });
        rows.push_str(&format!("{row}\n"));
    }
    fs::write(&path, rows).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_llm-quota"))
        .env_clear()
        .env("LLM_QUOTA_HISTORY", path)
        .args(["--format", "prometheus", "forecast", "--exit-code"])
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    let out = String::from_utf8(result.stdout).unwrap();
    assert!(out.contains("# TYPE llm_quota_used_percent gauge\n"));
    assert!(out.contains(r#"llm_quota_burn_percent_per_hour{provider="claude",binary="claude.a\"b\\c\nd",period_type="weekly"} 40"#), "{out}");
    assert!(!out.contains("safe_percent"));
    assert!(out.ends_with("# EOF\n"));
}

#[test]
fn usage_metrics_and_invalid_history_or_thresholds() {
    let sandbox = Sandbox::new();
    sandbox.stub("agy", &format!("printf '%s\\n' '{USAGE_JSON}'"));
    let result = sandbox.run(&[
        "usage",
        "list-usages",
        "--format",
        "prometheus",
        "--fail-above",
        "24",
    ]);
    assert_eq!(result.status.code(), Some(1));
    let out = String::from_utf8(result.stdout).unwrap();
    assert!(out.contains("llm_quota_used_percent{provider=\"antigravity\",binary=\"agy\""));
    assert!(out.ends_with("} 25\n# EOF\n"));
    for value in ["NaN", "101", "-1"] {
        error(
            &sandbox.run(&["usage", "list-usages", &format!("--fail-above={value}")]),
            252,
            "expected a percentage from 0 to 100",
        );
    }
    error(&sandbox.run(&["forecast"]), 252, "requires --history");
    error(
        &sandbox.run(&["forecast", "--window-hours", "0"]),
        252,
        "window-hours",
    );
    let unrecorded = sandbox.run(&["usage", "list-usages", "--history", ".", "--fail-above=24"]);
    error(&unrecorded, 255, "history I/O");
    assert_eq!(json(&unrecorded, 255)["Results"][0]["Status"], "ok");
    fs::write(sandbox.root.path().join("bad"), "FAKE_PRIVATE\n").unwrap();
    error(
        &sandbox.run(&["forecast", "--history", "bad"]),
        255,
        "line 1",
    );
}

#[test]
fn closed_stderr_keeps_the_report_and_exit_code() {
    let sandbox = Sandbox::new();
    sandbox.stub("agy", &format!("printf '%s\\n' '{USAGE_JSON}'"));
    sandbox.stub(
        "codex",
        r#"IFS= read -r init && IFS= read -r ready && IFS= read -r req || exit 9
printf '%s\n' '{"id":2,"result":{"rateLimits":{"primary":{"usedPercent":30,"windowDurationMins":300}}}}'"#,
    );
    let run = |args: &[&str]| {
        let (reader, writer) = std::io::pipe().expect("create pipe");
        drop(reader);
        Command::new(env!("CARGO_BIN_EXE_llm-quota"))
            .env_clear()
            .env("PATH", sandbox.root.path())
            .args(args)
            .stderr(writer)
            .output()
            .expect("run llm-quota")
    };
    let batch = json(&run(&["--debug", "usage", "list-usages"]), 0);
    assert_eq!(batch["Results"][0]["Status"], "ok");
    assert_eq!(batch["Results"][1]["Status"], "ok");
    let single = run(&["--debug", "usage", "get-antigravity-usage"]);
    assert_eq!(json(&single, 0)["Binary"], "agy");
    assert_eq!(run(&["forecast"]).status.code(), Some(252));
    assert_eq!(
        run(&["usage", "bogus", "file:///missing"]).status.code(),
        Some(252)
    );
}

#[test]
fn empty_history_variable_is_unset_and_append_repairs_a_missing_final_newline() {
    let sandbox = Sandbox::new();
    sandbox.stub("agy", &format!("printf '%s\\n' '{USAGE_JSON}'"));
    let run_with_empty_history = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_llm-quota"))
            .env_clear()
            .env("PATH", sandbox.root.path())
            .env("LLM_QUOTA_HISTORY", "")
            .args(args)
            .output()
            .expect("run llm-quota")
    };
    json(&run_with_empty_history(&["usage", "list-usages"]), 0);
    error(
        &run_with_empty_history(&["forecast"]),
        252,
        "requires --history",
    );

    let path = sandbox.root.path().join("ledger");
    let record = ["usage", "list-usages", "--history", "ledger"];
    json(&sandbox.run(&record), 0);
    let first = fs::read_to_string(&path).unwrap();
    fs::write(&path, first.trim_end()).unwrap();
    json(&sandbox.run(&record), 0);
    json(&sandbox.run(&record), 0);
    let contents = fs::read_to_string(&path).unwrap();
    assert!(contents.starts_with(&first));
    assert_eq!(contents.lines().count(), 3);
    json(&sandbox.run(&["forecast", "--history", "ledger"]), 0);
}
