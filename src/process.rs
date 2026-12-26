#[cfg(unix)]
use std::collections::HashSet;
use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(unix)]
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::time::timeout;

use crate::error::{Result, other, target};

const MAX_STDOUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = 1024 * 1024;
const MAX_STREAM_TOTAL_BYTES: usize = 16 * 1024 * 1024;
const MAX_IGNORED_FRAMES: usize = 4096;
const EXIT_STATUS_GRACE: Duration = Duration::from_millis(200);
const SHUTDOWN_GRACE: Duration = Duration::from_millis(500);

#[cfg(unix)]
static ACTIVE_PGIDS: LazyLock<Mutex<HashSet<i32>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

#[cfg(unix)]
fn register_pgid(pgid: i32) {
    ACTIVE_PGIDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(pgid);
}

#[cfg(unix)]
fn kill_registered_pgid(pgid: i32) {
    let removed = ACTIVE_PGIDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&pgid);
    if removed && pgid > 1 {
        // SAFETY: pgid > 1 is a dedicated process group from process_group(0).
        unsafe {
            let _ = libc::killpg(pgid, libc::SIGKILL);
        }
    }
}

pub fn kill_active_process_groups() {
    #[cfg(unix)]
    {
        let pgids: Vec<i32> = ACTIVE_PGIDS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain()
            .collect();
        for pgid in pgids {
            if pgid > 1 {
                // SAFETY: each registered pgid > 1 is an isolated child group.
                unsafe {
                    let _ = libc::killpg(pgid, libc::SIGKILL);
                }
            }
        }
    }
}

/// Picks a directory outside the caller's current one, which may hold untrusted project files.
fn safe_working_dir(temp_dir: PathBuf) -> PathBuf {
    [temp_dir, PathBuf::from("/tmp")]
        .into_iter()
        .find(|dir| dir.is_absolute() && dir.is_dir())
        .unwrap_or_else(|| Path::new("/").to_path_buf())
}

fn isolate_child(command: &mut Command) {
    command.current_dir(safe_working_dir(env::temp_dir()));
    #[cfg(unix)]
    {
        command.process_group(0);
    }
    #[cfg(target_os = "linux")]
    {
        // Capture parent PID before fork so parent death in the fork-to-prctl
        // window is detected under both PID 1 and PR_SET_CHILD_SUBREAPER.
        // Linux PR_SET_PDEATHSIG tracks the forking OS thread; Tokio worker
        // threads stay alive for the runtime lifetime, and process-group SIGKILL
        // handles normal, timeout, and signal shutdown on all Unix targets.
        let parent_pid = unsafe { libc::getpid() };
        // SAFETY: prctl(PR_SET_PDEATHSIG), getppid, and _exit are async-signal-safe.
        unsafe {
            command.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != parent_pid {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
    }
}

struct ChildGuard {
    child: Child,
    #[cfg(unix)]
    pgid: Option<i32>,
}

impl ChildGuard {
    fn spawn(mut command: Command, label: &str) -> Result<Self> {
        let child = command
            .spawn()
            .map_err(|error| other(format!("failed to spawn {label}: {error}")))?;
        #[cfg(unix)]
        let pgid = child
            .id()
            .and_then(|pid| i32::try_from(pid).ok())
            .filter(|&id| id > 1);
        #[cfg(unix)]
        if let Some(pgid) = pgid {
            register_pgid(pgid);
        }
        Ok(Self {
            child,
            #[cfg(unix)]
            pgid,
        })
    }

    fn kill_process_group(&mut self) {
        #[cfg(unix)]
        if let Some(pgid) = self.pgid.take() {
            kill_registered_pgid(pgid);
        }
    }

    async fn terminate(&mut self) {
        self.kill_process_group();
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_process_group();
    }
}

fn timed_out(label: &str, duration: Duration) -> crate::error::Error {
    target(format!("{label} timed out after {}s", duration.as_secs()))
}

#[derive(Default)]
struct StderrTracker {
    bytes: AtomicUsize,
    lines: AtomicUsize,
    trailing_unterminated: AtomicBool,
}

impl StderrTracker {
    fn snapshot(&self) -> (usize, usize) {
        let bytes = self.bytes.load(Ordering::Relaxed);
        let lines = self.lines.load(Ordering::Relaxed)
            + usize::from(self.trailing_unterminated.load(Ordering::Relaxed));
        (bytes, lines)
    }
}

async fn drain_stderr(
    stderr: &mut (impl AsyncRead + Unpin),
    label: &str,
    tracker: &StderrTracker,
) -> Result<()> {
    // Keep the provider's pipe writable without retaining potentially sensitive text.
    let mut buf = [0u8; 8192];
    loop {
        let read = stderr
            .read(&mut buf)
            .await
            .map_err(|error| target(format!("failed reading {label} stderr: {error}")))?;
        if read == 0 {
            return Ok(());
        }
        tracker.bytes.fetch_add(read, Ordering::Relaxed);
        let newlines = buf[..read].iter().filter(|&&b| b == b'\n').count();
        tracker.lines.fetch_add(newlines, Ordering::Relaxed);
        tracker
            .trailing_unterminated
            .store(buf[read - 1] != b'\n', Ordering::Relaxed);
    }
}

pub async fn run_command_stdout(
    mut command: Command,
    timeout_duration: Duration,
    debug: bool,
    label: &str,
) -> Result<String> {
    isolate_child(&mut command);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut guard = ChildGuard::spawn(command, label)?;
    let stdout = guard
        .child
        .stdout
        .take()
        .ok_or_else(|| other(format!("missing stdout pipe for {label}")))?;
    let mut stderr = guard
        .child
        .stderr
        .take()
        .ok_or_else(|| other(format!("missing stderr pipe for {label}")))?;
    let stderr_tracker = StderrTracker::default();

    let outcome = timeout(timeout_duration, async {
        tokio::try_join!(
            async {
                guard
                    .child
                    .wait()
                    .await
                    .map_err(|error| other(format!("failed waiting for {label}: {error}")))
            },
            async {
                let mut bytes = Vec::new();
                stdout
                    .take((MAX_STDOUT_BYTES + 1) as u64)
                    .read_to_end(&mut bytes)
                    .await
                    .map_err(|error| target(format!("failed reading {label} stdout: {error}")))?;
                if bytes.len() > MAX_STDOUT_BYTES {
                    return Err(target(format!(
                        "{label} stdout exceeded {MAX_STDOUT_BYTES} bytes"
                    )));
                }
                Ok(bytes)
            },
            drain_stderr(&mut stderr, label, &stderr_tracker),
        )
    })
    .await;

    let (status, stdout, ()) = match outcome {
        Ok(Ok(result)) => {
            guard.kill_process_group();
            result
        }
        Ok(Err(error)) => {
            guard.terminate().await;
            return Err(error);
        }
        Err(_) => {
            guard.terminate().await;
            return Err(timed_out(label, timeout_duration));
        }
    };

    if debug {
        let (stderr_bytes, stderr_lines) = stderr_tracker.snapshot();
        let _ = writeln!(
            io::stderr(),
            "[debug] {label} exit={status} stdout_bytes={} stderr_bytes={stderr_bytes} stderr_lines={stderr_lines}",
            stdout.len()
        );
    }
    if !status.success() {
        return Err(target(format!("{label} exited with {status}")));
    }
    String::from_utf8(stdout).map_err(|_| target(format!("{label} stdout is not valid UTF-8")))
}

// Unlike read_until, this never allocates beyond the frame limit, even when
// the process emits an endless stream of bytes with no line breaks.
async fn read_frame(
    reader: &mut (impl AsyncBufRead + Unpin),
    frame: &mut Vec<u8>,
    label: &str,
) -> Result<bool> {
    frame.clear();
    loop {
        let available = reader
            .fill_buf()
            .await
            .map_err(|error| target(format!("failed reading {label} stdout: {error}")))?;
        if available.is_empty() {
            return Ok(!frame.is_empty());
        }
        let newline = available.iter().position(|byte| *byte == b'\n');
        let len = newline.map_or(available.len(), |index| index + 1);
        if len > MAX_FRAME_BYTES - frame.len() {
            return Err(target(format!(
                "{label} stdout line exceeded {MAX_FRAME_BYTES} bytes"
            )));
        }
        frame.extend_from_slice(&available[..len]);
        reader.consume(len);
        if newline.is_some() {
            return Ok(true);
        }
    }
}

pub fn check_jsonrpc_early_error(value: &serde_json::Value, provider: &str) -> Result<()> {
    if !value.get("error").is_some_and(|err| !err.is_null()) {
        return Ok(());
    }
    match value.get("id") {
        Some(serde_json::Value::Number(num)) if num.as_i64() == Some(1) => {
            Err(target(format!("{provider} CLI rejected initialize")))
        }
        Some(serde_json::Value::String(id)) if id == "1" => {
            Err(target(format!("{provider} CLI rejected initialize")))
        }
        Some(serde_json::Value::Null) => Err(target(format!(
            "{provider} CLI rejected request (JSON-RPC error)"
        ))),
        _ => Ok(()),
    }
}

enum StreamFailure {
    Closed {
        ignored: usize,
        write_error: Option<io::Error>,
    },
    Protocol(crate::error::Error),
}

pub async fn run_json_line_exchange<F>(
    mut command: Command,
    requests: &[String],
    timeout_duration: Duration,
    debug: bool,
    label: &str,
    mut matcher: F,
) -> Result<serde_json::Value>
where
    F: FnMut(&serde_json::Value) -> Result<bool>,
{
    isolate_child(&mut command);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut guard = ChildGuard::spawn(command, label)?;
    let mut stdin = guard
        .child
        .stdin
        .take()
        .ok_or_else(|| other(format!("missing stdin pipe for {label}")))?;
    let stdout = guard
        .child
        .stdout
        .take()
        .ok_or_else(|| other(format!("missing stdout pipe for {label}")))?;
    let mut stderr = guard
        .child
        .stderr
        .take()
        .ok_or_else(|| other(format!("missing stderr pipe for {label}")))?;
    let stderr_tracker = StderrTracker::default();
    let started = Instant::now();

    let mut reader = BufReader::new(stdout);
    let mut stderr_eof = false;
    let outcome = {
        let exchange = async {
            let mut frame = Vec::new();
            let mut write_done = false;
            let mut write_error: Option<io::Error> = None;

            let write_requests = async {
                for request in requests {
                    stdin.write_all(request.as_bytes()).await?;
                    stdin.write_all(b"\n").await?;
                }
                stdin.flush().await
            };
            let read_response = async {
                let mut ignored = 0usize;
                let mut total_bytes = 0usize;
                while read_frame(&mut reader, &mut frame, label)
                    .await
                    .map_err(StreamFailure::Protocol)?
                {
                    total_bytes = total_bytes.saturating_add(frame.len());
                    if total_bytes > MAX_STREAM_TOTAL_BYTES {
                        return Err(StreamFailure::Protocol(target(format!(
                            "{label} stdout exceeded {MAX_STREAM_TOTAL_BYTES} bytes"
                        ))));
                    }
                    if let Ok(value) = serde_json::from_slice(&frame)
                        && matcher(&value).map_err(StreamFailure::Protocol)?
                    {
                        return Ok(Ok((value, ignored)));
                    }
                    ignored += 1;
                    if ignored > MAX_IGNORED_FRAMES {
                        return Err(StreamFailure::Protocol(target(format!(
                            "{label} exceeded {MAX_IGNORED_FRAMES} ignored lines without returning a response"
                        ))));
                    }
                }
                Ok(Err(ignored))
            };
            tokio::pin!(write_requests);
            tokio::pin!(read_response);
            let read_outcome = loop {
                tokio::select! {
                    res = &mut read_response => break res,
                    res = &mut write_requests, if !write_done => {
                        write_done = true;
                        if let Err(err) = res {
                            write_error = Some(err);
                        }
                    }
                }
            };
            match read_outcome? {
                Ok(matched) => Ok(matched),
                Err(ignored) => Err(StreamFailure::Closed {
                    ignored,
                    write_error,
                }),
            }
        };
        tokio::pin!(exchange);
        timeout(timeout_duration, async {
            loop {
                tokio::select! {
                    result = &mut exchange => break result,
                    res = drain_stderr(&mut stderr, label, &stderr_tracker), if !stderr_eof => {
                        stderr_eof = true;
                        if let Err(error) = res {
                            break Err(StreamFailure::Protocol(error));
                        }
                    }
                }
            }
        })
        .await
    };

    drop(stdin);
    match outcome {
        Ok(Ok((value, ignored))) => {
            // Closing stdin asks the CLI to exit. Keep its output pipes drained while it does.
            let grace = timeout_duration
                .saturating_sub(started.elapsed())
                .min(SHUTDOWN_GRACE);
            let _ = timeout(grace, async {
                let drain_pipes = async {
                    let mut discard = tokio::io::sink();
                    let _ = tokio::join!(tokio::io::copy_buf(&mut reader, &mut discard), async {
                        if !stderr_eof {
                            let _ = drain_stderr(&mut stderr, label, &stderr_tracker).await;
                        }
                    });
                    std::future::pending::<()>().await;
                };
                tokio::select! {
                    _ = guard.child.wait() => {}
                    () = drain_pipes => {}
                }
            })
            .await;
            if debug {
                let (stderr_bytes, stderr_lines) = stderr_tracker.snapshot();
                let _ = writeln!(
                    io::stderr(),
                    "[debug] {label} matched response; skipped {ignored} lines stderr_bytes={stderr_bytes} stderr_lines={stderr_lines}"
                );
            }
            guard.terminate().await;
            Ok(value)
        }
        Err(_) => {
            if debug {
                let (stderr_bytes, stderr_lines) = stderr_tracker.snapshot();
                let _ = writeln!(
                    io::stderr(),
                    "[debug] {label} timed out stderr_bytes={stderr_bytes} stderr_lines={stderr_lines}"
                );
            }
            guard.terminate().await;
            Err(timed_out(label, timeout_duration))
        }
        Ok(Err(failure)) => {
            let mut exit_status = guard.child.try_wait().ok().flatten();
            if matches!(failure, StreamFailure::Closed { .. }) {
                let grace = timeout_duration
                    .saturating_sub(started.elapsed())
                    .min(EXIT_STATUS_GRACE);
                let _ = timeout(grace, async {
                    let wait_child = async {
                        if exit_status.is_none() {
                            exit_status = guard.child.wait().await.ok();
                        }
                    };
                    let wait_stderr = async {
                        if !stderr_eof {
                            let _ = drain_stderr(&mut stderr, label, &stderr_tracker).await;
                        }
                    };
                    tokio::join!(wait_child, wait_stderr);
                })
                .await;
            }
            if debug {
                let (stderr_bytes, stderr_lines) = stderr_tracker.snapshot();
                match exit_status {
                    Some(status) => {
                        let _ = writeln!(
                            io::stderr(),
                            "[debug] {label} failed exit={status} stderr_bytes={stderr_bytes} stderr_lines={stderr_lines}"
                        );
                    }
                    None => {
                        let _ = writeln!(
                            io::stderr(),
                            "[debug] {label} failed stderr_bytes={stderr_bytes} stderr_lines={stderr_lines}"
                        );
                    }
                }
            }
            guard.terminate().await;
            match failure {
                StreamFailure::Protocol(error) => match exit_status {
                    Some(status) if !status.success() => {
                        Err(target(format!("{error} (exited with {status})")))
                    }
                    _ => Err(error),
                },
                StreamFailure::Closed {
                    ignored,
                    write_error,
                } => {
                    if let Some(status) = exit_status {
                        Err(target(format!(
                            "{label} exited with {status} before returning a response ({ignored} lines skipped)"
                        )))
                    } else if let Some(error) = write_error {
                        Err(target(format!("failed writing to {label} stdin: {error}")))
                    } else {
                        Err(target(format!(
                            "{label} closed stdout before returning a response ({ignored} lines skipped)"
                        )))
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::default() })]

        #[test]
        fn read_frame_splits_any_stream_after_each_newline(
            stream in prop::collection::vec(prop_oneof![Just(b'\n'), any::<u8>()], 0..512),
            capacity in 1usize..64,
        ) {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("runtime");
            let frames = runtime.block_on(async {
                let mut reader = BufReader::with_capacity(capacity, stream.as_slice());
                let mut frame = Vec::new();
                let mut frames = Vec::new();
                while read_frame(&mut reader, &mut frame, "test").await.expect("within limit") {
                    frames.push(frame.clone());
                }
                frames
            });
            let expected: Vec<Vec<u8>> = stream
                .split_inclusive(|byte| *byte == b'\n')
                .map(<[u8]>::to_vec)
                .collect();
            prop_assert_eq!(frames, expected);
        }
    }

    #[test]
    fn working_dir_is_never_relative_or_missing() {
        let temp = tempfile::tempdir().expect("tempdir");
        assert_eq!(safe_working_dir(temp.path().to_path_buf()), temp.path());
        for unusable in [
            PathBuf::new(),
            PathBuf::from("."),
            temp.path().join("missing"),
        ] {
            let chosen = safe_working_dir(unusable);
            assert!(chosen.is_absolute() && chosen.is_dir(), "{chosen:?}");
        }
    }

    #[tokio::test]
    async fn read_frame_is_invariant_across_chunk_boundaries_and_enforces_exact_limit() {
        let stream = b"first line\nsecond\r\nunterminated-tail";
        for capacity in [1usize, 2, 3, 7, 16, 64] {
            let mut reader = BufReader::with_capacity(capacity, &stream[..]);
            let mut frame = Vec::new();
            let mut collected = Vec::new();
            while read_frame(&mut reader, &mut frame, "test").await.unwrap() {
                collected.push(frame.clone());
            }
            assert_eq!(
                collected,
                vec![
                    b"first line\n".to_vec(),
                    b"second\r\n".to_vec(),
                    b"unterminated-tail".to_vec(),
                ],
                "capacity={capacity}"
            );
        }

        let mut exact = vec![b'x'; MAX_FRAME_BYTES - 1];
        exact.push(b'\n');
        let mut reader = BufReader::with_capacity(17, exact.as_slice());
        let mut frame = Vec::new();
        assert!(read_frame(&mut reader, &mut frame, "exact").await.unwrap());
        assert_eq!(frame.len(), MAX_FRAME_BYTES);
        assert!(!read_frame(&mut reader, &mut frame, "exact").await.unwrap());

        let exact_unterminated = vec![b'y'; MAX_FRAME_BYTES];
        let mut reader = BufReader::with_capacity(31, exact_unterminated.as_slice());
        assert!(
            read_frame(&mut reader, &mut frame, "exact_eof")
                .await
                .unwrap()
        );
        assert_eq!(frame.len(), MAX_FRAME_BYTES);

        let too_long = vec![b'z'; MAX_FRAME_BYTES + 1];
        let mut reader = BufReader::with_capacity(13, too_long.as_slice());
        let err = read_frame(&mut reader, &mut frame, "over")
            .await
            .expect_err("MAX_FRAME_BYTES + 1 must fail");
        assert_eq!(err.exit_code(), 254);
        assert!(err.message().contains("exceeded 1048576 bytes"));
    }
}
