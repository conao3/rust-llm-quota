#[cfg(unix)]
use std::collections::HashSet;
use std::io;
use std::process::Stdio;
#[cfg(unix)]
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::time::timeout;

use crate::error::{Result, other, target};

const MAX_STDOUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = 1024 * 1024;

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

fn apply_parent_death_signal(command: &mut Command) {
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
    #[cfg(not(unix))]
    {
        let _ = command;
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

async fn drain_stderr(mut stderr: impl AsyncRead + Unpin, label: &str) -> Result<()> {
    // Keep the provider's pipe writable without retaining potentially sensitive text.
    tokio::io::copy(&mut stderr, &mut tokio::io::sink())
        .await
        .map_err(|error| target(format!("failed reading {label} stderr: {error}")))?;
    Ok(())
}

pub async fn run_command_stdout(
    mut command: Command,
    timeout_duration: Duration,
    debug: bool,
    label: &str,
) -> Result<String> {
    apply_parent_death_signal(&mut command);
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
    let stderr = guard
        .child
        .stderr
        .take()
        .ok_or_else(|| other(format!("missing stderr pipe for {label}")))?;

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
            drain_stderr(stderr, label),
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
        eprintln!(
            "[debug] {label} exit={status} stdout_bytes={}",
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

pub async fn run_json_line_exchange<F>(
    mut command: Command,
    requests: &[String],
    timeout_duration: Duration,
    debug: bool,
    label: &str,
    mut matcher: F,
) -> Result<serde_json::Value>
where
    F: FnMut(&serde_json::Value) -> bool,
{
    apply_parent_death_signal(&mut command);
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
    let stderr = guard
        .child
        .stderr
        .take()
        .ok_or_else(|| other(format!("missing stderr pipe for {label}")))?;

    let exchange = async {
        let mut reader = BufReader::new(stdout);
        let mut frame = Vec::new();
        let mut ignored = 0usize;
        let write_requests = async {
            for request in requests {
                stdin.write_all(request.as_bytes()).await?;
                stdin.write_all(b"\n").await?;
            }
            stdin.flush().await
        };
        let read_response = async {
            while read_frame(&mut reader, &mut frame, label).await? {
                if let Ok(value) = serde_json::from_slice(&frame)
                    && matcher(&value)
                {
                    if debug {
                        eprintln!("[debug] {label} matched response; skipped {ignored} lines");
                    }
                    return Ok(value);
                }
                ignored += 1;
            }
            Err(target(format!(
                "{label} closed stdout before returning a response ({ignored} lines skipped)"
            )))
        };
        let (_, response) = tokio::try_join!(
            async {
                write_requests
                    .await
                    .map_err(|error| target(format!("failed writing to {label} stdin: {error}")))
            },
            read_response,
        )?;
        Ok(response)
    };
    let outcome = timeout(timeout_duration, async {
        tokio::select! {
            result = exchange => result,
            Err(error) = drain_stderr(stderr, label) => Err(error),
        }
    })
    .await;

    drop(stdin);
    guard.terminate().await;
    outcome.unwrap_or_else(|_| Err(timed_out(label, timeout_duration)))
}
