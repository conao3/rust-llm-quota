use std::io;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::time::timeout;

use crate::error::{Result, other, target};

const MAX_STDOUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_FRAME_BYTES: usize = 1024 * 1024;

fn apply_parent_death_signal(command: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: prctl(PR_SET_PDEATHSIG) and getppid/_exit are async-signal-safe.
        unsafe {
            command.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() == 1 {
                    libc::_exit(1);
                }
                Ok(())
            });
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = command;
    }
}

async fn terminate_child(child: &mut Child) {
    // Tokio's kill also waits for the child to be reaped.
    let _ = child.kill().await;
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

    let mut child = command
        .spawn()
        .map_err(|error| other(format!("failed to spawn {label}: {error}")))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| other(format!("missing stdout pipe for {label}")))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| other(format!("missing stderr pipe for {label}")))?;

    let outcome = timeout(timeout_duration, async {
        tokio::try_join!(
            async {
                child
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
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            terminate_child(&mut child).await;
            return Err(error);
        }
        Err(_) => {
            terminate_child(&mut child).await;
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

    let mut child = command
        .spawn()
        .map_err(|error| other(format!("failed to spawn {label}: {error}")))?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| other(format!("missing stdin pipe for {label}")))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| other(format!("missing stdout pipe for {label}")))?;
    let stderr = child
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
    terminate_child(&mut child).await;
    outcome.unwrap_or_else(|_| Err(timed_out(label, timeout_duration)))
}
