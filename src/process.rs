use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::time::timeout;

use crate::error::{Result, other, target};

pub fn apply_parent_death_signal(command: &mut Command) {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: prctl(PR_SET_PDEATHSIG) and getppid/_exit are async-signal-safe.
        unsafe {
            command.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                    return Err(std::io::Error::last_os_error());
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

pub async fn terminate_child(child: &mut Child) {
    let _ = child.kill().await;
    let _ = child.wait().await;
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

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| other(format!("missing stdout pipe for {label}")))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| other(format!("missing stderr pipe for {label}")))?;

    let stdout_task = tokio::spawn(async move {
        let mut reader = BufReader::new(stdout_pipe);
        let mut buf = String::new();
        let mut line = String::new();
        while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
            buf.push_str(&line);
            line.clear();
        }
        buf
    });
    let stderr_task = tokio::spawn(async move {
        let mut reader = BufReader::new(stderr_pipe);
        let mut buf = String::new();
        let mut line = String::new();
        while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
            buf.push_str(&line);
            line.clear();
        }
        buf
    });

    let status = match timeout(timeout_duration, child.wait()).await {
        Ok(Ok(status)) => status,
        Ok(Err(error)) => {
            terminate_child(&mut child).await;
            return Err(other(format!("failed waiting for {label}: {error}")));
        }
        Err(_) => {
            terminate_child(&mut child).await;
            return Err(target(format!(
                "{label} timed out after {}s",
                timeout_duration.as_secs()
            )));
        }
    };

    let stdout = stdout_task.await.unwrap_or_default();
    let stderr = stderr_task.await.unwrap_or_default();

    if debug {
        eprintln!("[debug] {label} exit={status}");
        if !stdout.is_empty() {
            eprintln!("[debug] {label} stdout:\n{stdout}");
        }
        if !stderr.is_empty() {
            eprintln!("[debug] {label} stderr:\n{stderr}");
        }
    }

    if !status.success() {
        let detail = stderr.trim();
        let detail = if detail.is_empty() {
            stdout.trim()
        } else {
            detail
        };
        return Err(target(if detail.is_empty() {
            format!("{label} exited with {status}")
        } else {
            format!("{label} exited with {status}: {detail}")
        }));
    }

    Ok(stdout)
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

    let stderr_task = tokio::spawn(async move {
        let mut reader = BufReader::new(stderr);
        let mut buf = String::new();
        let mut line = String::new();
        while reader.read_line(&mut line).await.unwrap_or(0) > 0 {
            if buf.len() < 16_384 {
                buf.push_str(&line);
            }
            line.clear();
        }
        buf
    });

    for request in requests {
        if debug {
            eprintln!("[debug] {label} -> {request}");
        }
        let mut payload = String::with_capacity(request.len() + 1);
        payload.push_str(request);
        payload.push('\n');
        if let Err(error) = stdin.write_all(payload.as_bytes()).await {
            terminate_child(&mut child).await;
            return Err(target(format!("failed writing to {label} stdin: {error}")));
        }
    }
    let _ = stdin.flush().await;

    let read_result = timeout(timeout_duration, async {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        loop {
            line.clear();
            let bytes = reader
                .read_line(&mut line)
                .await
                .map_err(|error| target(format!("failed reading {label} stdout: {error}")))?;
            if bytes == 0 {
                return Err(target(format!(
                    "{label} closed stdout before returning a response"
                )));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if debug {
                eprintln!("[debug] {label} <- {trimmed}");
            }
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed)
                && matcher(&value)
            {
                return Ok(value);
            }
        }
    })
    .await;

    drop(stdin);
    terminate_child(&mut child).await;
    let stderr_text = stderr_task.await.unwrap_or_default();
    if debug && !stderr_text.is_empty() {
        eprintln!("[debug] {label} stderr:\n{stderr_text}");
    }

    match read_result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => {
            let detail = stderr_text.trim();
            if detail.is_empty() {
                Err(error)
            } else {
                Err(target(format!("{}: {detail}", error.message())))
            }
        }
        Err(_) => {
            let detail = stderr_text.trim();
            if detail.is_empty() {
                Err(target(format!(
                    "{label} timed out after {}s",
                    timeout_duration.as_secs()
                )))
            } else {
                Err(target(format!(
                    "{label} timed out after {}s: {detail}",
                    timeout_duration.as_secs()
                )))
            }
        }
    }
}
