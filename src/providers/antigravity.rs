use std::env;
use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::process::Command;

use crate::error::{Result, target};
use crate::process::run_command_stdout;
use crate::providers::{ProviderFetchResult, UsageWindow};

pub async fn fetch(
    binary_path: &Path,
    timeout: Duration,
    debug: bool,
) -> Result<ProviderFetchResult> {
    let mut command = Command::new(binary_path);
    command
        .args(["-p", "/usage"])
        .env("AGY_CLI_DISABLE_AUTO_UPDATE", "1");

    for (key, _) in env::vars_os() {
        if key.to_string_lossy().eq_ignore_ascii_case("GOOGLE_API_KEY") {
            command.env_remove(&key);
        }
    }

    let label = format!("{} -p /usage", binary_path.display());
    let stdout = run_command_stdout(command, timeout, debug, &label).await?;
    let (windows, rows) = parse_usage_output(&stdout)?;

    Ok(ProviderFetchResult {
        plan: None,
        windows,
        raw: json!({ "rows": rows }),
    })
}

fn slugify(value: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    out.trim_end_matches('_').to_string()
}

fn family_info(group: &str) -> (String, String) {
    match group {
        "Gemini Models" => ("gemini".to_string(), "Gemini".to_string()),
        "Claude and GPT models" => ("claude_gpt".to_string(), "Claude & GPT".to_string()),
        other => (slugify(other), other.to_string()),
    }
}

fn window_info(label: &str) -> Option<(&'static str, &'static str)> {
    match label {
        "Weekly Limit Remaining" => Some(("weekly", "Weekly")),
        "Five Hour Limit Remaining" => Some(("5h", "5-hour")),
        _ => None,
    }
}

pub fn parse_usage_output(stdout: &str) -> Result<(Vec<UsageWindow>, Vec<Value>)> {
    let mut windows = Vec::new();
    let mut rows = Vec::new();

    for line in stdout.lines() {
        let line = line.trim_end_matches('\r');
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 4 {
            continue;
        }
        let group = cols[0].trim();
        let window_label = cols[1].trim();
        let remaining_str = cols[2].trim();
        let reset_str = cols[3].trim();

        let Some(remaining_num) = remaining_str.strip_suffix('%') else {
            continue;
        };
        let Ok(remaining) = remaining_num.parse::<f64>() else {
            continue;
        };
        if !remaining.is_finite() || !(0.0..=100.0).contains(&remaining) {
            continue;
        }

        let (family_slug, family_label) = family_info(group);
        let (window_slug, window_short) = match window_info(window_label) {
            Some((slug, short)) => (slug.to_string(), short.to_string()),
            None => (slugify(window_label), window_label.to_string()),
        };

        let resets_at = if reset_str.is_empty() || reset_str == "1970-01-01T00:00:00Z" {
            None
        } else {
            Some(reset_str.to_string())
        };

        let period_type = format!("{family_slug}_{window_slug}");
        let label = format!("{family_label} · {window_short}");

        rows.push(json!({
            "group": group,
            "window": window_label,
            "remaining_percent": remaining,
            "resets_at": reset_str,
        }));

        if let Some(existing) = windows
            .iter_mut()
            .find(|w: &&mut UsageWindow| w.period_type == period_type)
        {
            *existing = UsageWindow::from_remaining(period_type, label, remaining, None, resets_at);
        } else {
            windows.push(UsageWindow::from_remaining(
                period_type,
                label,
                remaining,
                None,
                resets_at,
            ));
        }
    }

    if windows.is_empty() {
        let preview = stdout.trim();
        return Err(target(if preview.is_empty() {
            "antigravity CLI returned no quota rows".to_string()
        } else {
            format!("antigravity CLI returned no parseable quota rows: {preview}")
        }));
    }

    Ok((windows, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tab_delimited_usage_output() {
        let sample = "\
Gemini Models\tWeekly Limit Remaining\t92%\t2026-12-06T15:25:30Z\n\
Gemini Models\tFive Hour Limit Remaining\t99%\t2026-12-01T01:31:18Z\n\
Claude and GPT models\tWeekly Limit Remaining\t100%\t1970-01-01T00:00:00Z\n\
Claude and GPT models\tFive Hour Limit Remaining\t100%\t1970-01-01T00:00:00Z\n";

        let (windows, rows) = parse_usage_output(sample).expect("parse should succeed");
        assert_eq!(rows.len(), 4);
        assert_eq!(windows.len(), 4);
        assert_eq!(windows[0].period_type, "gemini_weekly");
        assert_eq!(windows[0].label, "Gemini · Weekly");
        assert_eq!(windows[0].used_percent, 8.0);
        assert_eq!(windows[0].remaining_percent, 92.0);
        assert_eq!(
            windows[0].resets_at.as_deref(),
            Some("2026-12-06T15:25:30Z")
        );
        assert_eq!(windows[2].period_type, "claude_gpt_weekly");
        assert_eq!(windows[2].used_percent, 0.0);
        assert_eq!(windows[2].resets_at, None);
    }

    #[test]
    fn rejects_empty_output() {
        let err = parse_usage_output("").expect_err("empty output should fail");
        assert_eq!(err.exit_code(), 254);
    }
}
