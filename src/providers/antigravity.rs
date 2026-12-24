use std::env;
use std::path::Path;
use std::time::Duration;

use serde_json::Value;
use tokio::process::Command;

use crate::error::{Result, target};
use crate::process::run_command_stdout;
use crate::providers::{
    ProviderFetchResult, UsageWindow, slug_or_unknown, slugify, unique_period_type,
};
use crate::time::normalize_rfc3339;

pub async fn fetch(
    binary_path: &Path,
    timeout: Duration,
    debug: bool,
) -> Result<ProviderFetchResult> {
    let mut command = Command::new(binary_path);
    command
        .args(["usage", "--json"])
        .env("AGY_CLI_DISABLE_AUTO_UPDATE", "1");

    for (key, _) in env::vars_os() {
        if key.to_string_lossy().eq_ignore_ascii_case("GOOGLE_API_KEY") {
            command.env_remove(&key);
        }
    }

    let label = format!("{} usage --json", binary_path.display());
    let stdout = run_command_stdout(command, timeout, debug, &label).await?;
    parse_usage_json(&stdout)
}

fn family_info(group: &str) -> (String, String) {
    match group {
        "Gemini Models" => ("gemini".to_string(), "Gemini".to_string()),
        "Claude and GPT models" => ("claude_gpt".to_string(), "Claude & GPT".to_string()),
        other => (slug_or_unknown(other), other.to_string()),
    }
}

fn window_info(
    window: Option<&str>,
    name: Option<&str>,
    id: Option<&str>,
) -> Option<(String, String)> {
    match window {
        Some("weekly") => return Some(("weekly".to_string(), "Weekly".to_string())),
        Some("5h") => return Some(("5h".to_string(), "5-hour".to_string())),
        _ => {}
    }

    match name {
        Some("Weekly Limit Remaining") => {
            return Some(("weekly".to_string(), "Weekly".to_string()));
        }
        Some("Five Hour Limit Remaining") => return Some(("5h".to_string(), "5-hour".to_string())),
        _ => {}
    }

    if let Some(raw) = window.or(name).or(id) {
        let slug = slugify(raw);
        if !slug.is_empty() {
            let label = name.unwrap_or(raw).to_string();
            return Some((slug, label));
        }
    }

    None
}

fn non_empty_str<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub fn parse_usage_json(stdout: &str) -> Result<ProviderFetchResult> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Err(target("antigravity CLI returned empty output"));
    }

    let envelope: Value = serde_json::from_str(trimmed).map_err(|error| {
        target(format!(
            "antigravity CLI returned invalid JSON at line {}, column {}",
            error.line(),
            error.column()
        ))
    })?;

    if let Some(status) = envelope.get("status")
        && status.as_str() != Some("SUCCESS")
    {
        return Err(target("antigravity CLI reported a usage error"));
    }

    let data = envelope
        .pointer("/command/data")
        .ok_or_else(|| target("antigravity CLI JSON missing command.data"))?;

    let groups = data
        .get("groups")
        .and_then(Value::as_array)
        .ok_or_else(|| target("antigravity CLI JSON missing command.data.groups"))?;

    let mut windows = Vec::new();

    for group in groups {
        let Some(group_name) = non_empty_str(group, "name") else {
            continue;
        };
        let Some(buckets) = group.get("buckets").and_then(Value::as_array) else {
            continue;
        };
        let (family_slug, family_label) = family_info(group_name);

        for bucket in buckets {
            let window_key = non_empty_str(bucket, "window");
            let bucket_name = non_empty_str(bucket, "name");
            let bucket_id = non_empty_str(bucket, "id");
            let Some((window_slug, window_short)) = window_info(window_key, bucket_name, bucket_id)
            else {
                continue;
            };

            let remaining_fraction = match bucket.get("remaining_fraction") {
                Some(value) => {
                    let Some(fraction) = value.as_f64() else {
                        continue;
                    };
                    if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
                        continue;
                    }
                    fraction
                }
                None => 0.0,
            };

            let resets_at = non_empty_str(bucket, "reset_time")
                .and_then(normalize_rfc3339)
                .filter(|reset| reset != "1970-01-01T00:00:00Z");

            let period_type = format!("{family_slug}_{window_slug}");
            let label = format!("{family_label} - {window_short}");
            let remaining_percent = remaining_fraction * 100.0;

            if let Some(existing) = windows
                .iter_mut()
                .find(|w: &&mut UsageWindow| w.label == label)
            {
                *existing = UsageWindow::from_remaining(
                    existing.period_type.clone(),
                    label,
                    remaining_percent,
                    None,
                    resets_at,
                );
            } else {
                windows.push(UsageWindow::from_remaining(
                    unique_period_type(&windows, period_type),
                    label,
                    remaining_percent,
                    None,
                    resets_at,
                ));
            }
        }
    }

    if windows.is_empty() {
        return Err(target("antigravity CLI returned no quota buckets"));
    }

    Ok(ProviderFetchResult {
        plan: None,
        windows,
        raw: data.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_usage_json_output() {
        let sample = json!({
            "conversation_id": "",
            "status": "SUCCESS",
            "response": "Gemini Models\tWeekly Limit Remaining\t86%\t2026-12-08T06:04:58Z\n",
            "duration_seconds": 0,
            "num_turns": 0,
            "command": {
                "name": "usage",
                "data": {
                    "description": "Within each group, models share a weekly limit and a 5-hour limit.",
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "name": "Weekly Limit Remaining",
                                    "window": "weekly",
                                    "remaining_fraction": 0.859574556350708,
                                    "reset_time": "2026-12-08T06:04:58Z"
                                },
                                {
                                    "id": "gemini-5h",
                                    "name": "Five Hour Limit Remaining",
                                    "window": "5h",
                                    "remaining_fraction": 0.9987068772315979,
                                    "reset_time": "2026-12-03T04:35:31Z"
                                }
                            ]
                        },
                        {
                            "name": "Claude and GPT models",
                            "buckets": [
                                {
                                    "id": "3p-weekly",
                                    "name": "Weekly Limit Remaining",
                                    "window": "weekly",
                                    "remaining_fraction": 1,
                                    "reset_time": "1970-01-01T00:00:00Z"
                                },
                                {
                                    "id": "3p-5h",
                                    "name": "Five Hour Limit Remaining",
                                    "window": "5h",
                                    "remaining_fraction": 1,
                                    "reset_time": "1970-01-01T00:00:00Z"
                                }
                            ]
                        }
                    ]
                }
            }
        })
        .to_string();

        let parsed = parse_usage_json(&sample).expect("parse should succeed");
        assert_eq!(parsed.plan, None);
        assert_eq!(parsed.windows.len(), 4);
        assert_eq!(parsed.windows[0].period_type, "gemini_weekly");
        assert_eq!(parsed.windows[0].label, "Gemini - Weekly");
        assert_eq!(parsed.windows[0].remaining_percent, 85.96);
        assert_eq!(parsed.windows[0].used_percent, 14.04);
        assert_eq!(
            parsed.windows[0].resets_at.as_deref(),
            Some("2026-12-08T06:04:58Z")
        );
        assert_eq!(parsed.windows[1].period_type, "gemini_5h");
        assert_eq!(parsed.windows[1].label, "Gemini - 5-hour");
        assert_eq!(parsed.windows[1].remaining_percent, 99.87);
        assert_eq!(parsed.windows[1].used_percent, 0.13);
        assert_eq!(parsed.windows[2].period_type, "claude_gpt_weekly");
        assert_eq!(parsed.windows[2].label, "Claude & GPT - Weekly");
        assert_eq!(parsed.windows[2].used_percent, 0.0);
        assert_eq!(parsed.windows[2].remaining_percent, 100.0);
        assert_eq!(parsed.windows[2].resets_at, None);
        assert!(parsed.raw.get("groups").is_some());
    }

    #[test]
    fn treats_omitted_remaining_fraction_as_exhausted() {
        let sample = json!({
            "status": "SUCCESS",
            "command": {
                "name": "usage",
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "id": "gemini-5h",
                                    "name": "Five Hour Limit Remaining",
                                    "window": "5h",
                                    "reset_time": "2026-12-03T04:35:31Z"
                                }
                            ]
                        }
                    ]
                }
            }
        })
        .to_string();

        let parsed = parse_usage_json(&sample).expect("parse should succeed");
        assert_eq!(parsed.windows.len(), 1);
        assert_eq!(parsed.windows[0].remaining_percent, 0.0);
        assert_eq!(parsed.windows[0].used_percent, 100.0);
    }

    #[test]
    fn rejects_error_status() {
        let sample = json!({
            "status": "ERROR",
            "error": "not signed in"
        })
        .to_string();

        let err = parse_usage_json(&sample).expect_err("error status should fail");
        assert_eq!(err.exit_code(), 254);
        assert_eq!(err.message(), "antigravity CLI reported a usage error");
    }

    #[test]
    fn rejects_empty_output() {
        let err = parse_usage_json("").expect_err("empty output should fail");
        assert_eq!(err.exit_code(), 254);
    }

    #[test]
    fn falls_back_to_unknown_slug_for_non_ascii_group_name() {
        let sample = json!({
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [
                        {
                            "name": "\u{2605}\u{2606}",
                            "buckets": [
                                {
                                    "window": "weekly",
                                    "remaining_fraction": 0.6
                                }
                            ]
                        },
                        {
                            "name": "\u{2606}\u{2605}",
                            "buckets": [
                                {
                                    "window": "weekly",
                                    "remaining_fraction": 0.7,
                                    "reset_time": "1970-01-01T09:00:00.5+09:00"
                                }
                            ]
                        }
                    ]
                }
            }
        })
        .to_string();
        let parsed = parse_usage_json(&sample).expect("parse should succeed");
        assert_eq!(parsed.windows.len(), 2);
        assert_eq!(parsed.windows[0].period_type, "unknown_weekly");
        assert_eq!(parsed.windows[1].period_type, "unknown_weekly_2");
        assert_eq!(parsed.windows[1].resets_at, None);
    }

    #[test]
    fn covers_antigravity_error_branches_and_custom_window_fallbacks() {
        assert_eq!(parse_usage_json("{invalid").unwrap_err().exit_code(), 254);
        assert_eq!(
            parse_usage_json(r#"{"status":"SUCCESS"}"#)
                .unwrap_err()
                .exit_code(),
            254
        );
        assert_eq!(
            parse_usage_json(r#"{"status":"SUCCESS","command":{"data":{}}}"#)
                .unwrap_err()
                .exit_code(),
            254
        );
        assert_eq!(
            parse_usage_json(r#"{"status":"SUCCESS","command":{"data":{"groups":[]}}}"#)
                .unwrap_err()
                .exit_code(),
            254
        );

        let custom = json!({
            "status": "SUCCESS",
            "command": {
                "data": {
                    "groups": [{
                        "name": "Gemini Models",
                        "buckets": [
                            {"id": "daily-cap", "remaining_fraction": 1.5},
                            {"id": "daily-cap", "remaining_fraction": 0.25},
                            {"id": "daily-cap", "remaining_fraction": 0.40}
                        ]
                    }]
                }
            }
        })
        .to_string();
        let parsed = parse_usage_json(&custom).expect("custom bucket id fallback");
        assert_eq!(parsed.windows.len(), 1);
        assert_eq!(parsed.windows[0].period_type, "gemini_daily_cap");
        assert_eq!(parsed.windows[0].remaining_percent, 40.0);
    }
}
