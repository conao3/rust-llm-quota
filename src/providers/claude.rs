use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::process::Command;

use crate::error::{Result, target};
use crate::process::{check_jsonrpc_early_error, run_json_line_exchange};
use crate::providers::{ProviderFetchResult, UsageWindow, slug_or_unknown, unique_period_type};
use crate::time::normalize_rfc3339;

pub async fn fetch(
    binary_path: &Path,
    timeout: Duration,
    debug: bool,
) -> Result<ProviderFetchResult> {
    let mut command = Command::new(binary_path);
    command
        .args([
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--setting-sources",
            "",
        ])
        .env_remove("ELECTRON_RUN_AS_NODE");

    let requests = vec![
        json!({
            "type": "control_request",
            "request_id": "1",
            "request": { "subtype": "initialize" }
        })
        .to_string(),
        json!({
            "type": "control_request",
            "request_id": "2",
            "request": { "subtype": "get_usage" }
        })
        .to_string(),
    ];

    let label = format!("{} get_usage", binary_path.display());
    let envelope = run_json_line_exchange(command, &requests, timeout, debug, &label, |value| {
        check_jsonrpc_early_error(value, "claude")?;
        if value.get("type").and_then(Value::as_str) == Some("control_response") {
            let request_id = value
                .pointer("/response/request_id")
                .and_then(Value::as_str);
            let subtype = value.pointer("/response/subtype").and_then(Value::as_str);
            if request_id == Some("1") && subtype != Some("success") {
                return Err(target("claude CLI rejected initialize"));
            }
            if request_id == Some("2") {
                return Ok(true);
            }
        }
        Ok(false)
    })
    .await?;

    parse_control_response(&envelope)
}

fn push_unique(
    windows: &mut Vec<UsageWindow>,
    period_type: String,
    label: String,
    used: Option<f64>,
    resets_at: Option<&str>,
) {
    let Some(used) = used.filter(|value| value.is_finite() && *value >= 0.0) else {
        return;
    };
    if windows
        .iter()
        .any(|window| window.label.eq_ignore_ascii_case(&label))
    {
        return;
    }
    windows.push(UsageWindow::from_used(
        unique_period_type(windows, period_type),
        label,
        used,
        None,
        resets_at.and_then(normalize_rfc3339),
    ));
}

pub fn parse_control_response(envelope: &Value) -> Result<ProviderFetchResult> {
    let subtype = envelope
        .pointer("/response/subtype")
        .and_then(Value::as_str)
        .unwrap_or("");
    if subtype != "success" {
        return Err(target("claude CLI rejected get_usage"));
    }

    let payload = envelope
        .pointer("/response/response")
        .ok_or_else(|| target("claude CLI response missing payload"))?;

    let available = payload
        .get("rate_limits_available")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !available {
        return Err(target(
            "claude CLI reported rate_limits_available=false (not logged in to a subscription or rate limits unavailable)",
        ));
    }

    let rate_limits = payload
        .get("rate_limits")
        .and_then(Value::as_object)
        .ok_or_else(|| target("claude CLI response missing rate_limits"))?;

    let plan = payload
        .get("subscription_type")
        .and_then(Value::as_str)
        .map(str::to_string);

    let mut windows = Vec::new();

    if let Some(five) = rate_limits.get("five_hour").and_then(Value::as_object) {
        push_unique(
            &mut windows,
            "five_hour".to_string(),
            "5-hour".to_string(),
            five.get("utilization").and_then(Value::as_f64),
            five.get("resets_at").and_then(Value::as_str),
        );
    }

    let limits = rate_limits
        .get("limits")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();

    for limit in limits {
        if limit.get("kind").and_then(Value::as_str) == Some("weekly_all") {
            push_unique(
                &mut windows,
                "seven_day".to_string(),
                "Weekly".to_string(),
                limit.get("percent").and_then(Value::as_f64),
                limit.get("resets_at").and_then(Value::as_str),
            );
        }
    }

    if let Some(week) = rate_limits.get("seven_day").and_then(Value::as_object) {
        push_unique(
            &mut windows,
            "seven_day".to_string(),
            "Weekly".to_string(),
            week.get("utilization").and_then(Value::as_f64),
            week.get("resets_at").and_then(Value::as_str),
        );
    }

    let mut added_scoped_limit = false;
    for limit in limits {
        if limit.get("kind").and_then(Value::as_str) != Some("weekly_scoped") {
            continue;
        }
        let surface = limit.pointer("/scope/surface");
        if surface.is_some_and(|value| !value.is_null()) {
            continue;
        }
        let Some(display_name) = limit
            .pointer("/scope/model/display_name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
        else {
            continue;
        };
        let before = windows.len();
        push_unique(
            &mut windows,
            format!("seven_day_model_{}", slug_or_unknown(display_name)),
            format!("Weekly - {display_name}"),
            limit.get("percent").and_then(Value::as_f64),
            limit.get("resets_at").and_then(Value::as_str),
        );
        if windows.len() > before {
            added_scoped_limit = true;
        }
    }

    if !added_scoped_limit {
        for (key, label) in [
            ("seven_day_opus", "Weekly - Opus"),
            ("seven_day_sonnet", "Weekly - Sonnet"),
        ] {
            if let Some(scoped) = rate_limits.get(key).and_then(Value::as_object) {
                push_unique(
                    &mut windows,
                    key.to_string(),
                    label.to_string(),
                    scoped.get("utilization").and_then(Value::as_f64),
                    scoped.get("resets_at").and_then(Value::as_str),
                );
            }
        }
    }

    if windows.is_empty() {
        return Err(target("claude CLI returned no usable rate limit windows"));
    }

    Ok(ProviderFetchResult {
        plan,
        windows,
        raw: payload.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_claude_get_usage_response() {
        let sample = json!({
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": "2",
                "response": {
                    "subscription_type": "max",
                    "rate_limits_available": true,
                    "rate_limits": {
                        "five_hour": null,
                        "seven_day": {
                            "utilization": 32,
                            "resets_at": "2026-12-05T20:00:00.383065+00:00"
                        },
                        "limits": [
                            {
                                "kind": "weekly_all",
                                "percent": 32,
                                "resets_at": "2026-12-05T20:00:00.383065+00:00",
                                "scope": null
                            },
                            {
                                "kind": "weekly_scoped",
                                "percent": 11,
                                "resets_at": "2026-12-05T20:00:00.383230+00:00",
                                "scope": {
                                    "model": { "display_name": "Fable" },
                                    "surface": null
                                }
                            }
                        ]
                    }
                }
            }
        });

        let parsed = parse_control_response(&sample).expect("parse should succeed");
        assert_eq!(parsed.plan.as_deref(), Some("max"));
        assert_eq!(parsed.windows.len(), 2);
        assert_eq!(parsed.windows[0].period_type, "seven_day");
        assert_eq!(parsed.windows[0].used_percent, 32.0);
        assert_eq!(
            parsed.windows[0].resets_at.as_deref(),
            Some("2026-12-05T20:00:00Z")
        );
        assert_eq!(parsed.windows[0].remaining_percent, 68.0);
        assert_eq!(parsed.windows[1].period_type, "seven_day_model_fable");
        assert_eq!(parsed.windows[1].label, "Weekly - Fable");
        assert_eq!(parsed.windows[1].used_percent, 11.0);
    }

    #[test]
    fn slugs_model_names_and_keeps_models_whose_slugs_collide() {
        let scoped = |name: &str, percent: i64, resets_at: &str| {
            json!({
                "kind": "weekly_scoped",
                "percent": percent,
                "resets_at": resets_at,
                "scope": { "model": { "display_name": name } }
            })
        };
        let sample = json!({
            "response": {
                "subtype": "success",
                "response": {
                    "rate_limits_available": true,
                    "rate_limits": {
                        "limits": [
                            scoped("Opus 4.5", 10, "2026-12-05T20:00:00+09:00"),
                            scoped("opus 4.5", 20, "2026-12-05T20:00:00Z"),
                            scoped("Opus 4-5", 30, "tomorrow"),
                        ]
                    }
                }
            }
        });
        let windows = parse_control_response(&sample).expect("parse").windows;
        let summary: Vec<_> = windows
            .iter()
            .map(|w| {
                (
                    w.period_type.as_str(),
                    w.used_percent,
                    w.resets_at.as_deref(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                (
                    "seven_day_model_opus_4_5",
                    10.0,
                    Some("2026-12-05T11:00:00Z")
                ),
                ("seven_day_model_opus_4_5_2", 30.0, None),
            ]
        );
    }

    #[test]
    fn rejects_unavailable_rate_limits() {
        let sample = json!({
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": "2",
                "response": {
                    "rate_limits_available": false,
                    "rate_limits": null
                }
            }
        });
        let err = parse_control_response(&sample).expect_err("should fail when unavailable");
        assert_eq!(err.exit_code(), 254);
    }

    #[test]
    fn falls_back_to_legacy_scoped_windows_when_limits_lack_weekly_scoped() {
        let sample = json!({
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": "2",
                "response": {
                    "rate_limits_available": true,
                    "rate_limits": {
                        "seven_day_opus": {
                            "utilization": 45,
                            "resets_at": "2026-12-05T20:00:00Z"
                        },
                        "limits": [
                            {
                                "kind": "weekly_all",
                                "percent": 20,
                                "resets_at": "2026-12-05T20:00:00Z"
                            }
                        ]
                    }
                }
            }
        });
        let parsed = parse_control_response(&sample).expect("parse should succeed");
        assert_eq!(parsed.windows.len(), 2);
        assert_eq!(parsed.windows[0].period_type, "seven_day");
        assert_eq!(parsed.windows[1].period_type, "seven_day_opus");
        assert_eq!(parsed.windows[1].used_percent, 45.0);
    }

    #[test]
    fn covers_claude_rejection_surface_filtering_and_five_hour_window() {
        let rejected = json!({
            "type": "control_response",
            "response": { "subtype": "error", "request_id": "2" }
        });
        assert_eq!(
            parse_control_response(&rejected).unwrap_err().exit_code(),
            254
        );

        let no_windows = json!({
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": "2",
                "response": {
                    "rate_limits_available": true,
                    "rate_limits": {
                        "limits": [{
                            "kind": "weekly_scoped",
                            "percent": 10,
                            "scope": {
                                "model": { "display_name": "Sonnet" },
                                "surface": "web"
                            }
                        }]
                    }
                }
            }
        });
        assert_eq!(
            parse_control_response(&no_windows).unwrap_err().exit_code(),
            254
        );

        let five_hour = json!({
            "type": "control_response",
            "response": {
                "subtype": "success",
                "request_id": "2",
                "response": {
                    "rate_limits_available": true,
                    "rate_limits": {
                        "five_hour": { "utilization": 12.5, "resets_at": "2026-12-01T05:00:00Z" }
                    }
                }
            }
        });
        let parsed = parse_control_response(&five_hour).expect("five_hour window");
        assert_eq!(parsed.windows[0].period_type, "five_hour");
        assert_eq!(parsed.windows[0].used_percent, 12.5);
    }
}
