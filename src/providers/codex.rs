use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::process::Command;

use crate::error::{Result, target};
use crate::process::{check_jsonrpc_early_error, run_json_line_exchange};
use crate::providers::{
    ProviderFetchResult, UsageWindow, slug_or_unknown, unique_period_type, window_duration_label,
};
use crate::time::checked_unix_seconds_to_iso8601;

pub async fn fetch(
    binary_path: &Path,
    timeout: Duration,
    debug: bool,
) -> Result<ProviderFetchResult> {
    let mut command = Command::new(binary_path);
    command.arg("app-server");

    let requests = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "clientInfo": {
                    "name": "llm-quota",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "method": "initialized"
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "account/rateLimits/read",
            "params": {}
        })
        .to_string(),
    ];

    let label = format!("{} app-server", binary_path.display());
    let envelope = run_json_line_exchange(command, &requests, timeout, debug, &label, |value| {
        check_jsonrpc_early_error(value, "codex")?;
        Ok(value.get("id").and_then(Value::as_i64) == Some(2)
            && (value.get("result").is_some() || value.get("error").is_some()))
    })
    .await?;

    parse_rpc_response(&envelope)
}

fn parse_unix_seconds(value: &Value) -> Option<i64> {
    if let Some(secs) = value.as_i64() {
        return Some(secs);
    }
    let float = value.as_f64()?;
    if !float.is_finite() || float.fract() != 0.0 {
        return None;
    }
    const MAX_EXACT_INT: f64 = 9_007_199_254_740_992.0;
    if !(-MAX_EXACT_INT..=MAX_EXACT_INT).contains(&float) {
        return None;
    }
    Some(float as i64)
}

fn parse_window(prefix: Option<&str>, slot: &str, raw: &Value) -> Option<UsageWindow> {
    let obj = raw.as_object()?;
    let used_percent = obj
        .get("usedPercent")
        .or_else(|| obj.get("used_percent"))
        .and_then(Value::as_f64)
        .filter(|percent| percent.is_finite() && *percent >= 0.0)?;
    let window_minutes = obj
        .get("windowDurationMins")
        .or_else(|| obj.get("window_minutes"))
        .and_then(Value::as_i64)?;
    let duration_label = window_duration_label(window_minutes)?;
    let resets_at = obj
        .get("resetsAt")
        .or_else(|| obj.get("resets_at"))
        .and_then(parse_unix_seconds)
        .filter(|ts| *ts > 0)
        .and_then(checked_unix_seconds_to_iso8601);

    let period_type = match prefix {
        Some(name) => format!("{}_{slot}_{window_minutes}m", slug_or_unknown(name)),
        None => format!("{slot}_{window_minutes}m"),
    };
    let label = match prefix {
        Some(name) => format!("{name} - {duration_label}"),
        None => duration_label,
    };

    Some(UsageWindow::from_used(
        period_type,
        label,
        used_percent,
        None,
        resets_at,
    ))
}

pub fn parse_rpc_response(envelope: &Value) -> Result<ProviderFetchResult> {
    if envelope.get("error").is_some_and(|value| !value.is_null()) {
        return Err(target("codex CLI rejected account/rateLimits/read"));
    }

    let result = envelope
        .get("result")
        .ok_or_else(|| target("codex CLI response missing result"))?;

    let rate_limits = result
        .get("rateLimits")
        .ok_or_else(|| target("codex CLI response missing rateLimits"))?;

    let plan = rate_limits
        .get("planType")
        .and_then(Value::as_str)
        .map(str::to_string);

    let mut windows = Vec::new();
    for slot in ["primary", "secondary"] {
        if let Some(raw) = rate_limits.get(slot)
            && let Some(window) = parse_window(None, slot, raw)
        {
            windows.push(window);
        }
    }

    let primary_limit_id = rate_limits
        .get("limitId")
        .or_else(|| rate_limits.get("limit_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("codex");

    if let Some(by_id) = result.get("rateLimitsByLimitId").and_then(Value::as_object) {
        for (limit_id, entry) in by_id {
            if limit_id == primary_limit_id {
                continue;
            }
            let display_prefix = entry
                .get("limitName")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .unwrap_or(limit_id.as_str());
            for slot in ["primary", "secondary"] {
                if let Some(raw) = entry.get(slot)
                    && let Some(mut window) = parse_window(Some(display_prefix), slot, raw)
                {
                    window.period_type = unique_period_type(&windows, window.period_type);
                    windows.push(window);
                }
            }
        }
    }

    if windows.is_empty() {
        return Err(target(
            "codex CLI returned no rate limit windows (not logged in or no active limits)",
        ));
    }

    Ok(ProviderFetchResult {
        plan,
        windows,
        raw: result.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_codex_rate_limits_response() {
        let sample = json!({
            "id": 2,
            "result": {
                "rateLimits": {
                    "limitId": "codex",
                    "primary": {
                        "usedPercent": 22,
                        "windowDurationMins": 10080,
                        "resetsAt": 1796345546
                    },
                    "secondary": null,
                    "planType": "prolite"
                },
                "rateLimitsByLimitId": {
                    "codex": {
                        "limitId": "codex",
                        "primary": {
                            "usedPercent": 22,
                            "windowDurationMins": 10080,
                            "resetsAt": 1796345546
                        }
                    }
                }
            }
        });

        let parsed = parse_rpc_response(&sample).expect("parse should succeed");
        assert_eq!(parsed.plan.as_deref(), Some("prolite"));
        assert_eq!(parsed.windows.len(), 1);
        assert_eq!(parsed.windows[0].period_type, "primary_10080m");
        assert_eq!(parsed.windows[0].label, "Weekly");
        assert_eq!(parsed.windows[0].used_percent, 22.0);
        assert_eq!(parsed.windows[0].remaining_percent, 78.0);
        assert!(parsed.windows[0].resets_at.is_some());
    }

    #[test]
    fn deduplicates_custom_primary_limit_id_and_accepts_float_resets_at() {
        let sample = json!({
            "id": 2,
            "result": {
                "rateLimits": {
                    "limitId": "codex_pro",
                    "primary": {
                        "usedPercent": 15,
                        "windowDurationMins": 300,
                        "resetsAt": 1735689600.0
                    },
                    "secondary": {
                        "usedPercent": 40,
                        "windowDurationMins": 10080,
                        "resetsAt": 1796345546000_i64
                    }
                },
                "rateLimitsByLimitId": {
                    "codex_pro": {
                        "limitId": "codex_pro",
                        "primary": {
                            "usedPercent": 15,
                            "windowDurationMins": 300
                        }
                    },
                    "spark": {
                        "limitId": "spark",
                        "limitName": "GPT-5.3 Spark",
                        "primary": {
                            "usedPercent": 5,
                            "windowDurationMins": 300,
                            "resetsAt": 1735689600.5
                        }
                    },
                    "spark_v2": {
                        "limitName": "GPT 5.3 Spark",
                        "primary": {
                            "usedPercent": 6,
                            "windowDurationMins": 300
                        }
                    }
                }
            }
        });

        let parsed = parse_rpc_response(&sample).expect("parse should succeed");
        assert_eq!(parsed.windows.len(), 4);
        assert_eq!(parsed.windows[0].period_type, "primary_300m");
        assert_eq!(
            parsed.windows[0].resets_at.as_deref(),
            Some("2025-01-01T00:00:00Z")
        );
        assert_eq!(parsed.windows[1].period_type, "secondary_10080m");
        assert_eq!(parsed.windows[1].resets_at, None);
        assert_eq!(parsed.windows[2].period_type, "gpt_5_3_spark_primary_300m");
        assert_eq!(parsed.windows[2].label, "GPT-5.3 Spark - 5-hour");
        assert_eq!(
            parsed.windows[3].period_type,
            "gpt_5_3_spark_primary_300m_2"
        );
        assert_eq!(parsed.windows[2].resets_at, None);
    }

    #[test]
    fn blank_limit_name_falls_back_to_the_limit_id() {
        let window = json!({"usedPercent": 1, "windowDurationMins": 300});
        let sample = json!({"result": {"rateLimits": {}, "rateLimitsByLimitId": {
            "spark": {"limitName": " ", "primary": window},
        }}});
        let parsed = parse_rpc_response(&sample).expect("parse should succeed");
        assert_eq!(parsed.windows[0].label, "spark - 5-hour");
        assert_eq!(parsed.windows[0].period_type, "spark_primary_300m");
    }

    #[test]
    fn covers_codex_error_envelopes_and_snake_case_fields() {
        let rpc_err = json!({"id": 2, "error": {"code": -1, "message": "denied"}});
        assert_eq!(parse_rpc_response(&rpc_err).unwrap_err().exit_code(), 254);

        let empty = json!({"id": 2, "result": {"rateLimits": {}}});
        assert_eq!(parse_rpc_response(&empty).unwrap_err().exit_code(), 254);

        let snake = json!({
            "id": 2,
            "result": {
                "rateLimits": {
                    "primary": {
                        "used_percent": 33.5,
                        "window_minutes": 1440,
                        "resets_at": 1735689600
                    }
                }
            }
        });
        let parsed = parse_rpc_response(&snake).expect("snake_case codex fields");
        assert_eq!(parsed.windows[0].label, "Daily");
        assert_eq!(parsed.windows[0].used_percent, 33.5);
    }
}
