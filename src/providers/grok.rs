use std::path::Path;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::process::Command;

use crate::error::{Result, target};
use crate::process::{check_jsonrpc_early_error, run_json_line_exchange};
use crate::providers::{ProviderFetchResult, UsageWindow, slug_or_unknown};
use crate::time::normalize_rfc3339;

pub async fn fetch(
    binary_path: &Path,
    timeout: Duration,
    debug: bool,
) -> Result<ProviderFetchResult> {
    let mut command = Command::new(binary_path);
    command.args(["agent", "stdio"]);

    let requests = vec![
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {
                    "name": "llm-quota",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })
        .to_string(),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "_x.ai/billing",
            "params": {}
        })
        .to_string(),
    ];

    let label = format!("{} agent stdio", binary_path.display());
    let envelope = run_json_line_exchange(command, &requests, timeout, debug, &label, |value| {
        check_jsonrpc_early_error(value, "grok")?;
        Ok(value.get("id").and_then(Value::as_i64) == Some(2)
            && (value.get("result").is_some() || value.get("error").is_some()))
    })
    .await?;

    parse_billing_response(&envelope)
}

pub fn parse_billing_response(envelope: &Value) -> Result<ProviderFetchResult> {
    if envelope.get("error").is_some_and(|value| !value.is_null()) {
        return Err(target("grok CLI rejected _x.ai/billing"));
    }

    let result = envelope
        .get("result")
        .ok_or_else(|| target("grok CLI response missing result"))?;

    let plan = result
        .get("subscription_tier")
        .and_then(Value::as_str)
        .map(str::to_string);

    let config = result
        .get("config")
        .and_then(Value::as_object)
        .ok_or_else(|| target("grok CLI billing response missing config"))?;

    let used_percent = config
        .get("creditUsagePercent")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| target("grok CLI billing response missing creditUsagePercent"))?;

    let period = config
        .get("currentPeriod")
        .and_then(Value::as_object)
        .ok_or_else(|| target("grok CLI billing response missing currentPeriod"))?;

    let period_type = period
        .get("type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| target("grok CLI billing response missing currentPeriod.type"))?;

    let period_start = period
        .get("start")
        .and_then(Value::as_str)
        .and_then(normalize_rfc3339);
    let period_end = period
        .get("end")
        .and_then(Value::as_str)
        .and_then(normalize_rfc3339);

    let label = match period_type {
        "USAGE_PERIOD_TYPE_WEEKLY" => "Weekly",
        _ => "Current period",
    };

    let windows = vec![UsageWindow::from_used(
        slug_or_unknown(
            period_type
                .strip_prefix("USAGE_PERIOD_TYPE_")
                .unwrap_or(period_type),
        ),
        label.to_string(),
        used_percent,
        period_start,
        period_end,
    )];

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
    fn parses_grok_billing_response() {
        let sample = json!({
            "id": 2,
            "result": {
                "subscription_tier": "SuperGrok Heavy",
                "config": {
                    "creditUsagePercent": 42.5,
                    "currentPeriod": {
                        "type": "USAGE_PERIOD_TYPE_WEEKLY",
                        "start": "2026-11-25T00:00:00.123456Z",
                        "end": "2026-12-02T00:00:00Z"
                    }
                }
            }
        });

        let parsed = parse_billing_response(&sample).expect("parse should succeed");
        assert_eq!(parsed.plan.as_deref(), Some("SuperGrok Heavy"));
        assert_eq!(parsed.windows.len(), 1);
        assert_eq!(parsed.windows[0].period_type, "weekly");
        assert_eq!(parsed.windows[0].label, "Weekly");
        assert_eq!(parsed.windows[0].used_percent, 42.5);
        assert_eq!(parsed.windows[0].remaining_percent, 57.5);
        assert_eq!(
            parsed.windows[0].period_start.as_deref(),
            Some("2026-11-25T00:00:00Z")
        );
        assert_eq!(
            parsed.windows[0].resets_at.as_deref(),
            Some("2026-12-02T00:00:00Z")
        );
    }

    #[test]
    fn covers_grok_non_weekly_label_and_missing_field_errors() {
        for bad in [
            json!({"id": 2, "error": {"code": -1}}),
            json!({"id": 2}),
            json!({"id": 2, "result": {}}),
            json!({"id": 2, "result": {"config": {}}}),
            json!({"id": 2, "result": {"config": {"creditUsagePercent": 10.0}}}),
            json!({"id": 2, "result": {"config": {"creditUsagePercent": 10.0, "currentPeriod": {}}}}),
        ] {
            assert_eq!(parse_billing_response(&bad).unwrap_err().exit_code(), 254);
        }

        let monthly = json!({
            "id": 2,
            "result": {
                "config": {
                    "creditUsagePercent": 12.0,
                    "currentPeriod": { "type": "USAGE_PERIOD_TYPE_MONTHLY", "end": "soon" }
                }
            }
        });
        let parsed = parse_billing_response(&monthly).expect("monthly grok period");
        assert_eq!(parsed.windows[0].period_type, "monthly");
        assert_eq!(parsed.windows[0].label, "Current period");
        assert_eq!(parsed.windows[0].period_start, None);
        assert_eq!(parsed.windows[0].resets_at, None);
    }
}
