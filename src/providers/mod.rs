pub mod antigravity;
pub mod claude;
pub mod codex;
pub mod grok;

use std::fmt;
use std::path::Path;
use std::time::Duration;

use clap::ValueEnum;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::error::Result;
use crate::time::now_iso8601;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Provider {
    Antigravity,
    Claude,
    Codex,
    Grok,
}

impl Provider {
    pub const ALL: [Self; 4] = [Self::Antigravity, Self::Claude, Self::Codex, Self::Grok];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Grok => "grok",
        }
    }

    pub fn default_binary_name(self) -> &'static str {
        match self {
            Self::Antigravity => "agy",
            Self::Claude => "claude",
            Self::Codex => "codex",
            Self::Grok => "grok",
        }
    }

    pub fn env_override_var(self) -> &'static str {
        match self {
            Self::Antigravity => "LLM_QUOTA_AGY_BIN",
            Self::Claude => "LLM_QUOTA_CLAUDE_BIN",
            Self::Codex => "LLM_QUOTA_CODEX_BIN",
            Self::Grok => "LLM_QUOTA_GROK_BIN",
        }
    }
}

impl fmt::Display for Provider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "PascalCase")]
pub struct UsageWindow {
    pub period_type: String,
    pub label: String,
    pub used_percent: f64,
    pub remaining_percent: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub period_start: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resets_at: Option<String>,
}

impl UsageWindow {
    pub fn from_used(
        period_type: impl Into<String>,
        label: impl Into<String>,
        used_percent: f64,
        period_start: Option<String>,
        resets_at: Option<String>,
    ) -> Self {
        let used = round_percent(used_percent.clamp(0.0, 100.0));
        let remaining = round_percent((100.0 - used).clamp(0.0, 100.0));
        Self {
            period_type: period_type.into(),
            label: label.into(),
            used_percent: used,
            remaining_percent: remaining,
            period_start,
            resets_at,
        }
    }

    pub fn from_remaining(
        period_type: impl Into<String>,
        label: impl Into<String>,
        remaining_percent: f64,
        period_start: Option<String>,
        resets_at: Option<String>,
    ) -> Self {
        let remaining = round_percent(remaining_percent.clamp(0.0, 100.0));
        let used = round_percent((100.0 - remaining).clamp(0.0, 100.0));
        Self {
            period_type: period_type.into(),
            label: label.into(),
            used_percent: used,
            remaining_percent: remaining,
            period_start,
            resets_at,
        }
    }
}

fn round_percent(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "PascalCase")]
pub struct QuotaReport {
    pub provider: String,
    pub binary: String,
    pub binary_path: String,
    pub observed_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
    pub windows: Vec<UsageWindow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<Value>,
}

#[derive(Debug)]
pub struct ProviderFetchResult {
    pub plan: Option<String>,
    pub windows: Vec<UsageWindow>,
    pub raw: Value,
}

pub async fn fetch_quota(
    provider: Provider,
    binary_name: &str,
    binary_path: &Path,
    timeout: Duration,
    debug: bool,
    include_raw: bool,
) -> Result<QuotaReport> {
    let fetched = match provider {
        Provider::Antigravity => antigravity::fetch(binary_path, timeout, debug).await?,
        Provider::Claude => claude::fetch(binary_path, timeout, debug).await?,
        Provider::Codex => codex::fetch(binary_path, timeout, debug).await?,
        Provider::Grok => grok::fetch(binary_path, timeout, debug).await?,
    };
    Ok(QuotaReport {
        provider: provider.as_str().to_string(),
        binary: binary_name.to_string(),
        binary_path: binary_path.display().to_string(),
        observed_at: now_iso8601(),
        plan: fetched.plan,
        windows: fetched.windows,
        raw: include_raw.then(|| pascal_case_json(fetched.raw)),
    })
}

pub fn pascal_case_key(key: &str) -> String {
    let mut out = String::with_capacity(key.len());
    let mut capitalize_next = true;
    for ch in key.chars() {
        if ch == '_' || ch == '-' || ch == ' ' {
            capitalize_next = true;
        } else if capitalize_next {
            out.extend(ch.to_uppercase());
            capitalize_next = false;
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn pascal_case_json(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (key, val) in map {
                out.insert(pascal_case_key(&key), pascal_case_json(val));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.into_iter().map(pascal_case_json).collect()),
        other => other,
    }
}

pub fn window_duration_label(window_minutes: i64) -> Option<String> {
    if window_minutes <= 0 {
        return None;
    }
    let label = match window_minutes {
        300 => "5-hour".to_string(),
        1_440 => "Daily".to_string(),
        10_080 => "Weekly".to_string(),
        43_200 => "Monthly".to_string(),
        m if m < 60 => format!("{m}-minute"),
        m if m < 1_440 => format!("{}-hour", (m + 30) / 60),
        m => format!("{}-day", m / 1_440 + i64::from(m % 1_440 >= 720)),
    };
    Some(label)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn converts_json_keys_to_pascal_case() {
        let value = json!({
            "rate_limit": {
                "primary_window": { "usedPercent": 22 }
            }
        });
        assert_eq!(
            pascal_case_json(value),
            json!({
                "RateLimit": {
                    "PrimaryWindow": { "UsedPercent": 22 }
                }
            })
        );
    }

    #[test]
    fn usage_window_preserves_complement_sum_and_clamping() {
        for step in -200..=1_200 {
            let sample = (step as f64) * 0.1 + 0.005;
            let from_used = UsageWindow::from_used("w", "W", sample, None, None);
            assert!((0.0..=100.0).contains(&from_used.used_percent));
            assert!((0.0..=100.0).contains(&from_used.remaining_percent));
            assert_eq!(
                from_used.used_percent + from_used.remaining_percent,
                100.0,
                "from_used sample={sample}"
            );

            let from_rem = UsageWindow::from_remaining("w", "W", sample, None, None);
            assert!((0.0..=100.0).contains(&from_rem.used_percent));
            assert!((0.0..=100.0).contains(&from_rem.remaining_percent));
            assert_eq!(
                from_rem.used_percent + from_rem.remaining_percent,
                100.0,
                "from_remaining sample={sample}"
            );
        }
    }

    #[test]
    fn window_duration_label_covers_all_branches() {
        assert_eq!(window_duration_label(-5), None);
        assert_eq!(window_duration_label(0), None);
        assert_eq!(window_duration_label(15).as_deref(), Some("15-minute"));
        assert_eq!(window_duration_label(300).as_deref(), Some("5-hour"));
        assert_eq!(window_duration_label(90).as_deref(), Some("2-hour"));
        assert_eq!(window_duration_label(1_440).as_deref(), Some("Daily"));
        assert_eq!(window_duration_label(10_080).as_deref(), Some("Weekly"));
        assert_eq!(window_duration_label(43_200).as_deref(), Some("Monthly"));
        assert_eq!(window_duration_label(2_159).as_deref(), Some("1-day"));
        assert_eq!(window_duration_label(2_160).as_deref(), Some("2-day"));
    }
}
