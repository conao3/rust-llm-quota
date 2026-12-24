pub mod antigravity;
pub mod claude;
pub mod codex;
pub mod grok;

use std::fmt;
use std::path::Path;
use std::time::Duration;

use clap::ValueEnum;
use serde::Serialize;
use serde_json::Value;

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
        raw: include_raw.then_some(fetched.raw),
    })
}

/// Lowercases ASCII alphanumerics and joins the runs between other characters with `_`.
pub fn slugify(value: &str) -> String {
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

pub fn slug_or_unknown(value: &str) -> String {
    let slug = slugify(value);
    if slug.is_empty() {
        "unknown".to_string()
    } else {
        slug
    }
}

/// Appends `_2`, `_3`, ... when another window already uses `period_type`.
pub fn unique_period_type(windows: &[UsageWindow], period_type: String) -> String {
    let taken = |candidate: &str| windows.iter().any(|w| w.period_type == candidate);
    if !taken(&period_type) {
        return period_type;
    }
    (2..)
        .map(|n| format!("{period_type}_{n}"))
        .find(|candidate| !taken(candidate))
        .expect("a finite window list leaves a free suffix")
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
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::default() })]

        #[test]
        fn round_percent_is_nearest_hundredth_and_idempotent(value in 0.0f64..=100.0) {
            let rounded = round_percent(value);
            prop_assert!((0.0..=100.0).contains(&rounded));
            prop_assert!((rounded - value).abs() <= 0.005 + 1e-9);
            prop_assert_eq!(round_percent(rounded), rounded);
        }

        #[test]
        fn usage_windows_are_bounded_complements(value in -1e6f64..1e6) {
            for window in [
                UsageWindow::from_used("w", "W", value, None, None),
                UsageWindow::from_remaining("w", "W", value, None, None),
            ] {
                prop_assert!((0.0..=100.0).contains(&window.used_percent));
                prop_assert!((0.0..=100.0).contains(&window.remaining_percent));
                prop_assert!((window.used_percent + window.remaining_percent - 100.0).abs() < 1e-9);
            }
        }

        #[test]
        fn slugs_are_lowercase_ascii_words(value in any::<String>()) {
            let slug = slug_or_unknown(&value);
            let is_word = |word: &str| {
                !word.is_empty()
                    && word.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
            };
            prop_assert!(slug.split('_').all(is_word), "{}", slug);
            prop_assert_eq!(slugify(&slug), slug);
        }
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
