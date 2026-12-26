use std::collections::{BTreeMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::{Error, Result, other};
use crate::output::windows;
use crate::time::unix_seconds;

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct Snapshot {
    observed_at: String,
    provider: String,
    binary: String,
    period_type: String,
    used_percent: f64,
    period_start: Option<String>,
    resets_at: Option<String>,
}

fn io_error(error: io::Error) -> Error {
    other(format!("history I/O error: {error}"))
}

fn ends_mid_line(path: &Path) -> io::Result<bool> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::End(-1))?;
    let mut last = [0];
    file.read_exact(&mut last)?;
    Ok(last != *b"\n")
}

pub fn append(path: &Path, report: &Value) -> Result<()> {
    let mut bytes = Vec::new();
    for (row, window) in windows(report) {
        // Only persist normalized fields, even when --include-raw is enabled.
        let snapshot = json!({
            "ObservedAt": report["ObservedAt"],
            "Provider": row["Provider"],
            "Binary": row["Binary"],
            "PeriodType": window["PeriodType"],
            "UsedPercent": window["UsedPercent"],
            "PeriodStart": window["PeriodStart"],
            "ResetsAt": window["ResetsAt"],
        });
        serde_json::to_writer(&mut bytes, &snapshot).map_err(|e| other(e.to_string()))?;
        bytes.push(b'\n');
    }
    if bytes.is_empty() {
        return Ok(());
    }
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path).map_err(io_error)?;
    // A ledger that cannot be probed (empty, write-only or not seekable) is appended to as is.
    let is_file = file.metadata().is_ok_and(|metadata| metadata.is_file());
    if is_file && ends_mid_line(path).unwrap_or(false) {
        bytes.insert(0, b'\n');
    }
    file.write_all(&bytes).map_err(io_error)
}

#[derive(Default)]
struct Series {
    points: VecDeque<(i64, f64)>,
    latest: Option<Snapshot>,
}

impl Series {
    fn add(&mut self, at: i64, sample: Snapshot, horizon: i64) {
        if let Some(&(last, used)) = self.points.back() {
            if at < last {
                return;
            }
            let previous = self.latest.as_ref().unwrap();
            if sample.used_percent < used
                || previous.resets_at != sample.resets_at
                || previous.period_start != sample.period_start
                || previous
                    .resets_at
                    .as_deref()
                    .and_then(unix_seconds)
                    .is_some_and(|reset| last < reset && reset <= at)
            {
                self.points.clear();
            } else if at == last {
                self.points.pop_back();
            }
        }
        while self.points.front().is_some_and(|(t, _)| *t < at - horizon) {
            self.points.pop_front();
        }
        self.points.push_back((at, sample.used_percent));
        self.latest = Some(sample);
    }

    fn projection(self) -> Value {
        let sample = self.latest.unwrap();
        let (start, initial) = self.points[0];
        let (end, used) = *self.points.back().unwrap();
        let remaining = 100.0 - used;
        let rate = (end > start).then(|| (used - initial) * 3600.0 / (end - start) as f64);
        let exhaustion = if remaining == 0.0 {
            Some(0.0)
        } else {
            rate.filter(|r| *r > 0.0).map(|r| remaining * 3600.0 / r)
        };
        let reset = sample
            .resets_at
            .as_deref()
            .and_then(unix_seconds)
            .filter(|t| *t > end)
            .map(|t| t - end);
        let before = reset.and_then(|seconds| match exhaustion {
            Some(eta) => Some(eta < seconds as f64),
            None => rate.map(|_| false),
        });
        json!({
            "Provider": sample.provider, "Binary": sample.binary, "PeriodType": sample.period_type,
            "ObservedAt": sample.observed_at, "UsedPercent": used, "ResetsAt": sample.resets_at,
            "BurnPercentPerHour": rate, "SecondsToExhaustion": exhaustion,
            "SecondsToReset": reset, "ExhaustsBeforeReset": before,
            "SafePercentPerHour": reset.map(|s| remaining * 3600.0 / s as f64),
        })
    }
}

pub fn forecast(path: &Path, window_hours: u32) -> Result<Value> {
    let reader = BufReader::new(File::open(path).map_err(io_error)?);
    let mut series = BTreeMap::new();
    for (index, line) in reader.lines().enumerate() {
        let line = line.map_err(io_error)?;
        let invalid = || other(format!("invalid history record at line {}", index + 1));
        let sample: Snapshot = serde_json::from_str(&line).map_err(|_| invalid())?;
        let at = unix_seconds(&sample.observed_at).ok_or_else(invalid)?;
        if !(0.0..=100.0).contains(&sample.used_percent)
            || [&sample.period_start, &sample.resets_at]
                .into_iter()
                .flatten()
                .any(|s| unix_seconds(s).is_none())
        {
            return Err(invalid());
        }
        let key = (
            sample.provider.clone(),
            sample.binary.clone(),
            sample.period_type.clone(),
        );
        series.entry(key).or_insert_with(Series::default).add(
            at,
            sample,
            i64::from(window_hours) * 3600,
        );
    }
    let forecasts: Vec<_> = series.into_values().map(Series::projection).collect();
    Ok(json!({"WindowHours": window_hours, "Forecasts": forecasts}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timeline(points: &[(u8, f64, Option<u8>)], hours: i64) -> Value {
        let stamp = |hour| format!("2026-01-01T{hour:02}:00:00Z");
        let mut series = Series::default();
        for &(hour, used, reset) in points {
            series.add(
                unix_seconds(&stamp(hour)).unwrap(),
                Snapshot {
                    observed_at: stamp(hour),
                    provider: "codex".into(),
                    binary: "codex.work".into(),
                    period_type: "daily".into(),
                    used_percent: used,
                    period_start: None,
                    resets_at: reset.map(stamp),
                },
                hours * 3600,
            );
        }
        series.projection()
    }

    #[test]
    fn rolling_rate_includes_boundary_and_compares_with_reset() {
        let result = timeline(&[(0, 0., Some(8)), (2, 30., Some(8)), (4, 70., Some(8))], 2);
        assert_eq!(result["BurnPercentPerHour"], 20.);
        assert_eq!(result["SecondsToExhaustion"], 5400.);
        assert_eq!(result["SecondsToReset"], 14400);
        assert_eq!(result["SafePercentPerHour"], 7.5);
        assert_eq!(result["ExhaustsBeforeReset"], true);

        let at_reset = timeline(&[(1, 50., Some(6)), (2, 60., Some(6))], 24);
        assert_eq!(at_reset["ExhaustsBeforeReset"], false);
    }

    #[test]
    fn separates_rollovers_even_when_usage_increases() {
        for points in [
            [(0, 10., Some(1)), (1, 30., Some(2))],
            [(0, 10., Some(1)), (1, 30., Some(1))],
            [(0, 80., None), (1, 20., None)],
            [(0, 10., None), (3, 20., None)],
            [(1, 10., None), (1, 20., None)],
        ] {
            let result = timeline(&points, 2);
            assert!(result["BurnPercentPerHour"].is_null());
            assert!(result["SecondsToExhaustion"].is_null());
            assert!(result["ExhaustsBeforeReset"].is_null());
        }
        let result = timeline(
            &[(0, 90., Some(1)), (1, 5., Some(6)), (2, 15., Some(6))],
            24,
        );
        assert_eq!(result["BurnPercentPerHour"], 10.);
        assert_eq!(result["ExhaustsBeforeReset"], false);
    }

    #[test]
    fn idle_exhausted_and_unknown_reset() {
        let idle = timeline(&[(0, 20., Some(5)), (1, 20., Some(5))], 24);
        assert_eq!(idle["BurnPercentPerHour"], 0.);
        assert!(idle["SecondsToExhaustion"].is_null());
        assert_eq!(idle["ExhaustsBeforeReset"], false);
        assert_eq!(idle["SafePercentPerHour"], 20.);
        let full = timeline(&[(1, 100., Some(5))], 24);
        assert_eq!(full["SecondsToExhaustion"], 0.);
        assert_eq!(full["ExhaustsBeforeReset"], true);
        assert_eq!(full["SafePercentPerHour"], 0.);
        let unknown = timeline(&[(0, 10., None), (1, 20., None)], 24);
        assert_eq!(unknown["SecondsToExhaustion"], 28800.);
        assert!(unknown["SafePercentPerHour"].is_null());
        assert!(unknown["SecondsToReset"].is_null());
    }
}
