use std::ops::Range;
use std::time::{SystemTime, UNIX_EPOCH};

const MIN_FOUR_DIGIT_YEAR_SECS: i64 = -62_167_219_200;
const MAX_FOUR_DIGIT_YEAR_SECS: i64 = 253_402_300_799;

pub fn now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| i64::try_from(duration.as_secs()).unwrap_or(MAX_FOUR_DIGIT_YEAR_SECS))
        .unwrap_or(0);
    unix_seconds_to_iso8601(secs)
}

pub fn checked_unix_seconds_to_iso8601(secs: i64) -> Option<String> {
    if !(MIN_FOUR_DIGIT_YEAR_SECS..=MAX_FOUR_DIGIT_YEAR_SECS).contains(&secs) {
        return None;
    }
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    let (year, month, day) = civil_from_days(days)?;
    Some(format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
    ))
}

pub fn unix_seconds_to_iso8601(secs: i64) -> String {
    if let Some(formatted) = checked_unix_seconds_to_iso8601(secs) {
        return formatted;
    }
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    let (year, month, day) = civil_from_days(days).unwrap_or((9999, 12, 31));
    if year < 0 {
        format!(
            "-{:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z",
            year.unsigned_abs()
        )
    } else {
        format!("+{year:05}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
    }
}

/// Converts an RFC 3339 timestamp with any offset and fraction to `YYYY-MM-DDTHH:MM:SSZ`.
/// Fractional seconds are truncated, and anything that is not RFC 3339 yields `None`.
pub fn normalize_rfc3339(input: &str) -> Option<String> {
    checked_unix_seconds_to_iso8601(unix_seconds(input)?)
}

pub fn unix_seconds(input: &str) -> Option<i64> {
    let bytes = input.trim().as_bytes();
    let number = |range: Range<usize>| -> Option<i64> {
        bytes.get(range)?.iter().try_fold(0i64, |acc, byte| {
            byte.is_ascii_digit()
                .then(|| acc * 10 + i64::from(byte - b'0'))
        })
    };
    let is = |index: usize, expected: &[u8]| bytes.get(index).is_some_and(|b| expected.contains(b));

    let (year, month, day) = (number(0..4)?, number(5..7)?, number(8..10)?);
    let (hour, minute, second) = (number(11..13)?, number(14..16)?, number(17..19)?);
    if !(is(4, b"-") && is(7, b"-") && is(10, b"Tt ") && is(13, b":") && is(16, b":")) {
        return None;
    }
    // RFC 3339 allows second 60 for leap seconds.
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }

    let mut index = 19;
    if is(index, b".") {
        let digits = bytes[index + 1..]
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if digits == 0 {
            return None;
        }
        index += 1 + digits;
    }
    let (offset_secs, end) = if is(index, b"Zz") {
        (0, index + 1)
    } else if is(index, b"+-") && is(index + 3, b":") {
        let hours = number(index + 1..index + 3)?;
        let minutes = number(index + 4..index + 6)?;
        if hours > 23 || minutes > 59 {
            return None;
        }
        let sign = if is(index, b"-") { -1 } else { 1 };
        (sign * (hours * 3_600 + minutes * 60), index + 6)
    } else {
        return None;
    };
    if end != bytes.len() {
        return None;
    }

    let days = days_from_civil(year, month, day)?;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second - offset_secs)
}

/// Inverse of `civil_from_days` for years 0 through 9999; `None` for dates that do not exist.
fn days_from_civil(year: i64, month: i64, day: i64) -> Option<i64> {
    if !(0..=9_999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let (_, actual_month, actual_day) = civil_from_days(days)?;
    (i64::from(actual_month) == month && i64::from(actual_day) == day).then_some(days)
}

fn civil_from_days(days_since_epoch: i64) -> Option<(i64, u32, u32)> {
    let z = days_since_epoch.checked_add(719_468)?;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = era.checked_mul(400)?.checked_add(yoe as i64)?;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y.checked_add(if m <= 2 { 1 } else { 0 })?;
    Some((year, m as u32, d as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::default() })]

        #[test]
        fn civil_date_conversion_round_trips(days in -719_528i64..=2_932_896) {
            let (year, month, day) = civil_from_days(days).expect("in range");
            prop_assert!((0..=9_999).contains(&year));
            prop_assert!((1..=12).contains(&month));
            prop_assert!((1..=days_in_month(year, month)).contains(&day));
            prop_assert_eq!(days_from_civil(year, month.into(), day.into()), Some(days));
        }

        #[test]
        fn normalized_timestamps_are_offset_invariant(
            secs in -62_000_000_000i64..=253_000_000_000,
            offset_minutes in -1_439i64..=1_439,
            fraction in "(\\.[0-9]{1,9})?",
        ) {
            let local = unix_seconds_to_iso8601(secs + offset_minutes * 60);
            let sign = if offset_minutes < 0 { '-' } else { '+' };
            let (hours, minutes) = (offset_minutes.abs() / 60, offset_minutes.abs() % 60);
            let input = format!(
                "{}{fraction}{sign}{hours:02}:{minutes:02}",
                local.trim_end_matches('Z')
            );
            prop_assert_eq!(normalize_rfc3339(&input), Some(unix_seconds_to_iso8601(secs)));
        }

        #[test]
        fn normalization_never_panics_and_is_idempotent(input in "[-0-9TtZz:+. ]{0,30}|\\PC*") {
            if let Some(normalized) = normalize_rfc3339(&input) {
                prop_assert_eq!(normalize_rfc3339(&normalized), Some(normalized.clone()));
            }
        }
    }

    #[test]
    fn normalizes_rfc3339_and_rejects_everything_else() {
        for (input, expected) in [
            ("2026-12-05T20:00:00.383065+00:00", "2026-12-05T20:00:00Z"),
            (" 2026-12-05t20:00:00z ", "2026-12-05T20:00:00Z"),
            ("2024-03-01 00:30:00+01:00", "2024-02-29T23:30:00Z"),
            ("2016-12-31T23:59:60Z", "2017-01-01T00:00:00Z"),
        ] {
            assert_eq!(normalize_rfc3339(input).as_deref(), Some(expected));
        }
        for invalid in [
            "",
            "tomorrow",
            "2026-12-05",
            "2026-12-05T20:00:00",
            "2026-12-05T20:00:00.Z",
            "2026-12-05T20:00:00+0900",
            "2026-12-05T20:00:00Zjunk",
            "2026-12-05T24:00:00Z",
            "2026-02-29T00:00:00Z",
            "2026-13-01T00:00:00Z",
            "0000-01-01T00:00:00+00:01",
            "9999-12-31T23:59:59-00:01",
            "\u{ff12}026-12-05T20:00:00Z",
        ] {
            assert_eq!(normalize_rfc3339(invalid), None, "{invalid:?}");
        }
    }

    #[test]
    fn converts_unix_epoch_and_known_timestamps() {
        assert_eq!(unix_seconds_to_iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(
            unix_seconds_to_iso8601(1_735_689_600),
            "2025-01-01T00:00:00Z"
        );
        assert_eq!(
            unix_seconds_to_iso8601(1_709_164_800),
            "2024-02-29T00:00:00Z"
        );
        assert_eq!(
            checked_unix_seconds_to_iso8601(253_402_300_799).as_deref(),
            Some("9999-12-31T23:59:59Z")
        );
        assert_eq!(checked_unix_seconds_to_iso8601(253_402_300_800), None);
        assert_eq!(civil_from_days(i64::MAX), None);
        assert!(unix_seconds_to_iso8601(-62_167_219_201).starts_with("-0001-"));
        assert_eq!(unix_seconds_to_iso8601(-1), "1969-12-31T23:59:59Z");
        assert_eq!(unix_seconds_to_iso8601(86_399), "1970-01-01T23:59:59Z");
        assert_eq!(unix_seconds_to_iso8601(86_400), "1970-01-02T00:00:00Z");
        assert_eq!(unix_seconds_to_iso8601(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(
            unix_seconds_to_iso8601(-62_167_219_200),
            "0000-01-01T00:00:00Z"
        );
    }

    fn is_leap_year(year: i64) -> bool {
        (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
    }

    fn days_in_month(year: i64, month: u32) -> u32 {
        match month {
            1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
            4 | 6 | 9 | 11 => 30,
            2 if is_leap_year(year) => 29,
            2 => 28,
            _ => unreachable!(),
        }
    }

    #[test]
    fn verifies_all_days_from_1900_through_2400_monotonically() {
        // 1900-01-01 is 25,567 days before 1970-01-01; covers 182,987 days through 2400-12-31.
        let mut day_offset: i64 = -25_567;
        let mut prev = String::new();
        for expected_year in 1900..=2400 {
            for expected_month in 1..=12 {
                let max_day = days_in_month(expected_year, expected_month);
                for expected_day in 1..=max_day {
                    let (y, m, d) = civil_from_days(day_offset).expect("valid civil date");
                    assert_eq!(
                        (y, m, d),
                        (expected_year, expected_month, expected_day),
                        "mismatch at day_offset={day_offset}"
                    );
                    let formatted = unix_seconds_to_iso8601(day_offset * 86_400);
                    if !prev.is_empty() {
                        assert!(formatted > prev, "{formatted} <= {prev}");
                    }
                    prev = formatted;
                    day_offset += 1;
                }
            }
        }
        assert_eq!(day_offset - (-25_567), 182_987);
    }
}
