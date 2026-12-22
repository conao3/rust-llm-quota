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
