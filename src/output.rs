use clap::ValueEnum;
use serde_json::{Map, Value};
use unicode_width::UnicodeWidthStr;

use crate::error::{Result, other};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    Json,
    Prometheus,
    Text,
    Table,
}

pub struct Response {
    pub value: Value,
    pub exit_code: i32,
}

impl Response {
    pub fn success(value: Value) -> Self {
        Self {
            value,
            exit_code: 0,
        }
    }
}

pub fn render(title: &str, response: Response, format: OutputFormat) -> Result<String> {
    let value = response.value;
    Ok(match format {
        OutputFormat::Prometheus => prometheus(&value),
        OutputFormat::Json => {
            let mut out =
                serde_json::to_string_pretty(&value).map_err(|error| other(error.to_string()))?;
            out.push('\n');
            out
        }
        OutputFormat::Text => {
            let mut out = String::new();
            text(&with_fixed_columns(value), None, &mut out);
            out
        }
        OutputFormat::Table => {
            let mut out = String::new();
            table(title, &value, &mut out);
            out
        }
    })
}

const REPORT_COLUMNS: [&str; 5] = ["Provider", "Binary", "BinaryPath", "ObservedAt", "Plan"];
const RESULT_COLUMNS: [&str; 6] = [
    "Provider",
    "Binary",
    "BinaryPath",
    "Status",
    "Plan",
    "Error",
];
const WINDOW_COLUMNS: [&str; 6] = [
    "PeriodType",
    "Label",
    "UsedPercent",
    "RemainingPercent",
    "PeriodStart",
    "ResetsAt",
];

/// Puts `columns` first, in order, with `null` for each absent one.
fn fill_columns(value: Value, columns: &[&str]) -> Value {
    let Value::Object(mut map) = value else {
        return value;
    };
    let mut out = Map::with_capacity(map.len().max(columns.len()));
    for &column in columns {
        out.insert(
            column.to_string(),
            map.get_mut(column).map(Value::take).unwrap_or_default(),
        );
    }
    for (key, value) in map {
        out.entry(key).or_insert(value);
    }
    Value::Object(out)
}

fn fill_rows(report: &mut Value, key: &str, fill: impl Fn(Value) -> Value) -> bool {
    let Some(Value::Array(rows)) = report.get_mut(key) else {
        return false;
    };
    for row in rows {
        *row = fill(row.take());
    }
    true
}

fn fill_windows(report: &mut Value) -> bool {
    fill_rows(report, "Windows", |window| {
        fill_columns(window, &WINDOW_COLUMNS)
    })
}

/// Gives every row of a usage report the same columns, so that text output can be read by
/// field position. `Raw` payloads stay as they are.
fn with_fixed_columns(mut value: Value) -> Value {
    if fill_windows(&mut value) {
        return fill_columns(value, &REPORT_COLUMNS);
    }
    fill_rows(&mut value, "Results", |mut result| {
        fill_windows(&mut result);
        fill_columns(result, &RESULT_COLUMNS)
    });
    value
}

fn scalar(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(string) => string.clone(),
        other => other.to_string(),
    }
}

fn is_scalar(value: &Value) -> bool {
    !matches!(value, Value::Array(_) | Value::Object(_))
}

fn is_non_empty_scalar_array(value: &Value) -> bool {
    matches!(value, Value::Array(items) if !items.is_empty() && items.iter().all(is_scalar))
}

fn escape_control_char(ch: char, out: &mut String) {
    use std::fmt::Write;
    let _ = write!(out, "\\u{{{:02x}}}", ch as u32);
}

fn sanitize_control_chars(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_control() {
            escape_control_char(ch, &mut out);
        } else {
            out.push(ch);
        }
    }
    out
}

fn sanitize_inline(input: &str) -> String {
    let normalized = input.replace("\r\n", " ");
    let mut out = String::with_capacity(normalized.len());
    for ch in normalized.chars() {
        match ch {
            '\t' | '\n' => out.push(' '),
            c if c.is_control() => escape_control_char(c, &mut out),
            c => out.push(c),
        }
    }
    out
}

fn line(label: Option<&str>, values: Vec<String>, out: &mut String) {
    let mut fields = Vec::new();
    if let Some(label) = label {
        fields.push(sanitize_inline(&label.to_uppercase()));
    }
    fields.extend(values.into_iter().map(|v| sanitize_inline(&v)));
    out.push_str(&fields.join("\t"));
    out.push('\n');
}

fn text(value: &Value, label: Option<&str>, out: &mut String) {
    match value {
        Value::Object(map) => {
            let scalars: Vec<String> = map
                .values()
                .filter(|value| is_scalar(value))
                .map(scalar)
                .collect();
            if !scalars.is_empty() {
                line(label, scalars, out);
            }
            for (key, value) in map.iter().filter(|(_, value)| !is_scalar(value)) {
                text(value, Some(key), out);
            }
        }
        Value::Array(items) if items.iter().all(is_scalar) => {
            if !items.is_empty() {
                line(label, items.iter().map(scalar).collect(), out);
            }
        }
        Value::Array(items) => {
            for item in items {
                text(item, label, out);
            }
        }
        value => line(label, vec![scalar(value)], out),
    }
}

fn cell_lines(value: &Value) -> Vec<String> {
    let rendered = match value {
        Value::Array(items) => items.iter().map(scalar).collect::<Vec<_>>().join("\n"),
        value => scalar(value),
    };
    let rendered = rendered.replace("\r\n", "\n").replace('\t', "    ");
    let lines: Vec<String> = rendered.lines().map(sanitize_control_chars).collect();
    if lines.is_empty() {
        vec![String::new()]
    } else {
        lines
    }
}

fn pad(value: &str, width: usize) -> String {
    format!("{value}{}", " ".repeat(width.saturating_sub(value.width())))
}

fn table(title: &str, value: &Value, out: &mut String) {
    let title = sanitize_inline(title);
    let title = title.as_str();
    match value {
        Value::Object(map) => {
            let rows: Vec<(String, Vec<String>)> = map
                .iter()
                .filter(|(_, value)| is_scalar(value) || is_non_empty_scalar_array(value))
                .map(|(key, value)| (sanitize_inline(key), cell_lines(value)))
                .collect();
            let key_width = rows.iter().map(|(key, _)| key.width()).max().unwrap_or(0);
            let value_width = rows
                .iter()
                .flat_map(|(_, lines)| lines.iter().map(|line| line.width()))
                .max()
                .unwrap_or(0);
            let inner = if rows.is_empty() {
                title.width() + 2
            } else {
                (key_width + value_width + 5).max(title.width() + 2)
            };
            out.push_str(&format!("{}\n", "-".repeat(inner + 2)));
            let left = (inner - title.width()) / 2;
            out.push_str(&format!(
                "|{}{}{}|\n",
                " ".repeat(left),
                title,
                " ".repeat(inner - title.width() - left)
            ));
            if rows.is_empty() {
                out.push_str(&format!("+{}+\n", "-".repeat(inner)));
            } else {
                let value_width = inner - key_width - 5;
                let border = format!(
                    "+{}+{}+\n",
                    "-".repeat(key_width + 2),
                    "-".repeat(value_width + 2)
                );
                out.push_str(&border);
                for (key, lines) in &rows {
                    for (index, line) in lines.iter().enumerate() {
                        let key = if index == 0 { key.as_str() } else { "" };
                        out.push_str(&format!(
                            "| {} | {} |\n",
                            pad(key, key_width),
                            pad(line, value_width)
                        ));
                    }
                }
                out.push_str(&border);
            }
            for (key, value) in map.iter().filter(|(_, value)| match value {
                Value::Object(_) => true,
                Value::Array(_) => !is_non_empty_scalar_array(value),
                _ => false,
            }) {
                table(key, value, out);
            }
        }
        Value::Array(items) if !is_non_empty_scalar_array(value) => {
            for item in items {
                table(title, item, out);
            }
        }
        value => {
            let lines = cell_lines(value);
            let width = lines
                .iter()
                .map(|line| line.width())
                .max()
                .unwrap_or(0)
                .max(title.width());
            out.push_str(&format!("{}\n", "-".repeat(width + 4)));
            out.push_str(&format!("| {} |\n", pad(title, width)));
            out.push_str(&format!("+{}+\n", "-".repeat(width + 2)));
            for line in lines {
                out.push_str(&format!("| {} |\n", pad(&line, width)));
            }
            out.push_str(&format!("+{}+\n", "-".repeat(width + 2)));
        }
    }
}

pub fn windows(report: &Value) -> impl Iterator<Item = (&Value, &Value)> {
    let rows = |key: &str| report[key].as_array().into_iter().flatten();
    std::iter::once(report)
        .chain(rows("Results"))
        .flat_map(|row| {
            row["Windows"]
                .as_array()
                .into_iter()
                .flatten()
                .map(move |window| (row, window))
        })
        .chain(rows("Forecasts").map(|row| (row, row)))
}

fn prometheus(report: &Value) -> String {
    use std::collections::BTreeMap;
    use std::fmt::Write;

    fn escape(value: &Value) -> String {
        value
            .as_str()
            .unwrap_or_default()
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
    }

    let mut samples = BTreeMap::new();
    for (row, window) in windows(report) {
        let labels = format!(
            "provider=\"{}\",binary=\"{}\",period_type=\"{}\"",
            escape(&row["Provider"]),
            escape(&row["Binary"]),
            escape(&window["PeriodType"])
        );
        samples.insert(labels, window);
    }
    let mut out = String::new();
    for (field, name) in [
        ("UsedPercent", "used_percent"),
        ("BurnPercentPerHour", "burn_percent_per_hour"),
        ("SecondsToExhaustion", "seconds_to_exhaustion"),
        ("SecondsToReset", "seconds_to_reset"),
        ("ExhaustsBeforeReset", "exhausts_before_reset"),
        ("SafePercentPerHour", "safe_percent_per_hour"),
    ] {
        let mut header = false;
        for (labels, window) in &samples {
            if let Some(value) = window[field]
                .as_f64()
                .or_else(|| window[field].as_bool().map(f64::from))
            {
                if !header {
                    writeln!(out, "# TYPE llm_quota_{name} gauge").unwrap();
                    header = true;
                }
                writeln!(out, "llm_quota_{name}{{{labels}}} {value}").unwrap();
            }
        }
    }
    out.push_str("# EOF\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn text_puts_scalars_on_one_line_and_lists_under_their_key() {
        let value = json!({
            "Provider": "codex",
            "Strict": false,
            "Windows": [{"PeriodType": "five_hour", "UsedPercent": 22}],
            "Profiles": ["codex.work", "codex.personal"],
        });
        let mut out = String::new();
        text(&value, None, &mut out);
        assert_eq!(
            out,
            "codex\tFalse\nWINDOWS\tfive_hour\t22\nPROFILES\tcodex.work\tcodex.personal\n"
        );
    }

    #[test]
    fn text_reports_have_fixed_columns_while_json_omits_absent_fields() {
        let batch = json!({
            "ObservedAt": "2026-12-01T00:00:00Z",
            "Results": [
                {
                    "Provider": "codex", "Binary": "codex", "BinaryPath": "/bin/codex",
                    "Status": "ok", "Plan": "pro",
                    "Windows": [
                        {"PeriodType": "a", "Label": "A", "UsedPercent": 1.0, "RemainingPercent": 99.0},
                        {"PeriodType": "b", "Label": "B", "UsedPercent": 2.0, "RemainingPercent": 98.0,
                         "PeriodStart": "S", "ResetsAt": "R"},
                    ],
                    "Raw": {"Windows": [{"x": 1}]},
                },
                {"Provider": "grok", "Binary": "grok", "Status": "error", "Error": "gone"},
            ],
        });
        let show = |value: &Value, format| {
            render("T", Response::success(value.clone()), format).expect("render")
        };
        assert_eq!(
            show(&batch, OutputFormat::Text),
            "2026-12-01T00:00:00Z\n\
             RESULTS\tcodex\tcodex\t/bin/codex\tok\tpro\tNone\n\
             WINDOWS\ta\tA\t1.0\t99.0\tNone\tNone\n\
             WINDOWS\tb\tB\t2.0\t98.0\tS\tR\n\
             WINDOWS\t1\n\
             RESULTS\tgrok\tgrok\tNone\terror\tNone\tgone\n"
        );
        let round_trip: Value = serde_json::from_str(&show(&batch, OutputFormat::Json)).unwrap();
        assert_eq!(round_trip, batch);

        let single = json!({
            "Provider": "agy", "Binary": "agy", "BinaryPath": "/bin/agy",
            "ObservedAt": "2026-12-01T00:00:00Z", "Windows": [],
        });
        assert_eq!(
            show(&single, OutputFormat::Text),
            "agy\tagy\t/bin/agy\t2026-12-01T00:00:00Z\tNone\n"
        );
    }

    #[test]
    fn table_aligns_wide_characters() {
        let mut out = String::new();
        table(
            "GetClaudeUsage",
            &json!({"Label": "\u{9031}\u{6b21}\nWeekly"}),
            &mut out,
        );
        let widths: Vec<usize> = out.lines().map(UnicodeWidthStr::width).collect();
        assert!(widths.windows(2).all(|pair| pair[0] == pair[1]), "{out}");
    }

    fn assert_closed_table_boxes(rendered: &str) {
        assert!(!rendered.is_empty());
        let mut lines = rendered.lines().peekable();
        while let Some(top) = lines.next() {
            assert!(
                top.chars().all(|c| c == '-'),
                "expected box top border, got: {top}\nfull:\n{rendered}"
            );
            let box_width = top.width();
            let title_line = lines.next().expect("box must have title line");
            assert_eq!(title_line.width(), box_width, "{rendered}");
            assert!(title_line.starts_with('|') && title_line.ends_with('|'));

            let mut closed = false;
            while let Some(&next) = lines.peek() {
                if next.chars().all(|c| c == '-') {
                    break;
                }
                let line = lines.next().unwrap();
                assert_eq!(line.width(), box_width, "{rendered}");
                assert!(
                    !line.chars().any(char::is_control),
                    "control character leaked: {line:?}"
                );
                if line.starts_with('+') && line.ends_with('+') {
                    closed = true;
                }
            }
            assert!(closed, "unclosed box in:\n{rendered}");
        }
    }

    #[test]
    fn table_closes_empty_arrays_empty_objects_and_scalarless_containers() {
        for sample in [
            json!({"Binaries": []}),
            json!({"Binaries": [{"Provider": "codex", "Name": "codex", "Path": "/usr/bin/codex"}]}),
            json!({"ObservedAt": "2026-12-01T00:00:00Z", "Results": []}),
            json!({"Raw": {}}),
        ] {
            let rendered = render(
                "ListBinaries",
                Response::success(sample),
                OutputFormat::Table,
            )
            .unwrap();
            assert_closed_table_boxes(&rendered);
            assert!(!rendered.contains("| Binaries |"));
            assert!(!rendered.contains("| Results    |"));
        }
    }

    #[test]
    fn text_and_table_sanitize_terminal_control_sequences_and_delimiters() {
        let payload = json!({
            "Provider": "codex",
            "Plan": "\x1b[31mpro\x1b]52;c;ZWNobw==\x07\rspoof\u{009b}2J",
            "Note": "col1\tcol2\nline2\r\nline3",
        });

        let text_out = render(
            "GetCodexUsage",
            Response::success(payload.clone()),
            OutputFormat::Text,
        )
        .unwrap();
        let text_lines: Vec<&str> = text_out.lines().collect();
        assert_eq!(text_lines.len(), 1, "{text_out:?}");
        let fields: Vec<&str> = text_lines[0].split('\t').collect();
        assert_eq!(fields.len(), 3, "{text_out:?}");
        for field in fields {
            assert!(!field.chars().any(char::is_control), "{field:?}");
        }
        assert!(!text_out.contains('\x1b'));

        let table_out = render(
            "GetCodexUsage",
            Response::success(payload),
            OutputFormat::Table,
        )
        .unwrap();
        assert_closed_table_boxes(&table_out);
        assert!(!table_out.contains('\x1b'));
    }
}
