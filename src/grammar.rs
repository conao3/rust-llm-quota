use std::ffi::OsString;
use std::fs::File;
use std::io::{self, Read};

use clap::{Arg, Command, builder::ValueRange};

use crate::error::{Result, parameter};

const MAX_PARAMFILE_BYTES: usize = 64 * 1024;

fn strip_single_trailing_newline(mut content: String) -> String {
    if content.ends_with("\r\n") {
        content.truncate(content.len() - 2);
    } else if content.ends_with('\n') {
        content.truncate(content.len() - 1);
    }
    content
}

fn read_bounded_param(reader: &mut impl Read, value: &str) -> Result<String> {
    let mut bytes = Vec::new();
    reader
        .take((MAX_PARAMFILE_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            parameter(format!(
                "Error parsing parameter: Unable to load paramfile {value}: {error}"
            ))
        })?;
    if bytes.len() > MAX_PARAMFILE_BYTES {
        return Err(parameter(format!(
            "Error parsing parameter: Paramfile {value} exceeded {MAX_PARAMFILE_BYTES} bytes"
        )));
    }
    let content = String::from_utf8(bytes).map_err(|error| {
        parameter(format!(
            "Error parsing parameter: Unable to load paramfile {value}: {error}"
        ))
    })?;
    Ok(strip_single_trailing_newline(content))
}

fn expand_file_value(
    token: &str,
    stdin_consumed: &mut bool,
    stdin: &mut impl Read,
) -> Result<String> {
    let (prefix, value) = match token.split_once('=') {
        Some((name, value)) if name.starts_with("--") => (format!("{name}="), value),
        _ => (String::new(), token),
    };
    match value.strip_prefix("file://") {
        Some("/dev/stdin") => {
            if *stdin_consumed {
                return Err(parameter(
                    "Error parsing parameter: file:///dev/stdin cannot be used more than once",
                ));
            }
            *stdin_consumed = true;
            let content = read_bounded_param(stdin, value)?;
            Ok(format!("{prefix}{content}"))
        }
        Some(path) => {
            let mut file = File::open(path).map_err(|error| {
                parameter(format!(
                    "Error parsing parameter: Unable to load paramfile {value}: {error}"
                ))
            })?;
            let content = read_bounded_param(&mut file, value)?;
            Ok(format!("{prefix}{content}"))
        }
        None => Ok(token.to_string()),
    }
}

fn find_long<'a>(root: &'a Command, command: &'a Command, name: &str) -> Option<&'a Arg> {
    command
        .get_arguments()
        .chain(root.get_arguments().filter(|arg| arg.is_global_set()))
        .find(|arg| {
            arg.get_long() == Some(name)
                || arg
                    .get_visible_aliases()
                    .is_some_and(|aliases| aliases.contains(&name))
        })
}

fn value_range(arg: &Arg) -> ValueRange {
    arg.get_num_args().unwrap_or_else(|| {
        if arg.get_action().takes_values() {
            ValueRange::SINGLE
        } else {
            ValueRange::EMPTY
        }
    })
}

/// Expands `file://` values and rewrites a trailing `help` on an operation into `--help`.
pub fn prepare(root: &Command, raw: Vec<OsString>) -> Result<Vec<String>> {
    prepare_with_stdin(root, raw, &mut io::stdin().lock())
}

fn prepare_with_stdin(
    root: &Command,
    raw: Vec<OsString>,
    stdin: &mut impl Read,
) -> Result<Vec<String>> {
    // Each token is paired with whether its text came from a separate `file://` token.
    let mut tokens: Vec<(String, bool)> = Vec::with_capacity(raw.len());
    let mut after_double_dash = false;
    let mut stdin_consumed = false;
    for token in raw {
        let token = token
            .into_string()
            .map_err(|token| parameter(format!("argument is not UTF-8: {token:?}")))?;
        if tokens.is_empty() || after_double_dash {
            tokens.push((token, false));
        } else if token == "--" {
            after_double_dash = true;
            tokens.push((token, false));
        } else {
            let from_file = token.starts_with("file://");
            let expanded = expand_file_value(&token, &mut stdin_consumed, stdin)?;
            tokens.push((expanded, from_file));
        }
    }

    let mut command = root;
    let mut is_operation = false;
    let mut argv = Vec::with_capacity(tokens.len());
    let mut index = 0;
    while let Some((token, _)) = tokens.get(index) {
        index += 1;
        if index > 1 && token == "--" {
            argv.extend(tokens.drain(index - 1..).map(|(token, _)| token));
            break;
        }
        argv.push(token.clone());
        if index == 1 {
            continue;
        }
        if let Some(name) = token.strip_prefix("--") {
            if !name.contains('=')
                && let Some(arg) = find_long(root, command, name)
            {
                let range = value_range(arg);
                let is_leaf_operation = !command.has_subcommands() && is_operation;
                let mut taken = 0;
                let mut attached = false;
                while range.takes_values()
                    && taken < range.max_values()
                    && let Some((value, from_file)) = tokens.get(index)
                    && (*from_file
                        || !(value.starts_with("--")
                            || is_leaf_operation
                                && taken >= range.min_values()
                                && index + 1 == tokens.len()
                                && value == "help"))
                {
                    // clap reads a separate value that starts with `-` as an option, and an
                    // attached value ends the occurrence, so later values repeat the option.
                    if *from_file && value.starts_with('-') {
                        if taken == 0 {
                            argv.pop();
                        }
                        argv.push(format!("{token}={value}"));
                        attached = true;
                    } else {
                        if attached {
                            argv.push(token.clone());
                            attached = false;
                        }
                        argv.push(value.clone());
                    }
                    index += 1;
                    taken += 1;
                }
            }
        } else if !token.starts_with('-') {
            if let Some(subcommand) = command.find_subcommand(token) {
                command = subcommand;
                is_operation = true;
            } else if token == "help"
                && !command.has_subcommands()
                && is_operation
                && index == tokens.len()
                && let Some(last) = argv.last_mut()
            {
                *last = "--help".to_string();
            }
        }
    }
    Ok(argv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    use std::io::Cursor;

    fn run_prepare(args: &[&str], stdin_data: &[u8]) -> Result<Vec<String>> {
        let root = crate::Cli::command();
        let raw = args.iter().map(OsString::from).collect();
        let mut cursor = Cursor::new(stdin_data);
        prepare_with_stdin(&root, raw, &mut cursor)
    }

    #[test]
    fn rewrites_trailing_operation_help_and_preserves_option_values() {
        let cases: &[(&[&str], &[&str])] = &[
            (
                &["llm-quota", "usage", "get-codex-usage", "help"],
                &["llm-quota", "usage", "get-codex-usage", "--help"],
            ),
            (
                &["llm-quota", "usage", "get-codex-usage", "help", "extra"],
                &["llm-quota", "usage", "get-codex-usage", "help", "extra"],
            ),
            (
                &["llm-quota", "usage", "get-codex-usage", "--binary", "help"],
                &["llm-quota", "usage", "get-codex-usage", "--binary", "help"],
            ),
            (
                &[
                    "llm-quota",
                    "usage",
                    "list-usages",
                    "--providers",
                    "antigravity",
                    "help",
                ],
                &[
                    "llm-quota",
                    "usage",
                    "list-usages",
                    "--providers",
                    "antigravity",
                    "--help",
                ],
            ),
            (
                &[
                    "llm-quota",
                    "usage",
                    "list-usages",
                    "--binaries",
                    "a",
                    "help",
                ],
                &[
                    "llm-quota",
                    "usage",
                    "list-usages",
                    "--binaries",
                    "a",
                    "--help",
                ],
            ),
            (
                &["llm-quota", "usage", "list-usages", "--binaries", "help"],
                &["llm-quota", "usage", "list-usages", "--binaries", "help"],
            ),
            (
                &[
                    "llm-quota",
                    "usage",
                    "--output",
                    "table",
                    "get-antigravity-usage",
                    "help",
                ],
                &[
                    "llm-quota",
                    "usage",
                    "--output",
                    "table",
                    "get-antigravity-usage",
                    "--help",
                ],
            ),
            (
                &[
                    "llm-quota",
                    "usage",
                    "--output=table",
                    "get-antigravity-usage",
                    "help",
                ],
                &[
                    "llm-quota",
                    "usage",
                    "--output=table",
                    "get-antigravity-usage",
                    "--help",
                ],
            ),
        ];

        for (input, expected) in cases {
            let actual = run_prepare(input, b"").expect("prepare should succeed");
            assert_eq!(actual, *expected, "input: {input:?}");
        }
    }

    #[test]
    fn expands_paramfiles_and_stdin_with_bounds_and_double_dash_stop() {
        let stdin_uri = concat!("file:", "//", "/dev/stdin");
        let expanded = run_prepare(
            &[
                "llm-quota",
                "usage",
                "get-codex-usage",
                "--binary",
                stdin_uri,
            ],
            b"codex.agent001\r\n",
        )
        .expect("stdin paramfile");
        assert_eq!(expanded[4], "codex.agent001");

        let dup_err = run_prepare(&["llm-quota", stdin_uri, stdin_uri], b"x\n")
            .expect_err("duplicate stdin paramfile should fail");
        assert_eq!(dup_err.exit_code(), 252);

        let oversized = vec![b'a'; MAX_PARAMFILE_BYTES + 1];
        let size_err = run_prepare(&["llm-quota", stdin_uri], &oversized)
            .expect_err("oversized paramfile should fail");
        assert_eq!(size_err.exit_code(), 252);
        assert!(size_err.message().contains("exceeded"));

        let missing_uri = concat!("file:", "//", "/nonexistent/llm-quota-paramfile");
        let after_dash = run_prepare(&["llm-quota", "usage", "--", missing_uri, "help"], b"")
            .expect("tokens after -- must not expand");
        assert_eq!(after_dash[3], missing_uri);
        assert_eq!(after_dash[4], "help");

        let missing_err =
            run_prepare(&["llm-quota", missing_uri], b"").expect_err("missing file should fail");
        assert_eq!(missing_err.exit_code(), 252);

        let exact_max = vec![b'a'; MAX_PARAMFILE_BYTES];
        let exact_ok = run_prepare(&["llm-quota", stdin_uri], &exact_max)
            .expect("exact MAX_PARAMFILE_BYTES should succeed");
        assert_eq!(exact_ok[1].len(), MAX_PARAMFILE_BYTES);

        let bad_utf8_err = run_prepare(&["llm-quota", stdin_uri], b"\xff\xfe")
            .expect_err("non-UTF-8 paramfile should fail");
        assert_eq!(bad_utf8_err.exit_code(), 252);

        let dir = tempfile::tempdir().expect("tempdir");
        let param_path = dir.path().join("val.txt");
        std::fs::write(&param_path, "12\r\n").expect("write paramfile");
        let eq_token = format!(
            "--timeout-secs={}{}",
            concat!("file:", "//"),
            param_path.display()
        );
        let eq_expanded = run_prepare(
            &["llm-quota", "usage", "get-codex-usage", &eq_token, "help"],
            b"",
        )
        .expect("equals paramfile");
        assert_eq!(
            eq_expanded,
            vec![
                "llm-quota",
                "usage",
                "get-codex-usage",
                "--timeout-secs=12",
                "--help",
            ]
        );
    }

    #[test]
    fn separate_paramfile_content_stays_an_option_value() {
        use crate::{Command, UsageCommand};
        use clap::Parser;

        let dir = tempfile::tempdir().expect("tempdir");
        let file = |name: &str, content: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, content).expect("write paramfile");
            format!("file://{}", path.display())
        };
        let flag = file("flag", "--include-raw\n");
        let help = file("help", "help\n");

        for (values, expected) in [
            (vec!["agy", &flag], vec!["agy", "--include-raw"]),
            (vec![&flag, "agy"], vec!["--include-raw", "agy"]),
            (
                vec!["a", &flag, &flag, "b", "c"],
                vec!["a", "--include-raw", "--include-raw", "b", "c"],
            ),
            (vec!["a", &help], vec!["a", "help"]),
        ] {
            let args = [
                &["llm-quota", "usage", "list-usages", "--binaries"],
                &values[..],
            ]
            .concat();
            let argv = run_prepare(&args, b"").expect("prepare should succeed");
            match crate::Cli::try_parse_from(argv)
                .expect("should parse")
                .command
            {
                Command::Usage(UsageCommand::ListUsages {
                    binaries,
                    include_raw,
                    ..
                }) => {
                    assert_eq!(binaries, expected);
                    assert!(!include_raw);
                }
                _ => panic!("unexpected command"),
            }
        }

        let args = ["llm-quota", "usage", "get-codex-usage", "--binary", &flag];
        let argv = run_prepare(&args, b"").expect("prepare should succeed");
        assert_eq!(argv[3..], ["--binary=--include-raw"]);
    }
}
