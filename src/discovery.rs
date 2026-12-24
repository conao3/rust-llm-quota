use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::error::{Result, other, parameter};
use crate::providers::Provider;

fn serialize_display_path<S>(path: &Path, serializer: S) -> std::result::Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_str(&path.display().to_string())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "PascalCase")]
pub struct DiscoveredBinary {
    pub provider: Provider,
    pub name: String,
    #[serde(serialize_with = "serialize_display_path")]
    pub path: PathBuf,
}

pub fn matches_provider_name(provider: Provider, name: &str) -> bool {
    let base = provider.default_binary_name();
    name == base
        || name
            .strip_prefix(base)
            .and_then(|rest| rest.strip_prefix('.'))
            .is_some_and(|suffix| !suffix.is_empty())
}

pub fn infer_provider(name: &str) -> Option<Provider> {
    let file_name = Path::new(name)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(name);
    Provider::ALL
        .into_iter()
        .find(|provider| matches_provider_name(*provider, file_name))
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (metadata.permissions().mode() & 0o111) != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Returns the `PATH` entries as written, including empty and relative ones.
pub fn path_dirs() -> Vec<PathBuf> {
    env::var_os("PATH")
        .map(|paths| env::split_paths(&paths).collect())
        .unwrap_or_default()
}

/// Finds provider binaries in absolute `dirs`. Empty and relative entries refer to the
/// current directory, whose files must never run without being named explicitly.
pub fn discover_in_paths(providers: &[Provider], dirs: &[PathBuf]) -> Vec<DiscoveredBinary> {
    let mut seen: HashSet<(Provider, String)> = HashSet::new();
    let mut found = Vec::new();

    for dir in dirs.iter().filter(|dir| dir.is_absolute()) {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(name) = file_name.to_str() else {
                continue;
            };
            let path = entry.path();
            for &provider in providers {
                if !matches_provider_name(provider, name) {
                    continue;
                }
                if seen.contains(&(provider, name.to_string())) {
                    continue;
                }
                if !is_executable_file(&path) {
                    continue;
                }
                seen.insert((provider, name.to_string()));
                found.push(DiscoveredBinary {
                    provider,
                    name: name.to_string(),
                    path: path.clone(),
                });
            }
        }
    }

    found.sort_by(|a, b| {
        a.provider
            .cmp(&b.provider)
            .then_with(|| {
                let a_is_base = a.name == a.provider.default_binary_name();
                let b_is_base = b.name == b.provider.default_binary_name();
                b_is_base.cmp(&a_is_base)
            })
            .then_with(|| a.name.cmp(&b.name))
    });
    found
}

pub fn discover_binaries(providers: &[Provider]) -> Vec<DiscoveredBinary> {
    discover_in_paths(providers, &path_dirs())
}

fn absolute_path(path: &Path) -> Result<PathBuf> {
    std::path::absolute(path)
        .map_err(|error| other(format!("cannot resolve {}: {error}", path.display())))
}

pub fn resolve_explicit_in_paths(
    provider: Provider,
    binary: &str,
    dirs: &[PathBuf],
) -> Result<DiscoveredBinary> {
    let trimmed = binary.trim();
    if trimmed.is_empty() {
        return Err(parameter("--binary must not be empty"));
    }

    let candidate_path = PathBuf::from(trimmed);
    if trimmed.contains(std::path::MAIN_SEPARATOR) || trimmed.contains('/') {
        if !is_executable_file(&candidate_path) {
            return Err(other(format!(
                "binary is not an executable file: {}",
                candidate_path.display()
            )));
        }
        let name = candidate_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(trimmed)
            .to_string();
        let path = absolute_path(&candidate_path)?;
        return Ok(DiscoveredBinary {
            provider,
            name,
            path,
        });
    }

    for dir in dirs {
        let path = dir.join(trimmed);
        if is_executable_file(&path) {
            return Ok(DiscoveredBinary {
                provider,
                name: trimmed.to_string(),
                path: absolute_path(&path)?,
            });
        }
    }

    Err(other(format!("binary not found in PATH: {trimmed}")))
}

pub fn resolve_single_in_paths(
    provider: Provider,
    explicit: Option<&str>,
    env_override: Option<&str>,
    dirs: &[PathBuf],
) -> Result<DiscoveredBinary> {
    if let Some(binary) = explicit {
        return resolve_explicit_in_paths(provider, binary, dirs);
    }
    if let Some(binary) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_explicit_in_paths(provider, binary, dirs);
    }

    let candidates = discover_in_paths(&[provider], dirs);
    if candidates.is_empty() {
        return Err(other(format!(
            "no {} CLI binary found in PATH (looked for `{}` or `{}.*`, or set --binary / {})",
            provider,
            provider.default_binary_name(),
            provider.default_binary_name(),
            provider.env_override_var()
        )));
    }

    if let Some(exact) = candidates
        .iter()
        .find(|item| item.name == provider.default_binary_name())
    {
        return Ok(exact.clone());
    }

    if candidates.len() == 1 {
        return Ok(candidates[0].clone());
    }

    let names: Vec<&str> = candidates.iter().map(|item| item.name.as_str()).collect();
    Err(other(format!(
        "multiple {} CLI binaries found in PATH ({}); specify one with --binary <name>",
        provider,
        names.join(", ")
    )))
}

fn decode_env_override(
    var_name: &str,
    value: Option<std::ffi::OsString>,
) -> Result<Option<String>> {
    match value {
        None => Ok(None),
        Some(raw) => raw.into_string().map(Some).map_err(|_| {
            other(format!(
                "environment variable {var_name} is not valid UTF-8"
            ))
        }),
    }
}

pub fn resolve_single_binary(
    provider: Provider,
    explicit: Option<&str>,
) -> Result<DiscoveredBinary> {
    let dirs = path_dirs();
    if explicit.is_some() {
        return resolve_single_in_paths(provider, explicit, None, &dirs);
    }
    let var_name = provider.env_override_var();
    let env_override = decode_env_override(var_name, env::var_os(var_name))?;
    resolve_single_in_paths(provider, None, env_override.as_deref(), &dirs)
}

fn looks_like_provider_prefix(prefix: &str, rest: &str) -> bool {
    if prefix.is_empty()
        || prefix.contains('/')
        || prefix.contains('\\')
        || prefix.contains(std::path::MAIN_SEPARATOR)
    {
        return false;
    }
    if prefix.len() == 1
        && prefix.as_bytes()[0].is_ascii_alphabetic()
        && (rest.starts_with('/') || rest.starts_with('\\'))
    {
        return false;
    }
    true
}

pub fn parse_binary_spec(spec: &str) -> Result<(Provider, &str)> {
    let trimmed = spec.trim();
    if let Some((provider_str, binary)) = trimmed.split_once(':')
        && looks_like_provider_prefix(provider_str, binary)
    {
        let provider = match provider_str {
            "antigravity" | "agy" => Provider::Antigravity,
            "claude" => Provider::Claude,
            "codex" => Provider::Codex,
            "grok" => Provider::Grok,
            other_name => {
                return Err(parameter(format!(
                    "unknown provider prefix `{other_name}` in `{trimmed}` (expected antigravity, claude, codex, or grok)"
                )));
            }
        };
        let binary = binary.trim();
        if binary.is_empty() {
            return Err(parameter(
                "--binaries specs must include a binary name or path",
            ));
        }
        return Ok((provider, binary));
    }

    let provider = infer_provider(trimmed).ok_or_else(|| {
        parameter(format!(
            "cannot infer provider from binary `{trimmed}`; prefix it as <provider>:<binary> (e.g. antigravity:{trimmed})"
        ))
    })?;
    Ok((provider, trimmed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn make_executable(dir: &Path, name: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        fs::write(&path, "#!/bin/sh\n").expect("write stub");
        let mut perms = fs::metadata(&path).expect("metadata").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod");
        path
    }

    #[cfg(unix)]
    #[test]
    fn discovers_base_and_dotted_wrappers_but_skips_dashed_helpers() {
        let temp = tempfile::tempdir().expect("tempdir");
        make_executable(temp.path(), "agy.agent001");
        make_executable(temp.path(), "claude");
        make_executable(temp.path(), "claude.conao3");
        make_executable(temp.path(), "claude-agent-acp");
        make_executable(temp.path(), "codex-acp");
        make_executable(temp.path(), "codex.agent001");

        let found = discover_in_paths(&Provider::ALL, &[temp.path().to_path_buf()]);
        let names: Vec<(Provider, String)> = found
            .into_iter()
            .map(|item| (item.provider, item.name))
            .collect();
        assert_eq!(
            names,
            vec![
                (Provider::Antigravity, "agy.agent001".to_string()),
                (Provider::Claude, "claude".to_string()),
                (Provider::Claude, "claude.conao3".to_string()),
                (Provider::Codex, "codex.agent001".to_string()),
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolves_single_dotted_wrapper_automatically_and_supports_custom_name() {
        let temp = tempfile::tempdir().expect("tempdir");
        make_executable(temp.path(), "agy.agent001");
        make_executable(temp.path(), "agt.agent001");
        let dirs = vec![temp.path().to_path_buf()];

        let auto =
            resolve_single_in_paths(Provider::Antigravity, None, None, &dirs).expect("auto agy");
        assert_eq!(auto.name, "agy.agent001");

        let custom =
            resolve_single_in_paths(Provider::Antigravity, Some("agt.agent001"), None, &dirs)
                .expect("custom agt");
        assert_eq!(custom.name, "agt.agent001");

        let spec = parse_binary_spec("antigravity:agt.agent001").expect("spec");
        assert_eq!(spec, (Provider::Antigravity, "agt.agent001"));

        let env_chosen =
            resolve_single_in_paths(Provider::Antigravity, None, Some("  agt.agent001 "), &dirs)
                .expect("env override");
        assert_eq!(env_chosen.name, "agt.agent001");

        let explicit_wins = resolve_single_in_paths(
            Provider::Antigravity,
            Some("agy.agent001"),
            Some("agt.agent001"),
            &dirs,
        )
        .expect("explicit beats env");
        assert_eq!(explicit_wins.name, "agy.agent001");

        let blank_env_fallback =
            resolve_single_in_paths(Provider::Antigravity, None, Some("   "), &dirs)
                .expect("blank env falls back to PATH");
        assert_eq!(blank_env_fallback.name, "agy.agent001");
    }

    #[cfg(unix)]
    #[test]
    fn errors_when_multiple_wrappers_exist_without_base() {
        let temp = tempfile::tempdir().expect("tempdir");
        make_executable(temp.path(), "agy.agent001");
        make_executable(temp.path(), "agy.agent002");
        let dirs = vec![temp.path().to_path_buf()];

        let err = resolve_single_in_paths(Provider::Antigravity, None, None, &dirs)
            .expect_err("ambiguous wrappers should fail");
        assert_eq!(err.exit_code(), 255);
        assert!(err.message().contains("agy.agent001"));
        assert!(err.message().contains("agy.agent002"));
    }

    #[cfg(unix)]
    #[test]
    fn discovery_ignores_empty_and_relative_dirs_that_explicit_names_can_use() {
        let cwd = env::current_dir().expect("current dir");
        let temp = tempfile::tempdir_in(&cwd).expect("tempdir in current dir");
        make_executable(temp.path(), "agy");
        let relative = PathBuf::from(temp.path().file_name().expect("tempdir name"));

        let dirs = [PathBuf::new(), PathBuf::from("."), relative];
        assert_eq!(discover_in_paths(&Provider::ALL, &dirs), Vec::new());
        assert_eq!(
            resolve_single_in_paths(Provider::Antigravity, None, None, &dirs)
                .expect_err("relative dirs are not discovered")
                .exit_code(),
            255
        );

        let explicit =
            resolve_explicit_in_paths(Provider::Antigravity, "agy", &dirs).expect("explicit name");
        assert_eq!(explicit.path, temp.path().join("agy"));
    }

    #[test]
    fn skips_trailing_dot_names_and_handles_colon_paths() {
        assert!(!matches_provider_name(Provider::Antigravity, "agy."));
        assert!(matches_provider_name(Provider::Antigravity, "agy.1"));

        assert_eq!(
            parse_binary_spec("/tmp/dir:1/agy.agent001").expect("colon path"),
            (Provider::Antigravity, "/tmp/dir:1/agy.agent001")
        );
        assert_eq!(
            parse_binary_spec("agy:/tmp/dir:1/custom").expect("prefixed colon path"),
            (Provider::Antigravity, "/tmp/dir:1/custom")
        );
        let unknown = parse_binary_spec("openai:foo").expect_err("unknown prefix");
        assert_eq!(unknown.exit_code(), 252);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_non_utf8_env_override() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let bad = OsStr::from_bytes(b"agy.\xff").to_os_string();
        let err = decode_env_override("LLM_QUOTA_AGY_BIN", Some(bad))
            .expect_err("non-UTF-8 env var should fail");
        assert_eq!(err.exit_code(), 255);
        assert!(err.message().contains("LLM_QUOTA_AGY_BIN"));

        let binary = DiscoveredBinary {
            provider: Provider::Antigravity,
            name: "agy".to_string(),
            path: PathBuf::from(OsStr::from_bytes(b"/tmp/non-utf8-\xff/agy")),
        };
        let serialized = serde_json::to_value(&binary).expect("lossy path serialization");
        assert!(
            serialized["Path"]
                .as_str()
                .is_some_and(|path| path.ends_with("/agy"))
        );
    }
}
