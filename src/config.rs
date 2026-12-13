use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(crate) const DEFAULT_CONFIG_FILE: &str = "mergen.toml";
const LEGACY_CONFIG_FILE: &str = "zerohermes.toml";
const CONFIG_DIR_NAME: &str = "mergen";
const LEGACY_CONFIG_DIR_NAME: &str = "zerohermes";

const DEFAULT_MAX_OUTPUT_LINES: usize = 40;
const DEFAULT_MAX_OUTPUT_CHARS: usize = 4000;
const DEFAULT_MAX_TOOL_ITERATIONS: usize = 20;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct Config {
    pub(crate) api_url: String,
    #[serde(default)]
    pub(crate) api_key_env: String,
    /// An API key stored directly in the configuration file.
    ///
    /// It takes precedence over `api_key_env`, but the environment variable is
    /// the recommended way to keep the key out of the file. The web settings
    /// panel writes this field with `0600` file permissions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) api_key: Option<String>,
    pub(crate) model: String,
    /// Optional model used by `delegate` sub-agents; falls back to `model`.
    #[serde(default)]
    pub(crate) subagent_model: Option<String>,
    #[serde(default = "default_max_output_lines")]
    pub(crate) max_output_lines: usize,
    #[serde(default = "default_max_output_chars")]
    pub(crate) max_output_chars: usize,
    #[serde(default = "default_max_tool_iterations")]
    pub(crate) max_tool_iterations: usize,
    #[serde(default = "default_db_path")]
    pub(crate) db_path: String,
    #[serde(default = "default_skills_dir")]
    pub(crate) skills_dir: String,
    #[serde(default = "default_soul_path")]
    pub(crate) soul_path: String,
    #[serde(default = "default_memory_path")]
    pub(crate) memory_path: String,
    /// Context window of `model` in tokens, shown by the `[gauge ...]` line.
    /// Defaults to [`DEFAULT_CONTEXT_WINDOW`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) context_window: Option<u64>,
    /// Optional USD prices used to estimate the session cost in the gauge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) pricing: Option<PricingConfig>,
    /// MCP servers (`[mcp.servers.<name>]`). Parsed and written back by every
    /// build so the settings panel never drops the table, but only a binary
    /// built with `--features mcp` starts them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) mcp: Option<McpConfig>,
    /// Scheduled jobs (`[cron]`). Parsed and written back by every build, but
    /// only a binary built with `--features cron` runs jobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cron: Option<CronConfig>,
    /// Verification gate (`[verify]`): a command, and optionally a path
    /// scope, checked when the agent finishes a turn that changed files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) verify: Option<VerifyConfig>,
    /// Append-only JSONL evidence trail (`[evidence]`), kept out of the
    /// model's context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) evidence: Option<EvidenceConfig>,
}

/// The `[verify]` table; every field is optional.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub(crate) struct VerifyConfig {
    /// Shell command that must exit 0 (e.g. `cargo check`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) command: Option<String>,
    /// Wall-clock limit of the command (default 60 s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) timeout_secs: Option<u64>,
    /// Failed checks fed back to the model before the turn stops with
    /// `verify_failed` (default 2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) max_retries: Option<u32>,
    /// Path prefixes a turn may modify, relative to the repository root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) allowed_paths: Option<Vec<String>>,
}

/// The `[evidence]` table; every field is optional.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub(crate) struct EvidenceConfig {
    /// On when the table exists, unless set to `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) enabled: Option<bool>,
    /// Trace directory, relative to the workspace (default `.mergen/traces`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) dir: Option<String>,
}

/// The `[cron]` table; every field is optional.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub(crate) struct CronConfig {
    /// How often the scheduler looks for due jobs (default 15 s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) tick_secs: Option<u64>,
    /// Maximum number of stored jobs (default 20).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) max_jobs: Option<usize>,
    /// Tool-loop budget of a job run when `cron_add` gives none (default 6).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) default_max_turns: Option<usize>,
    /// Wall-clock limit of a job run (default 120 s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) default_timeout_secs: Option<u64>,
    /// Optional URL that receives a JSON summary after every run. It often
    /// embeds a token, so the settings panel masks it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) notify_webhook: Option<String>,
}

/// The `[mcp]` table.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub(crate) struct McpConfig {
    /// Servers by name; a `BTreeMap` keeps their order deterministic.
    #[serde(default)]
    pub(crate) servers: BTreeMap<String, McpServerConfig>,
}

/// One stdio MCP server (`[mcp.servers.<name>]`).
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub(crate) struct McpServerConfig {
    /// Executable to spawn, e.g. `npx`.
    pub(crate) command: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) args: Vec<String>,
    /// The only variables the server gets besides `PATH`, `HOME`, `LANG`
    /// and `TMPDIR`; nothing else from Mergen's environment is inherited.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) env: BTreeMap<String, String>,
    /// Timeout of `initialize`, `tools/list` and `tools/call` (default 30 s).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) timeout_secs: Option<u64>,
}

/// Context window assumed when `context_window` is not configured.
pub(crate) const DEFAULT_CONTEXT_WINDOW: u64 = 200_000;

/// Per-million-token USD prices for cost estimation (`[pricing]` table).
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize, Serialize)]
pub(crate) struct PricingConfig {
    /// Price of one million uncached input tokens.
    #[serde(default)]
    pub(crate) input_per_mtok: f64,
    /// Price of one million cached input tokens; defaults to `input_per_mtok`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cached_input_per_mtok: Option<f64>,
    /// Price of one million output tokens.
    #[serde(default)]
    pub(crate) output_per_mtok: f64,
}

impl PricingConfig {
    /// Estimated USD cost of the given token totals.
    pub(crate) fn cost_usd(&self, prompt: u64, cached: u64, completion: u64) -> f64 {
        let cached = cached.min(prompt);
        let uncached = prompt - cached;
        let cached_price = self.cached_input_per_mtok.unwrap_or(self.input_per_mtok);
        (uncached as f64 * self.input_per_mtok
            + cached as f64 * cached_price
            + completion as f64 * self.output_per_mtok)
            / 1_000_000.0
    }
}

impl Config {
    /// The configured context window, or the default.
    pub(crate) fn context_window_tokens(&self) -> u64 {
        self.context_window
            .filter(|w| *w > 0)
            .unwrap_or(DEFAULT_CONTEXT_WINDOW)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedConfig {
    pub(crate) cfg: Config,
    pub(crate) db_path: PathBuf,
    pub(crate) skills_dir: PathBuf,
    pub(crate) soul_path: PathBuf,
    pub(crate) memory_path: PathBuf,
    /// Home directory used to resolve user-global `~/.config/mergen/skills` playbooks.
    pub(crate) home_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DiscoveredConfig {
    pub(crate) path: PathBuf,
    pub(crate) is_legacy: bool,
}

fn default_max_output_lines() -> usize {
    DEFAULT_MAX_OUTPUT_LINES
}

fn default_max_output_chars() -> usize {
    DEFAULT_MAX_OUTPUT_CHARS
}

fn default_max_tool_iterations() -> usize {
    DEFAULT_MAX_TOOL_ITERATIONS
}

fn default_db_path() -> String {
    "state.db".to_string()
}

fn default_skills_dir() -> String {
    "skills".to_string()
}

fn default_soul_path() -> String {
    "SOUL.md".to_string()
}

fn default_memory_path() -> String {
    "MEMORY.md".to_string()
}

fn read_env_with_legacy_lookup<F>(
    primary: &str,
    legacy: &str,
    mut lookup: F,
) -> Option<(String, bool)>
where
    F: FnMut(&str) -> Option<String>,
{
    if let Some(val) = lookup(primary) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some((trimmed.to_string(), false));
        }
    }
    if let Some(val) = lookup(legacy) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some((trimmed.to_string(), true));
        }
    }
    None
}

pub(crate) fn env_with_legacy(primary: &str, legacy: &str) -> Option<String> {
    let (val, is_legacy) = read_env_with_legacy_lookup(primary, legacy, |k| std::env::var(k).ok())?;
    if is_legacy {
        eprintln!(
            "[deprecation] Environment variable `{legacy}` is deprecated; please migrate to `{primary}`."
        );
    }
    Some(val)
}

pub(crate) fn resolve_api_key(cfg: &Config) -> (Option<String>, Option<String>) {
    // A key stored directly in the configuration file wins over the
    // environment, so the web settings panel can set a key without an env var.
    if let Some(key) = cfg.api_key.as_deref().map(str::trim) {
        if !key.is_empty() {
            return (Some(key.to_string()), None);
        }
    }

    let env_name = cfg.api_key_env.trim();
    if !env_name.is_empty() {
        if let Ok(val) = std::env::var(env_name) {
            if !val.trim().is_empty() {
                return (Some(val), None);
            }
        }
        if let Some(fallback) = env_with_legacy("MERGEN_API_KEY", "ZEROHERMES_API_KEY") {
            return (Some(fallback), None);
        }
        return (
            None,
            Some(format!(
                "environment variable `{env_name}` (configured in `api_key_env`) is not set or empty"
            )),
        );
    }

    if let Some(fallback) = env_with_legacy("MERGEN_API_KEY", "ZEROHERMES_API_KEY") {
        return (Some(fallback), None);
    }
    (None, None)
}

fn resolve_path_relative_to(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn config_search_candidates_for(
    file_name: &str,
    dir_name: &str,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    xdg_config_home: Option<&Path>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = cwd {
        candidates.push(dir.join(file_name));
    }
    if let Some(dir) = exe_dir {
        let p = dir.join(file_name);
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    if let Some(xdg) = xdg_config_home {
        let p = xdg.join(dir_name).join(file_name);
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    if let Some(home) = home_dir {
        let p = home.join(".config").join(dir_name).join(file_name);
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    candidates
}

pub(crate) fn config_search_candidates(
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    xdg_config_home: Option<&Path>,
) -> Vec<PathBuf> {
    config_search_candidates_for(
        DEFAULT_CONFIG_FILE,
        CONFIG_DIR_NAME,
        cwd,
        exe_dir,
        home_dir,
        xdg_config_home,
    )
}

pub(crate) fn legacy_config_search_candidates(
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    xdg_config_home: Option<&Path>,
) -> Vec<PathBuf> {
    config_search_candidates_for(
        LEGACY_CONFIG_FILE,
        LEGACY_CONFIG_DIR_NAME,
        cwd,
        exe_dir,
        home_dir,
        xdg_config_home,
    )
}

pub(crate) fn find_config_with_fallback(
    primary_candidates: &[PathBuf],
    legacy_candidates: &[PathBuf],
) -> Option<DiscoveredConfig> {
    if let Some(found) = primary_candidates.iter().find(|p| p.is_file()) {
        return Some(DiscoveredConfig {
            path: found.clone(),
            is_legacy: false,
        });
    }
    if let Some(found) = legacy_candidates.iter().find(|p| p.is_file()) {
        return Some(DiscoveredConfig {
            path: found.clone(),
            is_legacy: true,
        });
    }
    None
}

fn apply_env_overrides(cfg: &mut Config) {
    if let Some(url) = env_with_legacy("MERGEN_API_URL", "ZEROHERMES_API_URL") {
        cfg.api_url = url;
    }
    if let Some(model) = env_with_legacy("MERGEN_MODEL", "ZEROHERMES_MODEL") {
        cfg.model = model;
    }
    if let Some(model) = env_with_legacy("MERGEN_SUBAGENT_MODEL", "ZEROHERMES_SUBAGENT_MODEL") {
        cfg.subagent_model = Some(model);
    }
    if let Some(key_env) = env_with_legacy("MERGEN_API_KEY_ENV", "ZEROHERMES_API_KEY_ENV") {
        cfg.api_key_env = key_env;
    }
}

fn load_config_from_file(path: &Path) -> Result<ResolvedConfig, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "failed to read config `{}`: {e}\nHint: copy `mergen.toml.example` to `mergen.toml`.",
            path.display()
        )
    })?;
    let mut cfg: Config =
        toml::from_str(&raw).map_err(|e| format!("failed to parse `{}`: {e}", path.display()))?;
    apply_env_overrides(&mut cfg);

    let base_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    Ok(ResolvedConfig {
        db_path: resolve_path_relative_to(&base_dir, &cfg.db_path),
        skills_dir: resolve_path_relative_to(&base_dir, &cfg.skills_dir),
        soul_path: resolve_path_relative_to(&base_dir, &cfg.soul_path),
        memory_path: resolve_path_relative_to(&base_dir, &cfg.memory_path),
        home_dir: detect_home_dir(),
        cfg,
    })
}

/// Resolves the user's home directory, used for `~/.config/mergen/skills`.
pub(crate) fn detect_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Locates the configuration file without parsing it.
///
/// Mirrors the search order of [`discover_and_load_config`] so the web UI can
/// show and edit the very file the harness actually loads.
#[cfg(feature = "web")]
pub(crate) fn discover_config_path() -> Option<PathBuf> {
    if let Some(explicit) = env_with_legacy("MERGEN_CONFIG", "ZEROHERMES_CONFIG") {
        let path = Path::new(&explicit).to_path_buf();
        return Some(path);
    }

    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    let xdg_config_home = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let primary_candidates = config_search_candidates(
        cwd.as_deref(),
        exe_dir.as_deref(),
        home_dir.as_deref(),
        xdg_config_home.as_deref(),
    );
    let legacy_candidates = legacy_config_search_candidates(
        cwd.as_deref(),
        exe_dir.as_deref(),
        home_dir.as_deref(),
        xdg_config_home.as_deref(),
    );

    find_config_with_fallback(&primary_candidates, &legacy_candidates).map(|f| f.path)
}

/// A configuration file that failed to parse.
#[cfg(feature = "web")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ConfigParseError {
    /// Human-readable description including the offending line.
    pub(crate) message: String,
}

/// Parses raw TOML text into a [`Config`], applying the environment overrides.
#[cfg(feature = "web")]
pub(crate) fn parse_config_toml(raw: &str) -> Result<Config, ConfigParseError> {
    let mut cfg: Config = toml::from_str(raw).map_err(|e| ConfigParseError {
        message: format!("{e}"),
    })?;
    apply_env_overrides(&mut cfg);
    Ok(cfg)
}

/// Serialises a [`Config`] back into TOML text.
#[cfg(feature = "web")]
pub(crate) fn config_to_toml(cfg: &Config) -> Result<String, String> {
    toml::to_string_pretty(cfg).map_err(|e| format!("failed to serialise config: {e}"))
}

/// Writes `contents` to `path` atomically.
///
/// The data is written to a temporary file in the same directory and then
/// renamed over the target, so a reader never observes a half-written file.
/// On Unix the file is created with `0600` because it may hold an API key.
#[cfg(feature = "web")]
pub(crate) fn write_config_atomically(path: &Path, contents: &str) -> Result<(), String> {
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create `{}`: {e}", dir.display()))?;

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("mergen.toml");
    let unique = format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default()
    );
    let temp_path = dir.join(unique);

    let write_result = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temp_path)?;
        file.write_all(contents.as_bytes())?;
        file.sync_all()
    })();

    if let Err(e) = write_result {
        let _ = std::fs::remove_file(&temp_path);
        return Err(format!("failed to write `{}`: {e}", temp_path.display()));
    }

    // `rename` is atomic on Unix; on Windows it replaces the destination too.
    if let Err(e) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(format!("failed to replace `{}`: {e}", path.display()));
    }

    // The rename preserves the temporary file's permissions on Unix, so the
    // mode is enforced again for the (rare) case of an existing target.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }

    Ok(())
}

pub(crate) fn discover_and_load_config() -> Result<ResolvedConfig, String> {
    if let Some(explicit) = env_with_legacy("MERGEN_CONFIG", "ZEROHERMES_CONFIG") {
        let path = Path::new(&explicit);
        if path.file_name().and_then(|n| n.to_str()) == Some(LEGACY_CONFIG_FILE) {
            eprintln!(
                "[deprecation] Loaded legacy config `{}`. Please migrate to `mergen.toml`.",
                path.display()
            );
        }
        return load_config_from_file(path);
    }

    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    let xdg_config_home = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let primary_candidates = config_search_candidates(
        cwd.as_deref(),
        exe_dir.as_deref(),
        home_dir.as_deref(),
        xdg_config_home.as_deref(),
    );
    let legacy_candidates = legacy_config_search_candidates(
        cwd.as_deref(),
        exe_dir.as_deref(),
        home_dir.as_deref(),
        xdg_config_home.as_deref(),
    );

    if let Some(found) = find_config_with_fallback(&primary_candidates, &legacy_candidates) {
        if found.is_legacy {
            eprintln!(
                "[deprecation] Loaded legacy config `{}`. Please rename or migrate to `mergen.toml` (or `~/.config/mergen/mergen.toml`).",
                found.path.display()
            );
        }
        return load_config_from_file(&found.path);
    }

    // Optional pure-env fallback when launched from a client like T3 Code with provider env vars only.
    if let (Some(api_url), Some(model)) = (
        env_with_legacy("MERGEN_API_URL", "ZEROHERMES_API_URL"),
        env_with_legacy("MERGEN_MODEL", "ZEROHERMES_MODEL"),
    ) {
        let api_key_env =
            env_with_legacy("MERGEN_API_KEY_ENV", "ZEROHERMES_API_KEY_ENV").unwrap_or_default();
        let base_dir = home_dir
            .as_deref()
            .map(|h| h.join(".config").join(CONFIG_DIR_NAME))
            .or(cwd)
            .unwrap_or_else(|| PathBuf::from("."));
        let cfg = Config {
            api_url,
            api_key_env,
            api_key: None,
            model,
            subagent_model: None,
            max_output_lines: default_max_output_lines(),
            max_output_chars: default_max_output_chars(),
            max_tool_iterations: default_max_tool_iterations(),
            db_path: default_db_path(),
            skills_dir: default_skills_dir(),
            soul_path: default_soul_path(),
            memory_path: default_memory_path(),
            context_window: None,
            pricing: None,
            mcp: None,
            cron: None,
            verify: None,
            evidence: None,
        };
        return Ok(ResolvedConfig {
            db_path: resolve_path_relative_to(&base_dir, &cfg.db_path),
            skills_dir: resolve_path_relative_to(&base_dir, &cfg.skills_dir),
            soul_path: resolve_path_relative_to(&base_dir, &cfg.soul_path),
            memory_path: resolve_path_relative_to(&base_dir, &cfg.memory_path),
            home_dir: detect_home_dir(),
            cfg,
        });
    }

    let searched = primary_candidates
        .iter()
        .map(|p| format!("  - {}", p.display()))
        .collect::<Vec<_>>()
        .join("\n");
    Err(format!(
        "could not locate `mergen.toml`. Searched:\n{searched}\nHint: copy `mergen.toml.example` to one of these paths or set `MERGEN_CONFIG`."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn config_discovery_checks_mergen_order_and_falls_back_to_legacy() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("mergen_cfg_discover_{nanos}"));
        let cwd = root.join("cwd");
        let exe = root.join("bin");
        let home = root.join("home");
        std::fs::create_dir_all(&cwd).unwrap();
        std::fs::create_dir_all(&exe).unwrap();
        std::fs::create_dir_all(home.join(".config/mergen")).unwrap();
        std::fs::create_dir_all(home.join(".config/zerohermes")).unwrap();

        let primary = config_search_candidates(Some(&cwd), Some(&exe), Some(&home), None);
        let legacy = legacy_config_search_candidates(Some(&cwd), Some(&exe), Some(&home), None);
        assert_eq!(primary.len(), 3);
        assert_eq!(legacy.len(), 3);
        assert!(find_config_with_fallback(&primary, &legacy).is_none());

        // Legacy zerohermes.toml is used only when no mergen.toml exists anywhere.
        let legacy_cwd_cfg = cwd.join("zerohermes.toml");
        std::fs::write(
            &legacy_cwd_cfg,
            "api_url = \"http://localhost\"\nmodel = \"m\"\n",
        )
        .unwrap();
        assert_eq!(
            find_config_with_fallback(&primary, &legacy),
            Some(DiscoveredConfig {
                path: legacy_cwd_cfg,
                is_legacy: true
            })
        );

        // As soon as ~/.config/mergen/mergen.toml exists, it takes precedence over legacy config.
        let home_cfg = home.join(".config/mergen/mergen.toml");
        std::fs::write(&home_cfg, "api_url = \"http://localhost\"\nmodel = \"m\"\n").unwrap();
        assert_eq!(
            find_config_with_fallback(&primary, &legacy),
            Some(DiscoveredConfig {
                path: home_cfg,
                is_legacy: false
            })
        );

        // Executable dir takes precedence over home config
        let exe_cfg = exe.join("mergen.toml");
        std::fs::write(&exe_cfg, "api_url = \"http://localhost\"\nmodel = \"m\"\n").unwrap();
        assert_eq!(
            find_config_with_fallback(&primary, &legacy),
            Some(DiscoveredConfig {
                path: exe_cfg,
                is_legacy: false
            })
        );

        // CWD takes highest precedence
        let cwd_cfg = cwd.join("mergen.toml");
        std::fs::write(&cwd_cfg, "api_url = \"http://localhost\"\nmodel = \"m\"\n").unwrap();
        assert_eq!(
            find_config_with_fallback(&primary, &legacy),
            Some(DiscoveredConfig {
                path: cwd_cfg,
                is_legacy: false
            })
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn env_lookup_prefers_mergen_and_falls_back_to_legacy_prefix() {
        let mut vars: HashMap<&str, &str> = HashMap::new();
        vars.insert("ZEROHERMES_MODEL", "legacy-model");
        assert_eq!(
            read_env_with_legacy_lookup("MERGEN_MODEL", "ZEROHERMES_MODEL", |k| {
                vars.get(k).map(|v| (*v).to_string())
            }),
            Some(("legacy-model".to_string(), true))
        );

        vars.insert("MERGEN_MODEL", "mergen-model");
        assert_eq!(
            read_env_with_legacy_lookup("MERGEN_MODEL", "ZEROHERMES_MODEL", |k| {
                vars.get(k).map(|v| (*v).to_string())
            }),
            Some(("mergen-model".to_string(), false))
        );
    }

    #[test]
    fn subagent_model_env_override_is_applied() {
        let mut cfg = Config {
            api_url: "https://api.openai.com/v1".to_string(),
            api_key_env: "MERGEN_API_KEY".to_string(),
            api_key: None,
            model: "main-model".to_string(),
            subagent_model: None,
            max_output_lines: 40,
            max_output_chars: 4000,
            max_tool_iterations: 20,
            db_path: String::new(),
            skills_dir: String::new(),
            soul_path: String::new(),
            memory_path: String::new(),
            context_window: None,
            pricing: None,
            mcp: None,
            cron: None,
            verify: None,
            evidence: None,
        };

        std::env::set_var("MERGEN_SUBAGENT_MODEL", "anthropic/claude-haiku");
        apply_env_overrides(&mut cfg);
        assert_eq!(
            cfg.subagent_model.as_deref(),
            Some("anthropic/claude-haiku")
        );
        std::env::remove_var("MERGEN_SUBAGENT_MODEL");

        cfg.subagent_model = None;
        std::env::set_var("ZEROHERMES_SUBAGENT_MODEL", "legacy/subagent");
        apply_env_overrides(&mut cfg);
        assert_eq!(cfg.subagent_model.as_deref(), Some("legacy/subagent"));
        std::env::remove_var("ZEROHERMES_SUBAGENT_MODEL");
    }

    #[test]
    fn the_example_pricing_block_parses_and_survives_a_settings_round_trip() {
        let example = include_str!("../mergen.toml.example");
        let enabled = example
            .lines()
            .map(|line| {
                for key in [
                    "context_window",
                    "[pricing]",
                    "input_per_mtok",
                    "cached_input_per_mtok",
                    "output_per_mtok",
                    "[mcp.servers.",
                    "command =",
                    "args =",
                    "env =",
                    "timeout_secs =",
                    "[cron]",
                    "tick_secs =",
                    "max_jobs =",
                    "default_max_turns =",
                    "default_timeout_secs =",
                    "notify_webhook =",
                    "[verify]",
                    "max_retries =",
                    "allowed_paths =",
                    "[evidence]",
                    "enabled =",
                    "dir =",
                ] {
                    if let Some(rest) = line.strip_prefix("# ") {
                        if rest.starts_with(key) {
                            return rest.to_string();
                        }
                    }
                }
                line.to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        let cfg: Config = toml::from_str(&enabled).expect("example with [pricing] enabled");
        assert_eq!(cfg.context_window_tokens(), 200_000);
        let pricing = cfg.pricing.expect("pricing table");
        assert_eq!(pricing.cached_input_per_mtok, Some(0.07));
        // 1M uncached input + 1M cached input + 1M output.
        let cost = pricing.cost_usd(2_000_000, 1_000_000, 1_000_000);
        assert!((cost - (0.27 + 0.07 + 1.10)).abs() < 1e-9, "{cost}");
        // Cached tokens can never exceed the prompt total.
        assert!((pricing.cost_usd(10, 50, 0) - 10.0 * 0.07 / 1e6).abs() < 1e-12);

        // The settings panel rewrites the file through `toml` serialisation: the
        // table must come back intact, and an absent table stays absent.
        let written = toml::to_string_pretty(&cfg).unwrap();
        let reparsed: Config = toml::from_str(&written).unwrap();
        assert_eq!(reparsed.pricing, cfg.pricing);
        assert_eq!(reparsed.context_window, Some(200_000));

        // The `[mcp.servers.*]` example parses and survives the round trip,
        // in every build: a binary without `--features mcp` must not drop it.
        let servers = &cfg.mcp.as_ref().expect("mcp table").servers;
        let fs = servers.get("filesystem").expect("filesystem server");
        assert_eq!(fs.command, "npx");
        assert_eq!(
            fs.args,
            ["-y", "@modelcontextprotocol/server-filesystem", "."]
        );
        assert_eq!(
            fs.env.get("NODE_ENV").map(String::as_str),
            Some("production")
        );
        assert_eq!(fs.timeout_secs, Some(30));
        assert_eq!(reparsed.mcp, cfg.mcp);

        // So does `[cron]`, in every build.
        let cron = cfg.cron.as_ref().expect("cron table");
        assert_eq!(cron.tick_secs, Some(15));
        assert_eq!(cron.max_jobs, Some(20));
        assert_eq!(cron.default_max_turns, Some(6));
        assert_eq!(cron.default_timeout_secs, Some(120));
        assert!(cron
            .notify_webhook
            .as_deref()
            .is_some_and(|url| url.starts_with("https://api.telegram.org/bot")));
        assert_eq!(reparsed.cron, cfg.cron);

        // `[verify]` and `[evidence]` too.
        let verify = cfg.verify.as_ref().expect("verify table");
        assert_eq!(verify.command.as_deref(), Some("cargo check"));
        assert_eq!(verify.timeout_secs, Some(60));
        assert_eq!(verify.max_retries, Some(2));
        assert_eq!(
            verify.allowed_paths.as_deref(),
            Some(&["src/".to_string(), "tests/".to_string()][..])
        );
        assert_eq!(reparsed.verify, cfg.verify);
        let evidence = cfg.evidence.as_ref().expect("evidence table");
        assert_eq!(evidence.enabled, Some(true));
        assert_eq!(evidence.dir.as_deref(), Some(".mergen/traces"));
        assert_eq!(reparsed.evidence, cfg.evidence);

        let plain: Config = toml::from_str(example).unwrap();
        assert!(plain.pricing.is_none());
        assert_eq!(plain.context_window, None);
        assert!(!toml::to_string_pretty(&plain).unwrap().contains("pricing"));
        assert!(plain.mcp.is_none());
        assert!(plain.cron.is_none());
        assert!(plain.verify.is_none());
        assert!(plain.evidence.is_none());
        assert!(!toml::to_string_pretty(&plain).unwrap().contains("mcp"));
    }
}
