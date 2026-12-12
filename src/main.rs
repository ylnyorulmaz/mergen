mod acp;
mod memory;
mod skills;
mod tools;
mod worktree;

use memory::{Checkpoint, MemoryStore};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{self, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::watch;
use tools::ToolContext;

const DEFAULT_CONFIG_FILE: &str = "zerohermes.toml";
const DEFAULT_MAX_OUTPUT_LINES: usize = 40;
const DEFAULT_MAX_OUTPUT_CHARS: usize = 4000;
const DEFAULT_MAX_TOOL_ITERATIONS: usize = 20;
pub(crate) const DEFAULT_PLANNING_DIR: &str = ".planning";
const RESUME_PROGRESS_TAIL_LINES: usize = 20;

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Config {
    pub(crate) api_url: String,
    #[serde(default)]
    pub(crate) api_key_env: String,
    pub(crate) model: String,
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
}

#[derive(Debug, Clone)]
pub(crate) struct ResolvedConfig {
    pub(crate) cfg: Config,
    pub(crate) db_path: PathBuf,
    pub(crate) skills_dir: PathBuf,
    pub(crate) soul_path: PathBuf,
    pub(crate) memory_path: PathBuf,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChatMessage {
    pub(crate) role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
}

pub(crate) fn system_chat_message(content: String) -> ChatMessage {
    ChatMessage {
        role: "system".to_string(),
        content: Some(content),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ToolCall {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) call_type: String,
    pub(crate) function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FunctionCall {
    pub(crate) name: String,
    pub(crate) arguments: String,
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    tools: &'a Value,
    tool_choice: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: ChatMessage,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub(crate) struct PromptTokensDetails {
    #[serde(default)]
    pub(crate) cached_tokens: u64,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub(crate) struct Usage {
    #[serde(default)]
    pub(crate) prompt_tokens: u64,
    #[serde(default)]
    pub(crate) completion_tokens: u64,
    #[serde(default)]
    pub(crate) prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)]
    pub(crate) cached_tokens: Option<u64>,
    #[serde(default)]
    pub(crate) cache_read_input_tokens: Option<u64>,
}

impl Usage {
    pub(crate) fn cached_input_tokens(&self) -> u64 {
        if let Some(details) = &self.prompt_tokens_details {
            if details.cached_tokens > 0 {
                return details.cached_tokens;
            }
        }
        if let Some(c) = self.cached_tokens {
            if c > 0 {
                return c;
            }
        }
        if let Some(c) = self.cache_read_input_tokens {
            if c > 0 {
                return c;
            }
        }
        0
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct TurnTelemetry {
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) llm_turns: u64,
}

impl TurnTelemetry {
    pub(crate) fn record(&mut self, usage: Option<&Usage>) {
        self.llm_turns += 1;
        if let Some(u) = usage {
            self.prompt_tokens += u.prompt_tokens;
            self.cached_tokens += u.cached_input_tokens();
            self.completion_tokens += u.completion_tokens;
        }
    }

    pub(crate) fn format_summary(&self) -> String {
        format!(
            "[telemetry] in: {} (cached: {}) | out: {} | turns: {}",
            self.prompt_tokens, self.cached_tokens, self.completion_tokens, self.llm_turns
        )
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct SessionTelemetry {
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) llm_turns: u64,
    pub(crate) user_turns: u64,
}

impl SessionTelemetry {
    pub(crate) fn add_turn(&mut self, turn: &TurnTelemetry) {
        self.prompt_tokens += turn.prompt_tokens;
        self.cached_tokens += turn.cached_tokens;
        self.completion_tokens += turn.completion_tokens;
        self.llm_turns += turn.llm_turns;
        self.user_turns += 1;
    }

    pub(crate) fn cache_hit_ratio_pct(&self) -> f64 {
        if self.prompt_tokens == 0 {
            0.0
        } else {
            (self.cached_tokens as f64 / self.prompt_tokens as f64) * 100.0
        }
    }

    pub(crate) fn format_stats(&self) -> String {
        format!(
            "Session Telemetry:\n\
             - User turns:        {}\n\
             - Total LLM turns:   {}\n\
             - Prompt tokens:     {} (cached: {})\n\
             - Completion tokens: {}\n\
             - Total tokens:      {}\n\
             - Cache hit ratio:   {:.1}%",
            self.user_turns,
            self.llm_turns,
            self.prompt_tokens,
            self.cached_tokens,
            self.completion_tokens,
            self.prompt_tokens + self.completion_tokens,
            self.cache_hit_ratio_pct()
        )
    }
}

#[derive(Debug, Default)]
struct LoopBreaker {
    consecutive_errors: usize,
    last_failed_signature: Option<(String, String)>,
    consecutive_identical_errors: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum LoopBreakerTripped {
    RepeatedIdenticalCall {
        tool_name: String,
        arguments: String,
        error_preview: String,
    },
    ConsecutiveErrors {
        count: usize,
        tool_name: String,
        error_preview: String,
    },
}

impl LoopBreakerTripped {
    fn diagnostic_message(&self) -> String {
        match self {
            LoopBreakerTripped::RepeatedIdenticalCall {
                tool_name,
                arguments,
                error_preview,
            } => format!(
                "[loop-breaker] Aborted turn: tool `{tool_name}` failed 2 times in a row with identical arguments ({arguments}). Last error: {error_preview}"
            ),
            LoopBreakerTripped::ConsecutiveErrors {
                count,
                tool_name,
                error_preview,
            } => format!(
                "[loop-breaker] Aborted turn: {count} consecutive tool errors (last tool: `{tool_name}`). Last error: {error_preview}"
            ),
        }
    }
}

impl LoopBreaker {
    const MAX_IDENTICAL_FAILURES: usize = 2;
    const MAX_CONSECUTIVE_ERRORS: usize = 3;

    fn record_success(&mut self) {
        self.consecutive_errors = 0;
        self.last_failed_signature = None;
        self.consecutive_identical_errors = 0;
    }

    fn record_error(
        &mut self,
        tool_name: &str,
        arguments: &str,
        error_output: &str,
    ) -> Option<LoopBreakerTripped> {
        self.consecutive_errors += 1;
        let sig = (tool_name.to_string(), normalize_tool_args(arguments));
        if self.last_failed_signature.as_ref() == Some(&sig) {
            self.consecutive_identical_errors += 1;
        } else {
            self.last_failed_signature = Some(sig);
            self.consecutive_identical_errors = 1;
        }

        let preview = first_line_preview(error_output, 200);
        if self.consecutive_identical_errors >= Self::MAX_IDENTICAL_FAILURES {
            return Some(LoopBreakerTripped::RepeatedIdenticalCall {
                tool_name: tool_name.to_string(),
                arguments: first_line_preview(arguments.trim(), 160),
                error_preview: preview,
            });
        }
        if self.consecutive_errors >= Self::MAX_CONSECUTIVE_ERRORS {
            return Some(LoopBreakerTripped::ConsecutiveErrors {
                count: self.consecutive_errors,
                tool_name: tool_name.to_string(),
                error_preview: preview,
            });
        }

        None
    }
}

fn normalize_tool_args(arguments: &str) -> String {
    let trimmed = arguments.trim();
    match serde_json::from_str::<Value>(trimmed) {
        Ok(val) => serde_json::to_string(&val).unwrap_or_else(|_| trimmed.to_string()),
        Err(_) => trimmed.to_string(),
    }
}

pub(crate) fn first_line_preview(text: &str, max_chars: usize) -> String {
    let first = text
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("(empty)")
        .trim();
    if first.chars().count() <= max_chars {
        return first.to_string();
    }
    let mut out: String = first.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

pub(crate) type ChatFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(ChatMessage, Option<Usage>), String>> + Send + 'a>>;

pub(crate) trait ChatBackend: Send + Sync {
    fn chat<'a>(&'a self, messages: &'a [ChatMessage], tools_schema: &'a Value) -> ChatFuture<'a>;
}

pub(crate) struct LlmClient {
    http: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
    api_key_error: Option<String>,
    model: String,
}

impl LlmClient {
    pub(crate) fn from_config(cfg: &Config, require_api_key_now: bool) -> Result<Self, String> {
        let (api_key, api_key_error) = resolve_api_key(cfg);
        if require_api_key_now {
            if let Some(err) = api_key_error {
                return Err(err);
            }
        }

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;

        Ok(Self {
            http,
            endpoint: chat_completions_url(&cfg.api_url),
            api_key,
            api_key_error,
            model: cfg.model.clone(),
        })
    }

    async fn chat_impl(
        &self,
        messages: &[ChatMessage],
        tools_schema: &Value,
    ) -> Result<(ChatMessage, Option<Usage>), String> {
        if let Some(err) = &self.api_key_error {
            return Err(err.clone());
        }

        let body = ChatCompletionRequest {
            model: &self.model,
            messages,
            tools: tools_schema,
            tool_choice: "auto",
        };

        let mut req = self.http.post(&self.endpoint).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| format!("HTTP request to {} failed: {e}", self.endpoint))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("failed to read HTTP response body: {e}"))?;

        if !status.is_success() {
            let preview: String = text.chars().take(500).collect();
            return Err(format!("LLM API error ({status}): {preview}"));
        }

        let parsed: ChatCompletionResponse = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse LLM JSON response: {e}"))?;

        let message = parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message)
            .ok_or_else(|| "LLM returned empty `choices` array".to_string())?;

        Ok((message, parsed.usage))
    }
}

impl ChatBackend for LlmClient {
    fn chat<'a>(&'a self, messages: &'a [ChatMessage], tools_schema: &'a Value) -> ChatFuture<'a> {
        Box::pin(self.chat_impl(messages, tools_schema))
    }
}

fn resolve_api_key(cfg: &Config) -> (Option<String>, Option<String>) {
    let env_name = cfg.api_key_env.trim();
    if !env_name.is_empty() {
        if let Ok(val) = std::env::var(env_name) {
            if !val.trim().is_empty() {
                return (Some(val), None);
            }
        }
        if let Ok(fallback) = std::env::var("ZEROHERMES_API_KEY") {
            if !fallback.trim().is_empty() {
                return (Some(fallback), None);
            }
        }
        return (
            None,
            Some(format!(
                "environment variable `{env_name}` (configured in `api_key_env`) is not set or empty"
            )),
        );
    }

    if let Ok(fallback) = std::env::var("ZEROHERMES_API_KEY") {
        if !fallback.trim().is_empty() {
            return (Some(fallback), None);
        }
    }
    (None, None)
}

fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

fn resolve_path_relative_to(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

fn config_search_candidates(
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    home_dir: Option<&Path>,
    xdg_config_home: Option<&Path>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = cwd {
        candidates.push(dir.join(DEFAULT_CONFIG_FILE));
    }
    if let Some(dir) = exe_dir {
        let p = dir.join(DEFAULT_CONFIG_FILE);
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    if let Some(xdg) = xdg_config_home {
        let p = xdg.join("zerohermes").join(DEFAULT_CONFIG_FILE);
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    if let Some(home) = home_dir {
        let p = home
            .join(".config")
            .join("zerohermes")
            .join(DEFAULT_CONFIG_FILE);
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    }
    candidates
}

fn find_config_path_in(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.is_file()).cloned()
}

fn apply_env_overrides(cfg: &mut Config) {
    if let Ok(url) = std::env::var("ZEROHERMES_API_URL") {
        if !url.trim().is_empty() {
            cfg.api_url = url.trim().to_string();
        }
    }
    if let Ok(model) = std::env::var("ZEROHERMES_MODEL") {
        if !model.trim().is_empty() {
            cfg.model = model.trim().to_string();
        }
    }
    if let Ok(key_env) = std::env::var("ZEROHERMES_API_KEY_ENV") {
        if !key_env.trim().is_empty() {
            cfg.api_key_env = key_env.trim().to_string();
        }
    }
}

fn load_config_from_file(path: &Path) -> Result<ResolvedConfig, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "failed to read config `{}`: {e}\nHint: copy `zerohermes.toml.example` to `zerohermes.toml`.",
            path.display()
        )
    })?;
    let mut cfg: Config = toml::from_str(&raw)
        .map_err(|e| format!("failed to parse `{}`: {e}", path.display()))?;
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
        cfg,
    })
}

fn discover_and_load_config() -> Result<ResolvedConfig, String> {
    if let Ok(explicit) = std::env::var("ZEROHERMES_CONFIG") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return load_config_from_file(Path::new(trimmed));
        }
    }

    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);
    let xdg_config_home = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);

    let candidates = config_search_candidates(
        cwd.as_deref(),
        exe_dir.as_deref(),
        home_dir.as_deref(),
        xdg_config_home.as_deref(),
    );

    if let Some(found) = find_config_path_in(&candidates) {
        return load_config_from_file(&found);
    }

    // Optional pure-env fallback when launched from a client like T3 Code with provider env vars only.
    if let (Ok(api_url), Ok(model)) = (
        std::env::var("ZEROHERMES_API_URL"),
        std::env::var("ZEROHERMES_MODEL"),
    ) {
        if !api_url.trim().is_empty() && !model.trim().is_empty() {
            let api_key_env = std::env::var("ZEROHERMES_API_KEY_ENV").unwrap_or_default();
            let base_dir = home_dir
                .as_deref()
                .map(|h| h.join(".config").join("zerohermes"))
                .or(cwd)
                .unwrap_or_else(|| PathBuf::from("."));
            let cfg = Config {
                api_url: api_url.trim().to_string(),
                api_key_env: api_key_env.trim().to_string(),
                model: model.trim().to_string(),
                max_output_lines: default_max_output_lines(),
                max_output_chars: default_max_output_chars(),
                max_tool_iterations: default_max_tool_iterations(),
                db_path: default_db_path(),
                skills_dir: default_skills_dir(),
                soul_path: default_soul_path(),
                memory_path: default_memory_path(),
            };
            return Ok(ResolvedConfig {
                db_path: resolve_path_relative_to(&base_dir, &cfg.db_path),
                skills_dir: resolve_path_relative_to(&base_dir, &cfg.skills_dir),
                soul_path: resolve_path_relative_to(&base_dir, &cfg.soul_path),
                memory_path: resolve_path_relative_to(&base_dir, &cfg.memory_path),
                cfg,
            });
        }
    }

    let searched = candidates
        .iter()
        .map(|p| format!("  - {}", p.display()))
        .collect::<Vec<_>>()
        .join("\n");
    Err(format!(
        "could not locate `zerohermes.toml`. Searched:\n{searched}\nHint: copy `zerohermes.toml.example` to one of these paths or set `ZEROHERMES_CONFIG`."
    ))
}

/// Assembles the immutable, cache-friendly system prompt prefix:
/// 1. `SOUL.md`
/// 2. `MEMORY.md` (hot memory, capped at ~60 lines)
/// 3. Deterministic 1-line-per-skill `skills/` index
/// No timestamps or dynamic counters are included so LLM prefix prompt caching stays intact.
pub(crate) fn build_fixed_system_prompt(
    soul_path: &Path,
    memory_path: &Path,
    skills_dir: &Path,
) -> String {
    let soul = std::fs::read_to_string(soul_path)
        .unwrap_or_else(|_| "You are ZeroHermes, a concise terminal AI agent.".to_string());
    let hot_memory = memory::read_hot_memory(memory_path);
    let skills_index = skills::build_skills_index(skills_dir)
        .unwrap_or_else(|e| format!("(failed to index skills: {e})"));

    format!(
        "{}\n\n---\n\n# Hot Memory (MEMORY.md)\n{}\n\n---\n\n# Skills Index (use `read_skill` before executing an unfamiliar skill)\n{}",
        soul.trim(),
        hot_memory.trim(),
        skills_index.trim()
    )
}

pub(crate) fn planning_dir_for_checkpoint(cp: &Checkpoint, fallback_planning_dir: &Path) -> PathBuf {
    if let Some(wt_path) = cp.worktree_path.as_deref() {
        let candidate = worktree::planning_dir_for_worktree(Path::new(wt_path));
        if candidate.join("task_plan.md").is_file() || candidate.join("progress.md").is_file() {
            return candidate;
        }
    }
    fallback_planning_dir.to_path_buf()
}

pub(crate) fn reattach_checkpoint_worktree(
    cp: &Checkpoint,
    active_cwd: &mut PathBuf,
) -> Option<String> {
    let wt_path_str = cp.worktree_path.as_deref()?;
    let wt_path = PathBuf::from(wt_path_str);
    if wt_path.is_dir() {
        *active_cwd = wt_path.clone();
        let branch = cp
            .worktree_branch
            .as_deref()
            .unwrap_or("(unknown branch)");
        Some(format!(
            "Re-attached session cwd to worktree `{branch}` ({})",
            wt_path.display()
        ))
    } else {
        Some(format!(
            "Warning: checkpoint #{} references worktree `{wt_path_str}`, which no longer exists on disk; keeping cwd at {}.",
            cp.id,
            active_cwd.display()
        ))
    }
}

pub(crate) fn build_resume_prompt(cp: &Checkpoint, planning_dir: &Path) -> String {
    let effective_planning_dir = planning_dir_for_checkpoint(cp, planning_dir);
    let plan_path = effective_planning_dir.join("task_plan.md");
    let progress_path = effective_planning_dir.join("progress.md");

    let plan_content = std::fs::read_to_string(&plan_path).unwrap_or_else(|_| {
        format!(
            "(no plan file found at {}; continue from checkpoint metadata below)",
            plan_path.display()
        )
    });

    let progress_tail = std::fs::read_to_string(&progress_path)
        .ok()
        .map(|content| {
            let lines: Vec<&str> = content.lines().collect();
            let start = lines.len().saturating_sub(RESUME_PROGRESS_TAIL_LINES);
            lines[start..].join("\n")
        })
        .unwrap_or_else(|| "(no progress log recorded yet)".to_string());

    let worktree_block = match (cp.worktree_branch.as_deref(), cp.worktree_path.as_deref()) {
        (Some(branch), Some(path)) if Path::new(path).is_dir() => format!(
            "Worktree branch: {branch}\nWorktree path: {path} (active session cwd re-attached)\n"
        ),
        (Some(branch), Some(path)) => format!(
            "Worktree branch: {branch}\nWorktree path: {path} (missing on disk; continuing in base cwd)\n"
        ),
        _ => String::new(),
    };

    format!(
        "Resume interrupted multi-step task from crash-safe checkpoint.\n\n\
         Checkpoint ID: #{}\n\
         Task: {}\n\
         Last recorded step: {}\n\
         Last updated: {}\n\
         {worktree_block}\n\
         --- {} ---\n\
         {}\n\n\
         --- {} (recent) ---\n\
         {}\n\n\
         Pick up from the last recorded step and call `checkpoint_update` for checkpoint #{} as you make progress or complete/fail the task.",
        cp.id,
        cp.task,
        cp.step,
        cp.updated_at,
        plan_path.display(),
        plan_content.trim(),
        progress_path.display(),
        progress_tail.trim(),
        cp.id
    )
}

pub(crate) fn format_checkpoints_list(memory_store: &MemoryStore) -> Result<String, String> {
    let list = memory_store.recent_checkpoints(10)?;
    if list.is_empty() {
        return Ok("(no checkpoints recorded yet)".to_string());
    }
    let lines = list
        .into_iter()
        .map(|cp| {
            let wt_suffix = match cp.worktree_branch.as_deref() {
                Some(branch) => format!(" | worktree={branch}"),
                None => String::new(),
            };
            format!(
                "#{} [{}] {} | step={} | task={}{wt_suffix}",
                cp.id, cp.status, cp.updated_at, cp.step, cp.task
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    Ok(lines)
}

pub(crate) fn handle_worktrees_command(base_cwd: &Path, active_cwd: &Path) -> String {
    if !worktree::is_git_repo(base_cwd) {
        return format!(
            "Not a Git repository: `{}` (git worktree isolation is unavailable here).",
            base_cwd.display()
        );
    }

    let root = match worktree::repo_root(base_cwd) {
        Ok(r) => r,
        Err(e) => return format!("[worktrees error] {e}"),
    };

    match worktree::list_worktrees(&root) {
        Ok(list) if list.is_empty() => "(no active zerohermes worktrees)".to_string(),
        Ok(list) => {
            let active_canon =
                std::fs::canonicalize(active_cwd).unwrap_or_else(|_| active_cwd.to_path_buf());
            list.into_iter()
                .map(|wt| {
                    let wt_canon =
                        std::fs::canonicalize(&wt.path).unwrap_or_else(|_| wt.path.clone());
                    let marker = if wt_canon == active_canon {
                        " [active]"
                    } else {
                        ""
                    };
                    format!("- {} | {}{}", wt.branch, wt.path.display(), marker)
                })
                .collect::<Vec<_>>()
                .join("\n")
        }
        Err(e) => format!("[worktrees error] {e}"),
    }
}

pub(crate) fn parse_worktree_clean_args(input: &str) -> Result<(String, bool), String> {
    let rest = input
        .trim()
        .strip_prefix("/worktree-clean")
        .unwrap_or("")
        .trim();
    if rest.is_empty() {
        return Err("Usage: /worktree-clean <path-or-branch> [--force]".to_string());
    }

    let mut force = false;
    let mut targets = Vec::new();
    for token in rest.split_whitespace() {
        if token == "--force" || token == "-f" {
            force = true;
        } else {
            targets.push(token);
        }
    }

    if targets.len() != 1 {
        return Err("Usage: /worktree-clean <path-or-branch> [--force]".to_string());
    }

    Ok((targets[0].to_string(), force))
}

pub(crate) fn handle_worktree_clean_command(
    input: &str,
    base_cwd: &Path,
    active_cwd: &mut PathBuf,
) -> String {
    let (target, force) = match parse_worktree_clean_args(input) {
        Ok(parsed) => parsed,
        Err(usage) => return usage,
    };

    if !worktree::is_git_repo(base_cwd) {
        return format!(
            "Not a Git repository: `{}` (no git worktrees to clean).",
            base_cwd.display()
        );
    }

    let root = match worktree::repo_root(base_cwd) {
        Ok(r) => r,
        Err(e) => return format!("[worktree-clean error] {e}"),
    };

    let wt = match worktree::find_managed_worktree(&root, &target) {
        Ok(Some(wt)) => wt,
        Ok(None) => {
            return format!(
                "No active `zerohermes/` worktree matched `{target}`. Run `/worktrees` to list active worktrees."
            );
        }
        Err(e) => return format!("[worktree-clean error] {e}"),
    };

    let wt_canon = std::fs::canonicalize(&wt.path).unwrap_or_else(|_| wt.path.clone());
    let active_canon =
        std::fs::canonicalize(active_cwd.as_path()).unwrap_or_else(|_| active_cwd.clone());
    let was_active = active_canon == wt_canon || active_canon.starts_with(&wt_canon);

    match worktree::remove_worktree(&root, &wt.path, force) {
        Ok(()) => {
            if was_active {
                *active_cwd = base_cwd.to_path_buf();
                format!(
                    "Removed worktree `{}` ({}). Switched active session cwd back to `{}`.",
                    wt.branch,
                    wt.path.display(),
                    active_cwd.display()
                )
            } else {
                format!(
                    "Removed worktree `{}` ({}).",
                    wt.branch,
                    wt.path.display()
                )
            }
        }
        Err(e) => format!("[worktree-clean error] {e}"),
    }
}

/// Lightweight observer interface shared by both interactive/one-shot CLI mode and ACP v1 stdio mode.
pub(crate) trait TurnObserver: Send {
    fn on_tool_start(&mut self, call_id: &str, tool_name: &str, arguments: &str);
    fn on_tool_finish(&mut self, call_id: &str, tool_name: &str, output: &str, is_error: bool);
    fn on_assistant_message(&mut self, content: &str);
    fn on_loop_breaker(&mut self, diagnostic: &str);
    fn on_telemetry(&mut self, summary: &str);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TurnOutcome {
    Completed,
    LoopBreakerAborted,
    Cancelled,
}

struct CliTurnObserver;

impl TurnObserver for CliTurnObserver {
    fn on_tool_start(&mut self, _call_id: &str, tool_name: &str, _arguments: &str) {
        eprintln!("[tool] {tool_name} ...");
    }

    fn on_tool_finish(&mut self, _call_id: &str, _tool_name: &str, _output: &str, _is_error: bool) {}

    fn on_assistant_message(&mut self, content: &str) {
        println!("\n{content}");
    }

    fn on_loop_breaker(&mut self, diagnostic: &str) {
        eprintln!("{diagnostic}");
    }

    fn on_telemetry(&mut self, summary: &str) {
        eprintln!("{summary}");
    }
}

fn is_cancelled(cancel_rx: &Option<&mut watch::Receiver<bool>>) -> bool {
    cancel_rx.as_ref().map(|rx| *rx.borrow()).unwrap_or(false)
}

async fn wait_for_cancel(cancel_rx: &mut Option<&mut watch::Receiver<bool>>) {
    match cancel_rx {
        Some(rx) => loop {
            if *rx.borrow() {
                return;
            }
            if rx.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        },
        None => std::future::pending::<()>().await,
    }
}

/// Shared Reason -> Act -> Observe turn runner used by both CLI mode and ACP v1 mode.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_agent_turn<B, O>(
    client: &B,
    messages: &mut Vec<ChatMessage>,
    tools_schema: &Value,
    tool_ctx: &mut ToolContext<'_>,
    user_input: &str,
    max_iterations: usize,
    session_telemetry: &mut SessionTelemetry,
    observer: &mut O,
    mut cancel_rx: Option<&mut watch::Receiver<bool>>,
) -> Result<TurnOutcome, String>
where
    B: ChatBackend + ?Sized,
    O: TurnObserver + ?Sized,
{
    if is_cancelled(&cancel_rx) {
        return Ok(TurnOutcome::Cancelled);
    }

    messages.push(ChatMessage {
        role: "user".to_string(),
        content: Some(user_input.to_string()),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    let mut turn_telemetry = TurnTelemetry::default();
    let mut loop_breaker = LoopBreaker::default();

    for _iter in 1..=max_iterations {
        if is_cancelled(&cancel_rx) {
            if turn_telemetry.llm_turns > 0 {
                session_telemetry.add_turn(&turn_telemetry);
                observer.on_telemetry(&turn_telemetry.format_summary());
            }
            return Ok(TurnOutcome::Cancelled);
        }

        let chat_result = tokio::select! {
            biased;
            _ = wait_for_cancel(&mut cancel_rx) => {
                if turn_telemetry.llm_turns > 0 {
                    session_telemetry.add_turn(&turn_telemetry);
                    observer.on_telemetry(&turn_telemetry.format_summary());
                }
                return Ok(TurnOutcome::Cancelled);
            }
            res = client.chat(messages, tools_schema) => res,
        };

        let (assistant_msg, usage) = chat_result?;
        turn_telemetry.record(usage.as_ref());

        let pending_calls = assistant_msg.tool_calls.clone().unwrap_or_default();
        messages.push(assistant_msg.clone());

        if pending_calls.is_empty() {
            let reply = assistant_msg.content.unwrap_or_default();
            observer.on_assistant_message(&reply);
            session_telemetry.add_turn(&turn_telemetry);
            observer.on_telemetry(&turn_telemetry.format_summary());
            return Ok(TurnOutcome::Completed);
        }

        let mut tripped: Option<LoopBreakerTripped> = None;
        let mut cancelled = false;

        for call in pending_calls {
            if tripped.is_some() {
                // Keep OpenAI tool_call_id history balanced if an earlier call tripped the breaker.
                messages.push(ChatMessage {
                    role: "tool".to_string(),
                    content: Some("SKIPPED: aborted by loop breaker".to_string()),
                    tool_calls: None,
                    tool_call_id: Some(call.id),
                    name: Some(call.function.name),
                });
                continue;
            }

            if cancelled || is_cancelled(&cancel_rx) {
                cancelled = true;
                messages.push(ChatMessage {
                    role: "tool".to_string(),
                    content: Some("CANCELLED: turn cancelled by client".to_string()),
                    tool_calls: None,
                    tool_call_id: Some(call.id),
                    name: Some(call.function.name),
                });
                continue;
            }

            observer.on_tool_start(&call.id, &call.function.name, &call.function.arguments);

            let exec_opt = tokio::select! {
                biased;
                _ = wait_for_cancel(&mut cancel_rx) => None,
                exec = tools::execute_tool(&call.function.name, &call.function.arguments, tool_ctx) => Some(exec),
            };

            let Some(exec) = exec_opt else {
                cancelled = true;
                observer.on_tool_finish(
                    &call.id,
                    &call.function.name,
                    "Cancelled by client",
                    true,
                );
                messages.push(ChatMessage {
                    role: "tool".to_string(),
                    content: Some("CANCELLED: turn cancelled by client".to_string()),
                    tool_calls: None,
                    tool_call_id: Some(call.id),
                    name: Some(call.function.name),
                });
                continue;
            };

            observer.on_tool_finish(
                &call.id,
                &call.function.name,
                &exec.output,
                exec.is_error,
            );

            if exec.is_error {
                tripped = loop_breaker.record_error(
                    &call.function.name,
                    &call.function.arguments,
                    &exec.output,
                );
            } else {
                loop_breaker.record_success();
            }

            messages.push(ChatMessage {
                role: "tool".to_string(),
                content: Some(exec.output),
                tool_calls: None,
                tool_call_id: Some(call.id),
                name: Some(call.function.name),
            });
        }

        if cancelled {
            session_telemetry.add_turn(&turn_telemetry);
            observer.on_telemetry(&turn_telemetry.format_summary());
            return Ok(TurnOutcome::Cancelled);
        }

        if let Some(reason) = tripped {
            let diagnostic = reason.diagnostic_message();
            observer.on_loop_breaker(&diagnostic);
            session_telemetry.add_turn(&turn_telemetry);
            observer.on_telemetry(&turn_telemetry.format_summary());
            return Ok(TurnOutcome::LoopBreakerAborted);
        }
    }

    session_telemetry.add_turn(&turn_telemetry);
    observer.on_telemetry(&turn_telemetry.format_summary());
    Err(format!(
        "reached max tool iterations ({max_iterations}) without final response"
    ))
}

#[derive(Debug, PartialEq, Eq)]
enum CliMode {
    Interactive,
    OneShot(String),
    Acp,
    Help,
    Version,
}

fn parse_cli_args(args: &[String]) -> CliMode {
    match args {
        [] => CliMode::Interactive,
        [flag] if flag == "--acp" => CliMode::Acp,
        [flag] if flag == "--help" || flag == "-h" => CliMode::Help,
        [flag] if flag == "--version" || flag == "-V" => CliMode::Version,
        _ => CliMode::OneShot(args.join(" ")),
    }
}

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("zerohermes error: {err}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    let cli_args: Vec<String> = std::env::args().skip(1).collect();
    let mode = parse_cli_args(&cli_args);

    match mode {
        CliMode::Version => {
            println!("zerohermes {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        CliMode::Help => {
            println!(
                "ZeroHermes v{}\n\n\
                 Usage:\n\
                   zerohermes               Start interactive CLI mode\n\
                   zerohermes \"<prompt>\"    Run a single one-shot prompt\n\
                   zerohermes --acp         Run Agent Client Protocol (ACP v1) server over stdio\n\
                   zerohermes --version     Print version\n\
                   zerohermes --help        Show this help",
                env!("CARGO_PKG_VERSION")
            );
            return Ok(());
        }
        CliMode::Acp => {
            let resolved = discover_and_load_config()?;
            let client: Arc<dyn ChatBackend> =
                Arc::new(LlmClient::from_config(&resolved.cfg, false)?);
            let memory_store = Arc::new(MemoryStore::open(&resolved.db_path)?);
            let runtime = Arc::new(acp::AcpRuntime::new(resolved, client, memory_store));
            return acp::run_acp_stdio(runtime).await;
        }
        CliMode::OneShot(_) | CliMode::Interactive => {}
    }

    let resolved = discover_and_load_config()?;
    let client = LlmClient::from_config(&resolved.cfg, true)?;
    let memory_store = MemoryStore::open(&resolved.db_path)?;

    let base_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut active_cwd = base_cwd.clone();
    let planning_dir = base_cwd.join(DEFAULT_PLANNING_DIR);

    let tools_schema = tools::tool_definitions();
    let max_output_lines = resolved.cfg.max_output_lines.max(1);
    let max_output_chars = resolved.cfg.max_output_chars.max(256);

    let system_prompt = build_fixed_system_prompt(
        &resolved.soul_path,
        &resolved.memory_path,
        &resolved.skills_dir,
    );
    let mut messages = vec![system_chat_message(system_prompt)];
    let mut session_telemetry = SessionTelemetry::default();
    let mut observer = CliTurnObserver;

    if let CliMode::OneShot(prompt) = mode {
        let mut tool_ctx = ToolContext {
            memory: &memory_store,
            skills_dir: &resolved.skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut active_cwd,
            max_output_lines,
            max_output_chars,
        };
        run_agent_turn(
            &client,
            &mut messages,
            &tools_schema,
            &mut tool_ctx,
            &prompt,
            resolved.cfg.max_tool_iterations,
            &mut session_telemetry,
            &mut observer,
            None,
        )
        .await?;
        return Ok(());
    }

    eprintln!(
        "ZeroHermes v{} | model={} | max_output_lines={} | commands: /stats /resume /skills /checkpoints /worktrees /worktree-clean /reset /exit",
        env!("CARGO_PKG_VERSION"),
        resolved.cfg.model,
        resolved.cfg.max_output_lines
    );

    if let Ok(active_checkpoints) = memory_store.in_progress_checkpoints() {
        if !active_checkpoints.is_empty() {
            eprintln!(
                "[recovery] Found {} in_progress checkpoint(s):",
                active_checkpoints.len()
            );
            for cp in &active_checkpoints {
                let plan_path = planning_dir_for_checkpoint(cp, &planning_dir).join("task_plan.md");
                let wt_note = match cp.worktree_branch.as_deref() {
                    Some(b) => format!(" | worktree: {b}"),
                    None => String::new(),
                };
                eprintln!(
                    "  - #{}: `{}` | last step: {} | plan: {}{wt_note}",
                    cp.id,
                    cp.task,
                    cp.step,
                    plan_path.display()
                );
            }
            eprintln!("[recovery] Run `/resume` to pick up the latest in_progress task.");
        }
    }

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin).lines();
    let mut stdout = io::stdout();

    loop {
        stdout
            .write_all(b"\n> ")
            .await
            .map_err(|e| format!("stdout error: {e}"))?;
        stdout
            .flush()
            .await
            .map_err(|e| format!("stdout flush error: {e}"))?;

        let Some(line) = reader
            .next_line()
            .await
            .map_err(|e| format!("stdin read error: {e}"))?
        else {
            break;
        };

        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        if input == "/worktree-clean" || input.starts_with("/worktree-clean ") {
            let rendered = handle_worktree_clean_command(input, &base_cwd, &mut active_cwd);
            println!("{rendered}");
            continue;
        }

        match input {
            "/exit" | "/quit" => break,
            "/stats" => {
                println!("{}", session_telemetry.format_stats());
            }
            "/worktrees" => {
                println!("{}", handle_worktrees_command(&base_cwd, &active_cwd));
            }
            "/resume" => match memory_store.latest_in_progress_checkpoint() {
                Ok(Some(cp)) => {
                    if let Some(note) = reattach_checkpoint_worktree(&cp, &mut active_cwd) {
                        eprintln!("[resume] {note}");
                    }
                    let resume_prompt = build_resume_prompt(&cp, &planning_dir);
                    eprintln!(
                        "[resume] Loading checkpoint #{}: `{}` (last step: {}) into user turn...",
                        cp.id, cp.task, cp.step
                    );
                    let mut tool_ctx = ToolContext {
                        memory: &memory_store,
                        skills_dir: &resolved.skills_dir,
                        planning_dir: &planning_dir,
                        cwd: &mut active_cwd,
                        max_output_lines,
                        max_output_chars,
                    };
                    if let Err(err) = run_agent_turn(
                        &client,
                        &mut messages,
                        &tools_schema,
                        &mut tool_ctx,
                        &resume_prompt,
                        resolved.cfg.max_tool_iterations,
                        &mut session_telemetry,
                        &mut observer,
                        None,
                    )
                    .await
                    {
                        eprintln!("[error] {err}");
                    }
                }
                Ok(None) => println!("(no in_progress checkpoints found to resume)"),
                Err(e) => eprintln!("[resume error] {e}"),
            },
            "/reset" => {
                let fresh_prefix = build_fixed_system_prompt(
                    &resolved.soul_path,
                    &resolved.memory_path,
                    &resolved.skills_dir,
                );
                messages.clear();
                messages.push(system_chat_message(fresh_prefix));
                active_cwd = base_cwd.clone();
                eprintln!("[reset] conversation cleared and fixed system prompt rebuilt.");
            }
            "/skills" => {
                let counts = memory_store.get_skill_usage_counts().unwrap_or_default();
                match skills::format_skills_with_usage(&resolved.skills_dir, &counts) {
                    Ok(idx) => println!("{idx}"),
                    Err(e) => eprintln!("[skills error] {e}"),
                }
            }
            "/checkpoints" => match format_checkpoints_list(&memory_store) {
                Ok(rendered) => println!("{rendered}"),
                Err(e) => eprintln!("[checkpoints error] {e}"),
            },
            _ => {
                let mut tool_ctx = ToolContext {
                    memory: &memory_store,
                    skills_dir: &resolved.skills_dir,
                    planning_dir: &planning_dir,
                    cwd: &mut active_cwd,
                    max_output_lines,
                    max_output_chars,
                };
                if let Err(err) = run_agent_turn(
                    &client,
                    &mut messages,
                    &tools_schema,
                    &mut tool_ctx,
                    input,
                    resolved.cfg.max_tool_iterations,
                    &mut session_telemetry,
                    &mut observer,
                    None,
                )
                .await
                {
                    eprintln!("[error] {err}");
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_completions_url_normalizes_trailing_slash() {
        assert_eq!(
            chat_completions_url("https://openrouter.ai/api/v1"),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://openrouter.ai/api/v1/"),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8000/v1/chat/completions"),
            "http://127.0.0.1:8000/v1/chat/completions"
        );
    }

    #[test]
    fn cli_arg_parsing_handles_acp_interactive_and_one_shot() {
        assert_eq!(parse_cli_args(&[]), CliMode::Interactive);
        assert_eq!(parse_cli_args(&["--acp".to_string()]), CliMode::Acp);
        assert_eq!(parse_cli_args(&["--version".to_string()]), CliMode::Version);
        assert_eq!(parse_cli_args(&["--help".to_string()]), CliMode::Help);
        assert_eq!(
            parse_cli_args(&["hello".to_string(), "world".to_string()]),
            CliMode::OneShot("hello world".to_string())
        );
    }

    #[test]
    fn config_discovery_checks_cwd_exe_and_home_config_in_order() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("zerohermes_cfg_discover_{nanos}"));
        let cwd = root.join("cwd");
        let exe = root.join("bin");
        let home = root.join("home");
        std::fs::create_dir_all(&cwd).unwrap();
        std::fs::create_dir_all(&exe).unwrap();
        std::fs::create_dir_all(home.join(".config/zerohermes")).unwrap();

        let candidates = config_search_candidates(Some(&cwd), Some(&exe), Some(&home), None);
        assert_eq!(candidates.len(), 3);
        assert!(find_config_path_in(&candidates).is_none());

        // Fallback to ~/.config/zerohermes/zerohermes.toml
        let home_cfg = home.join(".config/zerohermes/zerohermes.toml");
        std::fs::write(&home_cfg, "api_url = \"http://localhost\"\nmodel = \"m\"\n").unwrap();
        assert_eq!(find_config_path_in(&candidates), Some(home_cfg));

        // Executable dir takes precedence over home config
        let exe_cfg = exe.join("zerohermes.toml");
        std::fs::write(&exe_cfg, "api_url = \"http://localhost\"\nmodel = \"m\"\n").unwrap();
        assert_eq!(find_config_path_in(&candidates), Some(exe_cfg));

        // CWD takes highest precedence
        let cwd_cfg = cwd.join("zerohermes.toml");
        std::fs::write(&cwd_cfg, "api_url = \"http://localhost\"\nmodel = \"m\"\n").unwrap();
        assert_eq!(find_config_path_in(&candidates), Some(cwd_cfg));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fixed_system_prompt_keeps_order_soul_memory_skills() {
        let prompt = build_fixed_system_prompt(
            Path::new("SOUL.md"),
            Path::new("MEMORY.md"),
            Path::new("skills"),
        );
        let soul_idx = prompt.find("ZeroHermes").expect("soul present");
        let mem_idx = prompt.find("# Hot Memory (MEMORY.md)").expect("memory present");
        let skills_idx = prompt.find("# Skills Index").expect("skills present");
        assert!(soul_idx < mem_idx && mem_idx < skills_idx);
    }

    #[test]
    fn telemetry_parses_nested_and_top_level_and_missing_cache_fields() {
        let nested_json = r#"{
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 150,
                "prompt_tokens_details": { "cached_tokens": 900 }
            }
        }"#;
        let resp: ChatCompletionResponse =
            serde_json::from_str(nested_json).expect("parse nested usage");
        let u = resp.usage.expect("usage present");
        assert_eq!(u.prompt_tokens, 1200);
        assert_eq!(u.completion_tokens, 150);
        assert_eq!(u.cached_input_tokens(), 900);

        let top_cached: Usage = serde_json::from_str(
            r#"{"prompt_tokens": 500, "completion_tokens": 50, "cached_tokens": 300}"#,
        )
        .expect("parse top-level cached_tokens");
        assert_eq!(top_cached.cached_input_tokens(), 300);

        let anthropic_cached: Usage = serde_json::from_str(
            r#"{"prompt_tokens": 800, "completion_tokens": 80, "cache_read_input_tokens": 640}"#,
        )
        .expect("parse cache_read_input_tokens");
        assert_eq!(anthropic_cached.cached_input_tokens(), 640);

        let missing_json = r#"{
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 200}
        }"#;
        let resp_missing: ChatCompletionResponse =
            serde_json::from_str(missing_json).expect("parse missing fields");
        let u_missing = resp_missing.usage.expect("usage present");
        assert_eq!(u_missing.prompt_tokens, 200);
        assert_eq!(u_missing.completion_tokens, 0);
        assert_eq!(u_missing.cached_input_tokens(), 0);

        let no_usage_json =
            r#"{"choices": [{"message": {"role": "assistant", "content": "hi"}}]}"#;
        let resp_none: ChatCompletionResponse =
            serde_json::from_str(no_usage_json).expect("parse without usage");
        assert!(resp_none.usage.is_none());

        let mut turn = TurnTelemetry::default();
        turn.record(Some(&u));
        turn.record(Some(&u_missing));
        assert_eq!(
            turn.format_summary(),
            "[telemetry] in: 1400 (cached: 900) | out: 150 | turns: 2"
        );

        let mut session = SessionTelemetry::default();
        session.add_turn(&turn);
        assert_eq!(session.llm_turns, 2);
        assert_eq!(session.user_turns, 1);
        assert!((session.cache_hit_ratio_pct() - (900.0 / 1400.0 * 100.0)).abs() < 0.01);
    }

    #[test]
    fn loop_breaker_trips_on_two_identical_or_three_consecutive_errors() {
        let mut lb = LoopBreaker::default();
        assert!(lb
            .record_error("read_file", r#"{"path": "missing.txt"}"#, "ERROR: not found")
            .is_none());
        let tripped = lb
            .record_error("read_file", r#"{"path":"missing.txt"}"#, "ERROR: not found")
            .expect("must trip on 2nd identical failure");
        assert!(matches!(
            tripped,
            LoopBreakerTripped::RepeatedIdenticalCall { ref tool_name, .. } if tool_name == "read_file"
        ));
        assert!(tripped.diagnostic_message().contains("failed 2 times in a row"));

        let mut lb2 = LoopBreaker::default();
        assert!(lb2
            .record_error("read_file", r#"{"path":"a"}"#, "ERROR: missing a")
            .is_none());
        assert!(lb2
            .record_error("bash_exec", r#"{"command":"false"}"#, "[exit_code=1]")
            .is_none());
        let tripped3 = lb2
            .record_error("read_skill", r#"{"name":"nope"}"#, "ERROR: skill not found")
            .expect("must trip on 3rd consecutive error");
        assert!(matches!(
            tripped3,
            LoopBreakerTripped::ConsecutiveErrors { count: 3, ref tool_name, .. } if tool_name == "read_skill"
        ));

        let mut lb3 = LoopBreaker::default();
        assert!(lb3
            .record_error("read_file", r#"{"path":"a"}"#, "ERROR: missing a")
            .is_none());
        lb3.record_success();
        assert!(lb3
            .record_error("read_file", r#"{"path":"a"}"#, "ERROR: missing a")
            .is_none());
    }

    #[test]
    fn resume_prompt_includes_checkpoint_and_plan_without_mutating_system_prefix() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let planning_dir = std::env::temp_dir().join(format!("zerohermes_resume_test_{nanos}"));
        std::fs::create_dir_all(&planning_dir).expect("mkdir");
        std::fs::write(
            planning_dir.join("task_plan.md"),
            "# Plan\n- [x] Step 1\n- [ ] Step 2\n",
        )
        .expect("write plan");

        let cp = Checkpoint {
            id: 7,
            task: "Deploy service".to_string(),
            status: "in_progress".to_string(),
            step: "Step 1 complete".to_string(),
            updated_at: "2026-12-12T03:45:00Z".to_string(),
            worktree_path: None,
            worktree_branch: None,
        };
        let prompt = build_resume_prompt(&cp, &planning_dir);
        assert!(prompt.contains("Checkpoint ID: #7"));
        assert!(prompt.contains("Deploy service"));
        assert!(prompt.contains("Step 1 complete"));
        assert!(prompt.contains("- [ ] Step 2"));

        let _ = std::fs::remove_dir_all(&planning_dir);
    }

    #[test]
    fn worktree_cli_commands_parse_and_degrade_gracefully_outside_git() {
        assert_eq!(
            parse_worktree_clean_args("/worktree-clean zerohermes/foo-1234"),
            Ok(("zerohermes/foo-1234".to_string(), false))
        );
        assert_eq!(
            parse_worktree_clean_args("/worktree-clean zerohermes/foo-1234 --force"),
            Ok(("zerohermes/foo-1234".to_string(), true))
        );
        assert_eq!(
            parse_worktree_clean_args("/worktree-clean --force /tmp/wt"),
            Ok(("/tmp/wt".to_string(), true))
        );
        assert!(parse_worktree_clean_args("/worktree-clean").is_err());

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let non_git = std::env::temp_dir().join(format!("zerohermes_cli_nongit_{nanos}"));
        std::fs::create_dir_all(&non_git).expect("mkdir");

        let list_msg = handle_worktrees_command(&non_git, &non_git);
        assert!(list_msg.contains("Not a Git repository"));

        let mut active = non_git.clone();
        let clean_msg =
            handle_worktree_clean_command("/worktree-clean zerohermes/x", &non_git, &mut active);
        assert!(clean_msg.contains("Not a Git repository"));

        let _ = std::fs::remove_dir_all(&non_git);
    }
}
