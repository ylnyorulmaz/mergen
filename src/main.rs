mod acp;
mod axi;
mod config;
#[cfg(feature = "cron")]
mod cron;
mod delegate;
mod evidence;
mod gauge;
#[cfg(feature = "mcp")]
mod mcp;
mod memory;
mod playbooks;
mod skills;
mod tools;
mod verify;
#[cfg(feature = "web")]
mod web;
mod worktree;

pub(crate) use config::{Config, ResolvedConfig};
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

pub(crate) const DEFAULT_PLANNING_DIR: &str = ".planning";
const RESUME_PROGRESS_TAIL_LINES: usize = 20;
/// OpenRouter caps `session_id` at 256 characters.
const MAX_SESSION_ID_CHARS: usize = 256;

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

/// The MCP servers of a session. Without `--features mcp` this is an empty
/// placeholder, so no MCP code is compiled in at all.
#[cfg(feature = "mcp")]
pub(crate) type SessionMcp = mcp::McpManager;
/// The MCP servers of a session. Without `--features mcp` this is an empty
/// placeholder, so no MCP code is compiled in at all.
#[cfg(not(feature = "mcp"))]
pub(crate) type SessionMcp = NoMcp;

/// Stand-in for the MCP manager in builds without the `mcp` feature.
#[cfg(not(feature = "mcp"))]
#[derive(Debug, Default)]
pub(crate) struct NoMcp;

#[cfg(not(feature = "mcp"))]
impl NoMcp {
    /// Warns (on stderr) when servers are configured but cannot be used.
    pub(crate) fn from_config(cfg: &config::Config, _cwd: &Path) -> Self {
        if cfg.mcp.as_ref().is_some_and(|m| !m.servers.is_empty()) {
            eprintln!(
                "[mcp] `[mcp.servers.*]` is configured but this binary was built without `--features mcp`; ignoring it"
            );
        }
        Self
    }

    pub(crate) fn server_names(&self) -> Vec<String> {
        Vec::new()
    }

    pub(crate) async fn shutdown_all(&self) {}
}

/// The scheduled jobs of a workspace. Without `--features cron` this is an
/// empty placeholder, so no cron code is compiled in at all.
#[cfg(feature = "cron")]
pub(crate) type SessionCron = cron::CronService;
/// The scheduled jobs of a workspace. Without `--features cron` this is an
/// empty placeholder, so no cron code is compiled in at all.
#[cfg(not(feature = "cron"))]
pub(crate) type SessionCron = NoCron;

/// Stand-in for the cron service in builds without the `cron` feature.
#[cfg(not(feature = "cron"))]
#[derive(Debug, Default)]
pub(crate) struct NoCron;

#[cfg(not(feature = "cron"))]
impl NoCron {
    /// Warns (on stderr) when `[cron]` is configured but cannot be used.
    pub(crate) fn from_config(cfg: &config::Config, _workspace_root: &Path) -> Self {
        if cfg.cron.is_some() {
            eprintln!(
                "[cron] `[cron]` is configured but this binary was built without `--features cron`; ignoring it"
            );
        }
        Self
    }
}

/// The single static line that announces the cron tools. Present exactly
/// when the binary is built with `--features cron`.
pub(crate) const CRON_PROMPT_LINE: &str =
    "Cron tools available: cron_add (in=5m / every=15m), cron_list, cron_remove.";

/// Names of the usable MCP servers in `cfg` (always empty without the
/// `mcp` feature). Decides whether the MCP meta-tools are offered at all.
pub(crate) fn configured_mcp_servers(cfg: &config::Config) -> Vec<String> {
    #[cfg(feature = "mcp")]
    {
        mcp::valid_server_names(cfg)
    }
    #[cfg(not(feature = "mcp"))]
    {
        let _ = cfg;
        Vec::new()
    }
}

/// The single static line that announces lazily started MCP servers.
pub(crate) fn mcp_prompt_line(servers: &[String]) -> Option<String> {
    if servers.is_empty() {
        return None;
    }
    Some(format!(
        "Configured MCP servers (lazy): {}. Use mcp_list -> mcp_inspect -> mcp_call.",
        servers.join(", ")
    ))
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
    /// OpenRouter sticky-routing key. Omitted entirely for other providers.
    #[serde(skip_serializing_if = "Option::is_none")]
    session_id: Option<&'a str>,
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
    /// Cost of the call in USD, when the provider reports it (OpenRouter).
    #[serde(default)]
    pub(crate) cost: Option<f64>,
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
    /// Context size (prompt + completion) of the latest call with usage data.
    pub(crate) last_context_tokens: u64,
    /// Sum of provider-reported call costs, and how many calls reported one.
    pub(crate) reported_cost_usd: f64,
    pub(crate) reported_cost_calls: u64,
    /// Wall-clock time spent inside the turn.
    pub(crate) elapsed: Duration,
}

impl TurnTelemetry {
    pub(crate) fn record(&mut self, usage: Option<&Usage>) {
        self.llm_turns += 1;
        if let Some(u) = usage {
            self.prompt_tokens += u.prompt_tokens;
            self.cached_tokens += u.cached_input_tokens();
            self.completion_tokens += u.completion_tokens;
            let context = u.prompt_tokens + u.completion_tokens;
            if context > 0 {
                self.last_context_tokens = context;
            }
            if let Some(cost) = u.cost.filter(|c| c.is_finite() && *c >= 0.0) {
                self.reported_cost_usd += cost;
                self.reported_cost_calls += 1;
            }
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
    /// Token usage and turns spent inside `delegate` sub-agents.
    pub(crate) delegate_prompt_tokens: u64,
    pub(crate) delegate_cached_tokens: u64,
    pub(crate) delegate_completion_tokens: u64,
    pub(crate) delegate_turns: u64,
    /// Context size of the main agent's latest call.
    pub(crate) last_context_tokens: u64,
    /// Provider-reported cost (delegates included) and how many calls had one.
    pub(crate) reported_cost_usd: f64,
    pub(crate) reported_cost_calls: u64,
    /// Time spent working inside turns (idle time at the prompt excluded).
    pub(crate) active: Duration,
}

impl SessionTelemetry {
    pub(crate) fn add_turn(&mut self, turn: &TurnTelemetry) {
        self.prompt_tokens += turn.prompt_tokens;
        self.cached_tokens += turn.cached_tokens;
        self.completion_tokens += turn.completion_tokens;
        self.llm_turns += turn.llm_turns;
        self.user_turns += 1;
        if turn.last_context_tokens > 0 {
            self.last_context_tokens = turn.last_context_tokens;
        }
        self.reported_cost_usd += turn.reported_cost_usd;
        self.reported_cost_calls += turn.reported_cost_calls;
        self.active += turn.elapsed;
    }

    /// Merges a delegate sub-agent's usage into the parent session totals.
    pub(crate) fn add_delegate_usage(&mut self, usage: &delegate::DelegateUsage) {
        self.delegate_prompt_tokens += usage.prompt_tokens;
        self.delegate_cached_tokens += usage.cached_tokens;
        self.delegate_completion_tokens += usage.completion_tokens;
        self.delegate_turns += usage.turns;

        self.prompt_tokens += usage.prompt_tokens;
        self.cached_tokens += usage.cached_tokens;
        self.completion_tokens += usage.completion_tokens;
        self.llm_turns += usage.turns;
        self.reported_cost_usd += usage.reported_cost_usd;
        self.reported_cost_calls += usage.reported_cost_calls;
    }

    /// Clears every counter, as `/reset` does: tokens, cache, turns, delegate
    /// usage, cost and elapsed time all start again from zero.
    pub(crate) fn reset(&mut self) {
        *self = SessionTelemetry::default();
    }

    /// Estimated session cost in USD (see [`gauge::estimate_cost`]).
    pub(crate) fn cost_usd(&self, pricing: Option<&config::PricingConfig>) -> Option<f64> {
        gauge::estimate_cost(
            pricing,
            self.prompt_tokens,
            self.cached_tokens,
            self.completion_tokens,
            self.reported_cost_usd,
            self.reported_cost_calls,
        )
    }

    /// Seconds spent working in this session.
    pub(crate) fn elapsed_secs(&self) -> u64 {
        self.active.as_secs()
    }

    /// `/stats` footer with the estimated cost and the active time.
    pub(crate) fn format_cost_and_time(&self, pricing: Option<&config::PricingConfig>) -> String {
        let cost = self
            .cost_usd(pricing)
            .map(|c| format!("${}", gauge::format_cost(c)))
            .unwrap_or_else(|| "n/a (set [pricing] in mergen.toml)".to_string());
        format!(
            "- Estimated cost:    {cost}\n- Active time:       {}",
            gauge::format_elapsed(self.elapsed_secs())
        )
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
            "Mergen Session Telemetry:\n\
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

    /// Session telemetry plus the delegate sub-agent breakdown.
    pub(crate) fn format_stats_with_delegate(&self) -> String {
        format!(
            "{}\n\
             - Delegate turns:    {}\n\
             - Delegate tokens:   {} in (cached: {}) / {} out",
            self.format_stats(),
            self.delegate_turns,
            self.delegate_prompt_tokens,
            self.delegate_cached_tokens,
            self.delegate_completion_tokens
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
    fn chat<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        tools_schema: &'a Value,
        session_id: Option<&'a str>,
    ) -> ChatFuture<'a>;
}

/// A classified failure of a chat-completions request.
///
/// The variant decides whether the request is retried: only [`LlmError::Retryable`]
/// is, so a bad key or a malformed request fails fast instead of burning
/// attempts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LlmError {
    /// Rate limit (429), timeout (408), server error (5xx) or a transient
    /// network failure. `retry_after` carries the server's `Retry-After` hint.
    Retryable {
        message: String,
        retry_after: Option<Duration>,
    },
    /// 401/403: the key is missing, invalid or lacks access. Never retried.
    Auth(String),
    /// Any other 4xx: the request itself is wrong. Never retried.
    BadRequest(String),
    /// The provider answered 2xx but the body was not a usable response.
    Parse(String),
    /// A local problem such as a missing API key. Never retried.
    Config(String),
}

impl LlmError {
    /// Classifies a non-success HTTP status.
    pub(crate) fn from_status(
        status: reqwest::StatusCode,
        body: &str,
        retry_after: Option<Duration>,
    ) -> Self {
        let preview: String = body.chars().take(500).collect();
        let message = format!("LLM API error ({status}): {preview}");
        match status.as_u16() {
            401 | 403 => LlmError::Auth(message),
            408 | 429 | 500..=599 => LlmError::Retryable {
                message,
                retry_after,
            },
            _ => LlmError::BadRequest(message),
        }
    }
}

impl std::fmt::Display for LlmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LlmError::Retryable { message, .. }
            | LlmError::Auth(message)
            | LlmError::BadRequest(message)
            | LlmError::Parse(message)
            | LlmError::Config(message) => f.write_str(message),
        }
    }
}

/// Retry schedule for transient LLM failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RetryPolicy {
    /// Total attempts, the first one included.
    pub(crate) max_attempts: u32,
    /// Delay before the first retry; doubled on every further retry.
    pub(crate) base_delay: Duration,
    /// Upper bound for the exponential delay.
    pub(crate) max_delay: Duration,
    /// Upper bound for a server-provided `Retry-After`.
    pub(crate) max_retry_after: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 4,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(8),
            max_retry_after: Duration::from_secs(30),
        }
    }
}

impl RetryPolicy {
    /// Delay before retry number `retry` (0-based).
    ///
    /// A `Retry-After` hint wins (capped). Otherwise the delay grows
    /// exponentially and gets "equal jitter": a random point in the upper half
    /// of the window, so concurrent clients do not retry in lockstep.
    pub(crate) fn delay_for(&self, retry: u32, retry_after: Option<Duration>) -> Duration {
        if let Some(hint) = retry_after {
            return hint.min(self.max_retry_after);
        }
        let factor = 1u32.checked_shl(retry.min(16)).unwrap_or(u32::MAX);
        let window = self
            .base_delay
            .checked_mul(factor)
            .unwrap_or(self.max_delay)
            .min(self.max_delay);
        let half = window / 2;
        half + half.mul_f64(jitter_unit())
    }
}

/// A pseudo-random number in `[0, 1)` for retry jitter.
///
/// `RandomState` is seeded from the OS, so no extra crate is needed.
fn jitter_unit() -> f64 {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(SEQ.fetch_add(1, Ordering::Relaxed));
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default(),
    );
    (hasher.finish() >> 11) as f64 / (1u64 << 53) as f64
}

/// Parses a `Retry-After` header given in seconds. HTTP-date values are not
/// supported and fall back to the exponential schedule.
pub(crate) fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    let raw = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    let seconds: f64 = raw.trim().parse().ok()?;
    (seconds.is_finite() && seconds >= 0.0).then(|| Duration::from_secs_f64(seconds))
}

/// Time allowed to establish the TCP/TLS connection to the provider.
const LLM_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// Longest silence allowed between two reads of the response; a long
/// generation that keeps sending data is never cut off.
const LLM_READ_TIMEOUT: Duration = Duration::from_secs(120);

pub(crate) struct LlmClient {
    http: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
    api_key_error: Option<String>,
    model: String,
    /// Whether the endpoint is OpenRouter and therefore supports `session_id` sticky routing.
    is_openrouter: bool,
    retry: RetryPolicy,
}

impl LlmClient {
    pub(crate) fn from_config(cfg: &Config, require_api_key_now: bool) -> Result<Self, String> {
        let (api_key, api_key_error) = config::resolve_api_key(cfg);
        if require_api_key_now {
            if let Some(err) = api_key_error {
                return Err(err);
            }
        }
        // A custom `api_key_env` must not leak into `bash_exec` children either.
        tools::register_secret_env_var(&cfg.api_key_env);

        let http = reqwest::Client::builder()
            .connect_timeout(LLM_CONNECT_TIMEOUT)
            .read_timeout(LLM_READ_TIMEOUT)
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;

        Ok(Self {
            http,
            endpoint: chat_completions_url(&cfg.api_url),
            api_key,
            api_key_error,
            model: cfg.model.clone(),
            is_openrouter: is_openrouter_endpoint(&cfg.api_url),
            retry: RetryPolicy::default(),
        })
    }

    /// Creates a copy of this client for use as a `delegate` backend.
    ///
    /// The HTTP client is cheap to clone (the connection pool is shared), so
    /// the delegate reuses the same connection pool as the main agent.
    pub(crate) fn clone_for_delegate(&self) -> LlmClient {
        LlmClient {
            http: self.http.clone(),
            endpoint: self.endpoint.clone(),
            api_key: self.api_key.clone(),
            api_key_error: self.api_key_error.clone(),
            model: self.model.clone(),
            is_openrouter: self.is_openrouter,
            retry: self.retry,
        }
    }

    /// Sends the request, retrying transient failures with jittered
    /// exponential backoff. Auth and request errors are returned at once.
    async fn chat_with_retry(
        &self,
        messages: &[ChatMessage],
        tools_schema: &Value,
        session_id: Option<&str>,
    ) -> Result<(ChatMessage, Option<Usage>), LlmError> {
        let attempts = self.retry.max_attempts.max(1);
        let mut retry = 0u32;
        loop {
            match self.chat_once(messages, tools_schema, session_id).await {
                Ok(ok) => return Ok(ok),
                Err(LlmError::Retryable {
                    message,
                    retry_after,
                }) => {
                    if retry + 1 >= attempts {
                        return Err(LlmError::Retryable {
                            message: format!("{message} (gave up after {attempts} attempts)"),
                            retry_after,
                        });
                    }
                    let delay = self.retry.delay_for(retry, retry_after);
                    eprintln!(
                        "[llm] transient error, retry {}/{} in {:.1}s: {}",
                        retry + 1,
                        attempts - 1,
                        delay.as_secs_f64(),
                        first_line_preview(&message, 160)
                    );
                    tokio::time::sleep(delay).await;
                    retry += 1;
                }
                Err(other) => return Err(other),
            }
        }
    }

    /// Performs exactly one chat-completions request.
    async fn chat_once(
        &self,
        messages: &[ChatMessage],
        tools_schema: &Value,
        session_id: Option<&str>,
    ) -> Result<(ChatMessage, Option<Usage>), LlmError> {
        if let Some(err) = &self.api_key_error {
            return Err(LlmError::Config(err.clone()));
        }

        // `session_id` is an OpenRouter-specific extension: other providers
        // reject unknown body fields, so it is only sent to OpenRouter.
        let sticky_session_id = if self.is_openrouter {
            session_id.map(sanitize_session_id)
        } else {
            None
        };

        let body = ChatCompletionRequest {
            model: &self.model,
            messages,
            tools: tools_schema,
            tool_choice: "auto",
            session_id: sticky_session_id.as_deref(),
        };

        let mut req = self.http.post(&self.endpoint).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req.send().await.map_err(|e| {
            let message = format!("HTTP request to {} failed: {e}", self.endpoint);
            if e.is_builder() {
                LlmError::Config(message)
            } else {
                // Connect failures, timeouts and dropped connections are transient.
                LlmError::Retryable {
                    message,
                    retry_after: None,
                }
            }
        })?;

        let status = resp.status();
        let retry_after = parse_retry_after(resp.headers());
        let text = resp.text().await.map_err(|e| LlmError::Retryable {
            message: format!("failed to read HTTP response body: {e}"),
            retry_after: None,
        })?;

        if !status.is_success() {
            return Err(LlmError::from_status(status, &text, retry_after));
        }

        let parsed: ChatCompletionResponse = serde_json::from_str(&text)
            .map_err(|e| LlmError::Parse(format!("failed to parse LLM JSON response: {e}")))?;

        let message = parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message)
            .ok_or_else(|| LlmError::Parse("LLM returned empty `choices` array".to_string()))?;

        Ok((message, parsed.usage))
    }
}

impl ChatBackend for LlmClient {
    fn chat<'a>(
        &'a self,
        messages: &'a [ChatMessage],
        tools_schema: &'a Value,
        session_id: Option<&'a str>,
    ) -> ChatFuture<'a> {
        Box::pin(async move {
            self.chat_with_retry(messages, tools_schema, session_id)
                .await
                .map_err(|e| e.to_string())
        })
    }
}

/// Detects an OpenRouter endpoint from the configured base URL.
pub(crate) fn is_openrouter_endpoint(base_url: &str) -> bool {
    let trimmed = base_url.trim().to_ascii_lowercase();
    trimmed.contains("openrouter.ai")
}

/// Normalizes a session identifier into the shape OpenRouter accepts:
/// ASCII alphanumerics plus `-` and `_`, at most 256 characters.
pub(crate) fn sanitize_session_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_SESSION_ID_CHARS));
    for ch in raw.chars() {
        if out.chars().count() >= MAX_SESSION_ID_CHARS {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    out
}

/// Builds a stable session identity from a seed string.
/// The seed never changes during a session, so every turn of that session
/// carries the same key and OpenRouter keeps the turns pinned to one provider.
pub(crate) fn make_session_id(seed: &str) -> String {
    let mut hasher: u64 = 0xcbf29ce484222325;
    for byte in seed.as_bytes() {
        hasher ^= u64::from(*byte);
        hasher = hasher.wrapping_mul(0x100000001b3);
    }
    format!("mergen-{hasher:016x}")
}

/// Builds the session identity used by the interactive/one-shot CLI.
/// It is stable for the lifetime of the process.
pub(crate) fn cli_session_id(cwd: &Path) -> String {
    make_session_id(&format!("{}|{}", std::process::id(), cwd.display()))
}

fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

/// The three-line tool-output contract shipped in the default `SOUL.md`.
///
/// It is static text, so it never disturbs the cached prompt prefix; it is
/// also used when no `SOUL.md` exists.
pub(crate) const TOOL_OUTPUT_CONTRACT: &str = concat!(
    "- **Tool Output Contract:** Every tool result starts with a status line (`ok=… exit=… count=…`); lists arrive as TOON tables (`name[N]{cols}:` then one comma-separated row per line).\n",
    "- **Logs on Demand:** Long logs are summarized and the full copy is saved under `.mergen/logs/`; read it (with a line range) only when the summary is not enough, and follow `next:` hints after errors or clipping.\n",
    "- **Fuel Gauge:** Each tool result ends with `[gauge turn=… ctx=… cache=… cost=… elapsed=…]`; use it to pace your context and budget, never quote it back.",
);

/// Assembles the immutable, cache-friendly system prompt prefix:
/// 1. `SOUL.md`
/// 2. `MEMORY.md` (hot memory, capped at ~60 lines)
/// 3. Deterministic 1-line-per-skill `skills/` index
/// 4. Deterministic 1-line-per-playbook `SKILL.md` index (name + one-line description only;
///    full playbook bodies are never embedded and must be fetched with `load_skill`)
/// 5. With `--features cron`: one static line naming the cron tools
/// 6. With `--features mcp` and configured servers: one static line naming
///    them (never a tool list or schema)
///
/// No timestamps or dynamic counters are included so LLM prefix prompt caching stays intact.
pub(crate) fn build_fixed_system_prompt(
    soul_path: &Path,
    memory_path: &Path,
    skills_dir: &Path,
    workspace_root: &Path,
    home_dir: Option<&Path>,
    mcp_servers: &[String],
) -> String {
    let soul = std::fs::read_to_string(soul_path).unwrap_or_else(|_| {
        format!("You are Mergen, a concise terminal AI agent.\n\n{TOOL_OUTPUT_CONTRACT}")
    });
    let hot_memory = memory::read_hot_memory(memory_path);
    let skills_index = skills::build_skills_index(skills_dir)
        .unwrap_or_else(|e| format!("(failed to index skills: {e})"));
    let playbook_index = playbooks::build_playbook_index(workspace_root, home_dir);

    let mut prompt = format!(
        "{}\n\n---\n\n# Hot Memory (MEMORY.md)\n{}\n\n---\n\n# Skills Index (use `read_skill` before executing an unfamiliar skill)\n{}\n\n---\n\n# Playbooks Index (use `load_skill` to read a SKILL.md playbook before following its steps)\n{}",
        soul.trim(),
        hot_memory.trim(),
        skills_index.trim(),
        playbook_index.trim()
    );
    // A fixed line, independent of the jobs on disk, so scheduling or
    // finishing a job never changes the prefix.
    if cfg!(feature = "cron") {
        prompt.push_str("\n\n---\n\n");
        prompt.push_str(CRON_PROMPT_LINE);
    }
    // Server names only: tool lists and schemas are fetched on demand, so
    // this line is as static as the rest of the prefix.
    if let Some(line) = mcp_prompt_line(mcp_servers) {
        prompt.push_str("\n\n---\n\n");
        prompt.push_str(&line);
    }
    prompt
}

pub(crate) fn planning_dir_for_checkpoint(
    cp: &Checkpoint,
    fallback_planning_dir: &Path,
) -> PathBuf {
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
        let branch = cp.worktree_branch.as_deref().unwrap_or("(unknown branch)");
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
        Ok(list) if list.is_empty() => "(no active mergen worktrees)".to_string(),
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
                "No active `mergen/` worktree matched `{target}`. Run `/worktrees` to list active worktrees."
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
                format!("Removed worktree `{}` ({}).", wt.branch, wt.path.display())
            }
        }
        Err(e) => format!("[worktree-clean error] {e}"),
    }
}

/// Lightweight observer interface shared by both interactive/one-shot CLI mode and ACP v1 stdio mode.
pub(crate) trait TurnObserver: Send {
    fn on_tool_start(&mut self, call_id: &str, tool_name: &str, arguments: &str);
    fn on_tool_finish(&mut self, call_id: &str, tool_name: &str, output: &str, is_error: bool);
    /// Reports the raw arguments of a tool call that just ran.
    fn on_tool_args(&mut self, _tool_name: &str, _arguments: &str) {}
    fn on_assistant_message(&mut self, content: &str);
    fn on_loop_breaker(&mut self, diagnostic: &str);
    fn on_telemetry(&mut self, summary: &str);
    /// Reports a verification gate check (pass, retry or final failure).
    fn on_verify(&mut self, _event: &verify::VerifyEvent) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TurnOutcome {
    Completed,
    LoopBreakerAborted,
    Cancelled,
    /// The verification gate kept failing after `max_retries` fixes; the
    /// final text ends with the last `[VERIFY_FAILED]` summary.
    VerifyFailed,
}

struct CliTurnObserver;

impl TurnObserver for CliTurnObserver {
    fn on_verify(&mut self, event: &verify::VerifyEvent) {
        if event.passed {
            eprintln!("[verify] {} {}", event.hook, event.message);
        } else if event.gave_up {
            eprintln!(
                "[verify] verify_failed after {} attempt(s): {}",
                event.attempt, event.message
            );
        } else {
            eprintln!(
                "[verify] failed ({}/{}), asking the agent to fix it: {}",
                event.attempt,
                event.max_retries + 1,
                event.message
            );
        }
    }

    fn on_tool_start(&mut self, _call_id: &str, tool_name: &str, _arguments: &str) {
        eprintln!("[tool] {tool_name} ...");
    }

    fn on_tool_finish(&mut self, _call_id: &str, _tool_name: &str, _output: &str, _is_error: bool) {
    }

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

/// Observer used by the `delegate` sub-agent.
///
/// It stays silent (the parent's stream must not be polluted by sub-agent
/// chatter) and collects the sub-agent's token usage and modified files so
/// they can be reported back to the parent.
#[derive(Debug, Default)]
pub(crate) struct DelegateObserver {
    pub(crate) changed_files: Vec<String>,
}

impl TurnObserver for DelegateObserver {
    fn on_tool_start(&mut self, _call_id: &str, _tool_name: &str, _arguments: &str) {}

    fn on_tool_finish(&mut self, _call_id: &str, _tool_name: &str, _output: &str, _is_error: bool) {
    }

    fn on_tool_args(&mut self, tool_name: &str, arguments: &str) {
        if let Some(path) = tools::changed_file_from_call(tool_name, arguments) {
            if !self.changed_files.contains(&path) {
                self.changed_files.push(path);
            }
        }
    }

    fn on_assistant_message(&mut self, _content: &str) {}

    fn on_loop_breaker(&mut self, _diagnostic: &str) {}

    fn on_telemetry(&mut self, _summary: &str) {}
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

/// Options that drive a single Reason -> Act -> Observe turn.
///
/// Shared by the main agent and the in-process `delegate` sub-agent so both
/// run the exact same loop with different tool sets and prompts.
pub(crate) struct TurnOptions<'a> {
    pub(crate) tools_schema: &'a Value,
    pub(crate) user_input: &'a str,
    pub(crate) max_iterations: usize,
    pub(crate) session_id: Option<&'a str>,
    /// When set, every tool result ends with a `[gauge ...]` line. The
    /// delegate runs without one: its transcript is short-lived and bounded
    /// by `max_turns`, and the parent's gauge already includes its usage.
    pub(crate) gauge: Option<&'a gauge::GaugeContext>,
}

/// Outcome of a completed turn, including the assistant's final text.
pub(crate) struct TurnResult {
    pub(crate) outcome: TurnOutcome,
    pub(crate) final_text: String,
    pub(crate) telemetry: TurnTelemetry,
}

/// Shared Reason -> Act -> Observe turn runner used by both CLI mode and ACP v1 mode.
pub(crate) async fn run_agent_turn<B, O>(
    client: &B,
    messages: &mut Vec<ChatMessage>,
    tool_ctx: &mut ToolContext<'_>,
    opts: &TurnOptions<'_>,
    session_telemetry: &mut SessionTelemetry,
    observer: &mut O,
    mut cancel_rx: Option<&mut watch::Receiver<bool>>,
) -> Result<TurnOutcome, String>
where
    B: ChatBackend + ?Sized,
    O: TurnObserver + ?Sized,
{
    let result = run_turn_core(client, messages, tool_ctx, opts, &mut cancel_rx, observer).await?;
    session_telemetry.add_turn(&result.telemetry);
    observer.on_telemetry(&result.telemetry.format_summary());
    Ok(result.outcome)
}

/// The shared agent loop. Both the main agent and the delegate use this.
pub(crate) async fn run_turn_core<B, O>(
    client: &B,
    messages: &mut Vec<ChatMessage>,
    tool_ctx: &mut ToolContext<'_>,
    opts: &TurnOptions<'_>,
    cancel_rx: &mut Option<&mut watch::Receiver<bool>>,
    observer: &mut O,
) -> Result<TurnResult, String>
where
    B: ChatBackend + ?Sized,
    O: TurnObserver + ?Sized,
{
    let started = std::time::Instant::now();
    let mut result = run_turn_loop(
        client, messages, tool_ctx, opts, cancel_rx, observer, started,
    )
    .await;
    if let Ok(turn) = &mut result {
        turn.telemetry.elapsed = started.elapsed();
    }
    result
}

/// Prompt + completion tokens the delegates of this context have used so far.
fn delegate_tokens(ctx: &ToolContext<'_>) -> u64 {
    ctx.delegate_usage
        .as_deref()
        .map(|u| u.prompt_tokens + u.completion_tokens)
        .unwrap_or(0)
}

/// Appends a verification check to the evidence trail (it costs no tokens).
fn record_verify_step(log: Option<&evidence::EvidenceLog>, check: &verify::Check) {
    if let Some(log) = log {
        let mut step = evidence::Step::new(
            evidence::EvidenceKind::VerifyHook,
            &check.hook,
            &check.output,
        );
        step.exit_code = check.exit_code;
        step.log_path = check.log_path.clone();
        log.record(step);
    }
}

/// Builds a `tool` message. With a gauge, its reading becomes the last line,
/// so the cached prefix (system prompt and earlier messages) never changes.
fn tool_message(
    content: String,
    call: &ToolCall,
    opts: &TurnOptions<'_>,
    turn: &TurnTelemetry,
    delegate: Option<&delegate::DelegateUsage>,
    started: std::time::Instant,
) -> ChatMessage {
    let content = match opts.gauge {
        Some(gauge) => {
            let reading = gauge.reading(turn, delegate, started.elapsed());
            format!("{}\n{reading}", content.trim_end())
        }
        None => content,
    };
    ChatMessage {
        role: "tool".to_string(),
        content: Some(content),
        tool_calls: None,
        tool_call_id: Some(call.id.clone()),
        name: Some(call.function.name.clone()),
    }
}

async fn run_turn_loop<B, O>(
    client: &B,
    messages: &mut Vec<ChatMessage>,
    tool_ctx: &mut ToolContext<'_>,
    opts: &TurnOptions<'_>,
    cancel_rx: &mut Option<&mut watch::Receiver<bool>>,
    observer: &mut O,
    started: std::time::Instant,
) -> Result<TurnResult, String>
where
    B: ChatBackend + ?Sized,
    O: TurnObserver + ?Sized,
{
    if is_cancelled(cancel_rx) {
        return Ok(TurnResult {
            outcome: TurnOutcome::Cancelled,
            final_text: String::new(),
            telemetry: TurnTelemetry::default(),
        });
    }

    messages.push(ChatMessage {
        role: "user".to_string(),
        content: Some(opts.user_input.to_string()),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    let mut turn_telemetry = TurnTelemetry::default();
    let mut loop_breaker = LoopBreaker::default();
    // The gate and the evidence trail live outside the model's context:
    // neither ever touches the system prompt or earlier messages.
    let gate = tool_ctx.verify;
    let evidence = tool_ctx.evidence;
    let mut gate_state = verify::GateState::default();
    // Tokens of the latest LLM call, credited to the first step it caused.
    let mut pending_tokens: u64;

    for _iter in 1..=opts.max_iterations {
        if is_cancelled(cancel_rx) {
            return Ok(TurnResult {
                outcome: TurnOutcome::Cancelled,
                final_text: String::new(),
                telemetry: turn_telemetry,
            });
        }

        let chat_result = tokio::select! {
            biased;
            _ = wait_for_cancel(cancel_rx) => {
                return Ok(TurnResult {
                    outcome: TurnOutcome::Cancelled,
                    final_text: String::new(),
                    telemetry: turn_telemetry,
                });
            }
            res = client.chat(messages, opts.tools_schema, opts.session_id) => res,
        };

        let (assistant_msg, usage) = chat_result?;
        turn_telemetry.record(usage.as_ref());
        pending_tokens = usage
            .as_ref()
            .map(|u| u.prompt_tokens + u.completion_tokens)
            .unwrap_or(0);

        let pending_calls = assistant_msg.tool_calls.clone().unwrap_or_default();
        messages.push(assistant_msg.clone());

        if pending_calls.is_empty() {
            let reply = assistant_msg.content.unwrap_or_default();
            observer.on_assistant_message(&reply);
            if let Some(gate) = gate {
                match gate.check(&mut gate_state, tool_ctx).await {
                    verify::Verdict::Skipped => {}
                    verify::Verdict::Passed(check) => {
                        record_verify_step(evidence, &check);
                        observer.on_verify(&verify::VerifyEvent {
                            passed: true,
                            attempt: gate_state.failures + 1,
                            max_retries: gate.max_retries,
                            gave_up: false,
                            hook: check.hook,
                            message: format!("passed in {:.1}s", check.duration.as_secs_f64()),
                        });
                    }
                    verify::Verdict::Failed(check) => {
                        gate_state.failures += 1;
                        record_verify_step(evidence, &check);
                        let gave_up = gate_state.failures > gate.max_retries;
                        observer.on_verify(&verify::VerifyEvent {
                            passed: false,
                            attempt: gate_state.failures,
                            max_retries: gate.max_retries,
                            gave_up,
                            hook: check.hook.clone(),
                            message: check.feedback.clone(),
                        });
                        if gave_up {
                            return Ok(TurnResult {
                                outcome: TurnOutcome::VerifyFailed,
                                final_text: format!(
                                    "{}\n\nverify_failed after {} attempt(s): {}",
                                    reply.trim_end(),
                                    gate_state.failures,
                                    check.feedback
                                ),
                                telemetry: turn_telemetry,
                            });
                        }
                        // Appended like any user message, so the cached
                        // prefix (system prompt and history) is untouched.
                        messages.push(ChatMessage {
                            role: "user".to_string(),
                            content: Some(check.feedback),
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                        });
                        continue;
                    }
                }
            }
            return Ok(TurnResult {
                outcome: TurnOutcome::Completed,
                final_text: reply,
                telemetry: turn_telemetry,
            });
        }

        let mut tripped: Option<LoopBreakerTripped> = None;
        let mut cancelled = false;

        for call in pending_calls {
            if tripped.is_some() {
                // Keep OpenAI tool_call_id history balanced if an earlier call tripped the breaker.
                messages.push(tool_message(
                    "ok=false err=skipped\naborted by loop breaker".to_string(),
                    &call,
                    opts,
                    &turn_telemetry,
                    tool_ctx.delegate_usage.as_deref(),
                    started,
                ));
                continue;
            }

            if cancelled || is_cancelled(cancel_rx) {
                cancelled = true;
                messages.push(tool_message(
                    "ok=false err=cancelled\nturn cancelled by client".to_string(),
                    &call,
                    opts,
                    &turn_telemetry,
                    tool_ctx.delegate_usage.as_deref(),
                    started,
                ));
                continue;
            }

            observer.on_tool_start(&call.id, &call.function.name, &call.function.arguments);
            if gate.is_some() {
                gate_state
                    .before_tool(&call.function.name, tool_ctx.cwd.as_path())
                    .await;
            }
            let delegate_before = delegate_tokens(tool_ctx);

            let exec_opt = tokio::select! {
                biased;
                _ = wait_for_cancel(cancel_rx) => None,
                exec = tools::execute_tool(&call.function.name, &call.function.arguments, tool_ctx) => Some(exec),
            };

            let Some(exec) = exec_opt else {
                cancelled = true;
                observer.on_tool_finish(&call.id, &call.function.name, "Cancelled by client", true);
                messages.push(tool_message(
                    "ok=false err=cancelled\nturn cancelled by client".to_string(),
                    &call,
                    opts,
                    &turn_telemetry,
                    tool_ctx.delegate_usage.as_deref(),
                    started,
                ));
                continue;
            };

            observer.on_tool_finish(&call.id, &call.function.name, &exec.output, exec.is_error);
            if gate.is_some() && !exec.is_error {
                gate_state.after_tool(
                    &call.function.name,
                    &call.function.arguments,
                    tool_ctx.cwd.as_path(),
                );
            }
            if let Some(log) = evidence {
                let tokens = std::mem::take(&mut pending_tokens)
                    + delegate_tokens(tool_ctx).saturating_sub(delegate_before);
                evidence::record_tool_step(log, tool_ctx, &call, &exec, tokens).await;
            }
            // Only calls that actually ran are reported, so a rejected or
            // failed write never shows up as a modified file.
            if !exec.is_error {
                observer.on_tool_args(&call.function.name, &call.function.arguments);
            }

            if exec.is_error {
                tripped = loop_breaker.record_error(
                    &call.function.name,
                    &call.function.arguments,
                    &exec.output,
                );
            } else {
                loop_breaker.record_success();
            }

            messages.push(tool_message(
                exec.output,
                &call,
                opts,
                &turn_telemetry,
                tool_ctx.delegate_usage.as_deref(),
                started,
            ));
        }

        if cancelled {
            return Ok(TurnResult {
                outcome: TurnOutcome::Cancelled,
                final_text: String::new(),
                telemetry: turn_telemetry,
            });
        }

        if let Some(reason) = tripped {
            let diagnostic = reason.diagnostic_message();
            observer.on_loop_breaker(&diagnostic);
            return Ok(TurnResult {
                outcome: TurnOutcome::LoopBreakerAborted,
                final_text: String::new(),
                telemetry: turn_telemetry,
            });
        }
    }

    Err(format!(
        "reached max tool iterations ({}) without final response",
        opts.max_iterations
    ))
}

/// Immutable inputs shared by every interactive / one-shot CLI turn.
pub(crate) struct CliTurnEnv<'a> {
    pub(crate) memory: &'a MemoryStore,
    pub(crate) skills_dir: &'a Path,
    pub(crate) planning_dir: &'a Path,
    pub(crate) workspace_root: &'a Path,
    pub(crate) home_dir: Option<&'a Path>,
    pub(crate) max_output_lines: usize,
    pub(crate) max_output_chars: usize,
    pub(crate) max_iterations: usize,
    pub(crate) tools_schema: &'a Value,
    pub(crate) delegate_backend: &'a Arc<dyn ChatBackend + Send + Sync>,
    pub(crate) session_id: &'a str,
    /// Source of the gauge's context window and prices.
    pub(crate) config: &'a Config,
    /// File versions the agent has seen, for `edit_file`'s stale check.
    pub(crate) file_tracker: &'a tools::FileTracker,
    /// The session's MCP servers (an empty placeholder without `mcp`).
    pub(crate) mcp: &'a SessionMcp,
    /// The workspace's scheduled jobs (an empty placeholder without `cron`).
    pub(crate) cron: &'a SessionCron,
    /// `[verify]`, when configured.
    pub(crate) verify: Option<&'a verify::VerifyGate>,
    /// The session's evidence trail, when `[evidence]` is on.
    pub(crate) evidence: Option<&'a evidence::EvidenceLog>,
}

/// Runs one CLI turn and merges its delegate usage into the session totals.
///
/// The delegate sink is created fresh for every turn: earlier turns are
/// already part of `session_telemetry`, so a long-lived sink would add them
/// again on every turn.
pub(crate) async fn run_cli_turn<B, O>(
    client: &B,
    env: &CliTurnEnv<'_>,
    messages: &mut Vec<ChatMessage>,
    cwd: &mut PathBuf,
    user_input: &str,
    session_telemetry: &mut SessionTelemetry,
    observer: &mut O,
) -> Result<TurnOutcome, String>
where
    B: ChatBackend + ?Sized,
    O: TurnObserver + ?Sized,
{
    let mut delegate_usage = delegate::DelegateUsage::default();
    let gauge = gauge::GaugeContext::new(session_telemetry, env.config);
    let result = {
        let mut tool_ctx = ToolContext {
            memory: env.memory,
            skills_dir: env.skills_dir,
            planning_dir: env.planning_dir,
            cwd,
            max_output_lines: env.max_output_lines,
            max_output_chars: env.max_output_chars,
            workspace_root: env.workspace_root,
            home_dir: env.home_dir,
            full_tool_schema: Some(env.tools_schema),
            delegate_backend: Some(env.delegate_backend),
            delegate_usage: Some(&mut delegate_usage),
            allowed_tools: None,
            depth: 0,
            file_tracker: Some(env.file_tracker),
            mcp: Some(env.mcp),
            cron: Some(env.cron),
            cron_job: None,
            verify: env.verify,
            evidence: env.evidence,
        };
        run_agent_turn(
            client,
            messages,
            &mut tool_ctx,
            &TurnOptions {
                tools_schema: env.tools_schema,
                user_input,
                max_iterations: env.max_iterations,
                session_id: Some(env.session_id),
                gauge: Some(&gauge),
            },
            session_telemetry,
            observer,
            None,
        )
        .await
    };
    session_telemetry.add_delegate_usage(&delegate_usage);
    result
}

#[derive(Debug, PartialEq, Eq)]
enum CliMode {
    Interactive,
    OneShot(String),
    Acp,
    #[cfg(feature = "web")]
    Web {
        host: String,
        port: u16,
    },
    /// `mergen cron run`: run the scheduler in the foreground.
    #[cfg(feature = "cron")]
    CronRun,
    /// `mergen cron list`: print the scheduled jobs and exit.
    #[cfg(feature = "cron")]
    CronList,
    Help,
    Version,
}

/// Options that only exist when the `web` feature is compiled in.
#[cfg(feature = "web")]
#[derive(Debug, Clone, PartialEq, Eq)]
struct WebFlags {
    host: String,
    port: u16,
}

#[cfg(feature = "web")]
impl Default for WebFlags {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
        }
    }
}

/// Parses the `--web`, `--host` and `--port` flags.
///
/// Returns an error message when a flag is malformed or when `--host`/`--port`
/// are used without `--web`.
#[cfg(feature = "web")]
fn parse_web_flags(args: &[String]) -> Result<Option<WebFlags>, String> {
    let mut flags = WebFlags::default();
    let mut wants_web = false;
    let mut saw_host = false;
    let mut saw_port = false;
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "--web" => wants_web = true,
            "--host" => {
                saw_host = true;
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "`--host` requires an address argument".to_string())?;
                flags.host = value.clone();
                i += 1;
            }
            "--port" => {
                saw_port = true;
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "`--port` requires a port number".to_string())?;
                flags.port = value.parse::<u16>().map_err(|_| {
                    format!("`--port` expects a number between 0 and 65535, got `{value}`")
                })?;
                i += 1;
            }
            other if other.starts_with("--host=") => {
                saw_host = true;
                flags.host = other.trim_start_matches("--host=").to_string();
            }
            other if other.starts_with("--port=") => {
                saw_port = true;
                let value = other.trim_start_matches("--port=");
                flags.port = value.parse::<u16>().map_err(|_| {
                    format!("`--port` expects a number between 0 and 65535, got `{value}`")
                })?;
            }
            _ => {}
        }
        i += 1;
    }

    if (saw_host || saw_port) && !wants_web {
        return Err("`--host` and `--port` require `--web`".to_string());
    }

    Ok(wants_web.then_some(flags))
}

#[cfg(not(feature = "web"))]
fn parse_web_flags(args: &[String]) -> Result<Option<()>, String> {
    // The binary was built without the web feature: the flags are unknown.
    if args
        .iter()
        .any(|a| a == "--web" || a.starts_with("--host") || a.starts_with("--port"))
    {
        return Err(
            "this binary was built without the `web` feature; rebuild with `--features web` to use `--web`"
                .to_string(),
        );
    }
    Ok(None)
}

fn parse_cli_args(args: &[String]) -> Result<CliMode, String> {
    // `--web` is opt-in: without it the web module never starts, no port is
    // opened and no extra memory is used.
    #[cfg(feature = "web")]
    if let Some(flags) = parse_web_flags(args)? {
        return Ok(CliMode::Web {
            host: flags.host,
            port: flags.port,
        });
    }

    #[cfg(not(feature = "web"))]
    {
        parse_web_flags(args)?;
    }

    match args {
        [] => Ok(CliMode::Interactive),
        [flag] if flag == "--acp" => Ok(CliMode::Acp),
        #[cfg(feature = "cron")]
        [cmd, sub] if cmd == "cron" && sub == "run" => Ok(CliMode::CronRun),
        #[cfg(feature = "cron")]
        [cmd, sub] if cmd == "cron" && sub == "list" => Ok(CliMode::CronList),
        #[cfg(not(feature = "cron"))]
        [cmd, sub] if cmd == "cron" && (sub == "run" || sub == "list") => Err(
            "this binary was built without the `cron` feature; rebuild with `--features cron` to use `mergen cron`"
                .to_string(),
        ),
        [flag] if flag == "--help" || flag == "-h" => Ok(CliMode::Help),
        [flag] if flag == "--version" || flag == "-V" => Ok(CliMode::Version),
        _ => Ok(CliMode::OneShot(args.join(" "))),
    }
}

/// Starts the embedded web UI.
///
/// The web server is only reachable through this entry point: neither the
/// interactive CLI nor `--acp` ever opens a socket.
#[cfg(feature = "web")]
async fn run_web_mode(host: &str, port: u16) -> Result<(), String> {
    let web_config = web::build_web_config(host, port).map_err(|e| e.to_string())?;

    let resolved = config::discover_and_load_config()?;
    let client: Arc<dyn ChatBackend + Send + Sync> =
        Arc::new(LlmClient::from_config(&resolved.cfg, true)?);
    let memory_store = Arc::new(MemoryStore::open(&resolved.db_path)?);

    // The delegate may run on its own model; otherwise it reuses the main
    // client.
    let delegate: Arc<dyn ChatBackend + Send + Sync> =
        match resolved.cfg.subagent_model.as_deref().map(str::trim) {
            Some(model) if !model.is_empty() => {
                let mut delegate_cfg = resolved.cfg.clone();
                delegate_cfg.model = model.to_string();
                Arc::new(LlmClient::from_config(&delegate_cfg, false)?)
            }
            _ => Arc::new(LlmClient::from_config(&resolved.cfg, false)?),
        };

    let base_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let session_id = cli_session_id(&base_cwd);
    let mcp = SessionMcp::from_config(&resolved.cfg, &base_cwd);
    let tools_schema = tools::session_tool_definitions(&mcp.server_names());
    let system_prompt = build_fixed_system_prompt(
        &resolved.soul_path,
        &resolved.memory_path,
        &resolved.skills_dir,
        &base_cwd,
        resolved.home_dir.as_deref(),
        &mcp.server_names(),
    );

    let resolved_for_cron = resolved.clone();
    #[cfg(feature = "cron")]
    let (cron_client, cron_delegate) = (Arc::clone(&client), Arc::clone(&delegate));
    let state = Arc::new(web::WebState {
        models: tokio::sync::Mutex::new((
            resolved.cfg.model.clone(),
            resolved.cfg.subagent_model.clone(),
        )),
        resolved: tokio::sync::RwLock::new(resolved),
        memory: memory_store,
        client: tokio::sync::RwLock::new(client),
        delegate: tokio::sync::RwLock::new(delegate),
        tools_schema,
        base_cwd: base_cwd.clone(),
        session_id,
        telemetry: tokio::sync::Mutex::new(SessionTelemetry::default()),
        messages: tokio::sync::Mutex::new(vec![system_chat_message(system_prompt)]),
        config: tokio::sync::Mutex::new(web_config),
        config_path: config::discover_config_path(),
        cwd: tokio::sync::Mutex::new(base_cwd.clone()),
        files: tools::FileTracker::default(),
        mcp,
        cron: Arc::new(SessionCron::from_config(&resolved_for_cron.cfg, &base_cwd)),
        evidence: evidence::EvidenceLog::from_config(&resolved_for_cron.cfg, &base_cwd, "web"),
    });

    // The scheduler shares the job store with the session: jobs added in the
    // chat run here. It uses the backends of startup; restart to move jobs
    // to another model.
    #[cfg(feature = "cron")]
    {
        let env = Arc::new(cron::CronEnv::new(
            &resolved_for_cron,
            &base_cwd,
            cron_client,
            cron_delegate,
            Arc::clone(&state.memory),
        ));
        tokio::spawn(Arc::clone(&state.cron).run_scheduler(env));
        eprintln!(
            "[cron] scheduler running: every {}s, jobs in {}",
            state.cron.settings().tick_secs,
            state.cron.store_path().display()
        );
    }

    if let Some(log) = &state.evidence {
        eprintln!("[evidence] recording to {}", log.path().display());
    }

    web::serve(state).await
}

/// `mergen cron run`: recovers interrupted jobs, then runs due jobs every
/// `tick_secs` until the process is stopped. Run one scheduler per
/// workspace (`mergen --web` already includes one).
#[cfg(feature = "cron")]
async fn run_cron_mode() -> Result<(), String> {
    let resolved = config::discover_and_load_config()?;
    let client: Arc<dyn ChatBackend + Send + Sync> =
        Arc::new(LlmClient::from_config(&resolved.cfg, true)?);
    let delegate: Arc<dyn ChatBackend + Send + Sync> =
        match resolved.cfg.subagent_model.as_deref().map(str::trim) {
            Some(model) if !model.is_empty() => {
                let mut delegate_cfg = resolved.cfg.clone();
                delegate_cfg.model = model.to_string();
                Arc::new(LlmClient::from_config(&delegate_cfg, false)?)
            }
            _ => Arc::new(LlmClient::from_config(&resolved.cfg, false)?),
        };
    let memory = Arc::new(MemoryStore::open(&resolved.db_path)?);
    let base_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let service = Arc::new(SessionCron::from_config(&resolved.cfg, &base_cwd));
    let env = Arc::new(cron::CronEnv::new(
        &resolved, &base_cwd, client, delegate, memory,
    ));
    eprintln!(
        "[cron] scheduler running: every {}s, jobs in {} (Ctrl-C to stop)",
        service.settings().tick_secs,
        service.store_path().display()
    );
    service.run_scheduler(env).await;
    Ok(())
}

/// `mergen cron list`: the jobs on disk, as a TOON table on stdout.
#[cfg(feature = "cron")]
fn print_cron_jobs() -> Result<(), String> {
    let resolved = config::discover_and_load_config()?;
    let base_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let service = SessionCron::from_config(&resolved.cfg, &base_cwd);
    let jobs = service.load_jobs()?;
    let rows: Vec<Vec<String>> = jobs
        .iter()
        .map(|job| {
            let view = cron::job_view(job);
            ["id", "name", "schedule", "next_run", "status"]
                .iter()
                .map(|key| view[key].as_str().unwrap_or_default().to_string())
                .collect()
        })
        .collect();
    println!(
        "{}",
        axi::toon_table(
            "jobs",
            &["id", "name", "schedule", "next_run", "status"],
            &rows
        )
    );
    Ok(())
}

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("mergen error: {err}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    let cli_args: Vec<String> = std::env::args().skip(1).collect();
    let mode = parse_cli_args(&cli_args)?;

    match mode {
        CliMode::Version => {
            println!("mergen {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        CliMode::Help => {
            println!(
                "Mergen v{}\n\n\
                 Usage:\n\
                   mergen               Start interactive CLI mode\n\
                   mergen \"<prompt>\"    Run a single one-shot prompt\n\
                   mergen --acp         Run Agent Client Protocol (ACP v1) server over stdio\n\
                   mergen --version     Print version\n\
                   mergen --help        Show this help",
                env!("CARGO_PKG_VERSION")
            );
            #[cfg(feature = "web")]
            println!(
                "\n\
                 Web UI:\n\
                   mergen --web                  Start the embedded web UI (127.0.0.1:8080)\n\
                   mergen --web --host 0.0.0.0   Bind another address (requires MERGEN_WEB_TOKEN)\n\
                   mergen --web --port 9000      Use another port"
            );
            #[cfg(feature = "cron")]
            println!(
                "\n\
                 Scheduled jobs (jobs in .mergen/cron.json; `mergen --web` also runs them):\n\
                   mergen cron run               Run due jobs until stopped\n\
                   mergen cron list              List scheduled jobs"
            );
            return Ok(());
        }
        #[cfg(feature = "web")]
        CliMode::Web { host, port } => {
            return run_web_mode(&host, port).await;
        }
        #[cfg(feature = "cron")]
        CliMode::CronRun => return run_cron_mode().await,
        #[cfg(feature = "cron")]
        CliMode::CronList => return print_cron_jobs(),
        CliMode::Acp => {
            let resolved = config::discover_and_load_config()?;
            let llm_client = LlmClient::from_config(&resolved.cfg, false)?;
            let client: Arc<dyn ChatBackend> = Arc::new(llm_client);
            let memory_store = Arc::new(MemoryStore::open(&resolved.db_path)?);

            // The delegate may run on its own model; otherwise it reuses the
            // main client.
            let delegate_backend: Arc<dyn ChatBackend + Send + Sync> =
                match resolved.cfg.subagent_model.as_deref().map(str::trim) {
                    Some(model) if !model.is_empty() => {
                        let mut delegate_cfg = resolved.cfg.clone();
                        delegate_cfg.model = model.to_string();
                        Arc::new(LlmClient::from_config(&delegate_cfg, false)?)
                    }
                    _ => Arc::new(LlmClient::from_config(&resolved.cfg, false)?),
                };

            let runtime = Arc::new(
                acp::AcpRuntime::new(resolved, client, memory_store)
                    .with_delegate_backend(Some(delegate_backend)),
            );
            return acp::run_acp_stdio(runtime).await;
        }
        CliMode::OneShot(_) | CliMode::Interactive => {}
    }

    let resolved = config::discover_and_load_config()?;
    let client = LlmClient::from_config(&resolved.cfg, true)?;
    let memory_store = MemoryStore::open(&resolved.db_path)?;

    let base_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut active_cwd = base_cwd.clone();
    let planning_dir = base_cwd.join(DEFAULT_PLANNING_DIR);
    // Stable for the lifetime of the process so OpenRouter keeps every turn of
    // this session pinned to the same provider (warm prompt cache).
    let session_id = cli_session_id(&base_cwd);

    // MCP servers are only named here; each starts on first use.
    let mcp = SessionMcp::from_config(&resolved.cfg, &base_cwd);
    let cron = SessionCron::from_config(&resolved.cfg, &base_cwd);
    let verify_gate = verify::VerifyGate::from_config(&resolved.cfg, &base_cwd);
    let evidence_log = evidence::EvidenceLog::from_config(&resolved.cfg, &base_cwd, "session");
    if let Some(log) = &evidence_log {
        eprintln!("[evidence] recording to {}", log.path().display());
    }
    let tools_schema = tools::session_tool_definitions(&mcp.server_names());
    let max_output_lines = resolved.cfg.max_output_lines.max(1);
    let max_output_chars = resolved.cfg.max_output_chars.max(256);

    let system_prompt = build_fixed_system_prompt(
        &resolved.soul_path,
        &resolved.memory_path,
        &resolved.skills_dir,
        &base_cwd,
        resolved.home_dir.as_deref(),
        &mcp.server_names(),
    );
    let mut messages = vec![system_chat_message(system_prompt)];
    let mut session_telemetry = SessionTelemetry::default();
    let mut observer = CliTurnObserver;

    // The delegate runs on its own model when `subagent_model` is configured,
    // otherwise it reuses the main model.
    let delegate_client: Arc<dyn ChatBackend + Send + Sync> =
        match resolved.cfg.subagent_model.as_deref().map(str::trim) {
            Some(model) if !model.is_empty() => {
                let mut delegate_cfg = resolved.cfg.clone();
                delegate_cfg.model = model.to_string();
                match LlmClient::from_config(&delegate_cfg, false) {
                    Ok(sub_client) => Arc::new(sub_client),
                    Err(_) => Arc::new(client.clone_for_delegate()),
                }
            }
            _ => Arc::new(client.clone_for_delegate()),
        };
    let file_tracker = tools::FileTracker::default();
    let turn_env = CliTurnEnv {
        memory: &memory_store,
        skills_dir: &resolved.skills_dir,
        planning_dir: &planning_dir,
        workspace_root: &base_cwd,
        home_dir: resolved.home_dir.as_deref(),
        max_output_lines,
        max_output_chars,
        max_iterations: resolved.cfg.max_tool_iterations,
        tools_schema: &tools_schema,
        delegate_backend: &delegate_client,
        session_id: &session_id,
        config: &resolved.cfg,
        file_tracker: &file_tracker,
        mcp: &mcp,
        cron: &cron,
        verify: verify_gate.as_ref(),
        evidence: evidence_log.as_ref(),
    };

    if let CliMode::OneShot(prompt) = mode {
        let result = run_cli_turn(
            &client,
            &turn_env,
            &mut messages,
            &mut active_cwd,
            &prompt,
            &mut session_telemetry,
            &mut observer,
        )
        .await;
        mcp.shutdown_all().await;
        result?;
        return Ok(());
    }

    eprintln!(
        "Mergen v{} | model={} | max_output_lines={} | commands: /stats /resume /skills /checkpoints /worktrees /worktree-clean /reset /exit",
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
            .write_all(b"\nmergen> ")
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
                println!(
                    "{}\n{}",
                    session_telemetry.format_stats_with_delegate(),
                    session_telemetry.format_cost_and_time(resolved.cfg.pricing.as_ref())
                );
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
                    if let Err(err) = run_cli_turn(
                        &client,
                        &turn_env,
                        &mut messages,
                        &mut active_cwd,
                        &resume_prompt,
                        &mut session_telemetry,
                        &mut observer,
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
                    &base_cwd,
                    resolved.home_dir.as_deref(),
                    &mcp.server_names(),
                );
                messages.clear();
                messages.push(system_chat_message(fresh_prefix));
                active_cwd = base_cwd.clone();
                session_telemetry.reset();
                file_tracker.clear();
                // Running MCP servers stop; they start again on next use.
                mcp.shutdown_all().await;
                eprintln!(
                    "[reset] conversation cleared, fixed system prompt rebuilt and telemetry zeroed."
                );
                // A new evidence run; the previous trace file is kept.
                if let Some(log) = &evidence_log {
                    eprintln!("[reset] evidence run {}", log.rotate("session"));
                }
            }
            "/skills" => {
                let counts = memory_store.get_skill_usage_counts().unwrap_or_default();
                match skills::format_skills_with_usage(&resolved.skills_dir, &counts) {
                    Ok(idx) => println!("{idx}"),
                    Err(e) => eprintln!("[skills error] {e}"),
                }
                println!(
                    "\n{}",
                    playbooks::format_playbooks_list(&base_cwd, resolved.home_dir.as_deref())
                );
            }
            "/checkpoints" => match format_checkpoints_list(&memory_store) {
                Ok(rendered) => println!("{rendered}"),
                Err(e) => eprintln!("[checkpoints error] {e}"),
            },
            _ => {
                if let Err(err) = run_cli_turn(
                    &client,
                    &turn_env,
                    &mut messages,
                    &mut active_cwd,
                    input,
                    &mut session_telemetry,
                    &mut observer,
                )
                .await
                {
                    eprintln!("[error] {err}");
                }
            }
        }
    }

    mcp.shutdown_all().await;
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
        assert_eq!(parse_cli_args(&[]).unwrap(), CliMode::Interactive);
        assert_eq!(
            parse_cli_args(&["--acp".to_string()]).unwrap(),
            CliMode::Acp
        );
        assert_eq!(
            parse_cli_args(&["--version".to_string()]).unwrap(),
            CliMode::Version
        );
        assert_eq!(
            parse_cli_args(&["--help".to_string()]).unwrap(),
            CliMode::Help
        );
        assert_eq!(
            parse_cli_args(&["hello".to_string(), "world".to_string()]).unwrap(),
            CliMode::OneShot("hello world".to_string())
        );
    }

    #[cfg(feature = "web")]
    #[test]
    fn cli_arg_parsing_recognises_web_flags() {
        assert_eq!(
            parse_cli_args(&["--web".to_string()]).unwrap(),
            CliMode::Web {
                host: "127.0.0.1".to_string(),
                port: 8080,
            }
        );
        assert_eq!(
            parse_cli_args(&[
                "--web".to_string(),
                "--host".to_string(),
                "0.0.0.0".to_string(),
                "--port".to_string(),
                "9999".to_string(),
            ])
            .unwrap(),
            CliMode::Web {
                host: "0.0.0.0".to_string(),
                port: 9999,
            }
        );
    }

    #[cfg(feature = "web")]
    #[test]
    fn cli_arg_parsing_rejects_host_and_port_without_web() {
        let err = parse_cli_args(&["--host".to_string(), "0.0.0.0".to_string()])
            .expect_err("--host requires --web");
        assert!(err.contains("--web"), "unexpected error: {err}");
    }

    #[cfg(feature = "web")]
    #[test]
    fn cli_arg_parsing_rejects_malformed_port() {
        let err = parse_cli_args(&["--web".to_string(), "--port".to_string(), "abc".to_string()])
            .expect_err("malformed port is rejected");
        assert!(err.contains("--port"), "unexpected error: {err}");
    }

    #[test]
    fn fixed_system_prompt_keeps_order_soul_memory_skills() {
        let prompt = build_fixed_system_prompt(
            Path::new("SOUL.md"),
            Path::new("MEMORY.md"),
            Path::new("skills"),
            Path::new("."),
            None,
            &[],
        );
        let soul_idx = prompt.find("Mergen").expect("soul present");
        let mem_idx = prompt
            .find("# Hot Memory (MEMORY.md)")
            .expect("memory present");
        let skills_idx = prompt.find("# Skills Index").expect("skills present");
        let playbooks_idx = prompt.find("# Playbooks Index").expect("playbooks present");
        assert!(soul_idx < mem_idx && mem_idx < skills_idx && skills_idx < playbooks_idx);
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

        let no_usage_json = r#"{"choices": [{"message": {"role": "assistant", "content": "hi"}}]}"#;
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
    fn delegate_usage_is_aggregated_into_the_session_telemetry() {
        let mut session = SessionTelemetry::default();
        let usage =
            |prompt_tokens, cached_tokens, completion_tokens, turns| delegate::DelegateUsage {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                turns,
                ..delegate::DelegateUsage::default()
            };
        session.add_delegate_usage(&usage(500, 200, 80, 3));
        session.add_delegate_usage(&usage(100, 50, 20, 1));

        assert_eq!(session.delegate_prompt_tokens, 600);
        assert_eq!(session.delegate_cached_tokens, 250);
        assert_eq!(session.delegate_completion_tokens, 100);
        assert_eq!(session.delegate_turns, 4);

        let stats = session.format_stats_with_delegate();
        assert!(stats.contains("Delegate turns:    4"));
        assert!(stats.contains("Delegate tokens:   600 in (cached: 250) / 100 out"));
    }

    #[test]
    fn loop_breaker_trips_on_two_identical_or_three_consecutive_errors() {
        let mut lb = LoopBreaker::default();
        assert!(lb
            .record_error(
                "read_file",
                r#"{"path": "missing.txt"}"#,
                "ERROR: not found"
            )
            .is_none());
        let tripped = lb
            .record_error("read_file", r#"{"path":"missing.txt"}"#, "ERROR: not found")
            .expect("must trip on 2nd identical failure");
        assert!(matches!(
            tripped,
            LoopBreakerTripped::RepeatedIdenticalCall { ref tool_name, .. } if tool_name == "read_file"
        ));
        assert!(tripped
            .diagnostic_message()
            .contains("failed 2 times in a row"));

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
        let planning_dir = std::env::temp_dir().join(format!("mergen_resume_test_{nanos}"));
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
            parse_worktree_clean_args("/worktree-clean mergen/foo-1234"),
            Ok(("mergen/foo-1234".to_string(), false))
        );
        assert_eq!(
            parse_worktree_clean_args("/worktree-clean mergen/foo-1234 --force"),
            Ok(("mergen/foo-1234".to_string(), true))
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
        let non_git = std::env::temp_dir().join(format!("mergen_cli_nongit_{nanos}"));
        std::fs::create_dir_all(&non_git).expect("mkdir");

        let list_msg = handle_worktrees_command(&non_git, &non_git);
        assert!(list_msg.contains("Not a Git repository"));

        let mut active = non_git.clone();
        let clean_msg =
            handle_worktree_clean_command("/worktree-clean mergen/x", &non_git, &mut active);
        assert!(clean_msg.contains("Not a Git repository"));

        let _ = std::fs::remove_dir_all(&non_git);
    }

    #[test]
    fn openrouter_detection_only_matches_openrouter_hosts() {
        assert!(is_openrouter_endpoint("https://openrouter.ai/api/v1"));
        assert!(is_openrouter_endpoint("https://OPENROUTER.AI/api/v1"));
        assert!(is_openrouter_endpoint("  https://openrouter.ai/api/v1  "));
        assert!(!is_openrouter_endpoint("https://api.openai.com/v1"));
        assert!(!is_openrouter_endpoint("https://api.anthropic.com/v1"));
        assert!(!is_openrouter_endpoint("http://localhost:11434/v1"));
    }

    #[test]
    fn sanitize_session_id_keeps_safe_chars_and_caps_length() {
        assert_eq!(sanitize_session_id("mergen-abc_123"), "mergen-abc_123");
        assert_eq!(sanitize_session_id("a b/c"), "a-b-c");
        assert_eq!(sanitize_session_id("sess_1f2e_x"), "sess_1f2e_x");

        let long = "z".repeat(400);
        let capped = sanitize_session_id(&long);
        assert_eq!(capped.len(), MAX_SESSION_ID_CHARS);
    }

    #[test]
    fn make_session_id_is_stable_for_the_same_seed() {
        assert_eq!(make_session_id("seed-a"), make_session_id("seed-a"));
        assert_ne!(make_session_id("seed-a"), make_session_id("seed-b"));
        assert!(make_session_id("seed-a").starts_with("mergen-"));
    }

    #[test]
    fn chat_completion_request_omits_session_id_when_absent() {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: Some("hi".to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let body = ChatCompletionRequest {
            model: "m",
            messages: &messages,
            tools: &serde_json::json!({}),
            tool_choice: "auto",
            session_id: None,
        };
        let serialized = serde_json::to_value(&body).unwrap();
        assert!(
            serialized.get("session_id").is_none(),
            "session_id must be absent for non-OpenRouter providers"
        );
    }

    #[test]
    fn chat_completion_request_includes_session_id_when_present() {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: Some("hi".to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let body = ChatCompletionRequest {
            model: "m",
            messages: &messages,
            tools: &serde_json::json!({}),
            tool_choice: "auto",
            session_id: Some("mergen-deadbeef"),
        };
        let serialized = serde_json::to_value(&body).unwrap();
        assert_eq!(serialized["session_id"], "mergen-deadbeef");
    }

    /// Minimal single-shot HTTP server that records the request body it receives.
    async fn spawn_body_recording_server(
        response_body: &'static str,
    ) -> (String, tokio::task::JoinHandle<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock server");
        let addr = listener.local_addr().expect("local addr");
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            // Read until the full JSON body (terminated by the closing brace) arrives.
            loop {
                let n = match socket.read(&mut chunk).await {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(_) => break,
                };
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf);
                if let Some(idx) = text.find("\r\n\r\n") {
                    let headers = &text[..idx];
                    let content_len = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                v.trim().parse::<usize>().ok()
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    if text.len() - (idx + 4) >= content_len {
                        break;
                    }
                }
            }
            let text = String::from_utf8_lossy(&buf).to_string();
            let body = text
                .split_once("\r\n\r\n")
                .map(|(_, b)| b.to_string())
                .unwrap_or(text);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            let _ = socket.write_all(response.as_bytes()).await;
            let _ = socket.flush().await;
            body
        });
        (format!("http://{addr}/v1"), handle)
    }

    #[tokio::test]
    async fn openrouter_requests_carry_session_id_and_other_providers_do_not() {
        const OK_RESPONSE: &str =
            r#"{"choices":[{"message":{"role":"assistant","content":"ok"}}]}"#;

        // --- OpenRouter-style endpoint: session_id must be present ---
        let (url, server) = spawn_body_recording_server(OK_RESPONSE).await;
        let cfg = Config {
            api_url: url.clone(),
            api_key_env: "MERGEN_TEST_KEY".to_string(),
            api_key: None,
            model: "deepseek/deepseek-chat".to_string(),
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
        std::env::set_var("MERGEN_TEST_KEY", "test-key");

        // Force OpenRouter detection by pointing the client at an OpenRouter host.
        let mut client = LlmClient::from_config(&cfg, false).expect("client");
        client.is_openrouter = true;

        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: Some("hello".to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let (_msg, _usage) = client
            .chat(&messages, &serde_json::json!({}), Some("mergen-abc123"))
            .await
            .expect("chat should succeed");

        let body = server.await.expect("server task");
        let parsed: serde_json::Value = serde_json::from_str(&body).expect("body is json");
        assert_eq!(parsed["session_id"], "mergen-abc123");

        // --- Non-OpenRouter endpoint: session_id must be omitted ---
        let (url, server) = spawn_body_recording_server(OK_RESPONSE).await;
        let cfg = Config {
            api_url: url,
            ..cfg
        };
        let client = LlmClient::from_config(&cfg, false).expect("client");
        assert!(!client.is_openrouter);
        let (_msg, _usage) = client
            .chat(&messages, &serde_json::json!({}), Some("mergen-abc123"))
            .await
            .expect("chat should succeed");

        let body = server.await.expect("server task");
        let parsed: serde_json::Value = serde_json::from_str(&body).expect("body is json");
        assert!(
            parsed.get("session_id").is_none(),
            "session_id leaked to a non-OpenRouter provider: {parsed}"
        );

        std::env::remove_var("MERGEN_TEST_KEY");
    }

    // ------------------------------------------------------------------
    // Adversarial suite 3 (LLM side): retry and backoff.
    // ------------------------------------------------------------------

    /// One scripted HTTP reply: status, extra headers, body.
    pub(crate) type ScriptedReply = (u16, Vec<(&'static str, String)>, String);

    /// A mock chat-completions server that answers each request with the next
    /// scripted reply (the last one repeats) and records every request body.
    pub(crate) async fn spawn_scripted_server(
        replies: Vec<ScriptedReply>,
    ) -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let bodies = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let recorded = Arc::clone(&bodies);
        tokio::spawn(async move {
            let mut served = 0usize;
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let mut buf: Vec<u8> = Vec::new();
                let mut chunk = [0u8; 4096];
                let body = loop {
                    let n = match socket.read(&mut chunk).await {
                        Ok(0) | Err(_) => break None,
                        Ok(n) => n,
                    };
                    buf.extend_from_slice(&chunk[..n]);
                    let Some(idx) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
                        continue;
                    };
                    let headers = String::from_utf8_lossy(&buf[..idx]).to_string();
                    let content_len = headers
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())
                                .flatten()
                        })
                        .unwrap_or(0);
                    if buf.len() - (idx + 4) >= content_len {
                        break Some(String::from_utf8_lossy(&buf[idx + 4..]).to_string());
                    }
                };
                let Some(body) = body else { continue };
                recorded.lock().unwrap().push(body);
                let (status, headers, reply_body) = replies[served.min(replies.len() - 1)].clone();
                served += 1;
                let mut extra = String::new();
                for (name, value) in headers {
                    extra.push_str(&format!("{name}: {value}\r\n"));
                }
                let response = format!(
                    "HTTP/1.1 {status} Scripted\r\nContent-Type: application/json\r\n{extra}\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{reply_body}",
                    reply_body.len()
                );
                let _ = socket.write_all(response.as_bytes()).await;
                let _ = socket.flush().await;
                let _ = socket.shutdown().await;
            }
        });
        (format!("http://{addr}/v1"), bodies)
    }

    pub(crate) const OK_CHAT_BODY: &str = r#"{"choices":[{"message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}"#;

    /// A configuration for tests that never reach a real endpoint.
    fn plain_config() -> Config {
        Config {
            api_url: "http://127.0.0.1:1/v1".to_string(),
            api_key_env: "MERGEN_PLAIN_TEST_KEY_UNSET".to_string(),
            api_key: Some("test-key".to_string()),
            model: "test/model".to_string(),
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
        }
    }

    fn retry_test_client(url: &str, attempts: u32) -> LlmClient {
        let cfg = Config {
            api_url: url.to_string(),
            api_key_env: "MERGEN_RETRY_TEST_KEY_UNSET".to_string(),
            api_key: Some("test-key".to_string()),
            model: "test/model".to_string(),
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
        let mut client = LlmClient::from_config(&cfg, true).expect("client");
        client.retry = RetryPolicy {
            max_attempts: attempts,
            base_delay: Duration::from_millis(1),
            max_delay: Duration::from_millis(5),
            max_retry_after: Duration::from_millis(50),
        };
        client
    }

    fn hello() -> Vec<ChatMessage> {
        vec![ChatMessage {
            role: "user".to_string(),
            content: Some("hello".to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }]
    }

    #[tokio::test]
    async fn llm_client_retries_a_429_and_then_succeeds() {
        let (url, bodies) = spawn_scripted_server(vec![
            (
                429,
                vec![("Retry-After", "0".to_string())],
                r#"{"error":"rate limited"}"#.to_string(),
            ),
            (200, vec![], OK_CHAT_BODY.to_string()),
        ])
        .await;
        let client = retry_test_client(&url, 4);
        let (msg, usage) = client
            .chat(&hello(), &serde_json::json!([]), None)
            .await
            .expect("the retry must recover");
        assert_eq!(msg.content.as_deref(), Some("ok"));
        assert_eq!(usage.map(|u| u.prompt_tokens), Some(3));
        assert_eq!(bodies.lock().unwrap().len(), 2, "exactly one retry");
    }

    #[tokio::test]
    async fn llm_client_retries_5xx_and_gives_up_after_max_attempts() {
        let (url, bodies) =
            spawn_scripted_server(vec![(503, vec![], "upstream overloaded".to_string())]).await;
        let client = retry_test_client(&url, 3);
        let err = client
            .chat(&hello(), &serde_json::json!([]), None)
            .await
            .expect_err("a persistent 503 must fail");
        assert!(err.contains("503"), "{err}");
        assert!(err.contains("gave up after 3 attempts"), "{err}");
        assert_eq!(bodies.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn llm_client_never_retries_400_401_or_403() {
        for status in [400u16, 401, 403, 404, 422] {
            let (url, bodies) =
                spawn_scripted_server(vec![(status, vec![], r#"{"error":"nope"}"#.to_string())])
                    .await;
            let client = retry_test_client(&url, 5);
            let err = client
                .chat(&hello(), &serde_json::json!([]), None)
                .await
                .expect_err("must fail");
            assert!(err.contains(&status.to_string()), "{err}");
            assert!(
                !err.contains("gave up"),
                "{status} must not be retried: {err}"
            );
            assert_eq!(
                bodies.lock().unwrap().len(),
                1,
                "status {status} must be sent exactly once"
            );
        }
    }

    #[tokio::test]
    async fn llm_client_does_not_retry_an_unparseable_success_body() {
        let (url, bodies) =
            spawn_scripted_server(vec![(200, vec![], "this is not json".to_string())]).await;
        let client = retry_test_client(&url, 4);
        let err = client
            .chat(&hello(), &serde_json::json!([]), None)
            .await
            .expect_err("must fail");
        assert!(err.contains("failed to parse"), "{err}");
        assert_eq!(bodies.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn llm_client_retries_connection_failures() {
        // Nothing listens on port 1.
        let client = retry_test_client("http://127.0.0.1:1/v1", 2);
        let err = client
            .chat(&hello(), &serde_json::json!([]), None)
            .await
            .expect_err("must fail");
        assert!(err.contains("gave up after 2 attempts"), "{err}");
    }

    #[test]
    fn llm_errors_are_classified_by_status() {
        use reqwest::StatusCode;
        let class = |code: u16| match LlmError::from_status(
            StatusCode::from_u16(code).unwrap(),
            "body",
            None,
        ) {
            LlmError::Retryable { .. } => "retry",
            LlmError::Auth(_) => "auth",
            LlmError::BadRequest(_) => "bad",
            LlmError::Parse(_) => "parse",
            LlmError::Config(_) => "config",
        };
        assert_eq!(class(429), "retry");
        assert_eq!(class(408), "retry");
        assert_eq!(class(500), "retry");
        assert_eq!(class(502), "retry");
        assert_eq!(class(599), "retry");
        assert_eq!(class(401), "auth");
        assert_eq!(class(403), "auth");
        assert_eq!(class(400), "bad");
        assert_eq!(class(404), "bad");
        assert_eq!(class(422), "bad");
    }

    #[test]
    fn retry_delays_are_bounded_jittered_and_honor_retry_after() {
        let policy = RetryPolicy::default();
        assert_eq!(
            policy.delay_for(0, Some(Duration::from_secs(2))),
            Duration::from_secs(2)
        );
        assert_eq!(
            policy.delay_for(0, Some(Duration::from_secs(3600))),
            policy.max_retry_after,
            "a hostile Retry-After is capped"
        );
        for retry in 0..40 {
            let window = policy
                .base_delay
                .checked_mul(1u32 << retry.min(16))
                .unwrap_or(policy.max_delay)
                .min(policy.max_delay);
            let delay = policy.delay_for(retry, None);
            assert!(
                delay >= window / 2,
                "retry {retry}: {delay:?} < {:?}",
                window / 2
            );
            assert!(delay <= window, "retry {retry}: {delay:?} > {window:?}");
        }
    }

    #[test]
    fn retry_after_header_is_parsed_in_seconds_only() {
        use reqwest::header::{HeaderMap, HeaderValue, RETRY_AFTER};
        let mut headers = HeaderMap::new();
        assert_eq!(parse_retry_after(&headers), None);
        headers.insert(RETRY_AFTER, HeaderValue::from_static("7"));
        assert_eq!(parse_retry_after(&headers), Some(Duration::from_secs(7)));
        headers.insert(RETRY_AFTER, HeaderValue::from_static("-1"));
        assert_eq!(parse_retry_after(&headers), None);
        headers.insert(
            RETRY_AFTER,
            HeaderValue::from_static("Wed, 21 Oct 2015 07:28:00 GMT"),
        );
        assert_eq!(parse_retry_after(&headers), None);
    }

    // ------------------------------------------------------------------
    // CLI telemetry: delegate usage must be counted exactly once.
    // ------------------------------------------------------------------

    /// Replays queued responses; answers "done" once the queue is empty.
    struct QueueBackend {
        replies: std::sync::Mutex<std::collections::VecDeque<(ChatMessage, Option<Usage>)>>,
    }

    impl QueueBackend {
        fn new(replies: Vec<(ChatMessage, Option<Usage>)>) -> Self {
            Self {
                replies: std::sync::Mutex::new(replies.into()),
            }
        }
    }

    impl ChatBackend for QueueBackend {
        fn chat<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _tools_schema: &'a Value,
            _session_id: Option<&'a str>,
        ) -> ChatFuture<'a> {
            let next = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or((assistant_reply("done", None), None));
            Box::pin(async move { Ok(next) })
        }
    }

    fn assistant_reply(text: &str, tool_call: Option<(&str, &str)>) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_string(),
            content: tool_call.is_none().then(|| text.to_string()),
            tool_calls: tool_call.map(|(name, args)| {
                vec![ToolCall {
                    id: "call-1".to_string(),
                    call_type: "function".to_string(),
                    function: FunctionCall {
                        name: name.to_string(),
                        arguments: args.to_string(),
                    },
                }]
            }),
            tool_call_id: None,
            name: None,
        }
    }

    fn usage(prompt: u64, completion: u64) -> Option<Usage> {
        Some(Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            prompt_tokens_details: None,
            cached_tokens: None,
            cache_read_input_tokens: None,
            cost: None,
        })
    }

    #[tokio::test]
    async fn cli_turns_count_delegate_usage_exactly_once() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("mergen_cli_telemetry_{nanos}"));
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let schema = tools::tool_definitions();

        // Turn 1 delegates once (the delegate spends 100/20 tokens); turn 2
        // does not delegate at all.
        let main = QueueBackend::new(vec![
            (
                assistant_reply("", Some(("delegate", r#"{"task":"look around"}"#))),
                usage(10, 2),
            ),
            (assistant_reply("turn one done", None), usage(10, 2)),
            (assistant_reply("turn two done", None), usage(10, 2)),
        ]);
        let delegate_backend: Arc<dyn ChatBackend + Send + Sync> = Arc::new(QueueBackend::new(
            vec![(assistant_reply("delegate report", None), usage(100, 20))],
        ));

        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let env = CliTurnEnv {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            workspace_root: &root,
            home_dir: None,
            max_output_lines: 40,
            max_output_chars: 4000,
            max_iterations: 5,
            tools_schema: &schema,
            delegate_backend: &delegate_backend,
            session_id: "telemetry-test",
            config: &plain_config(),
            file_tracker: &tools::FileTracker::default(),
            mcp: &SessionMcp::from_config(&plain_config(), Path::new(".")),
            cron: &SessionCron::from_config(&plain_config(), Path::new(".")),
            verify: None,
            evidence: None,
        };
        let mut messages = vec![system_chat_message("fixed prefix".to_string())];
        let mut cwd = root.clone();
        let mut telemetry = SessionTelemetry::default();
        let mut observer = CliTurnObserver;

        run_cli_turn(
            &main,
            &env,
            &mut messages,
            &mut cwd,
            "first",
            &mut telemetry,
            &mut observer,
        )
        .await
        .expect("turn 1");
        assert_eq!(telemetry.delegate_turns, 1);
        assert_eq!(telemetry.delegate_prompt_tokens, 100);

        run_cli_turn(
            &main,
            &env,
            &mut messages,
            &mut cwd,
            "second",
            &mut telemetry,
            &mut observer,
        )
        .await
        .expect("turn 2");
        assert_eq!(
            telemetry.delegate_turns, 1,
            "turn 2 must not re-add turn 1's delegate usage"
        );
        assert_eq!(telemetry.delegate_prompt_tokens, 100);
        assert_eq!(telemetry.delegate_completion_tokens, 20);

        let _ = std::fs::remove_dir_all(&root);
    }

    // ------------------------------------------------------------------
    // v0.8: fuel gauge placement, cache-stable prefix and /reset.
    // ------------------------------------------------------------------

    /// Replays queued replies and records every request's message list.
    struct RecordingBackend {
        replies: std::sync::Mutex<std::collections::VecDeque<(ChatMessage, Option<Usage>)>>,
        requests: std::sync::Mutex<Vec<Vec<ChatMessage>>>,
    }

    impl ChatBackend for RecordingBackend {
        fn chat<'a>(
            &'a self,
            messages: &'a [ChatMessage],
            _tools_schema: &'a Value,
            _session_id: Option<&'a str>,
        ) -> ChatFuture<'a> {
            self.requests.lock().unwrap().push(messages.to_vec());
            let next = self
                .replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or((assistant_reply("done", None), None));
            Box::pin(async move { Ok(next) })
        }
    }

    fn serialized(messages: &[ChatMessage]) -> Vec<String> {
        messages
            .iter()
            .map(|m| serde_json::to_string(m).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn the_system_prefix_stays_byte_identical_and_gauges_only_end_tool_results() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("mergen_prefix_{nanos}"));
        std::fs::create_dir_all(root.join("skills")).unwrap();
        std::fs::write(root.join("SOUL.md"), "# Soul\nBe brief.\n").unwrap();
        std::fs::write(root.join("MEMORY.md"), "- uses cargo\n").unwrap();
        std::fs::write(root.join("notes.txt"), "alpha\n").unwrap();

        let build_prefix = || {
            build_fixed_system_prompt(
                &root.join("SOUL.md"),
                &root.join("MEMORY.md"),
                &root.join("skills"),
                &root,
                None,
                &[],
            )
        };
        let prefix = build_prefix();
        assert_eq!(
            prefix.as_bytes(),
            build_prefix().as_bytes(),
            "deterministic"
        );
        assert!(
            !prefix.contains("[gauge"),
            "the gauge never enters the prefix"
        );

        let call = |name: &str, args: &str| assistant_reply("", Some((name, args)));
        let backend = RecordingBackend {
            replies: std::sync::Mutex::new(
                vec![
                    (
                        call("bash_exec", r#"{"command":"echo hi"}"#),
                        usage(1_000, 20),
                    ),
                    (
                        call("read_file", r#"{"path":"notes.txt"}"#),
                        usage(1_100, 20),
                    ),
                    (assistant_reply("first done", None), usage(1_200, 10)),
                    (
                        call("bash_exec", r#"{"command":"exit 2"}"#),
                        usage(1_300, 20),
                    ),
                    (assistant_reply("second done", None), usage(1_400, 10)),
                ]
                .into(),
            ),
            requests: std::sync::Mutex::new(Vec::new()),
        };
        let delegate_backend: Arc<dyn ChatBackend + Send + Sync> =
            Arc::new(QueueBackend::new(vec![]));
        let store = MemoryStore::open_in_memory().unwrap();
        let schema = tools::tool_definitions();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut config = plain_config();
        config.context_window = Some(10_000);
        let tracker = tools::FileTracker::default();
        let env = CliTurnEnv {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            workspace_root: &root,
            home_dir: None,
            max_output_lines: 40,
            max_output_chars: 4000,
            max_iterations: 5,
            tools_schema: &schema,
            delegate_backend: &delegate_backend,
            session_id: "prefix-test",
            config: &config,
            file_tracker: &tracker,
            mcp: &SessionMcp::from_config(&plain_config(), Path::new(".")),
            cron: &SessionCron::from_config(&plain_config(), Path::new(".")),
            verify: None,
            evidence: None,
        };
        let mut messages = vec![system_chat_message(prefix.clone())];
        let mut cwd = root.clone();
        let mut telemetry = SessionTelemetry::default();
        let mut observer = CliTurnObserver;

        for input in ["first", "second"] {
            run_cli_turn(
                &backend,
                &env,
                &mut messages,
                &mut cwd,
                input,
                &mut telemetry,
                &mut observer,
            )
            .await
            .expect("turn");
        }

        let requests = backend.requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 5);
        for (i, request) in requests.iter().enumerate() {
            // The system prompt is byte-for-byte the same on every call ...
            assert_eq!(request[0].role, "system");
            assert_eq!(
                request[0].content.as_deref().unwrap().as_bytes(),
                prefix.as_bytes(),
                "call {i} changed the system prompt"
            );
            // ... and every request extends the previous one without
            // rewriting it, so the provider's prefix cache keeps hitting.
            if i > 0 {
                let before = serialized(&requests[i - 1]);
                let now = serialized(request);
                assert_eq!(
                    &now[..before.len()],
                    &before[..],
                    "call {i} rewrote history"
                );
            }
        }

        // Gauge lines sit only at the end of tool results.
        let tool_messages: Vec<&ChatMessage> =
            messages.iter().filter(|m| m.role == "tool").collect();
        assert_eq!(tool_messages.len(), 3);
        let gauges: Vec<&str> = tool_messages
            .iter()
            .map(|m| m.content.as_deref().unwrap().lines().last().unwrap())
            .collect();
        assert!(
            gauges[0].starts_with("[gauge turn=1 ctx=1k/10k(10%) cache=0% cost=n/a elapsed="),
            "{}",
            gauges[0]
        );
        assert!(
            gauges[1].starts_with("[gauge turn=2 ctx=1.1k/10k(11%) "),
            "{}",
            gauges[1]
        );
        // Turn 2 continues the session count (3 calls in turn 1 + 1).
        assert!(
            gauges[2].starts_with("[gauge turn=4 ctx=1.3k/10k(13%) "),
            "{}",
            gauges[2]
        );
        for gauge in &gauges {
            assert!(gauge.ends_with(']'));
        }
        for message in messages.iter().filter(|m| m.role != "tool") {
            assert!(
                !message
                    .content
                    .as_deref()
                    .unwrap_or_default()
                    .contains("[gauge"),
                "a {} message carries a gauge",
                message.role
            );
        }
        // The status line still comes first.
        assert!(tool_messages[0]
            .content
            .as_deref()
            .unwrap()
            .starts_with("ok=true exit=0 "));
        assert!(tool_messages[2]
            .content
            .as_deref()
            .unwrap()
            .starts_with("ok=false exit=2 "));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn reset_zeroes_every_session_counter() {
        let mut telemetry = SessionTelemetry::default();
        let mut turn = TurnTelemetry::default();
        turn.record(Some(&Usage {
            prompt_tokens: 1_000,
            completion_tokens: 200,
            cached_tokens: Some(600),
            cost: Some(0.02),
            ..Usage::default()
        }));
        turn.elapsed = Duration::from_secs(12);
        telemetry.add_turn(&turn);
        telemetry.add_delegate_usage(&delegate::DelegateUsage {
            prompt_tokens: 50,
            turns: 2,
            reported_cost_usd: 0.01,
            reported_cost_calls: 1,
            ..delegate::DelegateUsage::default()
        });
        assert!(telemetry.cost_usd(None).is_some());
        assert_eq!(telemetry.elapsed_secs(), 12);

        telemetry.reset();
        assert_eq!(telemetry.prompt_tokens, 0);
        assert_eq!(telemetry.cached_tokens, 0);
        assert_eq!(telemetry.cache_hit_ratio_pct(), 0.0);
        assert_eq!(telemetry.completion_tokens, 0);
        assert_eq!(telemetry.llm_turns, 0);
        assert_eq!(telemetry.user_turns, 0);
        assert_eq!(telemetry.delegate_turns, 0);
        assert_eq!(telemetry.delegate_prompt_tokens, 0);
        assert_eq!(telemetry.last_context_tokens, 0);
        assert_eq!(telemetry.cost_usd(None), None);
        assert_eq!(telemetry.elapsed_secs(), 0);
        assert!(telemetry.format_cost_and_time(None).contains("n/a"));
    }

    #[test]
    fn the_default_soul_carries_the_three_line_tool_contract() {
        let soul = include_str!("../SOUL.md");
        assert_eq!(TOOL_OUTPUT_CONTRACT.lines().count(), 3);
        for line in TOOL_OUTPUT_CONTRACT.lines() {
            assert!(soul.contains(line), "SOUL.md is missing: {line}");
        }
        // The contract describes the gauge; it never carries a live reading.
        assert!(
            !soul
                .match_indices("[gauge turn=")
                .any(|(i, m)| soul[i + m.len()..].starts_with(|c: char| c.is_ascii_digit())),
            "no live gauge value in SOUL.md"
        );

        let missing = std::env::temp_dir().join("mergen_no_such_soul_dir");
        let prompt = build_fixed_system_prompt(
            &missing.join("SOUL.md"),
            &missing.join("MEMORY.md"),
            &missing.join("skills"),
            &missing,
            None,
            &[],
        );
        assert!(prompt.contains(TOOL_OUTPUT_CONTRACT));
    }

    #[test]
    fn the_mcp_prompt_line_is_one_static_line_of_server_names() {
        assert_eq!(mcp_prompt_line(&[]), None);
        let servers = vec!["filesystem".to_string(), "github".to_string()];
        assert_eq!(
            mcp_prompt_line(&servers).as_deref(),
            Some("Configured MCP servers (lazy): filesystem, github. Use mcp_list -> mcp_inspect -> mcp_call.")
        );
        let missing = std::env::temp_dir().join("mergen_no_such_soul_dir");
        let build = |servers: &[String]| {
            build_fixed_system_prompt(
                &missing.join("SOUL.md"),
                &missing.join("MEMORY.md"),
                &missing.join("skills"),
                &missing,
                None,
                servers,
            )
        };
        let without = build(&[]);
        let with = build(&servers);
        assert!(!without.contains("MCP servers"));
        assert_eq!(
            with,
            format!("{without}\n\n---\n\n{}", mcp_prompt_line(&servers).unwrap()),
            "the line is appended after the existing prefix, nothing else changes"
        );
        assert_eq!(with.as_bytes(), build(&servers).as_bytes());
    }

    // ---------------- verification gate & evidence ----------------

    fn gate_root(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("mergen_gate_{tag}_{nanos}"));
        std::fs::create_dir_all(root.join("skills")).unwrap();
        root
    }

    fn git_in(root: &Path, args: &[&str]) {
        let status = std::process::Command::new("git")
            .args(["-c", "user.email=t@example.com", "-c", "user.name=t"])
            .args(args)
            .current_dir(root)
            .output()
            .unwrap();
        assert!(status.status.success(), "git {args:?}: {status:?}");
    }

    fn git_repo(tag: &str) -> PathBuf {
        let root = gate_root(tag);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn a() {}\n").unwrap();
        std::fs::write(root.join(".gitignore"), "skills/\n").unwrap();
        git_in(&root, &["init", "-q"]);
        git_in(&root, &["add", "."]);
        git_in(&root, &["commit", "-q", "-m", "init"]);
        root
    }

    fn gate(
        command: Option<&str>,
        max_retries: u32,
        allowed: &[&str],
        root: &Path,
    ) -> verify::VerifyGate {
        let mut cfg = plain_config();
        cfg.verify = Some(config::VerifyConfig {
            command: command.map(str::to_string),
            timeout_secs: Some(20),
            max_retries: Some(max_retries),
            allowed_paths: (!allowed.is_empty())
                .then(|| allowed.iter().map(|p| p.to_string()).collect()),
        });
        verify::VerifyGate::from_config(&cfg, root).expect("gate configured")
    }

    #[derive(Default)]
    struct GateObserver {
        events: Vec<verify::VerifyEvent>,
    }

    impl TurnObserver for GateObserver {
        fn on_tool_start(&mut self, _: &str, _: &str, _: &str) {}
        fn on_tool_finish(&mut self, _: &str, _: &str, _: &str, _: bool) {}
        fn on_assistant_message(&mut self, _: &str) {}
        fn on_loop_breaker(&mut self, _: &str) {}
        fn on_telemetry(&mut self, _: &str) {}
        fn on_verify(&mut self, event: &verify::VerifyEvent) {
            self.events.push(event.clone());
        }
    }

    struct GateRun {
        outcome: Result<TurnOutcome, String>,
        requests: Vec<Vec<ChatMessage>>,
        messages: Vec<ChatMessage>,
        events: Vec<verify::VerifyEvent>,
        telemetry: SessionTelemetry,
        prefix: String,
    }

    fn recording(replies: Vec<(ChatMessage, Option<Usage>)>) -> RecordingBackend {
        RecordingBackend {
            replies: std::sync::Mutex::new(replies.into()),
            requests: std::sync::Mutex::new(Vec::new()),
        }
    }

    async fn run_gate_turn(
        root: &Path,
        gate: Option<&verify::VerifyGate>,
        evidence: Option<&evidence::EvidenceLog>,
        replies: Vec<(ChatMessage, Option<Usage>)>,
        delegate_backend: Arc<dyn ChatBackend + Send + Sync>,
    ) -> GateRun {
        let prefix = build_fixed_system_prompt(
            &root.join("SOUL.md"),
            &root.join("MEMORY.md"),
            &root.join("skills"),
            root,
            None,
            &[],
        );
        let backend = recording(replies);
        let store = MemoryStore::open_in_memory().unwrap();
        let schema = tools::session_tool_definitions(&[]);
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let config = plain_config();
        let tracker = tools::FileTracker::default();
        let mcp = SessionMcp::from_config(&config, root);
        let cron = SessionCron::from_config(&config, root);
        let env = CliTurnEnv {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            workspace_root: root,
            home_dir: None,
            max_output_lines: 40,
            max_output_chars: 4000,
            max_iterations: 10,
            tools_schema: &schema,
            delegate_backend: &delegate_backend,
            session_id: "gate-test",
            config: &config,
            file_tracker: &tracker,
            mcp: &mcp,
            cron: &cron,
            verify: gate,
            evidence,
        };
        let mut messages = vec![system_chat_message(prefix.clone())];
        let mut cwd = root.to_path_buf();
        let mut telemetry = SessionTelemetry::default();
        let mut observer = GateObserver::default();
        let outcome = run_cli_turn(
            &backend,
            &env,
            &mut messages,
            &mut cwd,
            "do the task",
            &mut telemetry,
            &mut observer,
        )
        .await;
        let requests = backend.requests.lock().unwrap().clone();
        GateRun {
            outcome,
            requests,
            messages,
            events: observer.events,
            telemetry,
            prefix,
        }
    }

    fn no_delegate() -> Arc<dyn ChatBackend + Send + Sync> {
        Arc::new(QueueBackend::new(vec![]))
    }

    fn call(name: &str, args: &str) -> ChatMessage {
        assistant_reply("", Some((name, args)))
    }

    fn feedback_messages(messages: &[ChatMessage]) -> Vec<String> {
        messages
            .iter()
            .filter(|m| m.role == "user")
            .filter_map(|m| m.content.clone())
            .filter(|c| c.starts_with("[VERIFY_FAILED]"))
            .collect()
    }

    #[tokio::test]
    async fn the_gate_never_runs_on_chat_or_read_only_turns() {
        let root = git_repo("readonly");
        let gate = gate(Some("touch verify_ran"), 2, &[], &root);
        // Pure chat.
        let run = run_gate_turn(
            &root,
            Some(&gate),
            None,
            vec![(assistant_reply("hi", None), usage(10, 2))],
            no_delegate(),
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::Completed));
        assert_eq!(run.requests.len(), 1);
        // Read-only tools, a shell command included (porcelain unchanged).
        let run = run_gate_turn(
            &root,
            Some(&gate),
            None,
            vec![
                (call("read_file", r#"{"path":"src/lib.rs"}"#), usage(10, 2)),
                (
                    call("bash_exec", r#"{"command":"git log --oneline | head -1"}"#),
                    usage(10, 2),
                ),
                (assistant_reply("read it", None), usage(10, 2)),
            ],
            no_delegate(),
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::Completed));
        assert_eq!(run.requests.len(), 3, "no extra LLM call");
        assert!(run.events.is_empty(), "{:?}", run.events);
        assert!(!root.join("verify_ran").exists(), "the command never ran");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_passing_check_adds_no_llm_call_and_no_message() {
        let root = gate_root("pass");
        let gate = gate(Some("test -f app.txt && touch verified"), 2, &[], &root);
        let run = run_gate_turn(
            &root,
            Some(&gate),
            None,
            vec![
                (
                    call("write_file", r#"{"path":"app.txt","content":"v1\n"}"#),
                    usage(100, 10),
                ),
                (assistant_reply("written", None), usage(120, 5)),
            ],
            no_delegate(),
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::Completed));
        assert!(root.join("verified").exists(), "the hook ran");
        assert_eq!(run.requests.len(), 2, "zero extra turns");
        assert_eq!(run.telemetry.llm_turns, 2);
        assert_eq!(
            run.telemetry.prompt_tokens + run.telemetry.completion_tokens,
            235
        );
        assert!(feedback_messages(&run.messages).is_empty());
        assert_eq!(run.messages.last().unwrap().role, "assistant");
        assert_eq!(run.events.len(), 1);
        assert!(run.events[0].passed);
        let _ = std::fs::remove_dir_all(&root);
    }

    const FLAKY: &str = "grep -q fixed app.txt || { echo 'error[E0425]: cannot find value `x` in this scope'; echo '  --> src/lib.rs:2:5'; for i in $(seq 1 300); do echo \"noise line $i\"; done; exit 101; }";

    #[tokio::test]
    async fn a_failed_check_feeds_back_a_compact_summary_and_the_agent_fixes_it() {
        let root = gate_root("fix");
        let gate = gate(Some(FLAKY), 2, &[], &root);
        let run = run_gate_turn(
            &root,
            Some(&gate),
            None,
            vec![
                (
                    call("write_file", r#"{"path":"app.txt","content":"broken\n"}"#),
                    usage(100, 10),
                ),
                (assistant_reply("done", None), usage(110, 5)),
                (
                    call("write_file", r#"{"path":"app.txt","content":"fixed\n"}"#),
                    usage(150, 10),
                ),
                (assistant_reply("fixed it", None), usage(160, 5)),
            ],
            no_delegate(),
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::Completed));
        assert_eq!(run.requests.len(), 4);
        let feedback = feedback_messages(&run.messages);
        assert_eq!(feedback.len(), 1);
        let msg = &feedback[0];
        let expected_start = format!(
            "[VERIFY_FAILED] {FLAKY} exited with 101. Errors: error[E0425]: cannot find value `x` in this scope | --> src/lib.rs:2:5. Full log: .mergen/logs/verify-"
        );
        assert!(msg.starts_with(&expected_start), "{msg}");
        assert!(msg.ends_with(". Fix and retry."), "{msg}");
        let errors = msg.split(" Errors: ").nth(1).unwrap();
        assert!(
            !errors.contains("noise line"),
            "only error lines reach the model: {msg}"
        );
        let summary_len = msg.len() - FLAKY.len();
        assert!(
            summary_len < 260,
            "compact: {summary_len} bytes besides the command"
        );
        let log = msg
            .split("Full log: ")
            .nth(1)
            .unwrap()
            .split(". Fix")
            .next()
            .unwrap();
        let full = std::fs::read_to_string(root.join(log)).unwrap();
        assert!(full.contains("noise line 300"), "full output kept on disk");
        assert_eq!(run.events.len(), 2);
        assert!(!run.events[0].passed && !run.events[0].gave_up);
        assert_eq!(run.events[0].attempt, 1);
        assert!(run.events[1].passed);
        assert_eq!(run.events[1].attempt, 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_retry_lock_stops_at_max_retries_with_verify_failed() {
        for max_retries in [0_u32, 2] {
            let root = gate_root("retries");
            let gate = gate(
                Some("echo 'error: still broken' >&2; exit 2"),
                max_retries,
                &[],
                &root,
            );
            let mut replies = vec![(
                call("write_file", r#"{"path":"app.txt","content":"x\n"}"#),
                usage(10, 1),
            )];
            for i in 0..6 {
                replies.push((assistant_reply(&format!("done {i}"), None), usage(10, 1)));
            }
            let run = run_gate_turn(&root, Some(&gate), None, replies, no_delegate()).await;
            assert_eq!(
                run.outcome,
                Ok(TurnOutcome::VerifyFailed),
                "max_retries={max_retries}"
            );
            let checks = max_retries as usize + 1;
            assert_eq!(run.events.len(), checks);
            assert_eq!(feedback_messages(&run.messages).len(), max_retries as usize);
            // One call for the write, then one per check: no runaway loop.
            assert_eq!(run.requests.len(), 1 + checks);
            let last = run.events.last().unwrap();
            assert!(last.gave_up && !last.passed);
            assert!(
                last.message
                    .contains("exited with 2. Errors: error: still broken"),
                "{}",
                last.message
            );
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[tokio::test]
    async fn the_scope_hook_rejects_files_outside_allowed_paths() {
        let root = git_repo("scope");
        let gate = gate(None, 2, &["src/"], &root);
        let run = run_gate_turn(
            &root,
            Some(&gate),
            None,
            vec![
                (
                    call(
                        "write_file",
                        r#"{"path":"src/lib.rs","content":"pub fn b() {}\n"}"#,
                    ),
                    usage(10, 1),
                ),
                (
                    call("bash_exec", r#"{"command":"echo note > notes.txt"}"#),
                    usage(10, 1),
                ),
                (assistant_reply("done", None), usage(10, 1)),
                (
                    call("bash_exec", r#"{"command":"rm notes.txt"}"#),
                    usage(10, 1),
                ),
                (assistant_reply("reverted", None), usage(10, 1)),
            ],
            no_delegate(),
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::Completed));
        let feedback = feedback_messages(&run.messages);
        assert_eq!(
            feedback,
            vec!["[VERIFY_FAILED] out-of-scope file modified: notes.txt (allowed: src/). Revert those changes and retry.".to_string()]
        );
        assert!(run.events[1].passed);

        // A file tool writing outside the scope is caught without git too.
        let plain = gate_root("scope_plain");
        let gate = gate_for_plain(&plain);
        let run = run_gate_turn(
            &plain,
            Some(&gate),
            None,
            vec![
                (
                    call("write_file", r#"{"path":"README.md","content":"x\n"}"#),
                    usage(10, 1),
                ),
                (assistant_reply("done", None), usage(10, 1)),
            ],
            no_delegate(),
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::VerifyFailed));
        assert!(run.events[0]
            .message
            .contains("out-of-scope file modified: README.md"));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&plain);
    }

    fn gate_for_plain(root: &Path) -> verify::VerifyGate {
        gate(None, 0, &["src/"], root)
    }

    #[tokio::test]
    async fn delegates_are_verified_too() {
        let root = gate_root("delegate");
        let gate = gate(Some(FLAKY), 2, &[], &root);
        let child = Arc::new(recording(vec![
            (
                call("write_file", r#"{"path":"app.txt","content":"broken\n"}"#),
                usage(10, 1),
            ),
            (assistant_reply("child done", None), usage(10, 1)),
            (
                call("write_file", r#"{"path":"app.txt","content":"fixed\n"}"#),
                usage(10, 1),
            ),
            (assistant_reply("child fixed", None), usage(10, 1)),
        ]));
        let child_backend: Arc<dyn ChatBackend + Send + Sync> = child.clone();
        let run = run_gate_turn(
            &root,
            Some(&gate),
            None,
            vec![
                (
                    call(
                        "delegate",
                        r#"{"task":"write app.txt","mode":"edit","max_turns":8}"#,
                    ),
                    usage(10, 1),
                ),
                (assistant_reply("parent done", None), usage(10, 1)),
            ],
            child_backend,
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::Completed));
        let child_requests = child.requests.lock().unwrap().clone();
        assert_eq!(child_requests.len(), 4);
        assert!(
            feedback_messages(child_requests.last().unwrap()).len() == 1,
            "the sub-agent got the feedback"
        );
        // The parent's own check passes on the fixed file.
        assert_eq!(run.events.len(), 1);
        assert!(run.events[0].passed);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn evidence_records_every_step_outside_the_context_and_the_prefix_holds() {
        let root = gate_root("evidence");
        let gate = gate(Some(FLAKY), 2, &[], &root);
        let log = evidence::EvidenceLog::new(
            root.join(".mergen/traces"),
            evidence::new_run_id("session"),
        );
        let run = run_gate_turn(
            &root,
            Some(&gate),
            Some(&log),
            vec![
                (
                    call("write_file", r#"{"path":"app.txt","content":"broken\n"}"#),
                    usage(1_000, 20),
                ),
                (assistant_reply("done", None), usage(1_100, 5)),
                (
                    call("bash_exec", r#"{"command":"echo fixed > app.txt"}"#),
                    usage(1_200, 30),
                ),
                (assistant_reply("fixed", None), usage(1_300, 5)),
            ],
            no_delegate(),
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::Completed));

        // The prefix never changes and every request extends the previous one.
        assert_eq!(run.requests.len(), 4);
        for (i, request) in run.requests.iter().enumerate() {
            assert_eq!(
                request[0].content.as_deref().unwrap().as_bytes(),
                run.prefix.as_bytes(),
                "call {i}"
            );
            if i > 0 {
                let before = serialized(&run.requests[i - 1]);
                assert_eq!(
                    &serialized(request)[..before.len()],
                    &before[..],
                    "call {i}"
                );
            }
            let text = serialized(request).join("");
            assert!(
                !text.contains(&log.run_id()),
                "evidence never enters the context"
            );
        }

        let text = std::fs::read_to_string(log.path()).unwrap();
        let records: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let kinds: Vec<&str> = records
            .iter()
            .map(|r| r["kind"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            ["file_edit", "verify_hook", "tool_call", "verify_hook"]
        );
        let steps: Vec<u64> = records
            .iter()
            .map(|r| r["step"].as_u64().unwrap())
            .collect();
        assert_eq!(steps, [1, 2, 3, 4]);
        assert!(records.iter().all(|r| r["run_id"] == log.run_id().as_str()));
        // Tokens of the call that asked for the step; the gate costs none.
        assert_eq!(records[0]["tokens_used"], 1_020);
        assert_eq!(records[1]["tokens_used"], 0);
        assert_eq!(records[2]["tokens_used"], 1_230);
        assert_eq!(records[0]["command_or_tool"], "write_file app.txt");
        assert_eq!(records[0]["diff_stat"], Value::Null, "not a git repository");
        assert_eq!(records[1]["exit_code"], 101);
        assert!(records[1]["log_path"]
            .as_str()
            .unwrap()
            .starts_with(".mergen/logs/verify-"));
        assert_eq!(
            records[2]["command_or_tool"],
            "bash_exec: echo fixed > app.txt"
        );
        assert_eq!(records[2]["exit_code"], 0);
        assert_eq!(records[3]["exit_code"], 0);
        // The hash is the FNV-1a of the tool output, before the gauge line.
        let tool_output = run
            .messages
            .iter()
            .find(|m| m.role == "tool")
            .unwrap()
            .content
            .clone()
            .unwrap();
        let raw = tool_output.rsplit_once('\n').unwrap().0;
        assert_eq!(
            records[0]["output_hash"],
            evidence::fnv1a64_hex(raw.as_bytes()).as_str()
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn file_edits_carry_a_git_diff_stat() {
        let root = git_repo("diffstat");
        let log = evidence::EvidenceLog::new(
            root.join(".mergen/traces"),
            evidence::new_run_id("session"),
        );
        let run = run_gate_turn(
            &root,
            None,
            Some(&log),
            vec![
                (
                    call(
                        "write_file",
                        r#"{"path":"src/lib.rs","content":"pub fn a() {}\npub fn b() {}\n"}"#,
                    ),
                    usage(10, 1),
                ),
                (
                    call("write_file", r#"{"path":"src/new.rs","content":"x\n"}"#),
                    usage(10, 1),
                ),
                (assistant_reply("done", None), usage(10, 1)),
            ],
            no_delegate(),
        )
        .await;
        assert_eq!(run.outcome, Ok(TurnOutcome::Completed));
        let text = std::fs::read_to_string(log.path()).unwrap();
        let records: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(records[0]["diff_stat"], "src/lib.rs +1 -0");
        assert_eq!(records[1]["diff_stat"], "src/new.rs (untracked)");
        // The trail stays out of `git status`.
        let status = std::process::Command::new("git")
            .args(["status", "--porcelain"])
            .current_dir(&root)
            .output()
            .unwrap();
        assert!(!String::from_utf8_lossy(&status.stdout).contains(".mergen"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_cron_prompt_line_is_static_and_present_exactly_with_the_feature() {
        let missing = std::env::temp_dir().join("mergen_no_such_soul_dir_cron");
        let build = || {
            build_fixed_system_prompt(
                &missing.join("SOUL.md"),
                &missing.join("MEMORY.md"),
                &missing.join("skills"),
                &missing,
                None,
                &[],
            )
        };
        let prompt = build();
        assert_eq!(
            prompt.matches(CRON_PROMPT_LINE).count(),
            usize::from(cfg!(feature = "cron"))
        );
        if cfg!(feature = "cron") {
            assert!(prompt.ends_with(&format!("\n\n---\n\n{CRON_PROMPT_LINE}")));
        }
        assert_eq!(prompt.as_bytes(), build().as_bytes());
    }

    #[test]
    fn cron_subcommands_parse_only_with_the_feature() {
        let args = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        #[cfg(feature = "cron")]
        {
            assert_eq!(
                parse_cli_args(&args(&["cron", "run"])),
                Ok(CliMode::CronRun)
            );
            assert_eq!(
                parse_cli_args(&args(&["cron", "list"])),
                Ok(CliMode::CronList)
            );
        }
        #[cfg(not(feature = "cron"))]
        assert!(parse_cli_args(&args(&["cron", "run"]))
            .unwrap_err()
            .contains("--features cron"));
        // Anything else stays a one-shot prompt.
        assert_eq!(
            parse_cli_args(&args(&["cron", "jobs", "please"])),
            Ok(CliMode::OneShot("cron jobs please".to_string()))
        );
    }

    #[cfg(feature = "cron")]
    #[tokio::test]
    async fn cron_tool_calls_never_touch_the_system_prefix() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("mergen_cron_prefix_{nanos}"));
        std::fs::create_dir_all(root.join("skills")).unwrap();
        std::fs::write(root.join("SOUL.md"), "# Soul\n").unwrap();
        let prefix = build_fixed_system_prompt(
            &root.join("SOUL.md"),
            &root.join("MEMORY.md"),
            &root.join("skills"),
            &root,
            None,
            &[],
        );
        assert!(prefix.ends_with(CRON_PROMPT_LINE));

        let call = |name: &str, args: &str| assistant_reply("", Some((name, args)));
        let backend = RecordingBackend {
            replies: std::sync::Mutex::new(
                vec![
                    (
                        call(
                            "cron_add",
                            r#"{"name":"tests","schedule":"every=15m","prompt":"run tests"}"#,
                        ),
                        usage(1_000, 20),
                    ),
                    (call("cron_list", "{}"), usage(1_100, 20)),
                    (
                        call(
                            "cron_add",
                            r#"{"name":"bad","schedule":"every=5s","prompt":"x"}"#,
                        ),
                        usage(1_200, 20),
                    ),
                    (call("cron_list", "{}"), usage(1_300, 20)),
                    (assistant_reply("scheduled", None), usage(1_400, 10)),
                ]
                .into(),
            ),
            requests: std::sync::Mutex::new(Vec::new()),
        };
        let delegate_backend: Arc<dyn ChatBackend + Send + Sync> =
            Arc::new(QueueBackend::new(vec![]));
        let store = MemoryStore::open_in_memory().unwrap();
        let schema = tools::session_tool_definitions(&[]);
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let config = plain_config();
        let tracker = tools::FileTracker::default();
        let mcp = SessionMcp::from_config(&config, &root);
        let cron = SessionCron::from_config(&config, &root);
        let env = CliTurnEnv {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            workspace_root: &root,
            home_dir: None,
            max_output_lines: 40,
            max_output_chars: 4000,
            max_iterations: 8,
            tools_schema: &schema,
            delegate_backend: &delegate_backend,
            session_id: "cron-prefix-test",
            config: &config,
            file_tracker: &tracker,
            mcp: &mcp,
            cron: &cron,
            verify: None,
            evidence: None,
        };
        let mut messages = vec![system_chat_message(prefix.clone())];
        let mut cwd = root.clone();
        let mut telemetry = SessionTelemetry::default();
        let mut observer = CliTurnObserver;
        run_cli_turn(
            &backend,
            &env,
            &mut messages,
            &mut cwd,
            "schedule the tests",
            &mut telemetry,
            &mut observer,
        )
        .await
        .expect("turn");

        let requests = backend.requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 5);
        for (i, request) in requests.iter().enumerate() {
            assert_eq!(
                request[0].content.as_deref().unwrap().as_bytes(),
                prefix.as_bytes(),
                "call {i} changed the system prompt"
            );
            if i > 0 {
                let before = serialized(&requests[i - 1]);
                assert_eq!(&serialized(request)[..before.len()], &before[..]);
            }
        }
        let tools: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "tool")
            .map(|m| m.content.as_deref().unwrap())
            .collect();
        assert!(tools[0].starts_with("ok=true id="), "{}", tools[0]);
        assert!(
            tools[1].starts_with("ok=true count=1/20\njobs[1]{"),
            "{}",
            tools[1]
        );
        assert!(
            tools[2].starts_with("ok=false err=invalid_schedule"),
            "{}",
            tools[2]
        );
        // Every tool result ends with the gauge, never the prompt.
        assert!(tools
            .iter()
            .all(|t| t.lines().last().unwrap().starts_with("[gauge turn=")));
        assert_eq!(cron.load_jobs().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn mcp_turns_never_touch_the_system_prefix() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("mergen_mcp_prefix_{nanos}"));
        std::fs::create_dir_all(root.join("skills")).unwrap();
        std::fs::write(root.join("SOUL.md"), "# Soul\n").unwrap();
        let mcp = mcp::test_support::fake_manager("normal", None, &root);
        let prefix = build_fixed_system_prompt(
            &root.join("SOUL.md"),
            &root.join("MEMORY.md"),
            &root.join("skills"),
            &root,
            None,
            &mcp.server_names(),
        );
        assert!(prefix.ends_with(
            "Configured MCP servers (lazy): fake. Use mcp_list -> mcp_inspect -> mcp_call."
        ));

        let call = |name: &str, args: &str| assistant_reply("", Some((name, args)));
        let backend = RecordingBackend {
            replies: std::sync::Mutex::new(
                vec![
                    (call("mcp_list", "{}"), usage(1_000, 20)),
                    (
                        call("mcp_inspect", r#"{"server":"fake","tool":"echo"}"#),
                        usage(1_100, 20),
                    ),
                    (
                        call(
                            "mcp_call",
                            r#"{"server":"fake","tool":"echo","arguments":{"text":"hi"}}"#,
                        ),
                        usage(1_200, 20),
                    ),
                    (assistant_reply("done", None), usage(1_300, 10)),
                ]
                .into(),
            ),
            requests: std::sync::Mutex::new(Vec::new()),
        };
        let delegate_backend: Arc<dyn ChatBackend + Send + Sync> =
            Arc::new(QueueBackend::new(vec![]));
        let store = MemoryStore::open_in_memory().unwrap();
        let schema = tools::session_tool_definitions(&mcp.server_names());
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let config = plain_config();
        let tracker = tools::FileTracker::default();
        let env = CliTurnEnv {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            workspace_root: &root,
            home_dir: None,
            max_output_lines: 40,
            max_output_chars: 4000,
            max_iterations: 6,
            tools_schema: &schema,
            delegate_backend: &delegate_backend,
            session_id: "mcp-prefix-test",
            config: &config,
            file_tracker: &tracker,
            mcp: &mcp,
            cron: &SessionCron::from_config(&config, &root),
            verify: None,
            evidence: None,
        };
        let mut messages = vec![system_chat_message(prefix.clone())];
        let mut cwd = root.clone();
        let mut telemetry = SessionTelemetry::default();
        let mut observer = CliTurnObserver;
        run_cli_turn(
            &backend,
            &env,
            &mut messages,
            &mut cwd,
            "use the fake server",
            &mut telemetry,
            &mut observer,
        )
        .await
        .expect("turn");

        let requests = backend.requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 4);
        for (i, request) in requests.iter().enumerate() {
            assert_eq!(
                request[0].content.as_deref().unwrap().as_bytes(),
                prefix.as_bytes(),
                "call {i} changed the system prompt"
            );
            if i > 0 {
                let before = serialized(&requests[i - 1]);
                assert_eq!(&serialized(request)[..before.len()], &before[..]);
            }
        }
        let tools: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == "tool")
            .map(|m| m.content.as_deref().unwrap())
            .collect();
        assert!(
            tools[0].starts_with("ok=true servers=1 tools=6\ntools[6]{server,name,description}:")
        );
        assert!(tools[1].starts_with("ok=true server=fake tool=echo\n"));
        assert!(tools[2].contains("echo: hi (ping answered: true)"));
        for tool in &tools {
            assert!(tool.lines().last().unwrap().starts_with("[gauge turn="));
        }
        mcp.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&root);
    }
}
