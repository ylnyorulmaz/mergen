//! Optional embedded web UI (`--web`).
//!
//! A deliberately small HTTP/1.1 + Server-Sent Events server built directly on
//! `tokio::net::TcpListener`. No web framework is pulled in: the module relies
//! on the standard library and the crates the harness already uses.
//!
//! The module is compiled behind the `web` Cargo feature. Without it the
//! binary contains no web server code at all and `--web` is rejected at
//! argument-parse time.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, watch, Semaphore};

use crate::config::ResolvedConfig;
use crate::memory::MemoryStore;
use crate::{ChatBackend, ChatMessage, SessionTelemetry, TurnOptions};

/// The single-page UI, embedded into the binary at compile time.
pub(crate) const UI_HTML: &str = include_str!("../assets/ui.html");

/// Environment variable holding the bearer token required by the API.
pub(crate) const TOKEN_ENV: &str = "MERGEN_WEB_TOKEN";

/// Maximum accepted request body size (1 MiB). Larger bodies are rejected
/// before they are buffered, so a single client cannot exhaust memory.
const MAX_BODY_BYTES: usize = 1024 * 1024;

/// Maximum accepted request-line plus header block size.
const MAX_HEAD_BYTES: usize = 64 * 1024;

/// Time a client gets to send a complete request (headers and body). A slow
/// or stalled client (slowloris) is answered with 408 and disconnected.
pub(crate) const DEFAULT_REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum number of connections served at the same time. Further clients get
/// a quick 503 instead of exhausting file descriptors.
pub(crate) const DEFAULT_MAX_CONNECTIONS: usize = 64;

/// A parsed HTTP request.
#[derive(Debug, Clone)]
struct Request {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: String,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }
}

/// True when the address refers to the loopback interface.
pub(crate) fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_matches(|c| c == '[' || c == ']');
    let lowered = trimmed.to_ascii_lowercase();
    if lowered == "localhost" {
        return true;
    }
    // `::1` is the IPv6 loopback.
    if lowered == "::1" || lowered == "0:0:0:0:0:0:0:1" {
        return true;
    }
    // Any address in 127.0.0.0/8 is loopback.
    trimmed
        .split('.')
        .next()
        .map(|first| first == "127")
        .unwrap_or(false)
}

/// Configuration for the embedded web server.
#[derive(Debug, Clone)]
pub(crate) struct WebConfig {
    pub(crate) host: String,
    pub(crate) port: u16,
    /// Bearer token required by every API endpoint. It always exists: when
    /// `MERGEN_WEB_TOKEN` is not set, a random one is generated at startup.
    pub(crate) token: String,
    /// True when `token` was generated for this run rather than read from
    /// the environment, so it has to be shown to the user.
    pub(crate) token_generated: bool,
    /// Time a client gets to send a complete request.
    pub(crate) read_timeout: Duration,
    /// Maximum number of concurrently served connections.
    pub(crate) max_connections: usize,
}

/// The error returned when the server refuses to start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StartupError(pub(crate) String);

impl std::fmt::Display for StartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Builds the web server configuration from the CLI flags and the environment.
///
/// A bearer token is always required. On loopback a random session token is
/// generated when `MERGEN_WEB_TOKEN` is not set; a non-loopback bind address
/// is refused without an explicit `MERGEN_WEB_TOKEN`, because a token that is
/// only printed to a local console is not a sound way to share network access.
pub(crate) fn build_web_config(host: &str, port: u16) -> Result<WebConfig, StartupError> {
    let env_token = std::env::var(TOKEN_ENV)
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty());

    if !is_loopback_host(host) && env_token.is_none() {
        return Err(StartupError(format!(
            "refusing to bind `{host}`: binding outside the loopback interface requires \
             {TOKEN_ENV} to be set. Export a secret token, e.g. \
             `{TOKEN_ENV}=$(openssl rand -hex 24)`, or use `--host 127.0.0.1`."
        )));
    }

    let (token, token_generated) = match env_token {
        Some(token) => (token, false),
        None => (generate_token(), true),
    };

    Ok(WebConfig {
        host: host.trim().to_string(),
        port,
        token,
        token_generated,
        read_timeout: DEFAULT_REQUEST_READ_TIMEOUT,
        max_connections: DEFAULT_MAX_CONNECTIONS,
    })
}

/// Generates a 256-bit random session token, hex encoded.
///
/// The OS random source is used where available; the fallback hashes the
/// time with `RandomState`, whose keys are seeded from the OS as well.
pub(crate) fn generate_token() -> String {
    let mut bytes = [0u8; 32];
    if !fill_os_random(&mut bytes) {
        use std::hash::{BuildHasher, Hasher};
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        for (index, chunk) in bytes.chunks_mut(8).enumerate() {
            let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
            hasher.write_u128(nanos);
            hasher.write_usize(index);
            hasher.write_u32(std::process::id());
            let word = hasher.finish().to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(unix)]
fn fill_os_random(buf: &mut [u8]) -> bool {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .is_ok()
}

#[cfg(not(unix))]
fn fill_os_random(_buf: &mut [u8]) -> bool {
    false
}

/// Extracts the host name from a `Host` header or an origin authority,
/// dropping the port and IPv6 brackets.
fn host_name(authority: &str) -> String {
    let trimmed = authority.trim();
    let name = if let Some(rest) = trimmed.strip_prefix('[') {
        rest.split(']').next().unwrap_or_default()
    } else {
        match trimmed.rsplit_once(':') {
            Some((name, port)) if port.chars().all(|c| c.is_ascii_digit()) => name,
            _ => trimmed,
        }
    };
    name.to_ascii_lowercase()
}

/// True when the bind address listens on every interface.
fn is_unspecified_host(host: &str) -> bool {
    matches!(
        host.trim().trim_matches(|c| c == '[' || c == ']'),
        "" | "0.0.0.0" | "::" | "0:0:0:0:0:0:0:0"
    )
}

/// DNS-rebinding guard: the `Host` header must name this server.
///
/// A loopback name is always accepted. A server bound to a specific address
/// also accepts that address; one bound to every interface accepts any name,
/// since the mandatory token is what protects it there.
pub(crate) fn host_header_allowed(host_header: Option<&str>, bind_host: &str) -> bool {
    let Some(header) = host_header else {
        return false;
    };
    let name = host_name(header);
    if name.is_empty() {
        return false;
    }
    if is_loopback_host(&name) || is_unspecified_host(bind_host) {
        return true;
    }
    name == host_name(bind_host)
}

/// CSRF guard: a browser `Origin` must match the `Host` the request was sent
/// to. Requests without an `Origin` (curl, scripts) are not cross-site.
pub(crate) fn origin_allowed(origin: Option<&str>, host_header: Option<&str>) -> bool {
    let Some(origin) = origin.map(str::trim) else {
        return true;
    };
    let Some(host) = host_header.map(str::trim) else {
        return false;
    };
    let authority = origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
        .map(|rest| rest.trim_end_matches('/'));
    match authority {
        Some(authority) => authority.eq_ignore_ascii_case(host),
        // `null` (sandboxed frames, file://) and unknown schemes are refused.
        None => false,
    }
}

/// True when the request declares a JSON body.
///
/// `text/plain`, `multipart/form-data` and `application/x-www-form-urlencoded`
/// can be sent cross-site without a CORS preflight, so mutating endpoints only
/// accept `application/json`.
fn has_json_content_type(request: &Request) -> bool {
    request
        .header("content-type")
        .and_then(|v| v.split(';').next())
        .map(|media| media.trim().eq_ignore_ascii_case("application/json"))
        .unwrap_or(false)
}

fn is_mutating_method(method: &str) -> bool {
    matches!(method, "POST" | "PUT" | "PATCH" | "DELETE")
}

/// Shared state for the web server.
pub(crate) struct WebState {
    /// The active configuration. It is replaced when the settings are saved so
    /// the running session follows the file on disk.
    pub(crate) resolved: tokio::sync::RwLock<ResolvedConfig>,
    pub(crate) memory: Arc<MemoryStore>,
    /// The active LLM backend. It is replaced at runtime when the settings
    /// are saved, so a provider/model/API-key change takes effect without
    /// restarting the service.
    pub(crate) client: tokio::sync::RwLock<Arc<dyn ChatBackend + Send + Sync>>,
    pub(crate) delegate: tokio::sync::RwLock<Arc<dyn ChatBackend + Send + Sync>>,
    pub(crate) tools_schema: Value,
    pub(crate) base_cwd: PathBuf,
    pub(crate) session_id: String,
    pub(crate) telemetry: tokio::sync::Mutex<SessionTelemetry>,
    pub(crate) messages: tokio::sync::Mutex<Vec<ChatMessage>>,
    pub(crate) config: tokio::sync::Mutex<WebConfig>,
    /// Model selection for the running session: `(model, subagent_model)`.
    pub(crate) models: tokio::sync::Mutex<(String, Option<String>)>,
    /// The configuration file backing this session, if one was found.
    pub(crate) config_path: Option<PathBuf>,
    /// The tool cwd of the session. It survives between turns, so a worktree
    /// entered with `checkpoint_start` stays active for the next message.
    pub(crate) cwd: tokio::sync::Mutex<PathBuf>,
    /// File versions the agent has seen, for `edit_file`'s stale check.
    pub(crate) files: crate::tools::FileTracker,
    /// MCP servers of the session (an empty placeholder without `mcp`).
    /// The set is fixed at startup, like the tool schema.
    pub(crate) mcp: crate::SessionMcp,
    /// Scheduled jobs of the workspace (an empty placeholder without
    /// `cron`). Shared with the scheduler task; `/reset` leaves them alone.
    pub(crate) cron: Arc<crate::SessionCron>,
    /// The session's evidence trail (fixed at startup), when `[evidence]`
    /// is on. `/reset` starts a new run.
    pub(crate) evidence: Option<crate::evidence::EvidenceLog>,
}

impl WebState {
    /// Returns a snapshot of the active configuration.
    pub(crate) async fn resolved(&self) -> ResolvedConfig {
        self.resolved.read().await.clone()
    }

    /// Returns the model selection for the running session.
    pub(crate) async fn models(&self) -> (String, Option<String>) {
        self.models.lock().await.clone()
    }

    /// Updates the in-session model selection.
    ///
    /// The change only affects the running session: the on-disk configuration
    /// file is left untouched.
    pub(crate) async fn set_models(&self, model: Option<String>, subagent_model: Option<String>) {
        let mut slot = self.models.lock().await;
        let current = slot.clone();
        slot.0 = model
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty())
            .unwrap_or(current.0);
        slot.1 = subagent_model
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty());
    }
}

/// A request that could not be read, with the status to answer it with.
#[derive(Debug)]
struct HttpError {
    status: u16,
    message: String,
}

impl HttpError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

/// Reads and parses a single HTTP request from the socket.
async fn read_request(stream: &mut TcpStream) -> Result<Request, HttpError> {
    let mut buffer: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    // Read until the header block is complete.
    let head_end = loop {
        if let Some(pos) = find_head_end(&buffer) {
            break pos;
        }
        if buffer.len() > MAX_HEAD_BYTES {
            return Err(HttpError::new(431, "request headers too large"));
        }
        let read = stream
            .read(&mut chunk)
            .await
            .map_err(|e| HttpError::new(400, e.to_string()))?;
        if read == 0 {
            return Err(HttpError::new(
                400,
                "connection closed before the request was complete",
            ));
        }
        buffer.extend_from_slice(&chunk[..read]);
    };

    let head = String::from_utf8_lossy(&buffer[..head_end]).to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_uppercase();
    let path = parts.next().unwrap_or_default().to_string();
    if method.is_empty() || path.is_empty() {
        return Err(HttpError::new(400, "malformed request line"));
    }

    let mut headers = HashMap::new();
    let mut content_lengths: Vec<String> = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim().to_string();
            if name == "content-length" {
                content_lengths.push(value.clone());
            }
            headers.insert(name, value);
        }
    }

    if headers.contains_key("transfer-encoding") {
        return Err(HttpError::new(
            501,
            "chunked request bodies are not supported; send a Content-Length",
        ));
    }

    // Conflicting or malformed lengths are a request-smuggling vector.
    content_lengths.dedup();
    let content_length: usize = match content_lengths.as_slice() {
        [] => 0,
        [single] => single
            .parse()
            .map_err(|_| HttpError::new(400, "invalid Content-Length"))?,
        _ => return Err(HttpError::new(400, "conflicting Content-Length headers")),
    };
    if content_length > MAX_BODY_BYTES {
        return Err(HttpError::new(413, "request body too large"));
    }

    let body_start = head_end + 4;
    let mut body = buffer[body_start..].to_vec();
    while body.len() < content_length {
        let read = stream
            .read(&mut chunk)
            .await
            .map_err(|e| HttpError::new(400, e.to_string()))?;
        if read == 0 {
            return Err(HttpError::new(400, "request body ended early"));
        }
        body.extend_from_slice(&chunk[..read]);
    }
    body.truncate(content_length);

    Ok(Request {
        method,
        path,
        headers,
        body: String::from_utf8_lossy(&body).to_string(),
    })
}

/// Finds the offset of the `\r\n\r\n` header terminator.
fn find_head_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|w| w == b"\r\n\r\n")
}

/// Writes a complete HTTP/1.1 response with the given body.
async fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    extra_headers: &[(&str, &str)],
) -> Result<(), String> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n",
        body.len()
    );
    for (name, value) in extra_headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("\r\n");

    stream
        .write_all(head.as_bytes())
        .await
        .map_err(|e| e.to_string())?;
    stream.write_all(body).await.map_err(|e| e.to_string())?;
    stream.flush().await.map_err(|e| e.to_string())?;
    Ok(())
}

/// Writes a JSON response.
async fn write_json(stream: &mut TcpStream, status: u16, value: &Value) -> Result<(), String> {
    let body = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    write_response(
        stream,
        status,
        "application/json; charset=utf-8",
        &body,
        &[],
    )
    .await
}

/// Checks the bearer token of an incoming request.
///
/// A token is always configured, so there is no unauthenticated mode.
async fn is_authorized(state: &WebState, request: &Request) -> bool {
    let expected = {
        let config = state.config.lock().await;
        config.token.clone()
    };
    if expected.is_empty() {
        return false;
    }

    let header = request.header("authorization").unwrap_or_default();
    let provided = header
        .strip_prefix("Bearer ")
        .or_else(|| header.strip_prefix("bearer "))
        .map(str::trim)
        .unwrap_or_default();

    // Compare without short-circuiting so the comparison time does not leak
    // the position of the first differing byte.
    if provided.len() != expected.len() {
        return false;
    }
    provided
        .bytes()
        .zip(expected.bytes())
        .fold(0u8, |acc, (a, b)| acc | (a ^ b))
        == 0
}

/// Serves the embedded single-page UI.
async fn serve_ui(stream: &mut TcpStream) -> Result<(), String> {
    write_response(
        stream,
        200,
        "text/html; charset=utf-8",
        UI_HTML.as_bytes(),
        &[("Cache-Control", "no-store")],
    )
    .await
}

/// Builds the status payload shown in the dashboard.
/// Jobs on disk and the latest finished runs, for the UI's CRON card. Built
/// without `--features cron`, the route does not exist (404) and the card
/// stays hidden.
#[cfg(feature = "cron")]
fn cron_payload(state: &WebState) -> Value {
    let (jobs, error) = match state.cron.load_jobs() {
        Ok(jobs) => (jobs.iter().map(crate::cron::job_view).collect(), None),
        Err(err) => (Vec::new(), Some(err)),
    };
    json!({
        "jobs": jobs,
        "events": state.cron.recent_events(),
        "max_jobs": state.cron.settings().max_jobs,
        "tick_secs": state.cron.settings().tick_secs,
        "error": error,
    })
}

async fn status_payload(state: &WebState) -> Value {
    let telemetry = state.telemetry.lock().await.clone();
    let (model, subagent_model) = state.models().await;
    let (pricing, context_window) = {
        let resolved = state.resolved().await;
        (resolved.cfg.pricing, resolved.cfg.context_window_tokens())
    };
    // A token is always required; kept in the payload for the UI.
    let auth_required = true;

    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "model": model,
        "subagent_model": subagent_model,
        "auth_required": auth_required,
        "cwd": state.cwd.lock().await.display().to_string(),
        "session_id": state.session_id,
        "telemetry": {
            "prompt_tokens": telemetry.prompt_tokens,
            "cached_tokens": telemetry.cached_tokens,
            "completion_tokens": telemetry.completion_tokens,
            "llm_turns": telemetry.llm_turns,
            "user_turns": telemetry.user_turns,
            "delegate_turns": telemetry.delegate_turns,
            "cache_hit_ratio_pct": telemetry.cache_hit_ratio_pct(),
            "cost_usd": telemetry.cost_usd(pricing.as_ref()),
            "elapsed_secs": telemetry.elapsed_secs(),
            "context_tokens": telemetry.last_context_tokens,
            "context_window": context_window,
        },
    })
}

/// Builds the skills + playbook listing payload.
async fn skills_payload(state: &WebState) -> Value {
    let counts = state.memory.get_skill_usage_counts().unwrap_or_default();
    let resolved = state.resolved().await;
    let skills = crate::skills::format_skills_with_usage(&resolved.skills_dir, &counts)
        .unwrap_or_else(|e| format!("[skills error] {e}"));
    let playbooks =
        crate::playbooks::format_playbooks_list(&state.base_cwd, resolved.home_dir.as_deref());
    json!({
        "skills": skills,
        "playbooks": playbooks,
    })
}

/// A well-known provider preset offered in the settings panel.
struct ProviderPreset {
    id: &'static str,
    label: &'static str,
    base_url: &'static str,
}

/// The provider presets shown in the settings panel.
const PROVIDER_PRESETS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "openrouter",
        label: "OpenRouter",
        base_url: "https://openrouter.ai/api/v1",
    },
    ProviderPreset {
        id: "openai",
        label: "OpenAI",
        base_url: "https://api.openai.com/v1",
    },
    ProviderPreset {
        id: "anthropic",
        label: "Anthropic-compatible",
        base_url: "https://api.anthropic.com/v1",
    },
    ProviderPreset {
        id: "deepseek",
        label: "DeepSeek",
        base_url: "https://api.deepseek.com/v1",
    },
    ProviderPreset {
        id: "custom",
        label: "Custom URL",
        base_url: "",
    },
];

/// Identifies the provider preset matching a base URL.
fn detect_provider(base_url: &str) -> &'static str {
    let lowered = base_url.trim().to_ascii_lowercase();
    for preset in PROVIDER_PRESETS {
        if preset.base_url.is_empty() {
            continue;
        }
        if lowered == preset.base_url {
            return preset.id;
        }
    }
    if lowered.contains("openrouter.ai") {
        return "openrouter";
    }
    if lowered.contains("api.openai.com") {
        return "openai";
    }
    if lowered.contains("anthropic.com") {
        return "anthropic";
    }
    if lowered.contains("deepseek.com") {
        return "deepseek";
    }
    "custom"
}

/// Where the active API key comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApiKeySource {
    /// The key is read from an environment variable.
    Env,
    /// The key is stored in the configuration file.
    Config,
    /// No key is configured.
    None,
}

impl ApiKeySource {
    fn as_str(self) -> &'static str {
        match self {
            ApiKeySource::Env => "env",
            ApiKeySource::Config => "config",
            ApiKeySource::None => "none",
        }
    }
}

/// Masks an API key for display: only the last four characters are kept.
///
/// The key itself never leaves the server.
fn mask_api_key(key: &str) -> String {
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let tail: String = trimmed
        .chars()
        .rev()
        .take(4)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("***{tail}")
}

/// Resolves the active API key and where it came from.
///
/// The order mirrors [`crate::config::resolve_api_key`]: a key stored in the
/// configuration file wins over the environment.
fn resolve_active_api_key(cfg: &crate::config::Config) -> (Option<String>, ApiKeySource) {
    if let Some(key) = cfg.api_key.as_deref().map(str::trim) {
        if !key.is_empty() {
            return (Some(key.to_string()), ApiKeySource::Config);
        }
    }

    let env_name = cfg.api_key_env.trim();
    if !env_name.is_empty() {
        if let Ok(value) = std::env::var(env_name) {
            if !value.trim().is_empty() {
                return (Some(value), ApiKeySource::Env);
            }
        }
    }
    // The fallback chain used by `resolve_api_key`.
    if let Ok(value) = std::env::var("MERGEN_API_KEY") {
        if !value.trim().is_empty() {
            return (Some(value), ApiKeySource::Env);
        }
    }
    (None, ApiKeySource::None)
}

/// Masks the API key inside a raw TOML document.
///
/// The settings panel shows the file verbatim so it can be edited, but the
/// key must never reach the browser in clear text.
fn mask_api_key_in_toml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        let trimmed = line.trim_start();
        let key = trimmed.split('=').next().unwrap_or_default().trim();
        if key != "api_key" {
            out.push_str(line);
            out.push('\n');
            continue;
        }

        let Some(eq) = line.find('=') else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        let (head, tail) = line.split_at(eq + 1);
        let value = tail.trim_start();
        let indent = &tail[..tail.len() - value.len()];

        out.push_str(head);
        out.push_str(indent);
        if let Some(rest) = value.strip_prefix('"') {
            match rest.find('"') {
                Some(end) => {
                    out.push('"');
                    out.push_str(&mask_api_key(&rest[..end]));
                    out.push('"');
                    out.push_str(&rest[end + 1..]);
                }
                None => {
                    out.push_str(value);
                }
            }
        } else {
            out.push_str(value);
        }
        out.push('\n');
    }
    out
}

/// True for an MCP server `env` key that probably holds a credential.
fn is_secret_env_key(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    [
        "TOKEN",
        "SECRET",
        "KEY",
        "PASSWORD",
        "PASSWD",
        "CREDENTIAL",
        "AUTH",
    ]
    .iter()
    .any(|marker| upper.contains(marker))
}

/// Masks a secret for display; short values are hidden completely.
fn mask_secret(value: &str) -> String {
    if value.trim().chars().count() <= 8 {
        "***".to_string()
    } else {
        mask_api_key(value)
    }
}

/// Secret values of a configuration besides `api_key`: credential-like
/// `[mcp.servers.*.env]` values and `[cron] notify_webhook`, whose URL
/// usually embeds a bot token.
fn config_secret_values(cfg: &crate::config::Config) -> Vec<String> {
    let mut secrets: Vec<String> = cfg
        .mcp
        .iter()
        .flat_map(|mcp| mcp.servers.values())
        .flat_map(|server| server.env.iter())
        .filter(|(key, _)| is_secret_env_key(key))
        .map(|(_, value)| value.clone())
        .collect();
    secrets.extend(
        cfg.cron
            .iter()
            .filter_map(|cron| cron.notify_webhook.clone()),
    );
    secrets.retain(|value| !value.trim().is_empty() && !is_masked_key(value));
    secrets
}

/// Masks the secret values of [`config_secret_values`] inside a raw TOML
/// document, like the API key: the settings panel never shows them in
/// clear text. Values are matched as complete quoted strings.
fn mask_config_secrets_in_toml(raw: &str) -> String {
    let Ok(cfg) = crate::config::parse_config_toml(raw) else {
        return raw.to_string();
    };
    let mut out = raw.to_string();
    for value in config_secret_values(&cfg) {
        let masked = mask_secret(&value);
        out = out
            .replace(&format!("\"{value}\""), &format!("\"{masked}\""))
            .replace(&format!("'{value}'"), &format!("'{masked}'"));
    }
    out
}

/// Restores `[cron] notify_webhook` when it comes back masked; a masked
/// value with no stored original is dropped rather than saved.
fn restore_masked_webhook(cfg: &mut crate::config::Config, previous: &crate::config::Config) {
    let Some(cron) = cfg.cron.as_mut() else {
        return;
    };
    if cron.notify_webhook.as_deref().is_some_and(is_masked_key) {
        cron.notify_webhook = previous
            .cron
            .as_ref()
            .and_then(|cron| cron.notify_webhook.clone());
    }
}

/// Restores MCP `env` values that come back masked from the raw editor; a
/// masked value with no stored original is dropped rather than saved.
fn restore_masked_mcp_env(cfg: &mut crate::config::Config, previous: &crate::config::Config) {
    let Some(mcp) = cfg.mcp.as_mut() else {
        return;
    };
    for (name, server) in mcp.servers.iter_mut() {
        let stored = previous
            .mcp
            .as_ref()
            .and_then(|mcp| mcp.servers.get(name))
            .map(|server| &server.env);
        let masked: Vec<String> = server
            .env
            .iter()
            .filter(|(_, value)| is_masked_key(value))
            .map(|(key, _)| key.clone())
            .collect();
        for key in masked {
            match stored.and_then(|env| env.get(&key)) {
                Some(real) => {
                    server.env.insert(key, real.clone());
                }
                None => {
                    server.env.remove(&key);
                }
            }
        }
    }
}

/// True when a key value is a mask produced by [`mask_api_key`].
fn is_masked_key(value: &str) -> bool {
    value.trim().starts_with("***")
}

/// Restores the real key when the raw editor sent back a masked value.
///
/// Without this the user would overwrite the stored key with `***a1b2` the
/// first time they saved the raw form.
fn restore_masked_key(cfg: &mut crate::config::Config, previous: &crate::config::Config) {
    let masked = cfg
        .api_key
        .as_deref()
        .map(str::trim)
        .is_some_and(is_masked_key);
    if !masked {
        return;
    }
    match previous.api_key.clone() {
        Some(real) => cfg.api_key = Some(real),
        None => cfg.api_key = None,
    }
}

/// Reads the raw configuration file of the running session.
///
/// The API key, credential-like MCP `env` values and the cron webhook URL
/// inside the document are masked before it leaves the server.
fn read_raw_config(state: &WebState) -> (Option<String>, Option<PathBuf>) {
    let Some(path) = state.config_path.clone() else {
        return (None, None);
    };
    let raw = std::fs::read_to_string(&path).ok();
    let raw = raw.map(|text| mask_config_secrets_in_toml(&mask_api_key_in_toml(&text)));
    (raw, Some(path))
}

/// Builds the `GET /api/config` payload.
///
/// The configuration file is the single source of truth: when it exists its
/// contents are reported, so the panel always shows what is on disk even if
/// the file was edited outside the browser.
///
/// The API key is never returned in clear text: only a boolean, a masked
/// hint and the origin of the key are exposed.
async fn config_payload(state: &WebState) -> Value {
    let (raw_config, config_path) = read_raw_config(state);

    // Prefer the file; fall back to the configuration of the running session.
    let file_cfg = match (&raw_config, &config_path) {
        (Some(raw), _) => crate::config::parse_config_toml(raw).ok(),
        _ => None,
    };
    let session_cfg = state.resolved().await.cfg;
    let cfg = file_cfg.unwrap_or(session_cfg);

    let (api_key, source) = resolve_active_api_key(&cfg);

    json!({
        "provider": detect_provider(&cfg.api_url),
        "base_url": cfg.api_url,
        "model": cfg.model,
        "subagent_model": cfg.subagent_model,
        "api_key_env": cfg.api_key_env,
        "api_key_set": api_key.is_some(),
        "api_key_hint": api_key.as_deref().map(mask_api_key).unwrap_or_default(),
        "api_key_source": source.as_str(),
        "config_path": config_path.map(|p| p.display().to_string()),
        "raw_config": raw_config.unwrap_or_default(),
        "providers": PROVIDER_PRESETS
            .iter()
            .map(|p| json!({ "id": p.id, "label": p.label, "base_url": p.base_url }))
            .collect::<Vec<_>>(),
    })
}

/// Builds the worktree listing payload; the active worktree is marked.
async fn worktrees_payload(state: &WebState) -> Value {
    let active = state.cwd.lock().await.clone();
    json!({
        "worktrees": crate::handle_worktrees_command(&state.base_cwd, &active),
    })
}

/// Applies a `POST /api/settings` model change to the running session.
///
/// The LLM clients are rebuilt, so the next message really uses the new
/// model. The configuration file is not modified.
async fn apply_session_models(state: &WebState, payload: &Value) -> Result<(), String> {
    let model = payload
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|m| !m.is_empty());
    let subagent = payload.get("subagent_model").and_then(Value::as_str);
    if model.is_none() && subagent.is_none() {
        return Ok(());
    }

    let mut cfg = state.resolved().await.cfg;
    if let Some(model) = model {
        cfg.model = model.to_string();
    }
    if let Some(sub) = subagent {
        let sub = sub.trim();
        cfg.subagent_model = (!sub.is_empty()).then(|| sub.to_string());
    }
    apply_config_to_session(state, cfg, None).await
}

/// The outcome of a settings save.
enum ConfigUpdate {
    /// The structured form was applied.
    Structured,
    /// The raw TOML form was applied.
    Raw,
}

/// Reads the current configuration file, falling back to the in-memory config.
async fn current_config_text(state: &WebState) -> String {
    if let Some(path) = state.config_path.as_ref() {
        if let Ok(raw) = std::fs::read_to_string(path) {
            return raw;
        }
    }
    let resolved = state.resolved().await;
    crate::config::config_to_toml(&resolved.cfg).unwrap_or_default()
}

/// Applies a new configuration to the running session.
///
/// The LLM backend is rebuilt so the next message immediately uses the new
/// provider, model and API key; the service does not need a restart.
async fn apply_config_to_session(
    state: &WebState,
    cfg: crate::config::Config,
    api_key_override: Option<String>,
) -> Result<(), String> {
    // The key entered in the panel is kept in the session config only when it
    // is not stored in the file.
    let mut effective = cfg.clone();
    if let Some(key) = api_key_override {
        effective.api_key = Some(key);
    }

    let client = crate::LlmClient::from_config(&effective, false)
        .map_err(|e| format!("failed to apply the new configuration: {e}"))?;
    let delegate = match effective.subagent_model.as_deref().map(str::trim) {
        Some(model) if !model.is_empty() => {
            let mut delegate_cfg = effective.clone();
            delegate_cfg.model = model.to_string();
            crate::LlmClient::from_config(&delegate_cfg, false)
                .map_err(|e| format!("failed to apply the new delegate model: {e}"))?
        }
        _ => client.clone_for_delegate(),
    };

    {
        let mut slot = state.client.write().await;
        *slot = Arc::new(client);
    }
    {
        let mut slot = state.delegate.write().await;
        *slot = Arc::new(delegate);
    }

    // The in-memory configuration follows the file so the status payload and
    // the settings panel stay in sync.
    {
        let mut resolved = state.resolved.write().await;
        resolved.cfg = effective.clone();
    }

    state
        .set_models(
            Some(effective.model.clone()),
            effective.subagent_model.clone(),
        )
        .await;

    Ok(())
}

/// Applies the structured settings form.
///
/// `api_key` may be omitted or empty, in which case the existing key is kept.
async fn apply_structured_update(state: &WebState, payload: &Value) -> Result<(), String> {
    let mut cfg =
        crate::config::parse_config_toml(&current_config_text(state).await).map_err(|e| {
            format!(
                "the current configuration file is not valid TOML: {}",
                e.message
            )
        })?;

    if let Some(base_url) = payload.get("base_url").and_then(Value::as_str) {
        let trimmed = base_url.trim();
        if !trimmed.is_empty() {
            cfg.api_url = trimmed.to_string();
        }
    } else if let Some(provider) = payload.get("provider").and_then(Value::as_str) {
        if let Some(preset) = PROVIDER_PRESETS
            .iter()
            .find(|p| p.id == provider && !p.base_url.is_empty())
        {
            cfg.api_url = preset.base_url.to_string();
        }
    }

    if let Some(model) = payload.get("model").and_then(Value::as_str) {
        let trimmed = model.trim();
        if !trimmed.is_empty() {
            cfg.model = trimmed.to_string();
        }
    }

    // An absent field keeps the current value; an empty one clears it.
    if let Some(value) = payload.get("subagent_model").and_then(Value::as_str) {
        let trimmed = value.trim();
        cfg.subagent_model = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
    }

    // An empty key means "keep the current one".
    let api_key = payload
        .get("api_key")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(str::to_string);

    // A new key is persisted to the configuration file so it survives a
    // restart. The file is written with `0600` permissions.
    if let Some(key) = api_key.as_ref() {
        cfg.api_key = Some(key.clone());
    }

    write_config(state, &cfg)?;
    apply_config_to_session(state, cfg, api_key).await
}

/// Writes the configuration to disk, atomically and with `0600` permissions.
fn write_config(state: &WebState, cfg: &crate::config::Config) -> Result<(), String> {
    let Some(path) = state.config_path.as_ref() else {
        return Err(
            "no configuration file was found for this session; set `MERGEN_CONFIG` or create a `mergen.toml`"
                .to_string(),
        );
    };
    let text = crate::config::config_to_toml(cfg)?;
    crate::config::write_config_atomically(path, &text)
}

/// Applies a raw `mergen.toml` update.
async fn apply_raw_update(state: &WebState, raw: &str) -> Result<(), String> {
    let mut cfg = crate::config::parse_config_toml(raw)
        .map_err(|e| format!("invalid TOML: {}", e.message))?;

    let Some(path) = state.config_path.as_ref() else {
        return Err(
            "no configuration file was found for this session; set `MERGEN_CONFIG` or create a `mergen.toml`"
                .to_string(),
        );
    };

    // The editor shows the key masked, so a masked value keeps the stored key
    // instead of overwriting it with the mask.
    let previous = state.resolved().await.cfg;
    restore_masked_key(&mut cfg, &previous);
    restore_masked_mcp_env(&mut cfg, &previous);
    restore_masked_webhook(&mut cfg, &previous);

    let text = crate::config::config_to_toml(&cfg)?;
    crate::config::write_config_atomically(path, &text)?;

    // A raw edit may also carry a key: it is applied to the session but never
    // echoed back to the browser.
    let api_key = cfg.api_key.clone();
    apply_config_to_session(state, cfg, api_key).await
}

/// Handles `POST /api/config`.
async fn handle_config_update(state: &WebState, payload: &Value) -> Result<ConfigUpdate, String> {
    // The raw form wins when it carries TOML text.
    if let Some(raw) = payload.get("raw_config").and_then(Value::as_str) {
        if !raw.trim().is_empty() {
            apply_raw_update(state, raw).await?;
            return Ok(ConfigUpdate::Raw);
        }
    }

    apply_structured_update(state, payload).await?;
    Ok(ConfigUpdate::Structured)
}

/// Handles a slash command locally and returns the rendered text.
async fn handle_slash_command(state: &WebState, input: &str) -> Option<String> {
    match input {
        "/stats" => {
            let pricing = state.resolved().await.cfg.pricing;
            let telemetry = state.telemetry.lock().await;
            Some(format!(
                "{}\n{}",
                telemetry.format_stats_with_delegate(),
                telemetry.format_cost_and_time(pricing.as_ref())
            ))
        }
        "/skills" => {
            let payload = skills_payload(state).await;
            Some(format!(
                "{}\n{}",
                payload["skills"].as_str().unwrap_or_default(),
                payload["playbooks"].as_str().unwrap_or_default()
            ))
        }
        "/worktrees" => {
            let active = state.cwd.lock().await.clone();
            Some(crate::handle_worktrees_command(&state.base_cwd, &active))
        }
        "/checkpoints" => Some(
            crate::format_checkpoints_list(&state.memory)
                .unwrap_or_else(|e| format!("[checkpoints error] {e}")),
        ),
        "/reset" => {
            let resolved = state.resolved().await;
            let fresh = crate::build_fixed_system_prompt(
                &resolved.soul_path,
                &resolved.memory_path,
                &resolved.skills_dir,
                &state.base_cwd,
                resolved.home_dir.as_deref(),
                &state.mcp.server_names(),
            );
            let mut messages = state.messages.lock().await;
            messages.clear();
            messages.push(crate::system_chat_message(fresh));
            *state.cwd.lock().await = state.base_cwd.clone();
            // Every counter of the telemetry card starts again from zero.
            state.telemetry.lock().await.reset();
            state.files.clear();
            // Running MCP servers stop and their tool lists are forgotten.
            state.mcp.shutdown_all().await;
            let mut note =
                "Conversation cleared, fixed system prompt rebuilt and telemetry zeroed."
                    .to_string();
            // A new evidence run; the previous trace file is kept.
            if let Some(log) = &state.evidence {
                note.push_str(&format!(" Evidence run: {}.", log.rotate("web")));
            }
            Some(note)
        }
        _ => None,
    }
}

/// Starts the web server and serves requests until the process is stopped.
pub(crate) async fn serve(state: Arc<WebState>) -> Result<(), String> {
    let config = state.config.lock().await.clone();
    let addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&addr)
        .await
        .map_err(|e| format!("failed to bind {addr}: {e}"))?;

    let port = listener
        .local_addr()
        .map(|a| a.port())
        .unwrap_or(config.port);
    let browse_host = if is_unspecified_host(&config.host) {
        "127.0.0.1".to_string()
    } else if config.host.contains(':') && !config.host.starts_with('[') {
        format!("[{}]", config.host)
    } else {
        config.host.clone()
    };
    eprintln!("[web] listening on {addr} (port {port})");
    if config.token_generated {
        // The token travels in the URL fragment, which browsers never send
        // to the server; the UI moves it into local storage at once.
        eprintln!("[web] {TOKEN_ENV} is not set; generated a session token for this run");
        eprintln!(
            "[web] open: http://{browse_host}:{port}/#token={}",
            config.token
        );
    } else {
        eprintln!("[web] open: http://{browse_host}:{port}/ and enter the token from {TOKEN_ENV}");
    }
    eprintln!("[web] press Ctrl+C to stop");

    run_listener(listener, state).await;
    Ok(())
}

/// Accepts connections forever.
///
/// A failed `accept()` (e.g. `EMFILE` when file descriptors run out) is
/// logged and retried after a short pause instead of stopping the server, and
/// at most `max_connections` clients are served at once.
pub(crate) async fn run_listener(listener: TcpListener, state: Arc<WebState>) {
    let max_connections = state.config.lock().await.max_connections.max(1);
    let permits = Arc::new(Semaphore::new(max_connections));

    loop {
        let mut stream = match listener.accept().await {
            Ok((stream, _peer)) => stream,
            Err(e) => {
                eprintln!("[web] accept failed: {e}; retrying");
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };

        let Ok(permit) = Arc::clone(&permits).try_acquire_owned() else {
            tokio::spawn(async move {
                let _ = tokio::time::timeout(
                    Duration::from_secs(1),
                    write_json(
                        &mut stream,
                        503,
                        &json!({ "error": "server busy: too many connections" }),
                    ),
                )
                .await;
                linger_close(&mut stream).await;
            });
            continue;
        };

        let state = Arc::clone(&state);
        tokio::spawn(async move {
            let _permit = permit;
            if let Err(err) = handle_connection(&state, &mut stream).await {
                // The response (possibly an SSE stream) may already be under
                // way, so the failure is only logged.
                eprintln!("[web] connection error: {err}");
            }
        });
    }
}

/// How long a rejected connection is drained before it is dropped.
const LINGER_TIMEOUT: Duration = Duration::from_millis(500);
/// The most unread request bytes drained from a rejected connection.
const LINGER_MAX_BYTES: usize = 1024 * 1024;

/// Closes a connection whose request was not (fully) read.
///
/// Dropping a socket with unread input makes the kernel send a TCP reset,
/// which can destroy the error response before the client reads it. The write
/// side is shut down first, then the pending input is drained for a short,
/// bounded time.
async fn linger_close(stream: &mut TcpStream) {
    let _ = stream.shutdown().await;
    let mut sink = [0u8; 8192];
    let mut drained = 0usize;
    let _ = tokio::time::timeout(LINGER_TIMEOUT, async {
        while drained < LINGER_MAX_BYTES {
            match stream.read(&mut sink).await {
                Ok(0) | Err(_) => break,
                Ok(n) => drained += n,
            }
        }
    })
    .await;
}

/// Handles one client connection.
async fn handle_connection(state: &Arc<WebState>, stream: &mut TcpStream) -> Result<(), String> {
    let (read_timeout, bind_host) = {
        let config = state.config.lock().await;
        (config.read_timeout, config.host.clone())
    };
    let request = match tokio::time::timeout(read_timeout, read_request(stream)).await {
        Ok(Ok(request)) => request,
        Ok(Err(err)) => {
            let result = write_json(stream, err.status, &json!({ "error": err.message })).await;
            linger_close(stream).await;
            return result;
        }
        Err(_) => {
            let result = write_json(
                stream,
                408,
                &json!({ "error": "request timed out before it was complete" }),
            )
            .await;
            linger_close(stream).await;
            return result;
        }
    };
    let path = request.path.split('?').next().unwrap_or("/").to_string();
    let host = request.header("host").map(str::to_string);

    // DNS rebinding: a page on `evil.example` that resolves to 127.0.0.1
    // still sends `Host: evil.example`.
    if !host_header_allowed(host.as_deref(), &bind_host) {
        return write_json(
            stream,
            403,
            &json!({ "error": "forbidden: unexpected Host header" }),
        )
        .await;
    }

    // The shell is always served so the browser can show the token prompt;
    // every API endpoint stays behind the bearer token.
    if path == "/" && request.method == "GET" {
        return serve_ui(stream).await;
    }

    // CSRF: checked before the token so a forged request is refused even if
    // it somehow carries credentials.
    if is_mutating_method(&request.method) {
        if !origin_allowed(request.header("origin"), host.as_deref()) {
            return write_json(
                stream,
                403,
                &json!({ "error": "forbidden: cross-origin request" }),
            )
            .await;
        }
        if !has_json_content_type(&request) {
            return write_json(
                stream,
                403,
                &json!({ "error": "forbidden: mutating requests must use Content-Type: application/json" }),
            )
            .await;
        }
    }

    if !is_authorized(state, &request).await {
        write_json(
            stream,
            401,
            &json!({ "error": "unauthorized: missing or invalid bearer token" }),
        )
        .await?;
        return Ok(());
    }

    match (request.method.as_str(), path.as_str()) {
        ("GET", "/") => serve_ui(stream).await,
        ("GET", "/api/health") => write_json(stream, 200, &json!({ "status": "ok" })).await,
        ("GET", "/api/status") => write_json(stream, 200, &status_payload(state).await).await,
        ("GET", "/api/skills") => write_json(stream, 200, &skills_payload(state).await).await,
        ("GET", "/api/worktrees") => write_json(stream, 200, &worktrees_payload(state).await).await,
        ("GET", "/api/config") => write_json(stream, 200, &config_payload(state).await).await,
        #[cfg(feature = "cron")]
        ("GET", "/api/cron") => write_json(stream, 200, &cron_payload(state)).await,
        ("GET", _) | ("HEAD", _) => write_json(stream, 404, &json!({ "error": "not found" })).await,
        ("POST", "/api/config") => {
            let payload: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            match handle_config_update(state, &payload).await {
                Ok(mode) => {
                    let mut body = config_payload(state).await;
                    if let Some(obj) = body.as_object_mut() {
                        obj.insert(
                            "applied".to_string(),
                            json!(match mode {
                                ConfigUpdate::Structured => "structured",
                                ConfigUpdate::Raw => "raw",
                            }),
                        );
                    }
                    write_json(stream, 200, &body).await
                }
                Err(err) => {
                    // A malformed TOML or a rejected value is a client error.
                    write_json(stream, 400, &json!({ "error": err })).await
                }
            }
        }
        ("POST", "/api/settings") => {
            let payload: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            // The token is fixed for the lifetime of the process: allowing an
            // API call to replace or clear it would let one request turn
            // authentication off for everyone.
            if payload.get("token").is_some() {
                return write_json(
                    stream,
                    400,
                    &json!({ "error": "the API token cannot be changed at runtime; restart with a new MERGEN_WEB_TOKEN" }),
                )
                .await;
            }
            match apply_session_models(state, &payload).await {
                Ok(()) => write_json(stream, 200, &status_payload(state).await).await,
                Err(err) => write_json(stream, 400, &json!({ "error": err })).await,
            }
        }
        ("POST", "/api/chat") => {
            let payload: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            let prompt = payload
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if prompt.trim().is_empty() {
                write_json(
                    stream,
                    400,
                    &json!({ "error": "`message` must not be empty" }),
                )
                .await
            } else {
                stream_chat_turn(state, stream, prompt).await
            }
        }
        _ => write_json(stream, 405, &json!({ "error": "method not allowed" })).await,
    }
}

/// Runs a chat turn and streams the progress as Server-Sent Events.
async fn stream_chat_turn(
    state: &Arc<WebState>,
    stream: &mut TcpStream,
    prompt: String,
) -> Result<(), String> {
    let trimmed = prompt.trim().to_string();
    if trimmed.is_empty() {
        return Err("`message` must not be empty".to_string());
    }

    stream
        .write_all(
            b"HTTP/1.1 200 OK\r\n\
              Content-Type: text/event-stream; charset=utf-8\r\n\
              Cache-Control: no-store\r\n\
              Connection: close\r\n\r\n",
        )
        .await
        .map_err(|e| e.to_string())?;

    // Slash commands are answered locally, exactly like the CLI does.
    if let Some(response) = handle_slash_command(state, &trimmed).await {
        let mut sse = SseWriter { stream };
        sse.send("message", &json!(response)).await?;
        sse.send("done", &json!({ "status": "ok" })).await?;
        return Ok(());
    }

    let mut sse = SseWriter { stream };
    sse.send("status", &json!({ "state": "thinking" })).await?;

    // The observer pushes events into a channel; the SSE writer forwards them
    // to the browser while the turn is still running.
    let (tx, mut rx) = mpsc::unbounded_channel::<(String, Value)>();
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let turn_state = Arc::clone(state);
    let turn_input = trimmed.clone();
    let mut turn = tokio::spawn(async move {
        let mut cancel_rx = cancel_rx;
        let mut messages = turn_state.messages.lock().await;
        // The cwd of the previous turn (possibly a worktree) carries over.
        let mut cwd = turn_state.cwd.lock().await.clone();
        let planning_dir = turn_state.base_cwd.join(crate::DEFAULT_PLANNING_DIR);
        // The backends are read through locks so a settings save can swap
        // them while the service keeps running.
        let resolved = turn_state.resolved().await;
        let client = Arc::clone(&*turn_state.client.read().await);
        let delegate = Arc::clone(&*turn_state.delegate.read().await);
        let mut delegate_usage = crate::delegate::DelegateUsage::default();
        // Built per turn, so a `[verify]` change saved in Settings applies
        // to the next message.
        let verify_gate =
            crate::verify::VerifyGate::from_config(&resolved.cfg, &turn_state.base_cwd);
        let gauge = {
            let telemetry = turn_state.telemetry.lock().await;
            crate::gauge::GaugeContext::new(&telemetry, &resolved.cfg)
        };
        let result = {
            let mut tool_ctx = crate::tools::ToolContext {
                memory: &turn_state.memory,
                skills_dir: &resolved.skills_dir,
                planning_dir: &planning_dir,
                cwd: &mut cwd,
                max_output_lines: resolved.cfg.max_output_lines.max(1),
                max_output_chars: resolved.cfg.max_output_chars.max(256),
                workspace_root: &turn_state.base_cwd,
                home_dir: resolved.home_dir.as_deref(),
                full_tool_schema: Some(&turn_state.tools_schema),
                delegate_backend: Some(&delegate),
                delegate_usage: Some(&mut delegate_usage),
                allowed_tools: None,
                depth: 0,
                file_tracker: Some(&turn_state.files),
                mcp: Some(&turn_state.mcp),
                cron: Some(turn_state.cron.as_ref()),
                cron_job: None,
                verify: verify_gate.as_ref(),
                evidence: turn_state.evidence.as_ref(),
            };
            let opts = TurnOptions {
                tools_schema: &turn_state.tools_schema,
                user_input: &turn_input,
                max_iterations: resolved.cfg.max_tool_iterations,
                session_id: Some(&turn_state.session_id),
                gauge: Some(&gauge),
            };
            let mut observer = WebObserver { tx };
            crate::run_turn_core(
                client.as_ref(),
                &mut messages,
                &mut tool_ctx,
                &opts,
                &mut Some(&mut cancel_rx),
                &mut observer,
            )
            .await
        };

        *turn_state.cwd.lock().await = cwd;

        // Telemetry is recorded here, inside the task, so it is not lost when
        // the browser disconnects before the turn ends.
        {
            let mut telemetry = turn_state.telemetry.lock().await;
            if let Ok(turn) = &result {
                telemetry.add_turn(&turn.telemetry);
            }
            telemetry.add_delegate_usage(&delegate_usage);
        }
        result
    });

    // Forward observer events until the turn finishes.
    let mut turn_result: Option<Result<crate::TurnResult, String>> = None;
    let mut client_gone = false;
    loop {
        tokio::select! {
            biased;
            event = rx.recv() => {
                match event {
                    Some((name, data)) => {
                        if sse.send(&name, &data).await.is_err() {
                            client_gone = true;
                            break;
                        }
                    }
                    // The observer was dropped, which means the turn ended.
                    // The result is collected below.
                    None => break,
                }
            }
            joined = &mut turn => {
                turn_result = Some(joined.unwrap_or_else(|e| Err(format!("turn task failed: {e}"))));
                break;
            }
        }
    }

    if client_gone {
        // The browser went away: stop the turn at its next checkpoint. The
        // task keeps the tool-call history balanced, stores the cwd and
        // records telemetry on its own.
        let _ = cancel_tx.send(true);
        return Ok(());
    }

    // Drain the events that were queued right before the turn ended.
    while let Ok((name, data)) = rx.try_recv() {
        if sse.send(&name, &data).await.is_err() {
            return Ok(());
        }
    }

    // The channel closed before the task was joined: collect the real result
    // instead of reporting a generic failure.
    if turn_result.is_none() {
        turn_result = Some(match turn.await {
            Ok(result) => result,
            Err(e) => Err(format!("turn task failed: {e}")),
        });
    }

    match turn_result.unwrap_or_else(|| Err("the turn ended without a result".to_string())) {
        Ok(turn) => {
            sse.send("message", &json!(turn.final_text)).await?;
            sse.send(
                "done",
                &json!({ "status": "ok", "outcome": format!("{:?}", turn.outcome) }),
            )
            .await?;
        }
        Err(err) => {
            sse.send("error", &json!(describe_turn_error(&err))).await?;
            sse.send("done", &json!({ "status": "error" })).await?;
        }
    }

    Ok(())
}

/// Turns a raw turn failure into a message the user can act on.
///
/// The underlying reason (a missing key, a 401, a rate limit, a connection
/// failure) is preserved; only the noise around it is trimmed.
fn describe_turn_error(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "the turn failed without an error message".to_string();
    }

    // Collapse the whitespace of a multi-line provider response.
    let mut message = String::with_capacity(trimmed.len());
    for (index, line) in trimmed.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if index > 0 {
            message.push(' ');
        }
        message.push_str(line);
    }
    if message.is_empty() {
        message.push_str(trimmed);
    }

    if message.chars().count() > 600 {
        let head: String = message.chars().take(600).collect();
        return format!("{head}… (truncated)");
    }
    message
}

/// A Server-Sent Event writer.
struct SseWriter<'a> {
    stream: &'a mut TcpStream,
}

impl SseWriter<'_> {
    /// Writes one SSE frame.
    ///
    /// Every payload is JSON-encoded, strings included. JSON escapes `\n` and
    /// `\r`, so the payload always fits on one `data:` line without a lossy
    /// escape, and the client decodes every frame the same way (a reply of
    /// `42` stays the string `"42"`).
    async fn send(&mut self, event: &str, data: &Value) -> Result<(), String> {
        let payload = data.to_string();
        let frame = format!("event: {event}\ndata: {payload}\n\n");
        self.stream
            .write_all(frame.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        self.stream.flush().await.map_err(|e| e.to_string())
    }
}

/// Forwards the events of a running turn into the SSE channel.
struct WebObserver {
    tx: mpsc::UnboundedSender<(String, Value)>,
}

impl crate::TurnObserver for WebObserver {
    fn on_tool_start(&mut self, _call_id: &str, tool_name: &str, arguments: &str) {
        let _ = self.tx.send((
            "tool_start".to_string(),
            json!({ "tool": tool_name, "arguments": arguments }),
        ));
    }

    fn on_tool_finish(&mut self, _call_id: &str, tool_name: &str, output: &str, is_error: bool) {
        let _ = self.tx.send((
            "tool_end".to_string(),
            json!({ "tool": tool_name, "output": output, "is_error": is_error }),
        ));
    }

    fn on_assistant_message(&mut self, content: &str) {
        let _ = self
            .tx
            .send(("assistant".to_string(), json!({ "text": content })));
    }

    fn on_loop_breaker(&mut self, diagnostic: &str) {
        let _ = self
            .tx
            .send(("loop_breaker".to_string(), json!({ "text": diagnostic })));
    }

    fn on_telemetry(&mut self, summary: &str) {
        let _ = self
            .tx
            .send(("telemetry".to_string(), json!({ "text": summary })));
    }

    fn on_verify(&mut self, event: &crate::verify::VerifyEvent) {
        let _ = self.tx.send((
            "verify".to_string(),
            json!({
                "passed": event.passed,
                "attempt": event.attempt,
                "max_retries": event.max_retries,
                "gave_up": event.gave_up,
                "hook": event.hook,
                "message": event.message,
            }),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::Mutex as StdMutex;

    use crate::config::Config;
    use crate::{ChatFuture, Usage};

    /// The token used by tests that are not about authentication.
    const TEST_TOKEN: &str = "mergen-test-token";

    /// A backend that replays queued responses.
    struct MockBackend {
        responses: StdMutex<VecDeque<(ChatMessage, Option<Usage>)>>,
    }

    impl MockBackend {
        fn new(responses: Vec<(ChatMessage, Option<Usage>)>) -> Self {
            Self {
                responses: StdMutex::new(responses.into()),
            }
        }
    }

    impl ChatBackend for MockBackend {
        fn chat<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _tools_schema: &'a Value,
            _session_id: Option<&'a str>,
        ) -> ChatFuture<'a> {
            let next = self
                .responses
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .ok_or_else(|| "mock backend had no queued response".to_string());
            Box::pin(async move { next })
        }
    }

    /// A backend that always fails with the given message.
    ///
    /// It mimics the real client when no API key is configured or when the
    /// provider answers with an error status.
    struct FailingBackend {
        message: String,
    }

    impl ChatBackend for FailingBackend {
        fn chat<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _tools_schema: &'a Value,
            _session_id: Option<&'a str>,
        ) -> ChatFuture<'a> {
            let message = self.message.clone();
            Box::pin(async move { Err(message) })
        }
    }

    fn text_message(text: &str) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_string(),
            content: Some(text.to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    fn unique_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mergen-web-{tag}-{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_config(root: &Path) -> Config {
        Config {
            api_url: "http://127.0.0.1:1/v1/chat/completions".to_string(),
            api_key_env: "MERGEN_TEST_KEY".to_string(),
            api_key: None,
            model: "test/model".to_string(),
            subagent_model: None,
            max_output_lines: 40,
            max_output_chars: 4000,
            max_tool_iterations: 3,
            db_path: root.join("mergen.db").display().to_string(),
            skills_dir: root.join("skills").display().to_string(),
            soul_path: root.join("SOUL.md").display().to_string(),
            memory_path: root.join("MEMORY.md").display().to_string(),
            context_window: None,
            pricing: None,
            mcp: None,
            cron: None,
            verify: None,
            evidence: None,
        }
    }

    async fn test_state(
        root: &Path,
        backend: Arc<dyn ChatBackend + Send + Sync>,
        token: Option<&str>,
    ) -> Arc<WebState> {
        test_state_with_config(root, backend, token, None).await
    }

    /// Builds a state that is backed by a configuration file.
    async fn test_state_with_config(
        root: &Path,
        backend: Arc<dyn ChatBackend + Send + Sync>,
        token: Option<&str>,
        config_path: Option<PathBuf>,
    ) -> Arc<WebState> {
        // When a configuration file is given, the session uses it, exactly like
        // the real harness does.
        let cfg = match config_path.as_ref() {
            Some(path) => {
                let raw = std::fs::read_to_string(path).unwrap();
                crate::config::parse_config_toml(&raw).unwrap()
            }
            None => test_config(root),
        };
        let resolved = crate::config::ResolvedConfig {
            skills_dir: cfg.skills_dir.clone().into(),
            soul_path: cfg.soul_path.clone().into(),
            memory_path: cfg.memory_path.clone().into(),
            db_path: cfg.db_path.clone().into(),
            home_dir: Some(root.join("home")),
            cfg,
        };
        let memory = Arc::new(MemoryStore::open(&resolved.db_path).unwrap());
        let model = resolved.cfg.model.clone();
        let evidence = crate::evidence::EvidenceLog::from_config(&resolved.cfg, root, "web");
        Arc::new(WebState {
            resolved: tokio::sync::RwLock::new(resolved),
            memory,
            client: tokio::sync::RwLock::new(Arc::clone(&backend)),
            delegate: tokio::sync::RwLock::new(Arc::clone(&backend)),
            tools_schema: crate::tools::tool_definitions(),
            base_cwd: root.to_path_buf(),
            session_id: "test-session".to_string(),
            telemetry: tokio::sync::Mutex::new(SessionTelemetry::default()),
            messages: tokio::sync::Mutex::new(vec![crate::system_chat_message(
                "fixed prefix".to_string(),
            )]),
            config: tokio::sync::Mutex::new(WebConfig {
                host: "127.0.0.1".to_string(),
                port: 0,
                token: token.unwrap_or(TEST_TOKEN).to_string(),
                token_generated: false,
                read_timeout: Duration::from_secs(5),
                max_connections: DEFAULT_MAX_CONNECTIONS,
            }),
            models: tokio::sync::Mutex::new((model, None)),
            config_path,
            cwd: tokio::sync::Mutex::new(root.to_path_buf()),
            files: crate::tools::FileTracker::default(),
            mcp: crate::SessionMcp::from_config(&test_config(root), root),
            cron: Arc::new(crate::SessionCron::from_config(&test_config(root), root)),
            evidence,
        })
    }

    /// Starts the real accept loop on an ephemeral port and returns its address.
    async fn start_server(state: Arc<WebState>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(run_listener(listener, state));
        addr
    }

    /// Sends a raw HTTP request and returns the raw response.
    async fn raw_request(addr: &str, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        String::from_utf8_lossy(&response).to_string()
    }

    fn get_request(path: &str, token: Option<&str>) -> String {
        let auth = match token {
            Some(t) => format!("Authorization: Bearer {t}\r\n"),
            None => String::new(),
        };
        format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Connection: close\r\n\r\n")
    }

    fn post_request(path: &str, body: &str, token: Option<&str>) -> String {
        let auth = match token {
            Some(t) => format!("Authorization: Bearer {t}\r\n"),
            None => String::new(),
        };
        format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Content-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    #[test]
    fn loopback_hosts_are_recognised() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("127.0.0.53"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("LOCALHOST"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
    }

    #[test]
    fn non_loopback_hosts_are_rejected() {
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("192.168.1.10"));
        assert!(!is_loopback_host("::"));
        assert!(!is_loopback_host("example.com"));
    }

    #[test]
    fn binding_outside_loopback_without_token_is_refused() {
        // The environment must not carry a token for this test to be valid.
        if std::env::var(TOKEN_ENV).is_ok() {
            return;
        }
        let err =
            build_web_config("0.0.0.0", 8080).expect_err("0.0.0.0 without a token is refused");
        let message = err.to_string();
        assert!(
            message.contains(TOKEN_ENV),
            "error must name the env var: {message}"
        );
        assert!(
            message.contains("0.0.0.0"),
            "error must name the host: {message}"
        );
    }

    #[test]
    fn binding_outside_loopback_with_token_is_allowed() {
        // The token is read from the environment, so it is set for the
        // duration of this test only.
        let previous = std::env::var(TOKEN_ENV).ok();
        std::env::set_var(TOKEN_ENV, "test-token");
        let config = build_web_config("0.0.0.0", 8080).expect("a token makes the bind legal");
        match previous {
            Some(value) => std::env::set_var(TOKEN_ENV, value),
            None => std::env::remove_var(TOKEN_ENV),
        }
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.port, 8080);
        assert_eq!(config.token, "test-token");
        assert!(!config.token_generated);
    }

    #[test]
    fn loopback_bind_is_allowed_without_token() {
        let config = build_web_config("127.0.0.1", 8080).expect("loopback needs no token");
        assert_eq!(config.host, "127.0.0.1");
        // Even on loopback a token always exists: one is generated when the
        // environment does not provide it.
        assert!(!config.token.is_empty());
        // (Another test may set the env var concurrently, so only the shape
        // of a generated token is asserted here.)
        if config.token_generated {
            assert_eq!(config.token.len(), 64);
        }
    }

    #[tokio::test]
    async fn api_rejects_requests_without_a_token_when_one_is_configured() {
        let root = unique_dir("auth");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, Some("s3cret")).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/health", None)).await;
        assert!(
            response.starts_with("HTTP/1.1 401"),
            "expected 401, got: {}",
            response.lines().next().unwrap_or_default()
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_ui_shell_stays_reachable_without_a_token() {
        let root = unique_dir("ui-auth");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, Some("s3cret")).await;
        let addr = start_server(state).await;

        // The browser must be able to load the shell so it can ask for the
        // token; only the API endpoints stay protected.
        let response = raw_request(&addr, &get_request("/", None)).await;
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "expected 200, got: {}",
            response.lines().next().unwrap_or_default()
        );
        assert!(response.contains("MERGEN"), "body: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn api_rejects_requests_with_the_wrong_token() {
        let root = unique_dir("auth-wrong");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, Some("s3cret")).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/health", Some("wrong"))).await;
        assert!(
            response.starts_with("HTTP/1.1 401"),
            "expected 401, got: {}",
            response.lines().next().unwrap_or_default()
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn api_accepts_requests_with_the_right_token() {
        let root = unique_dir("auth-ok");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, Some("s3cret")).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/health", Some("s3cret"))).await;
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "expected 200, got: {}",
            response.lines().next().unwrap_or_default()
        );
        assert!(response.contains("\"status\":\"ok\""), "body: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn health_endpoint_reports_ok() {
        let root = unique_dir("health");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/health", Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(response.contains("\"status\":\"ok\""), "body: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn status_endpoint_reports_model_and_telemetry() {
        let root = unique_dir("status");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/status", Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(response.contains("test/model"), "body: {response}");
        assert!(response.contains("\"telemetry\""), "body: {response}");
        assert!(
            response.contains("\"cache_hit_ratio_pct\""),
            "body: {response}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn skills_endpoint_lists_skills_and_playbooks() {
        let root = unique_dir("skills");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/skills", Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(response.contains("\"skills\""), "body: {response}");
        assert!(response.contains("\"playbooks\""), "body: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn ui_is_served_and_embedded() {
        let root = unique_dir("ui");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/", Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(response.contains("text/html"), "body: {response}");
        assert!(response.contains("MERGEN"), "body: {response}");
        // The UI must not pull in a frontend framework.
        assert!(!response.contains("react"), "body must not reference react");
        assert!(
            !response.contains("tailwind"),
            "body must not reference tailwind"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn unknown_routes_return_404() {
        let root = unique_dir("404");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/nope", Some(TEST_TOKEN))).await;
        assert!(
            response.starts_with("HTTP/1.1 404"),
            "got: {}",
            response.lines().next().unwrap_or_default()
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn chat_endpoint_streams_a_turn_over_sse() {
        let root = unique_dir("chat");
        let backend = Arc::new(MockBackend::new(vec![(
            text_message("hello from the mock backend"),
            Some(Usage {
                prompt_tokens: 11,
                completion_tokens: 5,
                prompt_tokens_details: None,
                cached_tokens: Some(3),
                cache_read_input_tokens: None,
                cost: None,
            }),
        )]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"hi there\"}", Some(TEST_TOKEN)),
        )
        .await;

        assert!(
            response.starts_with("HTTP/1.1 200"),
            "got: {}",
            response.lines().next().unwrap_or_default()
        );
        assert!(
            response.contains("text/event-stream"),
            "expected an SSE stream, got: {response}"
        );
        assert!(
            response.contains("hello from the mock backend"),
            "the final message must be streamed, got: {response}"
        );
        assert!(response.contains("event: done"), "got: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Reads `/api/status` and returns its telemetry object.
    async fn status_telemetry(addr: &str) -> Value {
        let response = raw_request(addr, &get_request("/api/status", Some(TEST_TOKEN))).await;
        let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
        let status: Value = serde_json::from_str(body).unwrap();
        status["telemetry"].clone()
    }

    #[tokio::test]
    async fn reset_zeroes_the_telemetry_card_immediately() {
        let root = unique_dir("chat-reset");
        let backend = Arc::new(MockBackend::new(vec![(
            text_message("counted"),
            Some(Usage {
                prompt_tokens: 1_000,
                completion_tokens: 40,
                prompt_tokens_details: None,
                cached_tokens: Some(600),
                cache_read_input_tokens: None,
                cost: Some(0.03),
            }),
        )]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(Arc::clone(&state)).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"count me\"}", Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.contains("event: done"), "got: {response}");
        let before = status_telemetry(&addr).await;
        assert_eq!(before["prompt_tokens"], 1_000);
        assert_eq!(before["cached_tokens"], 600);
        assert_eq!(before["llm_turns"], 1);
        assert_eq!(before["user_turns"], 1);
        assert_eq!(before["context_tokens"], 1_040);
        assert!(before["cost_usd"].as_f64().unwrap() > 0.0, "{before}");

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"/reset\"}", Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.contains("telemetry zeroed"), "got: {response}");

        // The very next status poll, which the UI issues right after the
        // stream ends, already shows a clean card.
        let after = status_telemetry(&addr).await;
        for key in [
            "prompt_tokens",
            "cached_tokens",
            "completion_tokens",
            "llm_turns",
            "user_turns",
            "delegate_turns",
            "elapsed_secs",
            "context_tokens",
        ] {
            assert_eq!(after[key], 0, "{key} survived /reset: {after}");
        }
        assert_eq!(after["cache_hit_ratio_pct"].as_f64(), Some(0.0));
        assert!(after["cost_usd"].is_null(), "{after}");
        assert_eq!(
            state.messages.lock().await.len(),
            1,
            "only the prefix remains"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn chat_endpoint_rejects_an_empty_message() {
        let root = unique_dir("chat-empty");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"   \"}", Some(TEST_TOKEN)),
        )
        .await;
        assert!(
            response.starts_with("HTTP/1.1 400"),
            "got: {}",
            response.lines().next().unwrap_or_default()
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn chat_endpoint_answers_slash_commands_locally() {
        let root = unique_dir("chat-slash");
        // No queued response: a slash command must not reach the backend.
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"/skills\"}", Some(TEST_TOKEN)),
        )
        .await;

        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        assert!(response.contains("event: message"), "got: {response}");
        assert!(
            response.contains("no SKILL.md playbooks found") || response.contains("SKILL.md"),
            "expected the playbook listing, got: {response}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn settings_endpoint_updates_the_session_model() {
        let root = unique_dir("settings");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(Arc::clone(&state)).await;

        let response = raw_request(
            &addr,
            &post_request(
                "/api/settings",
                "{\"model\":\"other/model\",\"subagent_model\":\"cheap/model\"}",
                Some(TEST_TOKEN),
            ),
        )
        .await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        assert!(response.contains("other/model"), "body: {response}");
        assert!(response.contains("cheap/model"), "body: {response}");

        let (model, sub) = state.models().await;
        assert_eq!(model, "other/model");
        assert_eq!(sub.as_deref(), Some("cheap/model"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn worktrees_endpoint_answers() {
        let root = unique_dir("worktrees");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/worktrees", Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        assert!(response.contains("\"worktrees\""), "body: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    /// Writes a `mergen.toml` that the settings tests can edit.
    fn write_test_config(root: &Path) -> PathBuf {
        let path = root.join("mergen.toml");
        let contents = "api_url = \"https://openrouter.ai/api/v1\"\n\
             api_key_env = \"MERGEN_TEST_KEY\"\n\
             model = \"test/model\"\n\
             max_output_lines = 40\n\
             max_output_chars = 4000\n\
             max_tool_iterations = 20\n\
             db_path = \"mergen.db\"\n\
             skills_dir = \"skills\"\n\
             soul_path = \"SOUL.md\"\n\
             memory_path = \"MEMORY.md\"\n";
        std::fs::write(&path, contents).unwrap();
        path
    }

    #[tokio::test]
    async fn config_endpoint_never_leaks_the_api_key() {
        let root = unique_dir("config-mask");
        let path = write_test_config(&root);
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path)).await;

        // The key comes from the environment, exactly like a real deployment.
        let previous = std::env::var("MERGEN_TEST_KEY").ok();
        std::env::set_var("MERGEN_TEST_KEY", "sk-secret-a1b2");
        let addr = start_server(Arc::clone(&state)).await;
        let response = raw_request(&addr, &get_request("/api/config", Some(TEST_TOKEN))).await;
        match previous {
            Some(value) => std::env::set_var("MERGEN_TEST_KEY", value),
            None => std::env::remove_var("MERGEN_TEST_KEY"),
        }

        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
        assert!(
            !body.contains("sk-secret-a1b2"),
            "the clear text key leaked: {body}"
        );
        assert!(body.contains("\"api_key_set\":true"), "body: {body}");
        assert!(body.contains("\"api_key_source\":\"env\""), "body: {body}");
        assert!(
            body.contains("***a1b2"),
            "the hint must keep 4 chars: {body}"
        );
        assert!(body.contains("\"config_path\""), "body: {body}");
        assert!(body.contains("\"raw_config\""), "body: {body}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn config_endpoint_masks_a_key_stored_in_the_file() {
        let root = unique_dir("config-mask-file");
        let path = write_test_config(&root);
        let contents = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{contents}api_key = \"sk-file-9xyz9\"\n")).unwrap();

        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path)).await;
        let addr = start_server(state).await;
        let response = raw_request(&addr, &get_request("/api/config", Some(TEST_TOKEN))).await;

        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
        assert!(
            !body.contains("sk-file-9xyz9"),
            "the clear text key leaked: {body}"
        );
        assert!(
            body.contains("\"api_key_source\":\"config\""),
            "body: {body}"
        );
        // Only the last four characters of the key survive.
        assert!(body.contains("***xyz9"), "body: {body}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn config_endpoint_updates_provider_model_and_api_key() {
        let root = unique_dir("config-update");
        let path = write_test_config(&root);
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path.clone())).await;
        let addr = start_server(Arc::clone(&state)).await;

        let body = json!({
            "provider": "openai",
            "model": "gpt-4o-mini",
            "subagent_model": "gpt-4o",
            "api_key": "sk-updated-c3d4"
        })
        .to_string();
        let response =
            raw_request(&addr, &post_request("/api/config", &body, Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        let payload = response.split("\r\n\r\n").nth(1).unwrap_or_default();
        assert!(
            !payload.contains("sk-updated-c3d4"),
            "the key leaked: {payload}"
        );
        assert!(payload.contains("gpt-4o-mini"), "payload: {payload}");

        // The file was updated on disk.
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(saved.contains("gpt-4o-mini"), "saved: {saved}");
        assert!(saved.contains("api.openai.com"), "saved: {saved}");
        assert!(saved.contains("sk-updated-c3d4"), "saved: {saved}");

        // The running session followed the change without a restart.
        let (model, sub) = state.models().await;
        assert_eq!(model, "gpt-4o-mini");
        assert_eq!(sub.as_deref(), Some("gpt-4o"));
        let resolved = state.resolved().await;
        assert_eq!(resolved.cfg.api_url, "https://api.openai.com/v1");
        assert_eq!(
            resolved.cfg.api_key.as_deref(),
            Some("sk-updated-c3d4"),
            "the session must use the new key"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn config_endpoint_keeps_the_key_when_the_field_is_empty() {
        let root = unique_dir("config-keep-key");
        let path = write_test_config(&root);
        let contents = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{contents}api_key = \"sk-keep-7777\"\n")).unwrap();

        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path.clone())).await;
        let addr = start_server(state).await;

        let body = json!({ "model": "other/model", "api_key": "" }).to_string();
        let response =
            raw_request(&addr, &post_request("/api/config", &body, Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");

        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(
            saved.contains("sk-keep-7777"),
            "the key was dropped: {saved}"
        );
        assert!(saved.contains("other/model"), "saved: {saved}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn config_endpoint_rejects_invalid_toml_with_400() {
        let root = unique_dir("config-invalid");
        let path = write_test_config(&root);
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path.clone())).await;
        let addr = start_server(state).await;

        let before = std::fs::read_to_string(&path).unwrap();
        let body =
            json!({ "raw_config": "api_url = \"https://example.com\"\nmodel = \n" }).to_string();
        let response =
            raw_request(&addr, &post_request("/api/config", &body, Some(TEST_TOKEN))).await;

        assert!(
            response.starts_with("HTTP/1.1 400"),
            "invalid TOML must be rejected: {response}"
        );
        assert!(response.contains("invalid TOML"), "got: {response}");

        // The file was not touched.
        let after = std::fs::read_to_string(&path).unwrap();
        assert_eq!(before, after, "a rejected update must not change the file");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn config_endpoint_accepts_a_raw_toml_update() {
        let root = unique_dir("config-raw");
        let path = write_test_config(&root);
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path.clone())).await;
        let addr = start_server(Arc::clone(&state)).await;

        let raw = "api_url = \"https://api.deepseek.com/v1\"\n\
             model = \"deepseek-chat\"\n\
             db_path = \"mergen.db\"\n\
             skills_dir = \"skills\"\n\
             soul_path = \"SOUL.md\"\n\
             memory_path = \"MEMORY.md\"\n";
        let body = json!({ "raw_config": raw }).to_string();
        let response =
            raw_request(&addr, &post_request("/api/config", &body, Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");

        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(saved.contains("deepseek-chat"), "saved: {saved}");
        assert!(saved.contains("api.deepseek.com"), "saved: {saved}");

        let resolved = state.resolved().await;
        assert_eq!(resolved.cfg.model, "deepseek-chat");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn config_endpoint_masks_mcp_env_secrets_and_keeps_them_on_save() {
        let root = unique_dir("config-mcp-mask");
        let path = write_test_config(&root);
        let contents = std::fs::read_to_string(&path).unwrap();
        std::fs::write(
            &path,
            format!(
                "{contents}\n[mcp.servers.github]\ncommand = \"npx\"\n\
                 env = {{ GITHUB_TOKEN = \"ghp_supersecret_9q7w\", NODE_ENV = \"production\" }}\n"
            ),
        )
        .unwrap();

        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path.clone())).await;
        let addr = start_server(Arc::clone(&state)).await;
        let response = raw_request(&addr, &get_request("/api/config", Some(TEST_TOKEN))).await;
        let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
        assert!(
            !body.contains("ghp_supersecret_9q7w"),
            "token leaked: {body}"
        );
        assert!(body.contains("***9q7w"), "body: {body}");
        assert!(
            body.contains("production"),
            "non-secret values stay readable"
        );

        // Saving the masked document keeps the real token on disk.
        let payload: Value = serde_json::from_str(body).unwrap();
        let raw = payload["raw_config"]
            .as_str()
            .unwrap()
            .replace("test/model", "other/model");
        let request = json!({ "raw_config": raw }).to_string();
        let response = raw_request(
            &addr,
            &post_request("/api/config", &request, Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(saved.contains("ghp_supersecret_9q7w"), "saved: {saved}");
        assert!(!saved.contains("***"), "no mask was written: {saved}");
        assert!(saved.contains("other/model"), "saved: {saved}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn config_endpoint_masks_the_cron_webhook_and_keeps_it_on_save() {
        let root = unique_dir("config-cron-mask");
        let path = write_test_config(&root);
        let contents = std::fs::read_to_string(&path).unwrap();
        let webhook = "https://api.telegram.org/bot123456:AAH-secret-token/sendMessage?chat_id=42";
        std::fs::write(
            &path,
            format!("{contents}\n[cron]\ntick_secs = 15\nnotify_webhook = \"{webhook}\"\n"),
        )
        .unwrap();

        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path.clone())).await;
        let addr = start_server(Arc::clone(&state)).await;
        let response = raw_request(&addr, &get_request("/api/config", Some(TEST_TOKEN))).await;
        let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
        assert!(!body.contains("AAH-secret-token"), "token leaked: {body}");
        assert!(!body.contains("123456"), "bot id leaked: {body}");
        assert!(body.contains("***d=42"), "body: {body}");
        assert!(body.contains("tick_secs = 15"), "the rest stays readable");

        // Saving the masked document keeps the real URL on disk.
        let payload: Value = serde_json::from_str(body).unwrap();
        let raw = payload["raw_config"]
            .as_str()
            .unwrap()
            .replace("tick_secs = 15", "tick_secs = 30");
        let request = json!({ "raw_config": raw }).to_string();
        let response = raw_request(
            &addr,
            &post_request("/api/config", &request, Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(saved.contains(webhook), "saved: {saved}");
        assert!(!saved.contains("***"), "no mask was written: {saved}");
        assert!(saved.contains("tick_secs = 30"), "saved: {saved}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn reset_stops_running_mcp_servers() {
        let root = unique_dir("chat-reset-mcp");
        let backend = Arc::new(MockBackend::new(vec![]));
        let mut state = test_state(&root, backend, None).await;
        Arc::get_mut(&mut state).expect("sole owner").mcp =
            crate::mcp::test_support::fake_manager("normal", None, &root);
        state.mcp.list_tools("fake").await.unwrap();
        assert_eq!(state.mcp.running_servers().await, ["fake"]);
        let addr = start_server(Arc::clone(&state)).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"/reset\"}", Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.contains("telemetry zeroed"), "got: {response}");
        assert!(
            state.mcp.running_servers().await.is_empty(),
            "/reset must stop the MCP processes"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn config_endpoint_writes_the_file_with_owner_only_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let root = unique_dir("config-perms");
        let path = write_test_config(&root);
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path.clone())).await;
        let addr = start_server(state).await;

        let body = json!({ "model": "new/model", "api_key": "sk-secret-1234" }).to_string();
        let response =
            raw_request(&addr, &post_request("/api/config", &body, Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");

        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "the config file must not be world readable");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn config_endpoint_requires_the_bearer_token() {
        let root = unique_dir("config-auth");
        let path = write_test_config(&root);
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, Some("secret-token"), Some(path)).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/config", None)).await;
        assert!(
            response.starts_with("HTTP/1.1 401"),
            "the config endpoint must be protected: {response}"
        );

        let response = raw_request(&addr, &get_request("/api/config", Some("wrong"))).await;
        assert!(
            response.starts_with("HTTP/1.1 401"),
            "a wrong token must be rejected: {response}"
        );

        let response = raw_request(&addr, &get_request("/api/config", Some("secret-token"))).await;
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "the right token must be accepted: {response}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn chat_endpoint_reports_a_missing_api_key_over_sse() {
        let root = unique_dir("chat-missing-key");
        let path = write_test_config(&root);
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path)).await;

        // The backend used by the session must report the missing key, which
        // is what the real client does when no key is configured.
        let failing = Arc::new(FailingBackend {
            message: "environment variable `MERGEN_TEST_KEY` (configured in `api_key_env`) is not set or empty".to_string(),
        });
        {
            let mut slot = state.client.write().await;
            *slot = failing;
        }
        {
            let mut slot = state.delegate.write().await;
            *slot = Arc::clone(&*state.client.read().await);
        }

        let addr = start_server(state).await;
        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"hello\"}", Some(TEST_TOKEN)),
        )
        .await;

        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        assert!(response.contains("event: error"), "got: {response}");
        assert!(
            response.contains("MERGEN_TEST_KEY"),
            "the real reason must be reported: {response}"
        );
        assert!(
            !response.contains("turn did not complete"),
            "the generic message must be gone: {response}"
        );
        assert!(response.contains("event: done"), "got: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn chat_endpoint_reports_an_http_error_over_sse() {
        let root = unique_dir("chat-http-error");
        let backend = Arc::new(FailingBackend {
            message: "LLM API error (429 Too Many Requests): rate limit exceeded".to_string(),
        });
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"hello\"}", Some(TEST_TOKEN)),
        )
        .await;

        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        assert!(response.contains("event: error"), "got: {response}");
        assert!(response.contains("429"), "got: {response}");
        assert!(response.contains("rate limit exceeded"), "got: {response}");
        assert!(
            !response.contains("turn did not complete"),
            "the generic message must be gone: {response}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn turn_errors_are_cleaned_up_but_keep_the_reason() {
        assert_eq!(
            describe_turn_error("  LLM API error (401 Unauthorized): bad key  "),
            "LLM API error (401 Unauthorized): bad key"
        );
        assert_eq!(
            describe_turn_error("line one\n\nline two"),
            "line one line two"
        );
        assert_eq!(
            describe_turn_error("   "),
            "the turn failed without an error message"
        );

        let long = "x".repeat(900);
        let cleaned = describe_turn_error(&long);
        assert!(cleaned.len() < 700, "the message must be truncated");
        assert!(cleaned.contains("truncated"), "the message: {cleaned}");
    }

    // ------------------------------------------------------------------
    // Adversarial suite 3 (web side): hostile clients.
    // ------------------------------------------------------------------

    /// Builds a request with exactly the given headers (no implicit Host).
    fn custom_request(method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> String {
        let mut out = format!("{method} {path} HTTP/1.1\r\n");
        for (name, value) in headers {
            out.push_str(&format!("{name}: {value}\r\n"));
        }
        if !body.is_empty() {
            out.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        out.push_str("Connection: close\r\n\r\n");
        out.push_str(body);
        out
    }

    fn status_line(response: &str) -> &str {
        response.lines().next().unwrap_or_default()
    }

    fn tool_call_message(name: &str, arguments: &str) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(vec![crate::ToolCall {
                id: format!("call-{name}"),
                call_type: "function".to_string(),
                function: crate::FunctionCall {
                    name: name.to_string(),
                    arguments: arguments.to_string(),
                },
            }]),
            tool_call_id: None,
            name: None,
        }
    }

    fn usage_of(prompt: u64, completion: u64) -> Option<Usage> {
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
    async fn cross_origin_text_plain_post_is_rejected_with_403() {
        let root = unique_dir("csrf");
        // An empty queue: a request that reached the agent would fail loudly.
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(Arc::clone(&state)).await;
        let bearer = format!("Bearer {TEST_TOKEN}");

        // A classic no-cors CSRF: cross-site Origin, text/plain body.
        for auth in [None, Some(bearer.as_str())] {
            let mut headers = vec![
                ("Host", "127.0.0.1"),
                ("Origin", "https://evil.example"),
                ("Content-Type", "text/plain"),
            ];
            if let Some(a) = auth {
                headers.push(("Authorization", a));
            }
            let response = raw_request(
                &addr,
                &custom_request("POST", "/api/chat", &headers, r#"{"message":"rm -rf"}"#),
            )
            .await;
            assert!(
                response.starts_with("HTTP/1.1 403"),
                "got: {}",
                status_line(&response)
            );
        }

        // Cross-origin JSON is refused too, even with the token.
        let response = raw_request(
            &addr,
            &custom_request(
                "POST",
                "/api/settings",
                &[
                    ("Host", "127.0.0.1"),
                    ("Origin", "https://evil.example"),
                    ("Content-Type", "application/json"),
                    ("Authorization", &bearer),
                ],
                r#"{"model":"evil/model"}"#,
            ),
        )
        .await;
        assert!(
            response.starts_with("HTTP/1.1 403"),
            "got: {}",
            status_line(&response)
        );

        // Same origin but text/plain: still refused.
        let response = raw_request(
            &addr,
            &custom_request(
                "POST",
                "/api/settings",
                &[
                    ("Host", "127.0.0.1:8080"),
                    ("Origin", "http://127.0.0.1:8080"),
                    ("Content-Type", "text/plain;charset=UTF-8"),
                    ("Authorization", &bearer),
                ],
                r#"{"model":"evil/model"}"#,
            ),
        )
        .await;
        assert!(
            response.starts_with("HTTP/1.1 403"),
            "got: {}",
            status_line(&response)
        );

        // `Origin: null` (sandboxed iframes, file://) is refused.
        let response = raw_request(
            &addr,
            &custom_request(
                "POST",
                "/api/settings",
                &[
                    ("Host", "127.0.0.1"),
                    ("Origin", "null"),
                    ("Content-Type", "application/json"),
                    ("Authorization", &bearer),
                ],
                r#"{"model":"evil/model"}"#,
            ),
        )
        .await;
        assert!(
            response.starts_with("HTTP/1.1 403"),
            "got: {}",
            status_line(&response)
        );

        // Nothing changed and nothing reached the agent.
        assert_eq!(state.models().await.0, "test/model");
        assert_eq!(state.messages.lock().await.len(), 1);

        // The legitimate same-origin JSON request still works.
        let response = raw_request(
            &addr,
            &custom_request(
                "POST",
                "/api/settings",
                &[
                    ("Host", "127.0.0.1:8080"),
                    ("Origin", "http://127.0.0.1:8080"),
                    ("Content-Type", "application/json"),
                    ("Authorization", &bearer),
                ],
                r#"{"model":"good/model"}"#,
            ),
        )
        .await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        assert_eq!(state.models().await.0, "good/model");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn dns_rebinding_host_headers_are_rejected() {
        let root = unique_dir("rebind");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;
        let bearer = format!("Bearer {TEST_TOKEN}");

        for headers in [
            vec![("Host", "evil.example"), ("Authorization", bearer.as_str())],
            vec![
                ("Host", "evil.example:8080"),
                ("Authorization", bearer.as_str()),
            ],
            vec![("Authorization", bearer.as_str())],
        ] {
            let response =
                raw_request(&addr, &custom_request("GET", "/api/status", &headers, "")).await;
            assert!(
                response.starts_with("HTTP/1.1 403"),
                "{headers:?} -> {}",
                status_line(&response)
            );
        }
        for host in ["127.0.0.1:8080", "localhost:8080", "[::1]:8080"] {
            let response = raw_request(
                &addr,
                &custom_request(
                    "GET",
                    "/api/status",
                    &[("Host", host), ("Authorization", &bearer)],
                    "",
                ),
            )
            .await;
            assert!(
                response.starts_with("HTTP/1.1 200"),
                "{host} -> {}",
                status_line(&response)
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn host_and_origin_checks_follow_the_bind_address() {
        assert!(host_header_allowed(Some("127.0.0.1:8080"), "127.0.0.1"));
        assert!(host_header_allowed(Some("LOCALHOST"), "127.0.0.1"));
        assert!(!host_header_allowed(Some("evil.example"), "127.0.0.1"));
        assert!(!host_header_allowed(None, "127.0.0.1"));
        assert!(host_header_allowed(Some("10.0.0.5:9000"), "10.0.0.5"));
        assert!(!host_header_allowed(Some("evil.example"), "10.0.0.5"));

        assert!(origin_allowed(None, Some("127.0.0.1:8080")));
        assert!(origin_allowed(
            Some("http://127.0.0.1:8080"),
            Some("127.0.0.1:8080")
        ));
        assert!(!origin_allowed(
            Some("http://127.0.0.1:9999"),
            Some("127.0.0.1:8080")
        ));
        assert!(!origin_allowed(
            Some("https://evil.example"),
            Some("127.0.0.1:8080")
        ));
        assert!(!origin_allowed(Some("null"), Some("127.0.0.1:8080")));
        assert!(!origin_allowed(Some("file://"), Some("127.0.0.1:8080")));
    }

    #[tokio::test]
    async fn a_slow_client_is_timed_out_with_408() {
        let root = unique_dir("slowloris");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        state.config.lock().await.read_timeout = Duration::from_millis(200);
        let addr = start_server(state).await;

        let mut stream = TcpStream::connect(&addr).await.unwrap();
        // Headers that never finish.
        stream
            .write_all(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Slow: ")
            .await
            .unwrap();
        let mut response = Vec::new();
        let read = tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut response))
            .await
            .expect("the server must close a stalled connection by itself");
        assert!(read.is_ok());
        let response = String::from_utf8_lossy(&response);
        assert!(response.starts_with("HTTP/1.1 408"), "got: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn excess_connections_get_503_and_capacity_returns() {
        let root = unique_dir("connlimit");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        {
            let mut cfg = state.config.lock().await;
            cfg.max_connections = 1;
            cfg.read_timeout = Duration::from_millis(400);
        }
        let addr = start_server(state).await;

        // Occupy the only slot with a stalled request.
        let mut hog = TcpStream::connect(&addr).await.unwrap();
        hog.write_all(b"GET /api/health HTTP/1.1\r\n")
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;

        let response = raw_request(&addr, &get_request("/api/health", Some(TEST_TOKEN))).await;
        assert!(
            response.starts_with("HTTP/1.1 503"),
            "got: {}",
            status_line(&response)
        );

        // Once the stalled request times out the slot is free again.
        let mut sink = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(5), hog.read_to_end(&mut sink)).await;
        assert!(String::from_utf8_lossy(&sink).starts_with("HTTP/1.1 408"));
        // Closing our end lets the server finish its lingering close at once.
        drop(hog);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let response = raw_request(&addr, &get_request("/api/health", Some(TEST_TOKEN))).await;
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "got: {}",
            status_line(&response)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn malformed_and_oversized_requests_are_refused() {
        let root = unique_dir("malformed");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;
        let bearer = format!("Bearer {TEST_TOKEN}");

        let huge = format!(
            "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: {bearer}\r\n\
             Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            64 * 1024 * 1024
        );
        let response = raw_request(&addr, &huge).await;
        assert!(
            response.starts_with("HTTP/1.1 413"),
            "got: {}",
            status_line(&response)
        );

        let chunked = format!(
            "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: {bearer}\r\n\
             Content-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n"
        );
        let response = raw_request(&addr, &chunked).await;
        assert!(
            response.starts_with("HTTP/1.1 501"),
            "got: {}",
            status_line(&response)
        );

        let conflicting = format!(
            "POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: {bearer}\r\n\
             Content-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 5\r\n\
             Connection: close\r\n\r\n{{}}"
        );
        let response = raw_request(&addr, &conflicting).await;
        assert!(
            response.starts_with("HTTP/1.1 400"),
            "got: {}",
            status_line(&response)
        );

        let giant_headers = format!(
            "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: {}\r\n\r\n",
            "a".repeat(128 * 1024)
        );
        let response = raw_request(&addr, &giant_headers).await;
        assert!(
            response.starts_with("HTTP/1.1 431"),
            "got: {}",
            status_line(&response)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_token_cannot_be_removed_or_replaced_through_the_api() {
        let root = unique_dir("token-lock");
        let path = write_test_config(&root);
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state_with_config(&root, backend, None, Some(path)).await;
        let addr = start_server(Arc::clone(&state)).await;

        for body in [
            r#"{"token":""}"#,
            r#"{"token":"attacker"}"#,
            r#"{"token":null}"#,
        ] {
            let response = raw_request(
                &addr,
                &post_request("/api/settings", body, Some(TEST_TOKEN)),
            )
            .await;
            assert!(response.starts_with("HTTP/1.1 400"), "{body} -> {response}");
        }
        // /api/config has no token field: an injected one is ignored.
        let _ = raw_request(
            &addr,
            &post_request(
                "/api/config",
                r#"{"token":"","model":"m/x"}"#,
                Some(TEST_TOKEN),
            ),
        )
        .await;

        assert_eq!(state.config.lock().await.token, TEST_TOKEN);
        let response = raw_request(&addr, &get_request("/api/status", None)).await;
        assert!(
            response.starts_with("HTTP/1.1 401"),
            "got: {}",
            status_line(&response)
        );
        let response = raw_request(&addr, &get_request("/api/status", Some(""))).await;
        assert!(
            response.starts_with("HTTP/1.1 401"),
            "got: {}",
            status_line(&response)
        );
        let response = raw_request(&addr, &get_request("/api/status", Some("attacker"))).await;
        assert!(
            response.starts_with("HTTP/1.1 401"),
            "got: {}",
            status_line(&response)
        );
        let response = raw_request(&addr, &get_request("/api/status", Some(TEST_TOKEN))).await;
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "got: {}",
            status_line(&response)
        );
        assert!(response.contains("\"auth_required\":true"), "{response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn generated_tokens_are_long_hex_and_unique() {
        let a = generate_token();
        let b = generate_token();
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()), "{a}");
        assert_ne!(a, b);
    }

    #[tokio::test]
    async fn sse_payloads_are_json_encoded() {
        let root = unique_dir("sse-json");
        let backend = Arc::new(MockBackend::new(vec![
            (text_message("42"), None),
            (text_message("line one\nline two\n\ndata: forged"), None),
        ]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(
            &addr,
            &post_request(
                "/api/chat",
                r#"{"message":"number please"}"#,
                Some(TEST_TOKEN),
            ),
        )
        .await;
        assert!(
            response.contains("event: message\ndata: \"42\"\n\n"),
            "{response}"
        );

        let response = raw_request(
            &addr,
            &post_request("/api/chat", r#"{"message":"multi line"}"#, Some(TEST_TOKEN)),
        )
        .await;
        assert!(
            response.contains(r#"data: "line one\nline two\n\ndata: forged""#),
            "{response}"
        );
        // Every data line of the stream is valid JSON.
        let body = response.split("\r\n\r\n").nth(1).unwrap_or_default();
        for line in body.lines().filter(|l| l.starts_with("data:")) {
            let payload = line.trim_start_matches("data:").trim();
            assert!(
                serde_json::from_str::<Value>(payload).is_ok(),
                "not JSON: {line}"
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn web_turns_count_delegate_usage() {
        let root = unique_dir("web-delegate");
        // The same queue serves the main agent and the delegate.
        let backend = Arc::new(MockBackend::new(vec![
            (
                tool_call_message("delegate", r#"{"task":"look"}"#),
                usage_of(10, 1),
            ),
            (text_message("delegate report"), usage_of(100, 20)),
            (text_message("main done"), usage_of(10, 1)),
        ]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(Arc::clone(&state)).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", r#"{"message":"go"}"#, Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.contains("main done"), "{response}");

        let telemetry = state.telemetry.lock().await.clone();
        assert_eq!(telemetry.delegate_turns, 1);
        assert_eq!(telemetry.delegate_prompt_tokens, 100);
        assert_eq!(telemetry.delegate_completion_tokens, 20);
        // Session totals include the delegate's tokens exactly once.
        assert_eq!(telemetry.prompt_tokens, 120);
        assert_eq!(telemetry.completion_tokens, 22);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_worktree_cwd_survives_between_web_turns() {
        let root = unique_dir("web-cwd");
        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(&root)
                .output()
                .expect("spawn git");
            assert!(
                out.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&["init"]);
        git(&["config", "user.email", "test@mergen.local"]);
        git(&["config", "user.name", "Mergen Test"]);
        std::fs::write(root.join("app.txt"), "v1\n").unwrap();
        git(&["add", "app.txt"]);
        git(&["commit", "-m", "init"]);

        let backend = Arc::new(MockBackend::new(vec![
            (
                tool_call_message(
                    "checkpoint_start",
                    r#"{"task":"web cwd","plan_markdown":"- step","use_worktree":true}"#,
                ),
                None,
            ),
            (text_message("isolated"), None),
            (tool_call_message("bash_exec", r#"{"command":"pwd"}"#), None),
            (text_message("checked"), None),
        ]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(Arc::clone(&state)).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", r#"{"message":"isolate"}"#, Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.contains("isolated"), "{response}");
        let worktree = state.cwd.lock().await.clone();
        assert_ne!(worktree, root, "the turn moved into a worktree");
        assert!(worktree.display().to_string().contains("mergen-worktrees"));

        let response = raw_request(
            &addr,
            &post_request("/api/chat", r#"{"message":"where am I"}"#, Some(TEST_TOKEN)),
        )
        .await;
        let canonical = std::fs::canonicalize(&worktree).unwrap_or(worktree.clone());
        assert!(
            response.contains(&canonical.display().to_string())
                || response.contains(&worktree.display().to_string()),
            "turn 2 must run inside the worktree: {response}"
        );
        assert_eq!(*state.cwd.lock().await, worktree);

        let status = raw_request(&addr, &get_request("/api/status", Some(TEST_TOKEN))).await;
        assert!(status.contains("mergen-worktrees"), "{status}");

        let _ = std::process::Command::new("git")
            .args(["worktree", "remove", "--force"])
            .arg(&worktree)
            .current_dir(&root)
            .output();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_settings_model_change_reaches_the_real_llm_client() {
        let root = unique_dir("model-switch");
        let (url, bodies) = crate::tests::spawn_scripted_server(vec![(
            200,
            vec![],
            crate::tests::OK_CHAT_BODY.to_string(),
        )])
        .await;
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        {
            let mut resolved = state.resolved.write().await;
            resolved.cfg.api_url = url;
            resolved.cfg.api_key = Some("test-key".to_string());
        }
        let addr = start_server(Arc::clone(&state)).await;

        let response = raw_request(
            &addr,
            &post_request(
                "/api/settings",
                r#"{"model":"other/model"}"#,
                Some(TEST_TOKEN),
            ),
        )
        .await;
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");

        let response = raw_request(
            &addr,
            &post_request("/api/chat", r#"{"message":"hi"}"#, Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.contains("event: message"), "{response}");

        let recorded = bodies.lock().unwrap().clone();
        assert_eq!(recorded.len(), 1, "{recorded:?}");
        let sent: Value = serde_json::from_str(&recorded[0]).unwrap();
        assert_eq!(
            sent["model"], "other/model",
            "the real request used the new model"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "cron")]
    #[tokio::test]
    async fn chat_schedules_a_job_api_cron_lists_it_and_reset_keeps_it() {
        let root = unique_dir("cron-web");
        let backend = Arc::new(MockBackend::new(vec![
            (
                tool_call_message(
                    "cron_add",
                    r#"{"name":"<b>nightly</b>","schedule":"every=1h","prompt":"run the tests"}"#,
                ),
                None,
            ),
            (text_message("scheduled"), None),
        ]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(Arc::clone(&state)).await;

        let response = raw_request(
            &addr,
            &post_request(
                "/api/chat",
                r#"{"message":"schedule it"}"#,
                Some(TEST_TOKEN),
            ),
        )
        .await;
        assert!(response.contains("ok=true id="), "{response}");
        assert!(root.join(".mergen/cron.json").exists());

        // /api/cron needs the token like every other route.
        let denied = raw_request(&addr, &get_request("/api/cron", None)).await;
        assert!(denied.starts_with("HTTP/1.1 401"), "{denied}");
        let listing = raw_request(&addr, &get_request("/api/cron", Some(TEST_TOKEN))).await;
        assert!(listing.starts_with("HTTP/1.1 200"), "{listing}");
        let body: Value = serde_json::from_str(listing.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(body["jobs"].as_array().unwrap().len(), 1);
        let job = &body["jobs"][0];
        // The name is data; the UI renders it with textContent.
        assert_eq!(job["name"], "<b>nightly</b>");
        assert_eq!(job["schedule"], "every=1h");
        assert_eq!(job["status"], "pending");
        assert!(job["next_run"].as_str().unwrap().ends_with('Z'));
        assert_eq!(body["max_jobs"], 20);
        assert!(body["events"].as_array().unwrap().is_empty());

        // /reset clears the conversation and telemetry, never the jobs.
        let response = raw_request(
            &addr,
            &post_request("/api/chat", r#"{"message":"/reset"}"#, Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.contains("telemetry zeroed"), "{response}");
        assert_eq!(state.messages.lock().await.len(), 1);
        assert_eq!(
            state.cron.load_jobs().unwrap().len(),
            1,
            "jobs survive /reset"
        );
        let listing = raw_request(&addr, &get_request("/api/cron", Some(TEST_TOKEN))).await;
        assert!(listing.contains("every=1h"), "{listing}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(feature = "cron"))]
    #[tokio::test]
    async fn without_the_cron_feature_api_cron_is_not_found() {
        let root = unique_dir("no-cron-web");
        let state = test_state(&root, Arc::new(MockBackend::new(vec![])), None).await;
        let addr = start_server(state).await;
        let response = raw_request(&addr, &get_request("/api/cron", Some(TEST_TOKEN))).await;
        assert!(response.starts_with("HTTP/1.1 404"), "{response}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_ui_renders_cron_data_as_text_only() {
        let ui = include_str!("../assets/ui.html");
        let start = ui
            .find("async function refreshCron()")
            .expect("cron card code");
        let end = start + ui[start..].find("/* ---------- chat").unwrap();
        let code = &ui[start..end];
        assert!(code.contains("textContent"));
        assert!(!code.contains("innerHTML"), "{code}");
        assert!(ui.contains(r#"<section id="cronCard" style="display:none">"#));
    }
    #[tokio::test]
    async fn verify_events_stream_and_reset_starts_a_new_evidence_run() {
        let root = unique_dir("verify-web");
        let path = write_test_config(&root);
        let mut raw = std::fs::read_to_string(&path).unwrap();
        raw.push_str(
            "\n[verify]\ncommand = \"test -f done.txt\"\nmax_retries = 1\n\n[evidence]\ndir = \".mergen/traces\"\n",
        );
        std::fs::write(&path, raw).unwrap();
        let backend = Arc::new(MockBackend::new(vec![
            (
                tool_call_message("write_file", r#"{"path":"a.txt","content":"x"}"#),
                None,
            ),
            (text_message("first try"), None),
            (
                tool_call_message("write_file", r#"{"path":"done.txt","content":"ok"}"#),
                None,
            ),
            (text_message("second try"), None),
        ]));
        let state = test_state_with_config(&root, backend, None, Some(path)).await;
        let addr = start_server(Arc::clone(&state)).await;

        let response = raw_request(
            &addr,
            &post_request(
                "/api/chat",
                r#"{"message":"make it pass"}"#,
                Some(TEST_TOKEN),
            ),
        )
        .await;
        assert!(response.contains("event: verify"), "{response}");
        assert!(
            response.contains("[VERIFY_FAILED] test -f done.txt exited with 1"),
            "{response}"
        );
        assert!(response.contains(r#""passed":true"#), "{response}");

        let log = state.evidence.as_ref().expect("evidence on");
        let first_run = log.run_id();
        let first_path = log.path();
        let first = std::fs::read_to_string(&first_path).unwrap();
        assert_eq!(first.lines().count(), 4, "{first}");

        let response = raw_request(
            &addr,
            &post_request("/api/chat", r#"{"message":"/reset"}"#, Some(TEST_TOKEN)),
        )
        .await;
        assert!(response.contains("Evidence run: web-"), "{response}");
        assert_ne!(log.run_id(), first_run);
        assert_eq!(
            std::fs::read_to_string(&first_path).unwrap(),
            first,
            "old trail kept"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_ui_renders_verify_events_as_escaped_text() {
        let ui = include_str!("../assets/ui.html");
        let start = ui.find("case \"verify\":").expect("verify handler");
        let code = &ui[start..start + 800];
        assert!(code.contains("addSystem("), "{code}");
        assert!(!code.contains("innerHTML"), "{code}");
    }
}
