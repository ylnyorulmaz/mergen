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

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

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
    /// Bearer token required by every API endpoint, if any.
    pub(crate) token: Option<String>,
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
/// A non-loopback bind address is refused unless `MERGEN_WEB_TOKEN` is set:
/// exposing the agent to a network without a token is never acceptable.
pub(crate) fn build_web_config(host: &str, port: u16) -> Result<WebConfig, StartupError> {
    let token = std::env::var(TOKEN_ENV)
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty());

    if !is_loopback_host(host) && token.is_none() {
        return Err(StartupError(format!(
            "refusing to bind `{host}`: binding outside the loopback interface requires \
             {TOKEN_ENV} to be set. Export a secret token, e.g. \
             `{TOKEN_ENV}=$(openssl rand -hex 24)`, or use `--host 127.0.0.1`."
        )));
    }

    Ok(WebConfig {
        host: host.trim().to_string(),
        port,
        token,
    })
}

/// Shared state for the web server.
pub(crate) struct WebState {
    pub(crate) resolved: ResolvedConfig,
    pub(crate) memory: Arc<MemoryStore>,
    pub(crate) client: Arc<dyn ChatBackend + Send + Sync>,
    pub(crate) delegate: Arc<dyn ChatBackend + Send + Sync>,
    pub(crate) tools_schema: Value,
    pub(crate) base_cwd: PathBuf,
    pub(crate) session_id: String,
    pub(crate) telemetry: tokio::sync::Mutex<SessionTelemetry>,
    pub(crate) messages: tokio::sync::Mutex<Vec<ChatMessage>>,
    pub(crate) config: tokio::sync::Mutex<WebConfig>,
    /// Model selection for the running session: `(model, subagent_model)`.
    pub(crate) models: tokio::sync::Mutex<(String, Option<String>)>,
}

impl WebState {
    /// Replaces the bearer token at runtime (from the web settings form).
    pub(crate) async fn set_token(&self, token: Option<String>) {
        let mut config = self.config.lock().await;
        config.token = token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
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

/// Reads and parses a single HTTP request from the socket.
async fn read_request(stream: &mut TcpStream) -> Result<Request, String> {
    let mut buffer: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];

    // Read until the header block is complete.
    let head_end = loop {
        if let Some(pos) = find_head_end(&buffer) {
            break pos;
        }
        if buffer.len() > MAX_HEAD_BYTES {
            return Err("request headers too large".to_string());
        }
        let read = stream.read(&mut chunk).await.map_err(|e| e.to_string())?;
        if read == 0 {
            return Err("connection closed before the request was complete".to_string());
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
        return Err("malformed request line".to_string());
    }

    let mut headers = HashMap::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }

    let content_length: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if content_length > MAX_BODY_BYTES {
        return Err("request body too large".to_string());
    }

    let body_start = head_end + 4;
    let mut body = buffer[body_start..].to_vec();
    while body.len() < content_length {
        let read = stream.read(&mut chunk).await.map_err(|e| e.to_string())?;
        if read == 0 {
            break;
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
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        _ => "OK",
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
/// When no token is configured (loopback-only mode) every request is allowed.
async fn is_authorized(state: &WebState, request: &Request) -> bool {
    let expected = {
        let config = state.config.lock().await;
        config.token.clone()
    };
    let Some(expected) = expected else {
        return true;
    };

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
async fn status_payload(state: &WebState) -> Value {
    let telemetry = state.telemetry.lock().await.clone();
    let (model, subagent_model) = state.models().await;
    let auth_required = {
        let config = state.config.lock().await;
        config.token.is_some()
    };

    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "model": model,
        "subagent_model": subagent_model,
        "auth_required": auth_required,
        "cwd": state.base_cwd.display().to_string(),
        "session_id": state.session_id,
        "telemetry": {
            "prompt_tokens": telemetry.prompt_tokens,
            "cached_tokens": telemetry.cached_tokens,
            "completion_tokens": telemetry.completion_tokens,
            "llm_turns": telemetry.llm_turns,
            "user_turns": telemetry.user_turns,
            "delegate_turns": telemetry.delegate_turns,
            "cache_hit_ratio_pct": telemetry.cache_hit_ratio_pct(),
        },
    })
}

/// Builds the skills + playbook listing payload.
async fn skills_payload(state: &WebState) -> Value {
    let counts = state.memory.get_skill_usage_counts().unwrap_or_default();
    let skills = crate::skills::format_skills_with_usage(&state.resolved.skills_dir, &counts)
        .unwrap_or_else(|e| format!("[skills error] {e}"));
    let playbooks = crate::playbooks::format_playbooks_list(
        &state.base_cwd,
        state.resolved.home_dir.as_deref(),
    );
    json!({
        "skills": skills,
        "playbooks": playbooks,
    })
}

/// Builds the worktree listing payload.
fn worktrees_payload(state: &WebState) -> Value {
    json!({
        "worktrees": crate::handle_worktrees_command(&state.base_cwd, &state.base_cwd),
    })
}

/// Handles a slash command locally and returns the rendered text.
async fn handle_slash_command(state: &WebState, input: &str) -> Option<String> {
    match input {
        "/stats" => {
            let telemetry = state.telemetry.lock().await;
            Some(telemetry.format_stats_with_delegate())
        }
        "/skills" => {
            let payload = skills_payload(state).await;
            Some(format!(
                "{}\n{}",
                payload["skills"].as_str().unwrap_or_default(),
                payload["playbooks"].as_str().unwrap_or_default()
            ))
        }
        "/worktrees" => Some(crate::handle_worktrees_command(
            &state.base_cwd,
            &state.base_cwd,
        )),
        "/checkpoints" => Some(
            crate::format_checkpoints_list(&state.memory)
                .unwrap_or_else(|e| format!("[checkpoints error] {e}")),
        ),
        "/reset" => {
            let fresh = crate::build_fixed_system_prompt(
                &state.resolved.soul_path,
                &state.resolved.memory_path,
                &state.resolved.skills_dir,
                &state.base_cwd,
                state.resolved.home_dir.as_deref(),
            );
            let mut messages = state.messages.lock().await;
            messages.clear();
            messages.push(crate::system_chat_message(fresh));
            Some("Conversation cleared and fixed system prompt rebuilt.".to_string())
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

    let local = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| addr.clone());
    eprintln!("[web] listening on http://{local}");
    if config.token.is_some() {
        eprintln!("[web] API token required (Authorization: Bearer <token>)");
    }
    eprintln!("[web] open the URL in a browser; press Ctrl+C to stop");

    loop {
        let (mut stream, _peer) = listener
            .accept()
            .await
            .map_err(|e| format!("failed to accept connection: {e}"))?;
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(err) = handle_connection(&state, &mut stream).await {
                let _ = write_json(&mut stream, 400, &json!({ "error": err })).await;
            }
        });
    }
}

/// Handles one client connection.
async fn handle_connection(state: &Arc<WebState>, stream: &mut TcpStream) -> Result<(), String> {
    let request = read_request(stream).await?;
    let path = request.path.split('?').next().unwrap_or("/").to_string();

    // The shell is always served so the browser can show the token prompt;
    // every API endpoint stays behind the bearer token.
    if path == "/" && request.method == "GET" {
        return serve_ui(stream).await;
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
        ("GET", "/api/worktrees") => write_json(stream, 200, &worktrees_payload(state)).await,
        ("GET", _) | ("HEAD", _) => {
            write_json(stream, 404, &json!({ "error": "not found" })).await
        }
        ("POST", "/api/settings") => {
            let payload: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            if let Some(token) = payload.get("token").and_then(Value::as_str) {
                state.set_token(Some(token.to_string())).await;
            }
            if let Some(model) = payload.get("model").and_then(Value::as_str) {
                let sub = payload
                    .get("subagent_model")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                state.set_models(Some(model.to_string()), sub).await;
            }
            write_json(stream, 200, &status_payload(state).await).await
        }
        ("POST", "/api/chat") => {
            let payload: Value = serde_json::from_str(&request.body).unwrap_or(Value::Null);
            let prompt = payload
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if prompt.trim().is_empty() {
                write_json(stream, 400, &json!({ "error": "`message` must not be empty" })).await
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
    let turn_state = Arc::clone(state);
    let turn_input = trimmed.clone();
    let mut turn = tokio::spawn(async move {
        let mut messages = turn_state.messages.lock().await;
        let mut cwd = turn_state.base_cwd.clone();
        let planning_dir = turn_state.base_cwd.join(crate::DEFAULT_PLANNING_DIR);
        let mut tool_ctx = crate::tools::ToolContext {
            memory: &turn_state.memory,
            skills_dir: &turn_state.resolved.skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: turn_state.resolved.cfg.max_output_lines.max(1),
            max_output_chars: turn_state.resolved.cfg.max_output_chars.max(256),
            workspace_root: &turn_state.base_cwd,
            home_dir: turn_state.resolved.home_dir.as_deref(),
            full_tool_schema: Some(&turn_state.tools_schema),
            delegate_backend: Some(&turn_state.delegate),
            delegate_usage: None,
        };
        let opts = TurnOptions {
            tools_schema: &turn_state.tools_schema,
            user_input: &turn_input,
            max_iterations: turn_state.resolved.cfg.max_tool_iterations,
            session_id: Some(&turn_state.session_id),
        };
        let mut observer = WebObserver { tx };
        crate::run_turn_core(
            turn_state.client.as_ref(),
            &mut messages,
            &mut tool_ctx,
            &opts,
            &mut None,
            &mut observer,
        )
        .await
    });

    // Forward observer events until the turn finishes.
    let mut turn_result: Option<Result<crate::TurnResult, String>> = None;
    loop {
        tokio::select! {
            biased;
            event = rx.recv() => {
                match event {
                    Some((name, data)) => sse.send(&name, &data).await?,
                    None => break,
                }
            }
            joined = &mut turn => {
                turn_result = Some(joined.unwrap_or_else(|e| Err(format!("turn task failed: {e}"))));
                break;
            }
        }
    }

    // Drain the events that were queued right before the turn ended.
    while let Ok((name, data)) = rx.try_recv() {
        sse.send(&name, &data).await?;
    }

    match turn_result.unwrap_or_else(|| Err("turn did not complete".to_string())) {
        Ok(turn) => {
            {
                let mut telemetry = state.telemetry.lock().await;
                telemetry.add_turn(&turn.telemetry);
            }
            sse.send("message", &json!(turn.final_text)).await?;
            sse.send(
                "done",
                &json!({ "status": "ok", "outcome": format!("{:?}", turn.outcome) }),
            )
            .await?;
        }
        Err(err) => {
            sse.send("error", &json!(err)).await?;
            sse.send("done", &json!({ "status": "error" })).await?;
        }
    }

    Ok(())
}

/// A Server-Sent Event writer.
struct SseWriter<'a> {
    stream: &'a mut TcpStream,
}

impl SseWriter<'_> {
    /// Writes one SSE frame.
    async fn send(&mut self, event: &str, data: &Value) -> Result<(), String> {
        let payload = match data {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        // A newline inside the payload would break the SSE frame format.
        let payload = payload.replace('\n', "\\n");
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::Mutex as StdMutex;

    use crate::config::Config;
    use crate::{ChatFuture, Usage};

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
            model: "test/model".to_string(),
            subagent_model: None,
            max_output_lines: 40,
            max_output_chars: 4000,
            max_tool_iterations: 3,
            db_path: root.join("mergen.db").display().to_string(),
            skills_dir: root.join("skills").display().to_string(),
            soul_path: root.join("SOUL.md").display().to_string(),
            memory_path: root.join("MEMORY.md").display().to_string(),
        }
    }

    async fn test_state(
        root: &Path,
        backend: Arc<dyn ChatBackend + Send + Sync>,
        token: Option<&str>,
    ) -> Arc<WebState> {
        let cfg = test_config(root);
        let resolved = crate::config::ResolvedConfig {
            skills_dir: cfg.skills_dir.clone().into(),
            soul_path: cfg.soul_path.clone().into(),
            memory_path: cfg.memory_path.clone().into(),
            db_path: cfg.db_path.clone().into(),
            home_dir: Some(root.join("home")),
            cfg,
        };
        let memory = Arc::new(MemoryStore::open(&resolved.db_path).unwrap());
        Arc::new(WebState {
            resolved,
            memory,
            client: Arc::clone(&backend),
            delegate: Arc::clone(&backend),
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
                token: token.map(str::to_string),
            }),
            models: tokio::sync::Mutex::new(("test/model".to_string(), None)),
        })
    }

    /// Starts the server on an ephemeral port and returns its address.
    async fn start_server(state: Arc<WebState>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            loop {
                let (mut stream, _peer) = listener.accept().await.unwrap();
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    let _ = handle_connection(&state, &mut stream).await;
                });
            }
        });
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
        format!("GET {path} HTTP/1.1\r\nHost: {path}\r\n{auth}Connection: close\r\n\r\n")
    }

    fn post_request(path: &str, body: &str, token: Option<&str>) -> String {
        let auth = match token {
            Some(t) => format!("Authorization: Bearer {t}\r\n"),
            None => String::new(),
        };
        format!(
            "POST {path} HTTP/1.1\r\nHost: {path}\r\n{auth}Content-Type: application/json\r\n\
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
        let err = build_web_config("0.0.0.0", 8080).expect_err("0.0.0.0 without a token is refused");
        let message = err.to_string();
        assert!(
            message.contains(TOKEN_ENV),
            "error must name the env var: {message}"
        );
        assert!(message.contains("0.0.0.0"), "error must name the host: {message}");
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
        assert_eq!(config.token.as_deref(), Some("test-token"));
    }

    #[test]
    fn loopback_bind_is_allowed_without_token() {
        let config = build_web_config("127.0.0.1", 8080).expect("loopback needs no token");
        assert_eq!(config.host, "127.0.0.1");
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

        let response = raw_request(&addr, &get_request("/api/health", None)).await;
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

        let response = raw_request(&addr, &get_request("/api/status", None)).await;
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(response.contains("test/model"), "body: {response}");
        assert!(response.contains("\"telemetry\""), "body: {response}");
        assert!(response.contains("\"cache_hit_ratio_pct\""), "body: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn skills_endpoint_lists_skills_and_playbooks() {
        let root = unique_dir("skills");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/api/skills", None)).await;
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

        let response = raw_request(&addr, &get_request("/", None)).await;
        assert!(response.starts_with("HTTP/1.1 200"));
        assert!(response.contains("text/html"), "body: {response}");
        assert!(response.contains("MERGEN"), "body: {response}");
        // The UI must not pull in a frontend framework.
        assert!(!response.contains("react"), "body must not reference react");
        assert!(!response.contains("tailwind"), "body must not reference tailwind");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn unknown_routes_return_404() {
        let root = unique_dir("404");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(&addr, &get_request("/nope", None)).await;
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
            }),
        )]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"hi there\"}", None),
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

    #[tokio::test]
    async fn chat_endpoint_rejects_an_empty_message() {
        let root = unique_dir("chat-empty");
        let backend = Arc::new(MockBackend::new(vec![]));
        let state = test_state(&root, backend, None).await;
        let addr = start_server(state).await;

        let response = raw_request(
            &addr,
            &post_request("/api/chat", "{\"message\":\"   \"}", None),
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
            &post_request("/api/chat", "{\"message\":\"/skills\"}", None),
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
                None,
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

        let response = raw_request(&addr, &get_request("/api/worktrees", None)).await;
        assert!(response.starts_with("HTTP/1.1 200"), "got: {response}");
        assert!(response.contains("\"worktrees\""), "body: {response}");

        let _ = std::fs::remove_dir_all(&root);
    }
}
