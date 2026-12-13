//! Minimal MCP client over stdio (`--features mcp`).
//!
//! Each configured server is a child process that speaks newline-delimited
//! JSON-RPC 2.0 on stdin/stdout. Nothing starts with the session: a server is
//! spawned (and the `initialize` / `notifications/initialized` handshake is
//! run) the first time the model touches it through `mcp_list`,
//! `mcp_inspect` or `mcp_call`.
//!
//! Safety properties:
//! - **Environment isolation:** the child starts from an empty environment
//!   and only gets `PATH`, `HOME`, `LANG`, `TMPDIR` plus the server's own
//!   `env` table, so LLM API keys and `MERGEN_WEB_TOKEN` never reach it.
//! - **Bounded waits:** `initialize`, `tools/list` and `tools/call` each run
//!   under the server's `timeout_secs`. A server that times out is stopped
//!   and starts fresh on the next call.
//! - **Crash recovery:** a server that died is restarted on the next call, at
//!   most [`MAX_RESTARTS`] times per session; `/reset` clears the count.
//! - **Bounded memory:** a single message is capped at
//!   [`MAX_MESSAGE_BYTES`] and only a short stderr tail is kept.

use crate::config::{Config, McpServerConfig};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::task::JoinHandle;

/// MCP protocol revision announced in `initialize`.
pub(crate) const PROTOCOL_VERSION: &str = "2025-06-18";
/// Timeout used when a server sets no `timeout_secs`.
pub(crate) const DEFAULT_TIMEOUT_SECS: u64 = 30;
const MAX_TIMEOUT_SECS: u64 = 600;
/// Largest single JSON-RPC message accepted from a server.
pub(crate) const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_STDERR_LINE_BYTES: usize = 8 * 1024;
const STDERR_TAIL_LINES: usize = 20;
const STDERR_TAIL_IN_ERRORS: usize = 5;
/// How many times a server that died may be restarted in one session.
pub(crate) const MAX_RESTARTS: u32 = 3;
const MAX_LIST_PAGES: usize = 50;
const SHUTDOWN_GRACE: Duration = Duration::from_millis(500);

/// The only variables inherited from Mergen's environment.
pub(crate) const SAFE_ENV_VARS: &[&str] = &["PATH", "HOME", "LANG", "TMPDIR"];

/// A tool advertised by a server.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct McpTool {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) input_schema: Value,
}

/// Why an MCP request failed; [`McpError::code`] is the AXI `err=` code.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum McpError {
    UnknownServer {
        name: String,
        known: Vec<String>,
    },
    UnknownTool {
        server: String,
        tool: String,
    },
    Spawn(String),
    Timeout {
        method: String,
        secs: u64,
    },
    ProcessExited(String),
    /// The server died more than [`MAX_RESTARTS`] times this session.
    RestartLimit(String),
    Protocol(String),
    Rpc {
        code: i64,
        message: String,
    },
}

impl McpError {
    /// Stable code for the `err=` field of the tool envelope.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::UnknownServer { .. } => "unknown_server",
            Self::UnknownTool { .. } => "unknown_tool",
            Self::Spawn(_) => "mcp_spawn_failed",
            Self::Timeout { .. } => "mcp_timeout",
            Self::ProcessExited(_) | Self::RestartLimit(_) => "mcp_process_exited",
            Self::Protocol(_) => "mcp_protocol",
            Self::Rpc { .. } => "mcp_error",
        }
    }
}

impl fmt::Display for McpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownServer { name, known } => write!(
                f,
                "MCP server `{name}` is not configured (configured: {})",
                if known.is_empty() {
                    "none".to_string()
                } else {
                    known.join(", ")
                }
            ),
            Self::UnknownTool { server, tool } => {
                write!(f, "MCP server `{server}` has no tool `{tool}`")
            }
            Self::Spawn(message)
            | Self::ProcessExited(message)
            | Self::RestartLimit(message)
            | Self::Protocol(message) => f.write_str(message),
            Self::Timeout { method, secs } => write!(
                f,
                "`{method}` got no answer within {secs}s; the server was stopped"
            ),
            Self::Rpc { code, message } => write!(f, "server error {code}: {message}"),
        }
    }
}

/// One running server process and its JSON-RPC session.
pub(crate) struct McpServerProcess {
    name: String,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<StdMutex<VecDeque<String>>>,
    stderr_task: Option<JoinHandle<()>>,
    next_id: u64,
    /// Set when the server sent `notifications/tools/list_changed`.
    tools_changed: bool,
}

impl McpServerProcess {
    /// Spawns the server and runs the `initialize` handshake.
    async fn start(
        name: &str,
        cfg: &McpServerConfig,
        cwd: &Path,
        timeout: Duration,
    ) -> Result<Self, McpError> {
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        isolate_env(&mut cmd, &cfg.env);

        let mut child = cmd.spawn().map_err(|e| {
            McpError::Spawn(format!(
                "failed to start MCP server `{name}` (`{}`): {e}",
                cfg.command
            ))
        })?;
        let stdin = child.stdin.take();
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| McpError::Spawn(format!("MCP server `{name}` has no stdout pipe")))?;
        let stderr_tail = Arc::new(StdMutex::new(VecDeque::new()));
        let stderr_task = child.stderr.take().map(|stderr| {
            let tail = Arc::clone(&stderr_tail);
            tokio::spawn(drain_stderr(stderr, tail))
        });

        let mut process = Self {
            name: name.to_string(),
            child,
            stdin,
            stdout: BufReader::new(stdout),
            stderr_tail,
            stderr_task,
            next_id: 1,
            tools_changed: false,
        };

        let params = json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "mergen", "version": env!("CARGO_PKG_VERSION") },
        });
        let handshake = match process.request("initialize", params, timeout).await {
            Ok(_) => process.notify("notifications/initialized", None).await,
            Err(err) => Err(err),
        };
        if let Err(err) = handshake {
            process.kill().await;
            return Err(err);
        }
        Ok(process)
    }

    /// Sends a request and waits for its response, at most `timeout`.
    async fn request(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, McpError> {
        let id = self.next_id;
        self.next_id += 1;
        let message = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        match tokio::time::timeout(timeout, self.exchange(id, &message)).await {
            Ok(result) => result,
            Err(_) => {
                // Best effort: tell the server to stop working on it. The
                // caller stops the process anyway, since a half-read message
                // may be left in the pipe.
                let cancel = json!({ "requestId": id, "reason": "timeout" });
                let _ = tokio::time::timeout(
                    SHUTDOWN_GRACE,
                    self.notify("notifications/cancelled", Some(cancel)),
                )
                .await;
                Err(McpError::Timeout {
                    method: method.to_string(),
                    secs: timeout.as_secs(),
                })
            }
        }
    }

    /// Writes `message` and reads until the response with `id` arrives.
    ///
    /// Notifications are consumed (`tools/list_changed` invalidates the tool
    /// cache), server-to-client requests are answered, responses to earlier
    /// requests and non-JSON lines (banners some servers print) are skipped.
    async fn exchange(&mut self, id: u64, message: &Value) -> Result<Value, McpError> {
        self.write(message).await?;
        loop {
            let line = match read_bounded_line(&mut self.stdout, MAX_MESSAGE_BYTES).await {
                Ok(Some(line)) => line,
                Ok(None) => return Err(McpError::ProcessExited(self.exit_detail().await)),
                Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                    return Err(McpError::Protocol(format!(
                        "MCP server `{}` sent a message larger than {} MiB",
                        self.name,
                        MAX_MESSAGE_BYTES / (1024 * 1024)
                    )))
                }
                Err(e) => {
                    return Err(McpError::ProcessExited(format!(
                        "reading from MCP server `{}` failed: {e}",
                        self.name
                    )))
                }
            };
            let Ok(Value::Object(obj)) = serde_json::from_slice::<Value>(&line) else {
                continue;
            };
            if let Some(method) = obj.get("method").and_then(Value::as_str) {
                match obj.get("id") {
                    Some(request_id) => {
                        let method = method.to_string();
                        self.answer_server_request(request_id.clone(), &method)
                            .await?;
                    }
                    None if method == "notifications/tools/list_changed" => {
                        self.tools_changed = true;
                    }
                    None => {}
                }
                continue;
            }
            if obj.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(error) = obj.get("error") {
                return Err(McpError::Rpc {
                    code: error.get("code").and_then(Value::as_i64).unwrap_or(0),
                    message: error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown error")
                        .to_string(),
                });
            }
            return Ok(obj.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    /// Answers a request the server sent to the client: `ping` succeeds,
    /// anything else (sampling, roots, elicitation) is declined.
    async fn answer_server_request(&mut self, id: Value, method: &str) -> Result<(), McpError> {
        let reply = if method == "ping" {
            json!({ "jsonrpc": "2.0", "id": id, "result": {} })
        } else {
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("`{method}` is not supported by mergen") },
            })
        };
        self.write(&reply).await
    }

    async fn notify(&mut self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        let mut message = json!({ "jsonrpc": "2.0", "method": method });
        if let Some(params) = params {
            message["params"] = params;
        }
        self.write(&message).await
    }

    async fn write(&mut self, message: &Value) -> Result<(), McpError> {
        let mut line = serde_json::to_vec(message)
            .map_err(|e| McpError::Protocol(format!("failed to encode a request: {e}")))?;
        line.push(b'\n');
        let written = match self.stdin.as_mut() {
            Some(stdin) => match stdin.write_all(&line).await {
                Ok(()) => stdin.flush().await,
                Err(e) => Err(e),
            },
            None => Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "stdin is closed",
            )),
        };
        match written {
            Ok(()) => Ok(()),
            Err(_) => Err(McpError::ProcessExited(self.exit_detail().await)),
        }
    }

    fn has_exited(&mut self) -> bool {
        !matches!(self.child.try_wait(), Ok(None))
    }

    /// Describes how the process ended, with the tail of its stderr.
    async fn exit_detail(&mut self) -> String {
        let status = tokio::time::timeout(SHUTDOWN_GRACE, self.child.wait()).await;
        // Let the stderr reader catch the last lines the server wrote.
        if let Some(task) = self.stderr_task.take() {
            let _ = tokio::time::timeout(Duration::from_millis(200), task).await;
        }
        let status = match status {
            Ok(Ok(status)) => match status.code() {
                Some(code) => format!("exit code {code}"),
                None => "killed by a signal".to_string(),
            },
            Ok(Err(e)) => format!("status unknown: {e}"),
            Err(_) => "still running but closed its output".to_string(),
        };
        let tail = self.stderr_tail();
        if tail.is_empty() {
            format!("MCP server `{}` exited ({status})", self.name)
        } else {
            format!(
                "MCP server `{}` exited ({status}); stderr: {tail}",
                self.name
            )
        }
    }

    fn stderr_tail(&self) -> String {
        let Ok(tail) = self.stderr_tail.lock() else {
            return String::new();
        };
        let skip = tail.len().saturating_sub(STDERR_TAIL_IN_ERRORS);
        tail.iter()
            .skip(skip)
            .map(|line| clip_chars(line, 200))
            .collect::<Vec<_>>()
            .join(" | ")
    }

    /// Closes stdin (the MCP way to ask a stdio server to exit), then kills
    /// the process if it is still running after a short grace period.
    async fn shutdown(mut self) {
        self.stdin = None;
        if tokio::time::timeout(SHUTDOWN_GRACE, self.child.wait())
            .await
            .is_err()
        {
            self.kill().await;
        }
    }

    async fn kill(&mut self) {
        let _ = self.child.start_kill();
        let _ = tokio::time::timeout(SHUTDOWN_GRACE, self.child.wait()).await;
    }
}

/// Keeps the last [`STDERR_TAIL_LINES`] lines a server wrote to stderr.
async fn drain_stderr(stderr: ChildStderr, tail: Arc<StdMutex<VecDeque<String>>>) {
    let mut reader = BufReader::new(stderr);
    loop {
        let line = match read_bounded_line(&mut reader, MAX_STDERR_LINE_BYTES).await {
            Ok(Some(line)) => String::from_utf8_lossy(&line).trim_end().to_string(),
            Ok(None) => break,
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => "(overlong line)".to_string(),
            Err(_) => break,
        };
        if line.is_empty() {
            continue;
        }
        if let Ok(mut tail) = tail.lock() {
            if tail.len() == STDERR_TAIL_LINES {
                tail.pop_front();
            }
            tail.push_back(line);
        }
    }
}

/// Reads one `\n`-terminated line of at most `max` bytes.
///
/// An overlong line is consumed completely (so the framing of the next
/// message stays intact) and reported as `InvalidData`. Returns `None` at
/// end of stream.
pub(crate) async fn read_bounded_line<R>(
    reader: &mut R,
    max: usize,
) -> std::io::Result<Option<Vec<u8>>>
where
    R: AsyncBufRead + Unpin,
{
    let mut line = Vec::new();
    let mut overflow = false;
    let mut read_any = false;
    loop {
        let buf = reader.fill_buf().await?;
        if buf.is_empty() {
            break;
        }
        read_any = true;
        let (chunk, used, done) = match buf.iter().position(|b| *b == b'\n') {
            Some(i) => (&buf[..i], i + 1, true),
            None => (buf, buf.len(), false),
        };
        if !overflow {
            if line.len() + chunk.len() > max {
                overflow = true;
                line.clear();
            } else {
                line.extend_from_slice(chunk);
            }
        }
        reader.consume(used);
        if done {
            break;
        }
    }
    if overflow {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("line longer than {max} bytes"),
        ));
    }
    if !read_any {
        return Ok(None);
    }
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Ok(Some(line))
}

/// Starts the child from an empty environment plus the safe base variables
/// and the server's own `env` table.
pub(crate) fn isolate_env(cmd: &mut Command, extra: &BTreeMap<String, String>) {
    cmd.env_clear();
    for name in SAFE_ENV_VARS {
        if let Some(value) = std::env::var_os(name) {
            cmd.env(name, value);
        }
    }
    for (key, value) in extra {
        cmd.env(key, value);
    }
}

/// Server names appear in tool arguments, the system prompt and log file
/// names, so they are kept to a safe alphabet.
pub(crate) fn is_valid_server_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn configured_servers(cfg: &Config) -> impl Iterator<Item = (&String, &McpServerConfig)> {
    cfg.mcp.iter().flat_map(|mcp| mcp.servers.iter())
}

/// Why a configured server cannot be used, if it cannot.
fn server_problem(name: &str, server: &McpServerConfig) -> Option<&'static str> {
    if !is_valid_server_name(name) {
        Some("names may only use letters, digits, `-` and `_`")
    } else if server.command.trim().is_empty() {
        Some("`command` is empty")
    } else {
        None
    }
}

/// Names of the usable servers in `cfg`, sorted, without starting anything.
pub(crate) fn valid_server_names(cfg: &Config) -> Vec<String> {
    configured_servers(cfg)
        .filter(|(name, server)| server_problem(name, server).is_none())
        .map(|(name, _)| name.clone())
        .collect()
}

#[derive(Default)]
struct ManagerState {
    processes: HashMap<String, McpServerProcess>,
    /// `tools/list` results, cached until `/reset` or `tools/list_changed`.
    tools: HashMap<String, Vec<McpTool>>,
    /// How many times each server was started in this session.
    starts: HashMap<String, u32>,
}

/// The MCP servers of one session: their configuration, the processes that
/// are running and the cached tool lists.
pub(crate) struct McpManager {
    servers: BTreeMap<String, McpServerConfig>,
    cwd: PathBuf,
    state: tokio::sync::Mutex<ManagerState>,
}

impl McpManager {
    /// Builds the manager from `[mcp.servers.*]`; nothing is started.
    ///
    /// Servers with an unsafe name or an empty `command` are skipped with a
    /// warning on stderr (never stdout, which ACP reserves for JSON-RPC).
    pub(crate) fn from_config(cfg: &Config, cwd: &Path) -> Self {
        let mut servers = BTreeMap::new();
        for (name, server) in configured_servers(cfg) {
            match server_problem(name, server) {
                Some(problem) => eprintln!("[mcp] ignoring server `{name}`: {problem}"),
                None => {
                    servers.insert(name.clone(), server.clone());
                }
            }
        }
        Self::new(servers, cwd)
    }

    pub(crate) fn new(servers: BTreeMap<String, McpServerConfig>, cwd: &Path) -> Self {
        Self {
            servers,
            cwd: cwd.to_path_buf(),
            state: tokio::sync::Mutex::new(ManagerState::default()),
        }
    }

    /// Configured server names, sorted.
    pub(crate) fn server_names(&self) -> Vec<String> {
        self.servers.keys().cloned().collect()
    }

    fn server_config(&self, name: &str) -> Result<&McpServerConfig, McpError> {
        self.servers
            .get(name)
            .ok_or_else(|| McpError::UnknownServer {
                name: name.to_string(),
                known: self.server_names(),
            })
    }

    fn timeout(cfg: &McpServerConfig) -> Duration {
        Duration::from_secs(
            cfg.timeout_secs
                .unwrap_or(DEFAULT_TIMEOUT_SECS)
                .clamp(1, MAX_TIMEOUT_SECS),
        )
    }

    /// The server's tools, from the cache or from `tools/list` (all pages).
    pub(crate) async fn list_tools(&self, server: &str) -> Result<Vec<McpTool>, McpError> {
        self.server_config(server)?;
        let mut state = self.state.lock().await;
        if let Some(tools) = state.tools.get(server) {
            return Ok(tools.clone());
        }
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_LIST_PAGES {
            let params = match &cursor {
                Some(cursor) => json!({ "cursor": cursor }),
                None => json!({}),
            };
            let page = self
                .request_locked(&mut state, server, "tools/list", params)
                .await?;
            tools.extend(parse_tools(&page));
            cursor = page
                .get("nextCursor")
                .and_then(Value::as_str)
                .filter(|c| !c.is_empty())
                .map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }
        state.tools.insert(server.to_string(), tools.clone());
        Ok(tools)
    }

    /// One tool of a server, including its input schema.
    pub(crate) async fn tool(&self, server: &str, tool: &str) -> Result<McpTool, McpError> {
        self.list_tools(server)
            .await?
            .into_iter()
            .find(|t| t.name == tool)
            .ok_or_else(|| McpError::UnknownTool {
                server: server.to_string(),
                tool: tool.to_string(),
            })
    }

    /// Runs `tools/call` and returns the raw `result` object.
    pub(crate) async fn call_tool(
        &self,
        server: &str,
        tool: &str,
        arguments: Value,
    ) -> Result<Value, McpError> {
        self.server_config(server)?;
        let mut state = self.state.lock().await;
        // A cached listing lets an invented tool name fail without a round trip.
        if let Some(tools) = state.tools.get(server) {
            if !tools.iter().any(|t| t.name == tool) {
                return Err(McpError::UnknownTool {
                    server: server.to_string(),
                    tool: tool.to_string(),
                });
            }
        }
        let params = json!({ "name": tool, "arguments": arguments });
        self.request_locked(&mut state, server, "tools/call", params)
            .await
    }

    /// Sends one request, starting (or restarting) the server first if needed.
    async fn request_locked(
        &self,
        state: &mut ManagerState,
        server: &str,
        method: &str,
        params: Value,
    ) -> Result<Value, McpError> {
        let cfg = self.server_config(server)?;
        let timeout = Self::timeout(cfg);

        let exited = state
            .processes
            .get_mut(server)
            .is_some_and(McpServerProcess::has_exited);
        if exited {
            if let Some(mut dead) = state.processes.remove(server) {
                dead.kill().await;
            }
        }
        if !state.processes.contains_key(server) {
            let starts = state.starts.entry(server.to_string()).or_insert(0);
            if *starts > MAX_RESTARTS {
                return Err(McpError::RestartLimit(format!(
                    "MCP server `{server}` was restarted {MAX_RESTARTS} times and keeps failing"
                )));
            }
            *starts += 1;
            let process = McpServerProcess::start(server, cfg, &self.cwd, timeout).await?;
            state.processes.insert(server.to_string(), process);
        }

        let Some(process) = state.processes.get_mut(server) else {
            return Err(McpError::ProcessExited(format!(
                "MCP server `{server}` is not running"
            )));
        };
        let result = process.request(method, params, timeout).await;
        let tools_changed = std::mem::take(&mut process.tools_changed);
        if tools_changed {
            state.tools.remove(server);
        }
        // After a timeout the pipe may hold half a message, and a dead
        // process cannot answer: either way the next call starts afresh.
        if matches!(
            result,
            Err(McpError::Timeout { .. } | McpError::ProcessExited(_))
        ) {
            if let Some(mut process) = state.processes.remove(server) {
                process.kill().await;
            }
        }
        result
    }

    /// Stops every running server and forgets the cached tool lists and the
    /// restart counts. Called on `/reset` and when a session ends.
    pub(crate) async fn shutdown_all(&self) {
        let mut state = self.state.lock().await;
        let processes: Vec<McpServerProcess> = state
            .processes
            .drain()
            .map(|(_, process)| process)
            .collect();
        state.tools.clear();
        state.starts.clear();
        for process in processes {
            process.shutdown().await;
        }
    }

    /// Names of the servers whose process is currently running, sorted.
    #[cfg(test)]
    pub(crate) async fn running_servers(&self) -> Vec<String> {
        let state = self.state.lock().await;
        let mut names: Vec<String> = state.processes.keys().cloned().collect();
        names.sort();
        names
    }

    /// Process id of a running server.
    #[cfg(test)]
    pub(crate) async fn pid(&self, server: &str) -> Option<u32> {
        let state = self.state.lock().await;
        state.processes.get(server).and_then(|p| p.child.id())
    }
}

fn parse_tools(page: &Value) -> Vec<McpTool> {
    page.get("tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .filter_map(|tool| {
                    let name = tool.get("name")?.as_str()?.to_string();
                    Some(McpTool {
                        name,
                        description: tool
                            .get("description")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        input_schema: tool
                            .get("inputSchema")
                            .cloned()
                            .unwrap_or_else(|| json!({ "type": "object" })),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The text of a `tools/call` result.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CallOutput {
    pub(crate) text: String,
    pub(crate) blocks: usize,
    pub(crate) is_error: bool,
}

/// Flattens a `tools/call` result: text blocks verbatim, binary blocks and
/// resources as one-line summaries, `structuredContent` as JSON when there
/// is no content.
pub(crate) fn render_call_result(result: &Value) -> CallOutput {
    let is_error = result
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let blocks: &[Value] = result
        .get("content")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let mut parts: Vec<String> = blocks.iter().map(render_block).collect();
    if parts.is_empty() {
        if let Some(structured) = result.get("structuredContent") {
            parts.push(serde_json::to_string_pretty(structured).unwrap_or_default());
        }
    }
    CallOutput {
        text: parts.join("\n"),
        blocks: blocks.len(),
        is_error,
    }
}

fn render_block(block: &Value) -> String {
    let kind = block
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let str_field = |value: &Value, key: &str| {
        value
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    };
    match kind {
        "text" => str_field(block, "text"),
        "image" | "audio" => {
            let data_len = block
                .get("data")
                .and_then(Value::as_str)
                .map_or(0, str::len);
            format!(
                "[{kind} {} ~{} bytes]",
                str_field(block, "mimeType"),
                data_len / 4 * 3
            )
        }
        "resource" => {
            let resource = block.get("resource").cloned().unwrap_or(Value::Null);
            let header = format!(
                "[resource {} {}]",
                str_field(&resource, "uri"),
                str_field(&resource, "mimeType")
            );
            match resource.get("text").and_then(Value::as_str) {
                Some(text) => format!("{header}\n{text}"),
                None => {
                    let blob_len = resource
                        .get("blob")
                        .and_then(Value::as_str)
                        .map_or(0, str::len);
                    format!("{header} ~{} bytes", blob_len / 4 * 3)
                }
            }
        }
        "resource_link" => format!(
            "[resource_link {} name={}]",
            str_field(block, "uri"),
            str_field(block, "name")
        ),
        other => format!("[{other} block] {}", clip_chars(&block.to_string(), 200)),
    }
}

/// First non-empty line of a description, whitespace collapsed, clipped.
pub(crate) fn short_description(description: &str, max_chars: usize) -> String {
    let first = description
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or_default();
    let collapsed = first.split_whitespace().collect::<Vec<_>>().join(" ");
    clip_chars(&collapsed, max_chars)
}

fn clip_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut clipped: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    clipped.push('…');
    clipped
}

/// Test helpers: a real stdio MCP server, played by this very test binary.
///
/// [`fake_server_config`] points `command` at the running test executable
/// with a filter that selects only [`fake_mcp_server_main`]. That "test" is a
/// no-op in normal runs; with `MERGEN_FAKE_MCP` set (passed through the
/// server's `env` table, the only way past the environment isolation) it
/// speaks MCP on stdin/stdout. libtest prints a banner line first, which
/// also exercises the client's tolerance for non-JSON output.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::io::{BufRead, Write};

    /// A server named `fake` in the given mode; `timeout_secs` defaults to 10.
    pub(crate) fn fake_server_config(mode: &str, timeout_secs: Option<u64>) -> McpServerConfig {
        let exe = std::env::current_exe().expect("test executable path");
        let mut env = BTreeMap::new();
        env.insert("MERGEN_FAKE_MCP".to_string(), mode.to_string());
        env.insert("NODE_ENV".to_string(), "production".to_string());
        McpServerConfig {
            command: exe.display().to_string(),
            args: vec![
                "mcp::test_support::fake_mcp_server_main".to_string(),
                "--exact".to_string(),
                "--nocapture".to_string(),
                "--test-threads=1".to_string(),
                "--quiet".to_string(),
            ],
            env,
            timeout_secs: Some(timeout_secs.unwrap_or(10)),
        }
    }

    /// A manager with one `fake` server.
    pub(crate) fn fake_manager(mode: &str, timeout_secs: Option<u64>, cwd: &Path) -> McpManager {
        let mut servers = BTreeMap::new();
        servers.insert("fake".to_string(), fake_server_config(mode, timeout_secs));
        McpManager::new(servers, cwd)
    }

    #[test]
    fn fake_mcp_server_main() {
        let Ok(mode) = std::env::var("MERGEN_FAKE_MCP") else {
            return;
        };
        run_fake_server(&mode);
    }

    fn send(out: &mut impl Write, message: &Value) {
        let _ = writeln!(out, "{message}");
        let _ = out.flush();
    }

    fn text_result(text: &str) -> Value {
        json!({ "content": [{ "type": "text", "text": text }] })
    }

    fn tool(name: &str, description: &str, schema: Value) -> Value {
        json!({ "name": name, "description": description, "inputSchema": schema })
    }

    fn run_fake_server(mode: &str) {
        if mode == "crash_on_start" {
            eprintln!("fatal: cannot open the database");
            std::process::exit(7);
        }
        let stdin = std::io::stdin();
        let mut lines = stdin.lock().lines();
        let mut out = std::io::stdout();
        while let Some(Ok(line)) = lines.next() {
            let Ok(message) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            let Some(id) = message.get("id").cloned() else {
                continue; // notifications need no answer
            };
            let method = message["method"].as_str().unwrap_or_default();
            let params = &message["params"];
            let result = match method {
                "initialize" => json!({
                    "protocolVersion": params["protocolVersion"],
                    "capabilities": { "tools": { "listChanged": true } },
                    "serverInfo": { "name": "fake", "version": "1.0.0" },
                }),
                "tools/list" if params.get("cursor").is_none() => json!({
                    "tools": [
                        tool(
                            "echo",
                            "Echo the given text back.\nThis second line never reaches mcp_list.",
                            json!({
                                "type": "object",
                                "properties": { "text": { "type": "string" } },
                                "required": ["text"],
                            }),
                        ),
                        tool("long_output", "Print a long build log", json!({ "type": "object" })),
                    ],
                    "nextCursor": "page-2",
                }),
                "tools/list" => json!({
                    "tools": [
                        tool("env_dump", "List the server's environment", json!({ "type": "object" })),
                        tool("sleep", "Never answers in time", json!({ "type": "object" })),
                        tool("crash", "Exit abruptly", json!({ "type": "object" })),
                        tool("fail", "Report a tool-level error", json!({ "type": "object" })),
                    ],
                }),
                "tools/call" => {
                    let arguments = &params["arguments"];
                    match params["name"].as_str().unwrap_or_default() {
                        "echo" => {
                            // A notification and a server-to-client request
                            // arrive before the response.
                            send(
                                &mut out,
                                &json!({ "jsonrpc": "2.0", "method": "notifications/message",
                                         "params": { "level": "info", "data": "echoing" } }),
                            );
                            send(
                                &mut out,
                                &json!({ "jsonrpc": "2.0", "id": "srv-1", "method": "ping" }),
                            );
                            let answered = lines
                                .next()
                                .and_then(Result::ok)
                                .and_then(|l| serde_json::from_str::<Value>(&l).ok())
                                .is_some_and(|v| v["id"] == "srv-1" && v.get("result").is_some());
                            text_result(&format!(
                                "echo: {} (ping answered: {answered})",
                                arguments["text"].as_str().unwrap_or_default()
                            ))
                        }
                        "long_output" => {
                            let mut log = String::new();
                            for i in 1..=300 {
                                if i == 150 {
                                    log.push_str("error[E0308]: mismatched types in fake.rs\n");
                                } else {
                                    log.push_str(&format!("   Compiling crate_{i} v0.1.0\n"));
                                }
                            }
                            text_result(&log)
                        }
                        "env_dump" => {
                            let mut vars: Vec<String> =
                                std::env::vars().map(|(k, v)| format!("{k}={v}")).collect();
                            vars.sort();
                            text_result(&vars.join("\n"))
                        }
                        "sleep" => {
                            std::thread::sleep(Duration::from_secs(30));
                            text_result("too late")
                        }
                        "crash" => {
                            eprintln!("fatal: simulated crash");
                            std::process::exit(3);
                        }
                        "fail" => json!({
                            "content": [{ "type": "text", "text": "path must be absolute" }],
                            "isError": true,
                        }),
                        other => {
                            send(
                                &mut out,
                                &json!({ "jsonrpc": "2.0", "id": id,
                                         "error": { "code": -32602, "message": format!("unknown tool {other}") } }),
                            );
                            continue;
                        }
                    }
                }
                _ => {
                    send(
                        &mut out,
                        &json!({ "jsonrpc": "2.0", "id": id,
                                 "error": { "code": -32601, "message": "method not found" } }),
                    );
                    continue;
                }
            };
            send(
                &mut out,
                &json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::fake_manager;
    use super::*;

    fn unique_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mergen-mcp-{tag}-{nanos}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn servers_start_lazily_list_all_pages_and_cache_the_tools() {
        let root = unique_dir("lazy");
        let manager = fake_manager("normal", None, &root);
        assert_eq!(manager.server_names(), ["fake"]);
        assert!(
            manager.running_servers().await.is_empty(),
            "nothing at start"
        );

        let tools = manager.list_tools("fake").await.expect("tools/list");
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            ["echo", "long_output", "env_dump", "sleep", "crash", "fail"],
            "both pages are merged"
        );
        assert_eq!(manager.running_servers().await, ["fake"]);
        let pid = manager.pid("fake").await;

        // Cached: same process, no second listing needed for inspect.
        let echo = manager.tool("fake", "echo").await.unwrap();
        assert_eq!(echo.input_schema["required"], json!(["text"]));
        assert_eq!(manager.pid("fake").await, pid);

        // Notifications and a server-to-client ping are handled mid-call.
        let result = manager
            .call_tool("fake", "echo", json!({ "text": "merhaba ğ" }))
            .await
            .unwrap();
        let output = render_call_result(&result);
        assert_eq!(output.text, "echo: merhaba ğ (ping answered: true)");
        assert_eq!(output.blocks, 1);
        assert!(!output.is_error);

        let err = manager
            .call_tool("fake", "nope", json!({}))
            .await
            .unwrap_err();
        assert_eq!(err.code(), "unknown_tool");
        let err = manager.list_tools("ghost").await.unwrap_err();
        assert_eq!(err.code(), "unknown_server");
        assert!(err.to_string().contains("configured: fake"), "{err}");

        manager.shutdown_all().await;
        assert!(manager.running_servers().await.is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_child_environment_holds_only_safe_and_configured_variables() {
        let root = unique_dir("env");
        // Canaries that must never cross into the server process.
        std::env::set_var("MERGEN_MCP_CANARY_API_KEY", "sk-canary");
        std::env::set_var("MERGEN_MCP_CANARY_TOKEN", "tok-canary");
        let manager = fake_manager("normal", None, &root);
        let result = manager
            .call_tool("fake", "env_dump", json!({}))
            .await
            .unwrap();
        let text = render_call_result(&result).text;
        let names: Vec<&str> = text
            .lines()
            .filter_map(|line| line.split_once('=').map(|(k, _)| k))
            .collect();
        for name in &names {
            assert!(
                SAFE_ENV_VARS.contains(name) || ["MERGEN_FAKE_MCP", "NODE_ENV"].contains(name),
                "`{name}` leaked into the MCP server environment:\n{text}"
            );
        }
        assert!(names.contains(&"NODE_ENV"), "the server's own env arrives");
        assert!(names.contains(&"PATH"), "PATH is kept");
        for secret in [
            "MERGEN_MCP_CANARY_API_KEY",
            "MERGEN_MCP_CANARY_TOKEN",
            "MERGEN_WEB_TOKEN",
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
        ] {
            assert!(!names.contains(&secret), "{secret} leaked");
        }
        assert!(!text.contains("canary"));
        manager.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_timeout_stops_the_server_and_the_next_call_restarts_it() {
        let root = unique_dir("timeout");
        let manager = fake_manager("normal", Some(1), &root);
        manager.list_tools("fake").await.unwrap();
        let first_pid = manager.pid("fake").await.expect("running");

        let started = std::time::Instant::now();
        let err = manager
            .call_tool("fake", "sleep", json!({}))
            .await
            .unwrap_err();
        assert_eq!(err.code(), "mcp_timeout");
        assert!(err.to_string().contains("within 1s"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(
            manager.running_servers().await.is_empty(),
            "stopped after a timeout"
        );

        let result = manager
            .call_tool("fake", "echo", json!({ "text": "again" }))
            .await
            .unwrap();
        assert!(render_call_result(&result).text.starts_with("echo: again"));
        assert_ne!(
            manager.pid("fake").await,
            Some(first_pid),
            "a fresh process"
        );
        manager.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_crash_is_reported_with_its_exit_code_and_stderr_then_recovered() {
        let root = unique_dir("crash");
        let manager = fake_manager("normal", None, &root);
        let err = manager
            .call_tool("fake", "crash", json!({}))
            .await
            .unwrap_err();
        assert_eq!(err.code(), "mcp_process_exited");
        let message = err.to_string();
        assert!(message.contains("exit code 3"), "{message}");
        assert!(message.contains("fatal: simulated crash"), "{message}");

        let result = manager
            .call_tool("fake", "echo", json!({ "text": "back" }))
            .await
            .unwrap();
        assert!(render_call_result(&result).text.starts_with("echo: back"));
        manager.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_server_that_keeps_dying_hits_the_restart_limit_until_reset() {
        let root = unique_dir("restart");
        let manager = fake_manager("crash_on_start", None, &root);
        for _ in 0..=MAX_RESTARTS {
            let err = manager.list_tools("fake").await.unwrap_err();
            assert_eq!(err.code(), "mcp_process_exited");
            assert!(err.to_string().contains("exit code 7"), "{err}");
            assert!(
                err.to_string().contains("cannot open the database"),
                "{err}"
            );
        }
        let err = manager.list_tools("fake").await.unwrap_err();
        assert!(err.to_string().contains("restarted 3 times"), "{err}");

        manager.shutdown_all().await; // what /reset does
        let err = manager.list_tools("fake").await.unwrap_err();
        assert!(
            err.to_string().contains("exit code 7"),
            "the count was cleared: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn shutdown_all_stops_the_processes_and_drops_the_cache() {
        let root = unique_dir("shutdown");
        let manager = fake_manager("normal", None, &root);
        manager.list_tools("fake").await.unwrap();
        let pid = manager.pid("fake").await.expect("running");
        manager.shutdown_all().await;
        assert!(manager.running_servers().await.is_empty());
        #[cfg(target_os = "linux")]
        assert!(
            !Path::new(&format!("/proc/{pid}")).exists(),
            "process {pid} is gone"
        );
        // The cache is gone too: listing starts a new process.
        manager.list_tools("fake").await.unwrap();
        assert_ne!(manager.pid("fake").await, Some(pid));
        manager.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_missing_command_is_a_spawn_error() {
        let root = unique_dir("spawn");
        let mut servers = BTreeMap::new();
        servers.insert(
            "ghost".to_string(),
            McpServerConfig {
                command: "/nonexistent/mergen-mcp-server".to_string(),
                ..McpServerConfig::default()
            },
        );
        let manager = McpManager::new(servers, &root);
        let err = manager.list_tools("ghost").await.unwrap_err();
        assert_eq!(err.code(), "mcp_spawn_failed");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn from_config_skips_unsafe_names_and_empty_commands() {
        let raw = r#"
            api_url = "http://127.0.0.1:1/v1"
            model = "m"
            [mcp.servers.github]
            command = "npx"
            [mcp.servers."bad name"]
            command = "npx"
            [mcp.servers.empty]
            command = "  "
            [mcp.servers.filesystem]
            command = "npx"
        "#;
        let cfg: Config = toml::from_str(raw).unwrap();
        let manager = McpManager::from_config(&cfg, Path::new("."));
        assert_eq!(manager.server_names(), ["filesystem", "github"]);
        assert_eq!(valid_server_names(&cfg), manager.server_names());
        assert!(is_valid_server_name("my-server_2"));
        assert!(!is_valid_server_name("a/b"));
        assert!(!is_valid_server_name("a,b"));
        assert!(!is_valid_server_name(""));
    }

    #[test]
    fn call_results_render_text_binary_and_resource_blocks() {
        let result = json!({
            "content": [
                { "type": "text", "text": "hello" },
                { "type": "image", "mimeType": "image/png", "data": "AAAAAAAA" },
                { "type": "resource", "resource": { "uri": "file:///a.txt", "mimeType": "text/plain", "text": "inside" } },
                { "type": "resource", "resource": { "uri": "file:///b.bin", "blob": "AAAA" } },
                { "type": "resource_link", "uri": "file:///c", "name": "c" },
            ],
            "isError": true,
        });
        let output = render_call_result(&result);
        assert_eq!(output.blocks, 5);
        assert!(output.is_error);
        assert_eq!(
            output.text,
            "hello\n[image image/png ~6 bytes]\n[resource file:///a.txt text/plain]\ninside\n\
             [resource file:///b.bin ] ~3 bytes\n[resource_link file:///c name=c]"
        );

        let structured =
            render_call_result(&json!({ "content": [], "structuredContent": { "n": 1 } }));
        assert_eq!(structured.text, "{\n  \"n\": 1\n}");
        assert_eq!(render_call_result(&json!({})).text, "");
    }

    #[test]
    fn descriptions_are_shortened_to_their_first_line() {
        assert_eq!(
            short_description("\n  Read a   file.\nMore details", 80),
            "Read a file."
        );
        assert_eq!(short_description("abcdefghij", 5), "abcd…");
        assert_eq!(short_description("", 5), "");
    }

    #[tokio::test]
    async fn overlong_lines_are_rejected_without_breaking_the_framing() {
        let data = format!("{}\nnext\n", "x".repeat(100));
        let mut reader = BufReader::new(data.as_bytes());
        let err = read_bounded_line(&mut reader, 10).await.unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(
            read_bounded_line(&mut reader, 10).await.unwrap(),
            Some(b"next".to_vec())
        );
        assert_eq!(read_bounded_line(&mut reader, 10).await.unwrap(), None);
    }
}
