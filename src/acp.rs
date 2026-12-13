use crate::memory::MemoryStore;
use crate::playbooks;
use crate::skills;
use crate::tools::{self, ToolContext};
use crate::{
    build_fixed_system_prompt, build_resume_prompt, first_line_preview, format_checkpoints_list,
    handle_worktree_clean_command, handle_worktrees_command, reattach_checkpoint_worktree,
    run_agent_turn, system_chat_message, ChatBackend, ChatMessage, ResolvedConfig,
    SessionTelemetry, TurnObserver, TurnOptions, TurnOutcome, DEFAULT_PLANNING_DIR,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{self, AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;
const JSONRPC_INTERNAL_ERROR: i64 = -32603;

const MAX_TOOL_UPDATE_PREVIEW_CHARS: usize = 4000;

static SESSION_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(crate) struct AcpRuntime {
    pub(crate) resolved: ResolvedConfig,
    pub(crate) client: Arc<dyn ChatBackend>,
    pub(crate) memory_store: Arc<MemoryStore>,
    pub(crate) tools_schema: Value,
    /// Backend used to run in-process `delegate` sub-agents.
    pub(crate) delegate_backend: Option<Arc<dyn crate::ChatBackend + Send + Sync>>,
}

impl AcpRuntime {
    pub(crate) fn new(
        resolved: ResolvedConfig,
        client: Arc<dyn ChatBackend>,
        memory_store: Arc<MemoryStore>,
    ) -> Self {
        let tools_schema =
            tools::session_tool_definitions(&crate::configured_mcp_servers(&resolved.cfg));
        Self {
            resolved,
            client,
            memory_store,
            tools_schema,
            delegate_backend: None,
        }
    }

    /// Attaches the backend used for `delegate` sub-agents.
    pub(crate) fn with_delegate_backend(
        mut self,
        backend: Option<Arc<dyn crate::ChatBackend + Send + Sync>>,
    ) -> Self {
        self.delegate_backend = backend;
        self
    }
}

struct SessionState {
    id: String,
    base_cwd: PathBuf,
    cwd: PathBuf,
    planning_dir: PathBuf,
    messages: Vec<ChatMessage>,
    telemetry: SessionTelemetry,
    /// File versions the agent has seen, for `edit_file`'s stale check.
    files: crate::tools::FileTracker,
    /// MCP servers of this session, started lazily in its `cwd` and stopped
    /// on `/reset` or when the session is dropped.
    mcp: crate::SessionMcp,
    /// Scheduled jobs of this session's workspace (`.mergen/cron.json`).
    /// They persist across `/reset`; a scheduler runs them.
    cron: crate::SessionCron,
    /// `[verify]` for this session's workspace.
    verify: Option<crate::verify::VerifyGate>,
    /// The session's evidence trail; `/reset` starts a new run.
    evidence: Option<crate::evidence::EvidenceLog>,
}

struct PromptJob {
    request_id: Value,
    user_text: String,
    cancel_rx: watch::Receiver<bool>,
}

struct SessionHandle {
    prompt_tx: mpsc::UnboundedSender<PromptJob>,
    active_cancel: Arc<StdMutex<Option<watch::Sender<bool>>>>,
    worker: JoinHandle<()>,
}

/// Runs the ACP v1 JSON-RPC 2.0 server over process stdin/stdout.
/// Stdout hygiene invariant: ONLY newline-delimited JSON-RPC 2.0 objects are written to stdout.
pub(crate) async fn run_acp_stdio(runtime: Arc<AcpRuntime>) -> Result<(), String> {
    let stdin = BufReader::new(io::stdin());
    let stdout = io::stdout();
    let _ = run_acp_server(runtime, stdin, stdout).await?;
    Ok(())
}

/// Generic ACP v1 server loop over arbitrary async streams (used by both stdio and in-memory tests).
pub(crate) async fn run_acp_server<R, W>(
    runtime: Arc<AcpRuntime>,
    mut reader: R,
    mut writer: W,
) -> Result<W, String>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();

    let writer_handle: JoinHandle<Result<W, String>> = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            let mut serialized = serde_json::to_string(&msg)
                .map_err(|e| format!("failed to serialize JSON-RPC message: {e}"))?;
            serialized.push('\n');
            writer
                .write_all(serialized.as_bytes())
                .await
                .map_err(|e| format!("ACP writer error: {e}"))?;
            writer
                .flush()
                .await
                .map_err(|e| format!("ACP flush error: {e}"))?;
        }
        Ok(writer)
    });

    let mut sessions: HashMap<String, SessionHandle> = HashMap::new();
    let mut line = String::new();

    loop {
        line.clear();
        let bytes_read = reader
            .read_line(&mut line)
            .await
            .map_err(|e| format!("ACP reader error: {e}"))?;
        if bytes_read == 0 {
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[acp] parse error: {e}");
                let _ = out_tx.send(jsonrpc_error(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!("Parse error: {e}"),
                ));
                continue;
            }
        };

        let Some(obj) = msg.as_object() else {
            let _ = out_tx.send(jsonrpc_error(
                Value::Null,
                JSONRPC_INVALID_REQUEST,
                "Invalid Request: expected JSON object".to_string(),
            ));
            continue;
        };

        let id = obj.get("id").cloned();
        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            if let Some(req_id) = id {
                let _ = out_tx.send(jsonrpc_error(
                    req_id,
                    JSONRPC_INVALID_REQUEST,
                    "Invalid Request: missing string `method`".to_string(),
                ));
            }
            continue;
        };
        let params = obj.get("params").cloned().unwrap_or(Value::Null);

        match method {
            "initialize" => {
                let Some(req_id) = id else {
                    continue;
                };
                let result = handle_initialize();
                let _ = out_tx.send(jsonrpc_result(req_id, result));
            }
            "session/new" => {
                let Some(req_id) = id else {
                    continue;
                };
                handle_session_new(req_id, &params, &runtime, &out_tx, &mut sessions);
            }
            "session/prompt" => {
                let Some(req_id) = id else {
                    continue;
                };
                handle_session_prompt(req_id, &params, &out_tx, &sessions);
            }
            "session/cancel" => {
                handle_session_cancel(&params, &sessions);
                if let Some(req_id) = id {
                    let _ = out_tx.send(jsonrpc_result(req_id, Value::Null));
                }
            }
            other => {
                if let Some(req_id) = id {
                    let _ = out_tx.send(jsonrpc_error(
                        req_id,
                        JSONRPC_METHOD_NOT_FOUND,
                        format!("Method not found: {other}"),
                    ));
                } else {
                    eprintln!("[acp] ignoring unsupported notification `{other}`");
                }
            }
        }
    }

    // Drain all session workers cleanly in FIFO order before closing the writer channel.
    let mut workers = Vec::with_capacity(sessions.len());
    for (_id, handle) in sessions.drain() {
        drop(handle.prompt_tx);
        workers.push(handle.worker);
    }
    for worker in workers {
        let _ = worker.await;
    }

    drop(out_tx);
    writer_handle
        .await
        .map_err(|e| format!("ACP writer task panicked: {e}"))?
}

fn handle_initialize() -> Value {
    json!({
        "protocolVersion": 1,
        "agentInfo": {
            "name": "mergen",
            "title": "Mergen",
            "version": env!("CARGO_PKG_VERSION")
        },
        "agentCapabilities": {
            "loadSession": false,
            "promptCapabilities": {
                "image": false,
                "audio": false,
                "embeddedContext": true
            }
        },
        "authMethods": []
    })
}

fn generate_session_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = SESSION_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("sess_{:x}_{}_{}", nanos, std::process::id(), seq)
}

fn handle_session_new(
    req_id: Value,
    params: &Value,
    runtime: &Arc<AcpRuntime>,
    out_tx: &mpsc::UnboundedSender<Value>,
    sessions: &mut HashMap<String, SessionHandle>,
) {
    // Accept `cwd` (and ignore optional `mcpServers` gracefully).
    let cwd = match params.get("cwd").and_then(Value::as_str) {
        Some(raw) if !raw.trim().is_empty() => PathBuf::from(raw.trim()),
        _ => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let planning_dir = cwd.join(DEFAULT_PLANNING_DIR);

    let session_id = generate_session_id();
    let mcp = crate::SessionMcp::from_config(&runtime.resolved.cfg, &cwd);
    let cron = crate::SessionCron::from_config(&runtime.resolved.cfg, &cwd);
    let verify = crate::verify::VerifyGate::from_config(&runtime.resolved.cfg, &cwd);
    let evidence = crate::evidence::EvidenceLog::from_config(&runtime.resolved.cfg, &cwd, "acp");
    let system_prompt = build_fixed_system_prompt(
        &runtime.resolved.soul_path,
        &runtime.resolved.memory_path,
        &runtime.resolved.skills_dir,
        &cwd,
        runtime.resolved.home_dir.as_deref(),
        &mcp.server_names(),
    );

    let state = SessionState {
        id: session_id.clone(),
        base_cwd: cwd.clone(),
        cwd,
        planning_dir,
        messages: vec![system_chat_message(system_prompt)],
        telemetry: SessionTelemetry::default(),
        files: crate::tools::FileTracker::default(),
        mcp,
        cron,
        verify,
        evidence,
    };

    let (prompt_tx, mut prompt_rx) = mpsc::unbounded_channel::<PromptJob>();
    let active_cancel: Arc<StdMutex<Option<watch::Sender<bool>>>> = Arc::new(StdMutex::new(None));
    let worker_cancel = Arc::clone(&active_cancel);
    let worker_runtime = Arc::clone(runtime);
    let worker_out = out_tx.clone();

    let worker = tokio::spawn(async move {
        let mut session = state;
        while let Some(job) = prompt_rx.recv().await {
            process_prompt_job(&worker_runtime, &mut session, job, &worker_out).await;
            if let Ok(mut guard) = worker_cancel.lock() {
                // Only clear if the stored sender has no newer queued prompt waiting on a different channel.
                if guard.as_ref().map(|tx| tx.is_closed()).unwrap_or(false) {
                    *guard = None;
                }
            }
        }
    });

    sessions.insert(
        session_id.clone(),
        SessionHandle {
            prompt_tx,
            active_cancel,
            worker,
        },
    );

    // 1. Return sessionId response first so the client registers the session.
    let _ = out_tx.send(jsonrpc_result(
        req_id,
        json!({
            "sessionId": session_id
        }),
    ));

    // 2. Advertise available slash commands via `available_commands_update`.
    let _ = out_tx.send(available_commands_update(&session_id));
}

fn handle_session_prompt(
    req_id: Value,
    params: &Value,
    out_tx: &mpsc::UnboundedSender<Value>,
    sessions: &HashMap<String, SessionHandle>,
) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        let _ = out_tx.send(jsonrpc_error(
            req_id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: missing `sessionId`".to_string(),
        ));
        return;
    };

    let Some(handle) = sessions.get(session_id) else {
        let _ = out_tx.send(jsonrpc_error(
            req_id,
            JSONRPC_INVALID_PARAMS,
            format!("Invalid params: unknown sessionId `{session_id}`"),
        ));
        return;
    };

    let Some(prompt_val) = params.get("prompt") else {
        let _ = out_tx.send(jsonrpc_error(
            req_id,
            JSONRPC_INVALID_PARAMS,
            "Invalid params: missing `prompt`".to_string(),
        ));
        return;
    };

    let user_text = extract_prompt_text(prompt_val);
    let (cancel_tx, cancel_rx) = watch::channel(false);
    if let Ok(mut guard) = handle.active_cancel.lock() {
        *guard = Some(cancel_tx);
    }

    let job = PromptJob {
        request_id: req_id,
        user_text,
        cancel_rx,
    };

    if let Err(err) = handle.prompt_tx.send(job) {
        let _ = out_tx.send(jsonrpc_error(
            err.0.request_id,
            JSONRPC_INTERNAL_ERROR,
            "Session worker is no longer running".to_string(),
        ));
    }
}

fn handle_session_cancel(params: &Value, sessions: &HashMap<String, SessionHandle>) {
    let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
        eprintln!("[acp] session/cancel missing sessionId");
        return;
    };
    let Some(handle) = sessions.get(session_id) else {
        eprintln!("[acp] session/cancel for unknown sessionId `{session_id}`");
        return;
    };
    if let Ok(guard) = handle.active_cancel.lock() {
        if let Some(tx) = guard.as_ref() {
            let _ = tx.send(true);
        }
    }
}

async fn process_prompt_job(
    runtime: &AcpRuntime,
    session: &mut SessionState,
    mut job: PromptJob,
    out_tx: &mpsc::UnboundedSender<Value>,
) {
    if *job.cancel_rx.borrow() {
        let _ = out_tx.send(jsonrpc_result(
            job.request_id,
            json!({ "stopReason": "cancelled" }),
        ));
        return;
    }

    let trimmed = job.user_text.trim();
    if trimmed.is_empty() {
        let _ = out_tx.send(agent_message_chunk(&session.id, "(empty prompt received)"));
        let _ = out_tx.send(jsonrpc_result(
            job.request_id,
            json!({ "stopReason": "end_turn" }),
        ));
        return;
    }

    if trimmed == "/worktree-clean" || trimmed.starts_with("/worktree-clean ") {
        let rendered = handle_worktree_clean_command(trimmed, &session.base_cwd, &mut session.cwd);
        let _ = out_tx.send(agent_message_chunk(&session.id, &rendered));
        let _ = out_tx.send(jsonrpc_result(
            job.request_id,
            json!({ "stopReason": "end_turn" }),
        ));
        return;
    }

    match trimmed {
        "/stats" => {
            let stats = format!(
                "{}\n{}",
                session.telemetry.format_stats_with_delegate(),
                session
                    .telemetry
                    .format_cost_and_time(runtime.resolved.cfg.pricing.as_ref())
            );
            let _ = out_tx.send(agent_message_chunk(&session.id, &stats));
            let _ = out_tx.send(jsonrpc_result(
                job.request_id,
                json!({ "stopReason": "end_turn" }),
            ));
            return;
        }
        "/worktrees" => {
            let rendered = handle_worktrees_command(&session.base_cwd, &session.cwd);
            let _ = out_tx.send(agent_message_chunk(&session.id, &rendered));
            let _ = out_tx.send(jsonrpc_result(
                job.request_id,
                json!({ "stopReason": "end_turn" }),
            ));
            return;
        }
        "/skills" => {
            let counts = runtime
                .memory_store
                .get_skill_usage_counts()
                .unwrap_or_default();
            let rendered =
                match skills::format_skills_with_usage(&runtime.resolved.skills_dir, &counts) {
                    Ok(text) => text,
                    Err(e) => format!("[skills error] {e}"),
                };
            let playbooks = playbooks::format_playbooks_list(
                &session.base_cwd,
                runtime.resolved.home_dir.as_deref(),
            );
            // A single chunk keeps the two sections from running into each
            // other in clients that concatenate agent messages.
            let _ = out_tx.send(agent_message_chunk(
                &session.id,
                &format!("{rendered}\n{playbooks}"),
            ));
            let _ = out_tx.send(jsonrpc_result(
                job.request_id,
                json!({ "stopReason": "end_turn" }),
            ));
            return;
        }
        "/checkpoints" => {
            let rendered = match format_checkpoints_list(&runtime.memory_store) {
                Ok(text) => text,
                Err(e) => format!("[checkpoints error] {e}"),
            };
            let _ = out_tx.send(agent_message_chunk(&session.id, &rendered));
            let _ = out_tx.send(jsonrpc_result(
                job.request_id,
                json!({ "stopReason": "end_turn" }),
            ));
            return;
        }
        "/reset" => {
            let fresh_prefix = build_fixed_system_prompt(
                &runtime.resolved.soul_path,
                &runtime.resolved.memory_path,
                &runtime.resolved.skills_dir,
                &session.base_cwd,
                runtime.resolved.home_dir.as_deref(),
                &session.mcp.server_names(),
            );
            session.messages.clear();
            session.messages.push(system_chat_message(fresh_prefix));
            session.cwd = session.base_cwd.clone();
            session.telemetry.reset();
            session.files.clear();
            session.mcp.shutdown_all().await;
            let mut note =
                "Conversation cleared, fixed system prompt rebuilt and telemetry zeroed."
                    .to_string();
            // A new evidence run; the previous trace file is kept.
            if let Some(log) = &session.evidence {
                note.push_str(&format!(" Evidence run: {}.", log.rotate("acp")));
            }
            let _ = out_tx.send(agent_message_chunk(&session.id, &note));
            let _ = out_tx.send(jsonrpc_result(
                job.request_id,
                json!({ "stopReason": "end_turn" }),
            ));
            return;
        }
        "/resume" => match runtime.memory_store.latest_in_progress_checkpoint() {
            Ok(Some(cp)) => {
                if let Some(note) = reattach_checkpoint_worktree(&cp, &mut session.cwd) {
                    eprintln!("[acp] {note}");
                }
                let resume_prompt = build_resume_prompt(&cp, &session.planning_dir);
                run_prompt_with_engine(
                    runtime,
                    session,
                    job.request_id,
                    &resume_prompt,
                    &mut job.cancel_rx,
                    out_tx,
                )
                .await;
                return;
            }
            Ok(None) => {
                let _ = out_tx.send(agent_message_chunk(
                    &session.id,
                    "(no in_progress checkpoints found to resume)",
                ));
                let _ = out_tx.send(jsonrpc_result(
                    job.request_id,
                    json!({ "stopReason": "end_turn" }),
                ));
                return;
            }
            Err(e) => {
                let _ = out_tx.send(agent_message_chunk(
                    &session.id,
                    &format!("[resume error] {e}"),
                ));
                let _ = out_tx.send(jsonrpc_result(
                    job.request_id,
                    json!({ "stopReason": "end_turn" }),
                ));
                return;
            }
        },
        _ => {}
    }

    run_prompt_with_engine(
        runtime,
        session,
        job.request_id,
        trimmed,
        &mut job.cancel_rx,
        out_tx,
    )
    .await;
}

async fn run_prompt_with_engine(
    runtime: &AcpRuntime,
    session: &mut SessionState,
    request_id: Value,
    prompt_text: &str,
    cancel_rx: &mut watch::Receiver<bool>,
    out_tx: &mpsc::UnboundedSender<Value>,
) {
    let mut delegate_usage = crate::delegate::DelegateUsage::default();
    let gauge = crate::gauge::GaugeContext::new(&session.telemetry, &runtime.resolved.cfg);
    let mut tool_ctx = ToolContext {
        memory: &runtime.memory_store,
        skills_dir: &runtime.resolved.skills_dir,
        planning_dir: &session.planning_dir,
        cwd: &mut session.cwd,
        max_output_lines: runtime.resolved.cfg.max_output_lines.max(1),
        max_output_chars: runtime.resolved.cfg.max_output_chars.max(256),
        workspace_root: &session.base_cwd,
        home_dir: runtime.resolved.home_dir.as_deref(),
        full_tool_schema: Some(&runtime.tools_schema),
        delegate_backend: runtime.delegate_backend.as_ref(),
        delegate_usage: Some(&mut delegate_usage),
        allowed_tools: None,
        depth: 0,
        file_tracker: Some(&session.files),
        mcp: Some(&session.mcp),
        cron: Some(&session.cron),
        cron_job: None,
        verify: session.verify.as_ref(),
        evidence: session.evidence.as_ref(),
    };

    let mut observer = AcpTurnObserver::new(session.id.clone(), out_tx.clone());

    let turn_result = run_agent_turn(
        runtime.client.as_ref(),
        &mut session.messages,
        &mut tool_ctx,
        &TurnOptions {
            tools_schema: &runtime.tools_schema,
            user_input: prompt_text,
            max_iterations: runtime.resolved.cfg.max_tool_iterations,
            session_id: Some(&session.id),
            gauge: Some(&gauge),
        },
        &mut session.telemetry,
        &mut observer,
        Some(cancel_rx),
    )
    .await;

    // Merge the delegate sub-agent's usage into the session telemetry.
    session.telemetry.add_delegate_usage(&delegate_usage);

    match turn_result {
        Ok(TurnOutcome::Cancelled) => {
            observer.flush_pending();
            let _ = out_tx.send(jsonrpc_result(
                request_id,
                json!({ "stopReason": "cancelled" }),
            ));
        }
        Ok(
            TurnOutcome::Completed | TurnOutcome::LoopBreakerAborted | TurnOutcome::VerifyFailed,
        ) => {
            observer.flush_pending();
            let _ = out_tx.send(jsonrpc_result(
                request_id,
                json!({ "stopReason": "end_turn" }),
            ));
        }
        Err(err) => {
            observer.flush_pending();
            eprintln!("[acp] prompt turn error: {err}");
            let _ = out_tx.send(jsonrpc_error(request_id, JSONRPC_INTERNAL_ERROR, err));
        }
    }
}

struct AcpTurnObserver {
    session_id: String,
    out_tx: mpsc::UnboundedSender<Value>,
    pending_message: Option<String>,
}

impl AcpTurnObserver {
    fn new(session_id: String, out_tx: mpsc::UnboundedSender<Value>) -> Self {
        Self {
            session_id,
            out_tx,
            pending_message: None,
        }
    }

    fn flush_pending(&mut self) {
        if let Some(msg) = self.pending_message.take() {
            if !msg.is_empty() {
                let _ = self
                    .out_tx
                    .send(agent_message_chunk(&self.session_id, &msg));
            }
        }
    }
}

impl TurnObserver for AcpTurnObserver {
    fn on_tool_start(&mut self, call_id: &str, tool_name: &str, arguments: &str) {
        let raw_input: Value = serde_json::from_str(arguments)
            .unwrap_or_else(|_| Value::String(arguments.to_string()));
        let title = format_tool_title(tool_name, &raw_input);
        let kind = tool_kind(tool_name);

        let notification = json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": self.session_id,
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": call_id,
                    "title": title,
                    "name": tool_name,
                    "kind": kind,
                    "status": "in_progress",
                    "rawInput": raw_input
                }
            }
        });
        let _ = self.out_tx.send(notification);
    }

    fn on_tool_finish(&mut self, call_id: &str, _tool_name: &str, output: &str, is_error: bool) {
        let status = if is_error { "failed" } else { "completed" };
        let clipped = clip_acp_preview(output, MAX_TOOL_UPDATE_PREVIEW_CHARS);

        let notification = json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": self.session_id,
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": call_id,
                    "status": status,
                    "content": [
                        {
                            "type": "content",
                            "content": {
                                "type": "text",
                                "text": clipped
                            }
                        }
                    ]
                }
            }
        });
        let _ = self.out_tx.send(notification);
    }

    fn on_assistant_message(&mut self, content: &str) {
        self.pending_message = Some(content.to_string());
    }

    fn on_loop_breaker(&mut self, diagnostic: &str) {
        self.pending_message = Some(diagnostic.to_string());
    }

    /// A pass or a final failure is appended to the answer; a failure that
    /// is fed back to the agent is not (the agent's next answer follows).
    fn on_verify(&mut self, event: &crate::verify::VerifyEvent) {
        let line = if event.passed {
            format!("[verify] {} {}", event.hook, event.message)
        } else if event.gave_up {
            format!(
                "[verify] verify_failed after {} attempt(s): {}",
                event.attempt, event.message
            )
        } else {
            return;
        };
        self.pending_message = Some(match self.pending_message.take() {
            Some(text) if !text.trim().is_empty() => format!("{text}\n\n{line}"),
            _ => line,
        });
    }

    fn on_telemetry(&mut self, summary: &str) {
        let combined = match self.pending_message.take() {
            Some(text) if !text.trim().is_empty() => format!("{text}\n\n{summary}"),
            _ => summary.to_string(),
        };
        let _ = self
            .out_tx
            .send(agent_message_chunk(&self.session_id, &combined));
    }
}

fn tool_kind(name: &str) -> &'static str {
    match name {
        "bash_exec" => "execute",
        "read_file" | "read_skill" => "read",
        "write_file" | "save_skill" => "edit",
        "recall" => "search",
        "remember" | "checkpoint_start" | "checkpoint_update" => "think",
        _ => "other",
    }
}

fn format_tool_title(name: &str, raw_input: &Value) -> String {
    match name {
        "bash_exec" => raw_input
            .get("command")
            .and_then(Value::as_str)
            .map(|cmd| format!("Run `{}`", first_line_preview(cmd, 80)))
            .unwrap_or_else(|| "Run bash command".to_string()),
        "read_file" => raw_input
            .get("path")
            .and_then(Value::as_str)
            .map(|p| format!("Read {p}"))
            .unwrap_or_else(|| "Read file".to_string()),
        "write_file" => raw_input
            .get("path")
            .and_then(Value::as_str)
            .map(|p| format!("Write {p}"))
            .unwrap_or_else(|| "Write file".to_string()),
        "recall" => raw_input
            .get("query")
            .and_then(Value::as_str)
            .map(|q| format!("Recall `{}`", first_line_preview(q, 60)))
            .unwrap_or_else(|| "Recall memory".to_string()),
        "remember" => raw_input
            .get("topic")
            .and_then(Value::as_str)
            .map(|t| format!("Remember `{}`", first_line_preview(t, 60)))
            .unwrap_or_else(|| "Remember fact".to_string()),
        "read_skill" => raw_input
            .get("name")
            .and_then(Value::as_str)
            .map(|n| format!("Read skill `{n}`"))
            .unwrap_or_else(|| "Read skill".to_string()),
        "save_skill" => raw_input
            .get("name")
            .and_then(Value::as_str)
            .map(|n| format!("Save skill `{n}`"))
            .unwrap_or_else(|| "Save skill".to_string()),
        "checkpoint_start" => raw_input
            .get("task")
            .and_then(Value::as_str)
            .map(|t| format!("Start checkpoint: {}", first_line_preview(t, 60)))
            .unwrap_or_else(|| "Start checkpoint".to_string()),
        "checkpoint_update" => raw_input
            .get("step")
            .and_then(Value::as_str)
            .map(|s| format!("Update checkpoint: {}", first_line_preview(s, 60)))
            .unwrap_or_else(|| "Update checkpoint".to_string()),
        other => other.to_string(),
    }
}

fn clip_acp_preview(output: &str, max_chars: usize) -> String {
    if output.chars().count() <= max_chars {
        return output.to_string();
    }
    let mut clipped: String = output.chars().take(max_chars.saturating_sub(24)).collect();
    clipped.push_str("\n...[output clipped]");
    clipped
}

fn extract_prompt_text(prompt: &Value) -> String {
    if let Some(text) = prompt.as_str() {
        return text.to_string();
    }
    let Some(blocks) = prompt.as_array() else {
        return String::new();
    };

    let mut parts = Vec::new();
    for block in blocks {
        let Some(obj) = block.as_object() else {
            continue;
        };
        match obj.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = obj.get("text").and_then(Value::as_str) {
                    if !t.is_empty() {
                        parts.push(t.to_string());
                    }
                }
            }
            Some("resource") => {
                if let Some(res) = obj.get("resource").and_then(Value::as_object) {
                    if let Some(text) = res.get("text").and_then(Value::as_str) {
                        if let Some(uri) = res.get("uri").and_then(Value::as_str) {
                            parts.push(format!("[resource: {uri}]\n{text}"));
                        } else {
                            parts.push(text.to_string());
                        }
                    }
                }
            }
            Some("resource_link") => {
                if let Some(uri) = obj.get("uri").and_then(Value::as_str) {
                    parts.push(format!("[resource: {uri}]"));
                }
            }
            _ => {}
        }
    }
    parts.join("\n\n")
}

fn available_commands_update(session_id: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": session_id,
            "update": {
                "sessionUpdate": "available_commands_update",
                "availableCommands": [
                    {
                        "name": "stats",
                        "description": "Display cumulative session token usage, cache hit ratio, and total LLM turns"
                    },
                    {
                        "name": "skills",
                        "description": "List indexed skills alongside usage counts and locally loaded SKILL.md playbooks with their source paths"
                    },
                    {
                        "name": "checkpoints",
                        "description": "Show recent crash-safe task checkpoints"
                    },
                    {
                        "name": "worktrees",
                        "description": "List active mergen git worktrees with branch name and path"
                    },
                    {
                        "name": "worktree-clean",
                        "description": "Safely remove a finished or discarded mergen worktree (/worktree-clean <path-or-branch> [--force])"
                    },
                    {
                        "name": "resume",
                        "description": "Resume the latest in_progress checkpoint (and re-attach its worktree if present) without mutating the system prompt"
                    },
                    {
                        "name": "reset",
                        "description": "Clear conversation history and rebuild the fixed system prompt"
                    }
                ]
            }
        }
    })
}

fn agent_message_chunk(session_id: &str, text: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": session_id,
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": text
                }
            }
        }
    })
}

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i64, message: String) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatFuture, Config, FunctionCall, PromptTokensDetails, ToolCall, Usage};
    use std::collections::VecDeque;
    use std::io::Cursor;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    struct MockBackend {
        responses: StdMutex<VecDeque<(ChatMessage, Option<Usage>)>>,
        delay_ms: u64,
    }

    impl MockBackend {
        fn new(responses: Vec<(ChatMessage, Option<Usage>)>) -> Self {
            Self {
                responses: StdMutex::new(responses.into()),
                delay_ms: 0,
            }
        }

        fn with_delay(mut self, delay_ms: u64) -> Self {
            self.delay_ms = delay_ms;
            self
        }
    }

    impl ChatBackend for MockBackend {
        fn chat<'a>(
            &'a self,
            _messages: &'a [ChatMessage],
            _tools_schema: &'a Value,
            _session_id: Option<&'a str>,
        ) -> ChatFuture<'a> {
            let delay = self.delay_ms;
            let next = self
                .responses
                .lock()
                .ok()
                .and_then(|mut q| q.pop_front())
                .ok_or_else(|| "mock backend had no queued response".to_string());
            Box::pin(async move {
                if delay > 0 {
                    tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                }
                next
            })
        }
    }

    fn build_test_runtime(
        tmp_root: &std::path::Path,
        backend: Arc<dyn ChatBackend>,
    ) -> Arc<AcpRuntime> {
        build_test_runtime_with_delegate(tmp_root, backend, None)
    }

    fn build_test_runtime_with_delegate(
        tmp_root: &std::path::Path,
        backend: Arc<dyn ChatBackend>,
        delegate_backend: Option<Arc<dyn ChatBackend + Send + Sync>>,
    ) -> Arc<AcpRuntime> {
        let skills_dir = tmp_root.join("skills");
        let soul_path = tmp_root.join("SOUL.md");
        let memory_path = tmp_root.join("MEMORY.md");
        let db_path = tmp_root.join("state.db");
        std::fs::create_dir_all(&skills_dir).expect("create skills dir");
        std::fs::write(&soul_path, "You are Mergen test agent.").expect("write soul");
        std::fs::write(&memory_path, "# Hot Memory\n- test fact").expect("write memory");

        let cfg = Config {
            subagent_model: None,
            api_url: "http://127.0.0.1:0/v1".to_string(),
            api_key_env: String::new(),
            api_key: None,
            model: "test-model".to_string(),
            max_output_lines: 40,
            max_output_chars: 4000,
            max_tool_iterations: 8,
            db_path: db_path.to_string_lossy().to_string(),
            skills_dir: skills_dir.to_string_lossy().to_string(),
            soul_path: soul_path.to_string_lossy().to_string(),
            memory_path: memory_path.to_string_lossy().to_string(),
            context_window: None,
            pricing: None,
            mcp: None,
            cron: None,
            verify: None,
            evidence: None,
        };
        let resolved = ResolvedConfig {
            cfg,
            db_path,
            skills_dir,
            soul_path,
            memory_path,
            home_dir: Some(tmp_root.join("home")),
        };
        let store = Arc::new(MemoryStore::open_in_memory().expect("in-memory store"));
        Arc::new(AcpRuntime::new(resolved, backend, store).with_delegate_backend(delegate_backend))
    }

    fn parse_strict_ndjson(raw: &[u8]) -> Vec<Value> {
        let text = std::str::from_utf8(raw).expect("ACP output must be valid UTF-8");
        assert!(!text.is_empty(), "ACP output stream must not be empty");
        assert!(
            text.ends_with('\n'),
            "ACP output stream must be newline-delimited"
        );
        let mut messages = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            assert!(
                !line.trim().is_empty(),
                "line {idx} must not be blank or non-JSON noise"
            );
            let parsed: Value = serde_json::from_str(line).unwrap_or_else(|e| {
                panic!("non-JSON output emitted on line {idx}: `{line}` ({e})")
            });
            assert_eq!(
                parsed.get("jsonrpc").and_then(Value::as_str),
                Some("2.0"),
                "every output line must be a valid JSON-RPC 2.0 frame"
            );
            messages.push(parsed);
        }
        messages
    }

    #[tokio::test]
    async fn acp_lifecycle_initialize_session_new_slash_commands_and_unknown_method() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_acp_test_{nanos}"));
        std::fs::create_dir_all(&tmp_root).unwrap();

        let runtime = build_test_runtime(&tmp_root, Arc::new(MockBackend::new(vec![])));
        skills::save_skill(
            &runtime.resolved.skills_dir,
            "check_disk",
            "Inspect disk usage",
            "df -h",
        )
        .expect("save skill");
        runtime
            .memory_store
            .record_skill_usage("check_disk")
            .expect("record skill usage");

        // Step 1: initialize + session/new + unknown method over in-memory streams
        let (mut client_in, server_in) = tokio::io::duplex(16 * 1024);
        let (server_out, mut client_out) = tokio::io::duplex(16 * 1024);

        let server_task = tokio::spawn({
            let rt = Arc::clone(&runtime);
            async move {
                run_acp_server(rt, BufReader::new(server_in), server_out)
                    .await
                    .map(|_| ())
            }
        });

        // Send initialize
        client_in
            .write_all(
                br#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":1}}
"#,
            )
            .await
            .unwrap();
        // Send session/new (including mcpServers to verify graceful ignore)
        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {
                "cwd": tmp_root.to_string_lossy(),
                "mcpServers": [{"name": "ignored-mcp", "command": "noop"}]
            }
        });
        client_in
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();

        // Read initialize response, session/new response, and available_commands_update notification
        let mut out_reader = BufReader::new(&mut client_out);
        let mut line = String::new();

        out_reader.read_line(&mut line).await.unwrap();
        let init_resp: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(init_resp["id"], 1);
        assert_eq!(init_resp["result"]["protocolVersion"], 1);
        assert_eq!(init_resp["result"]["agentInfo"]["name"], "mergen");
        assert_eq!(
            init_resp["result"]["agentInfo"]["version"],
            env!("CARGO_PKG_VERSION")
        );
        assert!(init_resp["result"]["agentCapabilities"]["promptCapabilities"].is_object());

        line.clear();
        out_reader.read_line(&mut line).await.unwrap();
        let new_resp: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(new_resp["id"], 2);
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .expect("sessionId returned")
            .to_string();
        assert!(!session_id.is_empty());

        line.clear();
        out_reader.read_line(&mut line).await.unwrap();
        let cmd_notif: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(cmd_notif["method"], "session/update");
        assert_eq!(cmd_notif["params"]["sessionId"], session_id);
        assert_eq!(
            cmd_notif["params"]["update"]["sessionUpdate"],
            "available_commands_update"
        );
        let advertised: Vec<&str> = cmd_notif["params"]["update"]["availableCommands"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["name"].as_str())
            .collect();
        assert_eq!(
            advertised,
            vec![
                "stats",
                "skills",
                "checkpoints",
                "worktrees",
                "worktree-clean",
                "resume",
                "reset"
            ]
        );

        // Send /stats, /skills, and an unsupported method (must return -32601 without crashing)
        let stats_req = json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "/stats"}]
            }
        });
        let skills_req = json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "/skills"}]
            }
        });
        let unknown_req = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/nonexistent_method",
            "params": {}
        });
        let after_unknown_req = json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "/checkpoints"}]
            }
        });

        for req in [stats_req, skills_req, unknown_req, after_unknown_req] {
            client_in
                .write_all(format!("{req}\n").as_bytes())
                .await
                .unwrap();
        }
        client_in.flush().await.unwrap();
        drop(client_in); // EOF after sending all requests

        let mut remaining_bytes = Vec::new();
        out_reader.read_to_end(&mut remaining_bytes).await.unwrap();
        server_task.await.unwrap().expect("server exited cleanly");

        let frames = parse_strict_ndjson(&remaining_bytes);

        // Verify /stats chunk + end_turn
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                && f["params"]["update"]["content"]["text"]
                    .as_str()
                    .map(|t| t.contains("Session Telemetry:") && t.contains("Cache hit ratio:"))
                    .unwrap_or(false)
        }));
        assert!(frames
            .iter()
            .any(|f| f["id"] == 3 && f["result"]["stopReason"] == "end_turn"));

        // Verify /skills chunk + end_turn
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                && f["params"]["update"]["content"]["text"]
                    .as_str()
                    .map(|t| t.contains("check_disk.sh (uses: 1) — Inspect disk usage"))
                    .unwrap_or(false)
        }));
        assert!(frames
            .iter()
            .any(|f| f["id"] == 4 && f["result"]["stopReason"] == "end_turn"));

        // Verify unknown method returned -32601 AND server kept processing request #6
        assert!(frames
            .iter()
            .any(|f| f["id"] == 5 && f["error"]["code"] == JSONRPC_METHOD_NOT_FOUND));
        assert!(frames
            .iter()
            .any(|f| f["id"] == 6 && f["result"]["stopReason"] == "end_turn"));

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn acp_skills_command_lists_local_playbooks_with_source_paths() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_acp_skills_test_{nanos}"));
        std::fs::create_dir_all(&tmp_root).unwrap();

        let project_dir = tmp_root.join(".mergen/skills/code-review");
        std::fs::create_dir_all(&project_dir).unwrap();
        std::fs::write(
            project_dir.join("SKILL.md"),
            "---\nname: code-review\ndescription: Review Rust code for correctness\n---\n\n# Steps\n",
        )
        .unwrap();

        let runtime = build_test_runtime(&tmp_root, Arc::new(MockBackend::new(vec![])));

        let (mut client_in, server_in) = tokio::io::duplex(16 * 1024);
        let (server_out, mut client_out) = tokio::io::duplex(16 * 1024);

        let server_task = tokio::spawn({
            let rt = Arc::clone(&runtime);
            async move {
                run_acp_server(rt, BufReader::new(server_in), server_out)
                    .await
                    .map(|_| ())
            }
        });

        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": { "cwd": tmp_root.to_string_lossy() }
        });
        client_in
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();

        let mut out_reader = BufReader::new(&mut client_out);
        let mut line = String::new();

        // session/new response
        out_reader.read_line(&mut line).await.unwrap();
        let new_resp: Value = serde_json::from_str(line.trim()).unwrap();
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .expect("sessionId returned")
            .to_string();

        // available_commands_update must advertise the `skills` command
        line.clear();
        out_reader.read_line(&mut line).await.unwrap();
        let cmd_notif: Value = serde_json::from_str(line.trim()).unwrap();
        let advertised: Vec<&str> = cmd_notif["params"]["update"]["availableCommands"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["name"].as_str())
            .collect();
        assert!(
            advertised.contains(&"skills"),
            "ACP must advertise the `skills` command, got: {advertised:?}"
        );

        let skills_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "/skills"}]
            }
        });
        client_in
            .write_all(format!("{skills_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();
        drop(client_in);

        let mut remaining_bytes = Vec::new();
        out_reader.read_to_end(&mut remaining_bytes).await.unwrap();
        server_task.await.unwrap().expect("server exited cleanly");

        let frames = parse_strict_ndjson(&remaining_bytes);

        // The playbook listing must include the name, scope and on-disk source path.
        assert!(
            frames.iter().any(|f| {
                f["method"] == "session/update"
                    && f["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                    && f["params"]["update"]["content"]["text"]
                        .as_str()
                        .map(|t| {
                            t.contains("code-review (project)")
                                && t.contains("Review Rust code for correctness")
                                && t.contains("SKILL.md")
                        })
                        .unwrap_or(false)
            }),
            "playbook listing missing from /skills output"
        );

        assert!(frames
            .iter()
            .any(|f| f["id"] == 2 && f["result"]["stopReason"] == "end_turn"));

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn acp_prompt_emits_tool_call_updates_telemetry_and_strict_json_only() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_acp_tool_test_{nanos}"));
        std::fs::create_dir_all(&tmp_root).unwrap();
        std::fs::write(tmp_root.join("note.txt"), "hello from session cwd\n").unwrap();

        let mock = Arc::new(MockBackend::new(vec![
            (
                ChatMessage {
                    role: "assistant".to_string(),
                    content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_read_1".to_string(),
                        call_type: "function".to_string(),
                        function: FunctionCall {
                            name: "read_file".to_string(),
                            arguments: r#"{"path":"note.txt"}"#.to_string(),
                        },
                    }]),
                    tool_call_id: None,
                    name: None,
                },
                Some(Usage {
                    prompt_tokens: 500,
                    completion_tokens: 40,
                    prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: 300 }),
                    cached_tokens: None,
                    cache_read_input_tokens: None,
                    cost: None,
                }),
            ),
            (
                ChatMessage {
                    role: "assistant".to_string(),
                    content: Some("The file says: hello from session cwd".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                Some(Usage {
                    prompt_tokens: 600,
                    completion_tokens: 25,
                    prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: 500 }),
                    cached_tokens: None,
                    cache_read_input_tokens: None,
                    cost: None,
                }),
            ),
        ]));

        let runtime = build_test_runtime(&tmp_root, mock);

        // First create session via duplex so we know the generated sessionId, then drive prompt.
        let (mut client_in, server_in) = tokio::io::duplex(16 * 1024);
        let (server_out, mut client_out) = tokio::io::duplex(16 * 1024);
        let server_task = tokio::spawn({
            let rt = Arc::clone(&runtime);
            async move {
                run_acp_server(rt, BufReader::new(server_in), server_out)
                    .await
                    .map(|_| ())
            }
        });

        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": { "cwd": tmp_root.to_string_lossy() }
        });
        client_in
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();

        let mut out_reader = BufReader::new(&mut client_out);
        let mut line = String::new();
        out_reader.read_line(&mut line).await.unwrap();
        let new_resp: Value = serde_json::from_str(line.trim()).unwrap();
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_string();
        // consume available_commands_update
        line.clear();
        out_reader.read_line(&mut line).await.unwrap();

        let prompt_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "Read note.txt"}]
            }
        });
        client_in
            .write_all(format!("{prompt_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();
        drop(client_in);

        let mut output_bytes = Vec::new();
        out_reader.read_to_end(&mut output_bytes).await.unwrap();
        server_task.await.unwrap().expect("server ok");

        let frames = parse_strict_ndjson(&output_bytes);

        // 1. tool_call notification
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "tool_call"
                && f["params"]["update"]["toolCallId"] == "call_read_1"
                && f["params"]["update"]["kind"] == "read"
                && f["params"]["update"]["status"] == "in_progress"
        }));

        // 2. tool_call_update notification with completed status and file content
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "tool_call_update"
                && f["params"]["update"]["toolCallId"] == "call_read_1"
                && f["params"]["update"]["status"] == "completed"
                && f["params"]["update"]["content"][0]["content"]["text"]
                    .as_str()
                    .map(|t| t.contains("hello from session cwd"))
                    .unwrap_or(false)
        }));

        // 3. agent_message_chunk containing final reply + [telemetry]
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                && f["params"]["update"]["content"]["text"]
                    .as_str()
                    .map(|t| {
                        t.contains("The file says: hello from session cwd")
                            && t.contains("[telemetry] in: 1100 (cached: 800) | out: 65 | turns: 2")
                    })
                    .unwrap_or(false)
        }));

        // 4. prompt response stopReason: end_turn
        assert!(frames
            .iter()
            .any(|f| f["id"] == 2 && f["result"]["stopReason"] == "end_turn"));

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn acp_cancel_aborts_in_flight_prompt_and_emits_only_valid_json() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_acp_cancel_test_{nanos}"));
        std::fs::create_dir_all(&tmp_root).unwrap();

        let slow_mock = Arc::new(
            MockBackend::new(vec![(
                ChatMessage {
                    role: "assistant".to_string(),
                    content: Some("Should be cancelled".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                None,
            )])
            .with_delay(5_000),
        );
        let runtime = build_test_runtime(&tmp_root, slow_mock);

        let (mut client_in, server_in) = tokio::io::duplex(16 * 1024);
        let (server_out, mut client_out) = tokio::io::duplex(16 * 1024);
        let server_task = tokio::spawn({
            let rt = Arc::clone(&runtime);
            async move {
                run_acp_server(rt, BufReader::new(server_in), server_out)
                    .await
                    .map(|_| ())
            }
        });

        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": { "cwd": tmp_root.to_string_lossy() }
        });
        client_in
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();

        let mut out_reader = BufReader::new(&mut client_out);
        let mut line = String::new();
        out_reader.read_line(&mut line).await.unwrap();
        let new_resp: Value = serde_json::from_str(line.trim()).unwrap();
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_string();
        line.clear();
        out_reader.read_line(&mut line).await.unwrap(); // available_commands_update

        // Start a slow prompt, then send session/cancel notification
        let prompt_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "Take a long time"}]
            }
        });
        let cancel_notif = json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": { "sessionId": session_id }
        });
        client_in
            .write_all(format!("{prompt_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        client_in
            .write_all(format!("{cancel_notif}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();
        drop(client_in);

        let mut output_bytes = Vec::new();
        out_reader.read_to_end(&mut output_bytes).await.unwrap();
        server_task.await.unwrap().expect("server ok");

        let frames = parse_strict_ndjson(&output_bytes);
        assert!(frames
            .iter()
            .any(|f| f["id"] == 2 && f["result"]["stopReason"] == "cancelled"));

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn acp_writer_emits_zero_non_json_bytes_even_on_invalid_input() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_acp_hygiene_test_{nanos}"));
        std::fs::create_dir_all(&tmp_root).unwrap();

        let runtime = build_test_runtime(&tmp_root, Arc::new(MockBackend::new(vec![])));
        let input = concat!(
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n",
            "not-valid-json\n",
            "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"bogus/method\"}\n"
        );
        let raw_out = run_acp_server(
            runtime,
            BufReader::new(Cursor::new(input.as_bytes())),
            Vec::<u8>::new(),
        )
        .await
        .expect("server ok");

        let frames = parse_strict_ndjson(&raw_out);
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0]["id"], 1);
        assert_eq!(frames[0]["result"]["protocolVersion"], 1);
        assert_eq!(frames[1]["error"]["code"], JSONRPC_PARSE_ERROR);
        assert_eq!(frames[2]["id"], 2);
        assert_eq!(frames[2]["error"]["code"], JSONRPC_METHOD_NOT_FOUND);

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn acp_resume_reattaches_persisted_worktree_and_worktree_commands_work() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base_tmp = std::env::temp_dir().join(format!(
            "mergen_acp_wt_test_{}_{}",
            std::process::id(),
            nanos
        ));
        let repo = base_tmp.join("repo");
        std::fs::create_dir_all(&repo).unwrap();

        let git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args(args)
                .output()
                .expect("spawn git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        git(&["init"]);
        git(&["config", "user.email", "test@mergen.local"]);
        git(&["config", "user.name", "Mergen Test"]);
        std::fs::write(repo.join("marker.txt"), "main tree\n").unwrap();
        git(&["add", "marker.txt"]);
        git(&["commit", "-m", "init"]);

        // Create a worktree and persist an in_progress checkpoint in state.db
        let wt = crate::worktree::create_worktree(&repo, "Resume Feature").expect("create wt");
        std::fs::write(wt.path.join("marker.txt"), "worktree tree\n").unwrap();
        let wt_plan_dir = crate::worktree::planning_dir_for_worktree(&wt.path);
        std::fs::create_dir_all(&wt_plan_dir).unwrap();
        std::fs::write(
            wt_plan_dir.join("task_plan.md"),
            "# Task Plan\n- [ ] Finish feature\n",
        )
        .unwrap();

        let db_path = base_tmp.join("state.db");
        {
            let store = MemoryStore::open(&db_path).expect("open db");
            store
                .create_checkpoint_with_worktree(
                    "Resume Feature",
                    "step 1 done",
                    Some(&wt.path.to_string_lossy()),
                    Some(&wt.branch),
                )
                .expect("insert checkpoint");
        }

        // Mock backend: on /resume, calls read_file("marker.txt") to verify cwd was re-attached to worktree
        let mock = Arc::new(MockBackend::new(vec![
            (
                ChatMessage {
                    role: "assistant".to_string(),
                    content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_resume_read".to_string(),
                        call_type: "function".to_string(),
                        function: FunctionCall {
                            name: "read_file".to_string(),
                            arguments: r#"{"path":"marker.txt"}"#.to_string(),
                        },
                    }]),
                    tool_call_id: None,
                    name: None,
                },
                None,
            ),
            (
                ChatMessage {
                    role: "assistant".to_string(),
                    content: Some("Resumed inside isolated worktree.".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                None,
            ),
        ]));

        let skills_dir = base_tmp.join("skills");
        let soul_path = base_tmp.join("SOUL.md");
        let memory_path = base_tmp.join("MEMORY.md");
        std::fs::create_dir_all(&skills_dir).unwrap();
        std::fs::write(&soul_path, "Test soul").unwrap();
        std::fs::write(&memory_path, "Test memory").unwrap();
        let cfg = Config {
            subagent_model: None,
            api_url: "http://127.0.0.1:0/v1".to_string(),
            api_key_env: String::new(),
            api_key: None,
            model: "test-model".to_string(),
            max_output_lines: 40,
            max_output_chars: 4000,
            max_tool_iterations: 8,
            db_path: db_path.to_string_lossy().to_string(),
            skills_dir: skills_dir.to_string_lossy().to_string(),
            soul_path: soul_path.to_string_lossy().to_string(),
            memory_path: memory_path.to_string_lossy().to_string(),
            context_window: None,
            pricing: None,
            mcp: None,
            cron: None,
            verify: None,
            evidence: None,
        };
        let resolved = ResolvedConfig {
            cfg,
            db_path: db_path.clone(),
            skills_dir,
            soul_path,
            memory_path,
            home_dir: None,
        };
        let reopened_store = Arc::new(MemoryStore::open(&db_path).expect("reopen db"));
        let runtime = Arc::new(AcpRuntime::new(resolved, mock, reopened_store));

        let (mut client_in, server_in) = tokio::io::duplex(32 * 1024);
        let (server_out, mut client_out) = tokio::io::duplex(32 * 1024);
        let server_task = tokio::spawn({
            let rt = Arc::clone(&runtime);
            async move {
                run_acp_server(rt, BufReader::new(server_in), server_out)
                    .await
                    .map(|_| ())
            }
        });

        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "session/new",
            "params": { "cwd": repo.to_string_lossy() }
        });
        client_in
            .write_all(format!("{new_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();

        let mut out_reader = BufReader::new(&mut client_out);
        let mut line = String::new();
        out_reader.read_line(&mut line).await.unwrap();
        let new_resp: Value = serde_json::from_str(line.trim()).unwrap();
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_string();
        line.clear();
        out_reader.read_line(&mut line).await.unwrap(); // available_commands_update

        // 1. /resume -> re-attaches cwd to worktree and reads "worktree tree" instead of "main tree"
        // 2. /worktrees -> lists active worktree with [active] marker
        // 3. /worktree-clean <branch> -> refuses dirty worktree
        // 4. /worktree-clean <branch> --force -> removes dirty worktree cleanly
        let reqs = [
            json!({
                "jsonrpc": "2.0", "id": 2, "method": "session/prompt",
                "params": { "sessionId": session_id, "prompt": [{"type": "text", "text": "/resume"}] }
            }),
            json!({
                "jsonrpc": "2.0", "id": 3, "method": "session/prompt",
                "params": { "sessionId": session_id, "prompt": [{"type": "text", "text": "/worktrees"}] }
            }),
            json!({
                "jsonrpc": "2.0", "id": 4, "method": "session/prompt",
                "params": { "sessionId": session_id, "prompt": [{"type": "text", "text": format!("/worktree-clean {}", wt.branch)}] }
            }),
            json!({
                "jsonrpc": "2.0", "id": 5, "method": "session/prompt",
                "params": { "sessionId": session_id, "prompt": [{"type": "text", "text": format!("/worktree-clean {} --force", wt.branch)}] }
            }),
        ];
        for r in reqs {
            client_in
                .write_all(format!("{r}\n").as_bytes())
                .await
                .unwrap();
        }
        client_in.flush().await.unwrap();
        drop(client_in);

        let mut output_bytes = Vec::new();
        out_reader.read_to_end(&mut output_bytes).await.unwrap();
        server_task.await.unwrap().expect("server ok");

        let frames = parse_strict_ndjson(&output_bytes);

        // Tool read_file during /resume MUST have read from worktree ("worktree tree"), not main repo ("main tree")
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "tool_call_update"
                && f["params"]["update"]["toolCallId"] == "call_resume_read"
                && f["params"]["update"]["content"][0]["content"]["text"]
                    .as_str()
                    .map(|t| t.contains("worktree tree"))
                    .unwrap_or(false)
        }));

        // /worktrees output lists the branch and marks it [active]
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                && f["params"]["update"]["content"]["text"]
                    .as_str()
                    .map(|t| t.contains(&wt.branch) && t.contains("[active]"))
                    .unwrap_or(false)
        }));

        // /worktree-clean without --force refused dirty worktree
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                && f["params"]["update"]["content"]["text"]
                    .as_str()
                    .map(|t| t.contains("--force"))
                    .unwrap_or(false)
        }));

        // /worktree-clean --force removed the worktree and switched cwd back
        assert!(frames.iter().any(|f| {
            f["method"] == "session/update"
                && f["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                && f["params"]["update"]["content"]["text"]
                    .as_str()
                    .map(|t| {
                        t.contains("Removed worktree")
                            && t.contains("Switched active session cwd back")
                    })
                    .unwrap_or(false)
        }));
        assert!(!wt.path.exists());

        // Main repo still untouched
        assert_eq!(
            std::fs::read_to_string(repo.join("marker.txt")).unwrap(),
            "main tree\n"
        );

        let _ = std::fs::remove_dir_all(&base_tmp);
    }

    #[tokio::test]
    async fn acp_delegate_runs_a_subagent_and_reports_only_its_summary() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_acp_delegate_{nanos}"));
        std::fs::create_dir_all(&tmp_root).unwrap();

        // The parent asks the delegate for a narrow investigation.
        let parent = Arc::new(MockBackend::new(vec![
            (
                ChatMessage {
                    role: "assistant".to_string(),
                    content: None,
                    tool_calls: Some(vec![ToolCall {
                        id: "call_delegate_1".to_string(),
                        call_type: "function".to_string(),
                        function: FunctionCall {
                            name: "delegate".to_string(),
                            arguments: r#"{"task":"find the answer","mode":"readonly"}"#
                                .to_string(),
                        },
                    }]),
                    tool_call_id: None,
                    name: None,
                },
                Some(Usage {
                    prompt_tokens: 400,
                    completion_tokens: 30,
                    prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: 200 }),
                    cached_tokens: None,
                    cache_read_input_tokens: None,
                    cost: None,
                }),
            ),
            (
                ChatMessage {
                    role: "assistant".to_string(),
                    content: Some("The sub-agent found the answer.".to_string()),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                Some(Usage {
                    prompt_tokens: 500,
                    completion_tokens: 20,
                    prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: 450 }),
                    cached_tokens: None,
                    cache_read_input_tokens: None,
                    cost: None,
                }),
            ),
        ]));

        // The delegate backend answers with a short report.
        let delegate: Arc<dyn ChatBackend + Send + Sync> = Arc::new(MockBackend::new(vec![(
            ChatMessage {
                role: "assistant".to_string(),
                content: Some("Answer: 42, located in src/answer.rs.".to_string()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            Some(Usage {
                prompt_tokens: 120,
                completion_tokens: 15,
                prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: 100 }),
                cached_tokens: None,
                cache_read_input_tokens: None,
                cost: None,
            }),
        )]));

        let runtime = build_test_runtime_with_delegate(&tmp_root, parent, Some(delegate));

        let (mut client_in, server_in) = tokio::io::duplex(16 * 1024);
        let (server_out, mut client_out) = tokio::io::duplex(64 * 1024);
        let server_task = tokio::spawn({
            let rt = Arc::clone(&runtime);
            async move {
                run_acp_server(rt, BufReader::new(server_in), server_out)
                    .await
                    .map(|_| ())
            }
        });

        client_in
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"session/new\",\"params\":{\"cwd\":\".\",\"mcpServers\":[]}}\n",
            )
            .await
            .unwrap();
        client_in.flush().await.unwrap();

        let mut session_id = String::new();
        let mut buffer = vec![0u8; 8192];
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        while tokio::time::Instant::now() < deadline {
            let read = tokio::time::timeout_at(deadline, client_out.read(&mut buffer))
                .await
                .expect("timed out waiting for session/new")
                .unwrap();
            if read == 0 {
                break;
            }
            let text = String::from_utf8_lossy(&buffer[..read]).to_string();
            for line in text.lines() {
                if let Ok(v) = serde_json::from_str::<Value>(line) {
                    if let Some(id) = v.get("result").and_then(|r| r.get("sessionId")) {
                        session_id = id.as_str().unwrap_or_default().to_string();
                    }
                }
            }
            if !session_id.is_empty() {
                break;
            }
        }
        assert!(
            !session_id.is_empty(),
            "session/new must return a sessionId"
        );

        let prompt_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/prompt",
            "params": {
                "sessionId": session_id,
                "prompt": [{"type": "text", "text": "find the answer"}]
            }
        });
        client_in
            .write_all(format!("{prompt_req}\n").as_bytes())
            .await
            .unwrap();
        client_in.flush().await.unwrap();
        drop(client_in);

        let mut output = Vec::new();
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            client_out.read_to_end(&mut output),
        )
        .await;
        let text = String::from_utf8_lossy(&output).to_string();

        assert!(
            text.contains("42"),
            "the delegate report must reach the parent: {text}"
        );
        assert!(
            text.contains("src/answer.rs"),
            "the delegate report must reach the parent: {text}"
        );

        server_task.abort();
        let _ = std::fs::remove_dir_all(&tmp_root);
    }
}
