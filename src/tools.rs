use crate::axi::{self, Envelope};
use crate::delegate::{self, DelegateArgs, DelegateUsage};
use crate::memory::MemoryStore;
use crate::playbooks;
use crate::skills;
use crate::worktree;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

const MAX_PREVIEW_LINE_CHARS: usize = 240;
const DEFAULT_BASH_TIMEOUT_SECS: u64 = 60;
const MAX_BASH_TIMEOUT_SECS: u64 = 300;
const MAX_DIFF_PREVIEW_LINES: usize = 20;

/// Where full logs of clipped tool output are kept, relative to the workspace.
pub(crate) const LOG_DIR: &str = ".mergen/logs";
/// Logs kept in [`LOG_DIR`]; older ones are pruned.
const MAX_LOG_FILES: usize = 100;

static OFFLOAD_COUNTER: AtomicU64 = AtomicU64::new(0);
static LOG_COUNTER: AtomicU64 = AtomicU64::new(0);
static EDIT_COUNTER: AtomicU64 = AtomicU64::new(0);

pub struct ToolContext<'a> {
    pub memory: &'a MemoryStore,
    pub skills_dir: &'a Path,
    pub planning_dir: &'a Path,
    pub cwd: &'a mut PathBuf,
    pub max_output_lines: usize,
    pub max_output_chars: usize,
    /// Workspace root used to resolve project-local `SKILL.md` playbooks.
    pub workspace_root: &'a Path,
    /// Home directory used to resolve user-global `~/.config/mergen/skills` playbooks.
    pub home_dir: Option<&'a Path>,
    /// Full tool schema; the delegate filters it down to its own profile.
    pub full_tool_schema: Option<&'a Value>,
    /// Backend used to run the in-process `delegate` sub-agent.
    pub delegate_backend: Option<&'a Arc<dyn crate::ChatBackend + Send + Sync>>,
    /// Sink for delegate token usage, merged into the session telemetry after the turn.
    pub delegate_usage: Option<&'a mut DelegateUsage>,
    /// Tools this context may execute. `None` means every registered tool.
    ///
    /// Enforced by the dispatcher, not only by the schema shown to the model:
    /// a call to a tool outside this list is rejected even if the model
    /// invents it or a prompt injection asks for it.
    pub allowed_tools: Option<&'a [&'a str]>,
    /// Sub-agent nesting depth: 0 for the main agent, 1 inside a delegate.
    pub depth: u8,
    /// Remembers the on-disk state of files the agent read or wrote, so
    /// `edit_file` can refuse to patch a file that changed since. `None`
    /// disables the check.
    pub file_tracker: Option<&'a FileTracker>,
    /// MCP servers reachable from this context. `None` (delegates, tests)
    /// makes every MCP tool fail before anything is spawned.
    pub mcp: Option<&'a crate::SessionMcp>,
    /// Scheduled jobs reachable from this context. `None` (delegates,
    /// tests) makes every cron tool fail.
    pub cron: Option<&'a crate::SessionCron>,
    /// Id of the cron job this context runs, if any. A running job may list
    /// jobs but never add or remove one, so it cannot schedule itself again.
    pub cron_job: Option<&'a str>,
    /// Verification gate checked when a turn that changed files ends.
    /// Delegates inherit it, so a sub-agent's edits are verified too.
    pub verify: Option<&'a crate::verify::VerifyGate>,
    /// Evidence trail of the run. Delegates write into their parent's.
    pub evidence: Option<&'a crate::evidence::EvidenceLog>,
}

/// Size and modification time of a file at the moment the agent saw it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
}

impl FileStamp {
    fn of(path: &Path) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        Some(Self {
            modified: meta.modified().ok(),
            len: meta.len(),
        })
    }
}

/// Session-wide record of which file versions the agent has seen.
///
/// `read_file`, `write_file` and `edit_file` record the file's stamp; before
/// patching, `edit_file` compares the stamp with the disk. A mismatch means
/// something else (a formatter, a build script, the user) changed the file,
/// so `old_text` may be based on stale content.
#[derive(Debug, Default)]
pub struct FileTracker {
    seen: Mutex<HashMap<PathBuf, FileStamp>>,
}

impl FileTracker {
    /// Records the current on-disk state of `path` (a canonical path).
    pub(crate) fn record(&self, path: &Path) {
        if let (Some(stamp), Ok(mut seen)) = (FileStamp::of(path), self.seen.lock()) {
            seen.insert(path.to_path_buf(), stamp);
        }
    }

    /// True when `path` was seen before and has changed on disk since.
    pub(crate) fn is_stale(&self, path: &Path) -> bool {
        let Ok(seen) = self.seen.lock() else {
            return false;
        };
        match seen.get(path) {
            Some(stamp) => FileStamp::of(path) != Some(*stamp),
            None => false,
        }
    }

    /// Forgets everything (used by `/reset`).
    pub(crate) fn clear(&self) {
        if let Ok(mut seen) = self.seen.lock() {
            seen.clear();
        }
    }
}

/// Environment variables that are always removed from `bash_exec` children.
const SENSITIVE_ENV_VARS: &[&str] = &[
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
    "XAI_API_KEY",
    "TOGETHER_API_KEY",
    "MERGEN_API_KEY",
    "ZEROHERMES_API_KEY",
    "MERGEN_WEB_TOKEN",
];

/// Extra variable names (such as a custom `api_key_env`) registered at runtime.
static EXTRA_SECRET_ENV: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Registers an additional environment variable that must never reach a
/// `bash_exec` child, e.g. the variable named by `api_key_env`.
pub(crate) fn register_secret_env_var(name: &str) {
    let name = name.trim();
    if name.is_empty() {
        return;
    }
    if let Ok(mut extra) = EXTRA_SECRET_ENV.lock() {
        if !extra.iter().any(|n| n == name) {
            extra.push(name.to_string());
        }
    }
}

/// True when an environment variable name looks like a credential.
pub(crate) fn is_sensitive_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if SENSITIVE_ENV_VARS.contains(&upper.as_str()) || upper.ends_with("_API_KEY") {
        return true;
    }
    EXTRA_SECRET_ENV
        .lock()
        .map(|extra| extra.iter().any(|n| n.eq_ignore_ascii_case(name)))
        .unwrap_or(false)
}

/// Removes every credential-like variable from a child process environment.
fn scrub_sensitive_env(cmd: &mut Command) {
    for (key, _) in std::env::vars_os() {
        if let Some(name) = key.to_str() {
            if is_sensitive_env_name(name) {
                cmd.env_remove(&key);
            }
        }
    }
    for name in SENSITIVE_ENV_VARS {
        cmd.env_remove(name);
    }
}

#[derive(Debug, Clone)]
pub struct ToolExecution {
    pub output: String,
    pub is_error: bool,
}

/// The MCP meta-tools. They exist only with `--features mcp`, but the policy
/// check refuses them by name in every build.
pub(crate) const MCP_TOOL_NAMES: &[&str] = &["mcp_list", "mcp_inspect", "mcp_call"];

/// The cron tools. They exist only with `--features cron`, but the policy
/// check refuses them by name in every build.
pub(crate) const CRON_TOOL_NAMES: &[&str] = &["cron_add", "cron_list", "cron_remove"];

/// The tool schema of a session: the built-in tools, then the three MCP
/// meta-tools (with `--features mcp` and at least one configured server),
/// then the three cron tools (with `--features cron`). With neither feature,
/// or no MCP server and no cron, the schema is exactly [`tool_definitions`],
/// so the optional features cost no tokens at all.
pub fn session_tool_definitions(mcp_servers: &[String]) -> Value {
    #[cfg(feature = "mcp")]
    let mcp_tools = if mcp_servers.is_empty() {
        Vec::new()
    } else {
        mcp_tool_definitions()
    };
    #[cfg(not(feature = "mcp"))]
    let mcp_tools: Vec<Value> = {
        let _ = mcp_servers;
        Vec::new()
    };
    #[cfg(feature = "cron")]
    let cron_tools = crate::cron::tool_definitions();
    #[cfg(not(feature = "cron"))]
    let cron_tools: Vec<Value> = Vec::new();

    let mut tools = tool_definitions();
    if let Value::Array(list) = &mut tools {
        list.extend(mcp_tools);
        list.extend(cron_tools);
    }
    tools
}

/// Schemas of `mcp_list`, `mcp_inspect` and `mcp_call`. Server tools are
/// never listed here: the model discovers them on demand.
#[cfg(feature = "mcp")]
fn mcp_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "mcp_list",
                "description": "List the tools of a configured MCP server (or of all servers) as a compact table of name and one-line description. Servers start on first use.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": { "type": "string", "description": "Server name; omit to list every configured server." }
                    }
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "mcp_inspect",
                "description": "Show the input schema of one MCP tool. Call it before mcp_call.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": { "type": "string" },
                        "tool": { "type": "string" }
                    },
                    "required": ["server", "tool"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "mcp_call",
                "description": "Call an MCP tool with arguments matching its input schema. Long output is digested and the full text saved under .mergen/logs/.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": { "type": "string" },
                        "tool": { "type": "string" },
                        "arguments": { "type": "object", "description": "Arguments for the tool (default {})." }
                    },
                    "required": ["server", "tool"]
                }
            }
        }),
    ]
}

/// OpenAI-compatible function tool definitions exposed to the model.
pub fn tool_definitions() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "bash_exec",
                "description": "Execute a bash command. Batch related read-only commands together to minimize round-trips. Long output (> max_output_lines or > 4000 chars) is offloaded to a temp file. Discovery recipes (prefer these over blind `ls`/`cat`): `rg --files -g '<glob>'` to list files, `rg -n '<pattern>'` to search text, `fd '<name>'` for filename search, `git grep -n '<pattern>'` for tracked files only. Always scope with `-g`/`--glob` and pipe to `head` to keep output small.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to run via `bash -c`."
                        },
                        "timeout_secs": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (default 60, max 300)."
                        }
                    },
                    "required": ["command"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a text file, optionally sliced by 1-based inclusive start_line and end_line.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the file to read."
                        },
                        "start_line": {
                            "type": "integer",
                            "description": "Optional 1-based starting line number."
                        },
                        "end_line": {
                            "type": "integer",
                            "description": "Optional 1-based inclusive ending line number."
                        }
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Create or overwrite a file with the given content (creating parent directories if needed).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Destination file path."
                        },
                        "content": {
                            "type": "string",
                            "description": "Full text content to write."
                        }
                    },
                    "required": ["path", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Surgically edit a text file by replacing an exact text block. Prefer this over write_file for small, targeted changes. Fails when old_text is missing or matches more than once (unless replace_all is true).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the file to edit (relative to the active workspace/worktree cwd)."
                        },
                        "old_text": {
                            "type": "string",
                            "description": "Exact existing text block to replace. Must match the file verbatim, including whitespace."
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement text."
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Replace every occurrence of old_text instead of requiring exactly one match (default false)."
                        }
                    },
                    "required": ["path", "old_text", "new_text"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "remember",
                "description": "Store a durable, non-sensitive fact in SQLite FTS5 cold memory for future recall.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "description": "Short topic label (e.g. architecture, deploy, preferences)."
                        },
                        "fact": {
                            "type": "string",
                            "description": "Concise factual note to remember. Never include secrets or tokens."
                        }
                    },
                    "required": ["topic", "fact"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "recall",
                "description": "Search SQLite FTS5 cold memory for previously remembered facts.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search keywords or topic terms."
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of results to return (default 5, max 20)."
                        }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "save_skill",
                "description": "Save a reusable executable bash script to skills/ with a 1-line description. Validated with `bash -n` before acceptance.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Alphanumeric skill name (ASCII letters, digits, _, -)."
                        },
                        "description": {
                            "type": "string",
                            "description": "Concise 1-line description stored in the # header."
                        },
                        "script": {
                            "type": "string",
                            "description": "Bash script body."
                        }
                    },
                    "required": ["name", "description", "script"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_skill",
                "description": "Read the full bash script of an indexed skill from skills/.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Skill name from the 1-line skills/ index."
                        }
                    },
                    "required": ["name"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "load_skill",
                "description": "Load the full body of a SKILL.md playbook listed in the Playbooks Index. Use this before following a playbook's steps.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Playbook name from the Playbooks Index."
                        }
                    },
                    "required": ["name"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "delegate",
                "description": "Delegate one narrow, self-contained subtask to an in-process sub-agent that starts with no conversation history. Use it for focused investigation or a scoped edit so the main context stays small; the sub-agent returns only a short report. The sub-agent can never delegate again. It cannot run shell commands: run builds and tests yourself.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "Self-contained task the sub-agent can finish on its own. State exactly what to look for or change."
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["readonly", "edit"],
                            "description": "readonly (default): the sub-agent may only read files. edit: it may also use edit_file/write_file inside the active workspace."
                        },
                        "max_turns": {
                            "type": "integer",
                            "description": "Maximum agent turns for the sub-agent (default 6, hard cap 12)."
                        },
                        "focus_paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional file or directory hints the sub-agent should inspect first."
                        }
                    },
                    "required": ["task"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "checkpoint_start",
                "description": "Start a crash-safe checkpoint for a multi-step or long-running task (NEVER call for simple 1-turn queries). Writes task_plan.md and progress.md and inserts an in_progress row in state.db. Set use_worktree: true ONLY for multi-file or risky code changes inside a Git repo so edits stay isolated from the user's main working tree. Returns the checkpoint id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "Short task title describing the multi-step goal."
                        },
                        "plan_markdown": {
                            "type": "string",
                            "description": "Markdown checklist/plan saved to task_plan.md."
                        },
                        "use_worktree": {
                            "type": "boolean",
                            "description": "Optional (default false). When true inside a Git repo, creates an isolated git worktree branch (mergen/<slug>-<id>) and switches tool execution cwd to it."
                        }
                    },
                    "required": ["task", "plan_markdown"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "checkpoint_update",
                "description": "Update an existing multi-step task checkpoint in state.db and append a timestamped progress note to .planning/progress.md.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "integer",
                            "description": "Checkpoint ID returned by checkpoint_start."
                        },
                        "status": {
                            "type": "string",
                            "enum": ["in_progress", "completed", "failed"],
                            "description": "Updated checkpoint status."
                        },
                        "step": {
                            "type": "string",
                            "description": "Short label of the current or completed step."
                        },
                        "note": {
                            "type": "string",
                            "description": "Concise progress note appended with a UTC timestamp to .planning/progress.md."
                        }
                    },
                    "required": ["id", "status", "step", "note"]
                }
            }
        }
    ])
}

#[derive(Deserialize)]
struct BashExecArgs {
    command: String,
    timeout_secs: Option<u64>,
}

#[derive(Deserialize)]
struct ReadFileArgs {
    path: String,
    start_line: Option<usize>,
    end_line: Option<usize>,
}

#[derive(Deserialize)]
struct WriteFileArgs {
    path: String,
    content: String,
}

#[derive(Deserialize)]
struct EditFileArgs {
    path: String,
    old_text: String,
    new_text: String,
    #[serde(default)]
    replace_all: bool,
}

#[derive(Deserialize)]
struct RememberArgs {
    topic: String,
    fact: String,
}

#[derive(Deserialize)]
struct RecallArgs {
    query: String,
    limit: Option<usize>,
}

#[derive(Deserialize)]
struct SaveSkillArgs {
    name: String,
    description: String,
    script: String,
}

#[derive(Deserialize)]
struct ReadSkillArgs {
    name: String,
}

#[derive(Deserialize)]
struct LoadSkillArgs {
    name: String,
}

#[derive(Deserialize)]
struct CheckpointStartArgs {
    task: String,
    plan_markdown: String,
    #[serde(default)]
    use_worktree: bool,
}

#[derive(Deserialize)]
struct CheckpointUpdateArgs {
    id: i64,
    status: String,
    step: String,
    note: String,
}

/// Executes a tool by name.
///
/// The call is boxed so the `delegate` sub-agent can call back into this
/// dispatcher without the compiler rejecting the (bounded, depth = 1)
/// recursion.
pub async fn execute_tool(name: &str, args_json: &str, ctx: &mut ToolContext<'_>) -> ToolExecution {
    Box::pin(execute_tool_dispatch(name, args_json, ctx)).await
}

async fn execute_tool_dispatch(
    name: &str,
    args_json: &str,
    ctx: &mut ToolContext<'_>,
) -> ToolExecution {
    let envelope = match dispatch_envelope(name, args_json, ctx).await {
        Ok(envelope) | Err(envelope) => envelope,
    };
    ToolExecution {
        is_error: !envelope.ok,
        output: envelope.render(),
    }
}

/// Parses a tool's JSON arguments.
fn parse_args<T: serde::de::DeserializeOwned>(tool: &str, args_json: &str) -> Result<T, Envelope> {
    serde_json::from_str::<T>(args_json)
        .map_err(|e| Envelope::from_error_message(format!("invalid arguments for {tool}: {e}")))
}

/// Wraps a plain-text tool result in the AXI envelope.
fn plain(result: Result<String, String>) -> Result<Envelope, Envelope> {
    result.map(Envelope::ok).map_err(Envelope::from)
}

/// Runs a tool and returns its AXI envelope (`Err` for a failed call).
async fn dispatch_envelope(
    name: &str,
    args_json: &str,
    ctx: &mut ToolContext<'_>,
) -> Result<Envelope, Envelope> {
    if let Err(reason) = check_tool_policy(name, ctx) {
        return Err(Envelope::from_error_message(reason).field("tool", name));
    }
    // A running cron job may list jobs but not add or remove them: a job
    // that schedules itself would turn into an endless, billed chain.
    if let Some(job) = ctx.cron_job {
        if name == "cron_add" || name == "cron_remove" {
            return Err(Envelope::error(
                "cron_nested_forbidden",
                format!("a running cron job cannot call `{name}`"),
            )
            .field("tool", name)
            .field("job", job)
            .with_next("finish this run with a summary; schedule jobs from a normal session"));
        }
    }

    match name {
        "bash_exec" => run_bash_exec(parse_args(name, args_json)?, ctx).await,
        "read_file" => run_read_file(parse_args(name, args_json)?, ctx).await,
        "write_file" => run_write_file(parse_args(name, args_json)?, ctx).await,
        "edit_file" => run_edit_file(parse_args(name, args_json)?, ctx).await,
        "remember" => {
            let args: RememberArgs = parse_args(name, args_json)?;
            plain(ctx.memory.remember(&args.topic, &args.fact))
        }
        "recall" => run_recall(parse_args(name, args_json)?, ctx),
        "save_skill" => {
            let args: SaveSkillArgs = parse_args(name, args_json)?;
            plain(skills::save_skill(
                ctx.skills_dir,
                &args.name,
                &args.description,
                &args.script,
            ))
        }
        "read_skill" => run_read_skill(parse_args(name, args_json)?, ctx),
        "load_skill" => run_load_skill(parse_args(name, args_json)?, ctx),
        "delegate" => plain(run_delegate(parse_args(name, args_json)?, ctx).await),
        "checkpoint_start" => plain(run_checkpoint_start(parse_args(name, args_json)?, ctx).await),
        "checkpoint_update" => {
            plain(run_checkpoint_update(parse_args(name, args_json)?, ctx).await)
        }
        #[cfg(feature = "mcp")]
        "mcp_list" => run_mcp_list(parse_args(name, args_json)?, ctx).await,
        #[cfg(feature = "mcp")]
        "mcp_inspect" => run_mcp_inspect(parse_args(name, args_json)?, ctx).await,
        #[cfg(feature = "mcp")]
        "mcp_call" => run_mcp_call(parse_args(name, args_json)?, ctx).await,
        #[cfg(feature = "cron")]
        "cron_add" => crate::cron::run_cron_add(parse_args(name, args_json)?, ctx),
        #[cfg(feature = "cron")]
        "cron_list" => crate::cron::run_cron_list(ctx),
        #[cfg(feature = "cron")]
        "cron_remove" => crate::cron::run_cron_remove(parse_args(name, args_json)?, ctx),
        other => Err(Envelope::from_error_message(format!(
            "unknown tool `{other}`"
        ))),
    }
}

/// Enforces the tool allow-list and the delegate depth limit of a context.
fn check_tool_policy(name: &str, ctx: &ToolContext<'_>) -> Result<(), String> {
    if let Some(allowed) = ctx.allowed_tools {
        if !allowed.contains(&name) {
            return Err(format!(
                "tool `{name}` is not permitted in this context (allowed: {})",
                allowed.join(", ")
            ));
        }
    }
    if MCP_TOOL_NAMES.contains(&name) && ctx.mcp.is_none() {
        return Err(format!(
            "tool `{name}` is not permitted in this context: MCP servers are only reachable from the main agent"
        ));
    }
    if CRON_TOOL_NAMES.contains(&name) && ctx.cron.is_none() {
        return Err(format!(
            "tool `{name}` is not permitted in this context: cron jobs are only managed from the main agent"
        ));
    }
    if name == "delegate" && ctx.depth >= delegate::MAX_DELEGATE_DEPTH {
        return Err(format!(
            "tool `delegate` is not permitted at depth {}: a sub-agent cannot spawn another sub-agent",
            ctx.depth
        ));
    }
    Ok(())
}

/// Runtime safety guard that blocks obvious destructive shell commands before spawning bash.
pub fn check_safety_guard(command: &str) -> Result<(), String> {
    let normalized = collapse_whitespace(&command.to_lowercase());

    // Direct substring patterns that are unconditionally destructive.
    let direct_blocks: &[(&str, &str)] = &[
        ("mkfs", "filesystem formatting (`mkfs`) is blocked"),
        ("dd if=", "raw disk/stream overwrite (`dd if=`) is blocked"),
        ("wipefs", "disk signature wiping (`wipefs`) is blocked"),
        (":(){", "fork bomb syntax is blocked"),
        ("(){ :|:&", "fork bomb syntax is blocked"),
        (
            ">/dev/sd",
            "direct write to block device `/dev/sd*` is blocked",
        ),
        (
            "> /dev/sd",
            "direct write to block device `/dev/sd*` is blocked",
        ),
        (
            ">/dev/nvme",
            "direct write to block device `/dev/nvme*` is blocked",
        ),
        (
            "> /dev/nvme",
            "direct write to block device `/dev/nvme*` is blocked",
        ),
        (
            ">/dev/hd",
            "direct write to block device `/dev/hd*` is blocked",
        ),
        (
            "> /dev/hd",
            "direct write to block device `/dev/hd*` is blocked",
        ),
        (
            ">/dev/vd",
            "direct write to block device `/dev/vd*` is blocked",
        ),
        (
            "> /dev/vd",
            "direct write to block device `/dev/vd*` is blocked",
        ),
        ("shred /dev/", "shredding raw block devices is blocked"),
        ("chmod -r 777 /", "recursive `chmod 777 /` is blocked"),
    ];

    for (pattern, reason) in direct_blocks {
        if normalized.contains(pattern) {
            return Err(format!("blocked by runtime safety guard: {reason}"));
        }
    }

    // Inspect each shell command segment separately for destructive `rm` and power commands.
    for segment in split_shell_segments(&normalized) {
        let mut tokens: Vec<&str> = segment.split_whitespace().collect();
        while let Some(first) = tokens.first() {
            if matches!(*first, "sudo" | "env" | "command" | "nohup") || first.contains('=') {
                tokens.remove(0);
            } else {
                break;
            }
        }
        let Some(&cmd) = tokens.first() else {
            continue;
        };

        if matches!(cmd, "shutdown" | "reboot" | "poweroff" | "halt") {
            return Err(format!(
                "blocked by runtime safety guard: system power command `{cmd}` is not allowed"
            ));
        }
        if cmd == "init" && matches!(tokens.get(1).copied(), Some("0" | "6")) {
            return Err(
                "blocked by runtime safety guard: system runlevel change (`init 0/6`) is not allowed"
                    .to_string(),
            );
        }

        if cmd == "rm" && is_destructive_rm(&tokens[1..]) {
            return Err(
                "blocked by runtime safety guard: destructive recursive `rm` on root/home/current directory is not allowed"
                    .to_string(),
            );
        }
    }

    Ok(())
}

fn is_destructive_rm(args: &[&str]) -> bool {
    let mut recursive = false;
    let mut force = false;
    let mut no_preserve_root = false;
    let mut targets: Vec<&str> = Vec::new();
    let mut after_double_dash = false;

    for &arg in args {
        if !after_double_dash && arg == "--" {
            after_double_dash = true;
            continue;
        }
        if !after_double_dash && arg.starts_with("--") {
            match arg {
                "--recursive" => recursive = true,
                "--force" => force = true,
                "--no-preserve-root" => no_preserve_root = true,
                _ => {}
            }
            continue;
        }
        if !after_double_dash && arg.starts_with('-') && arg.len() > 1 {
            for ch in arg[1..].chars() {
                if ch == 'r' {
                    recursive = true;
                } else if ch == 'f' {
                    force = true;
                }
            }
            continue;
        }
        targets.push(arg);
    }

    if no_preserve_root {
        return true;
    }
    if !(recursive && force) {
        return false;
    }

    for target in targets {
        let cleaned = target.trim_matches(|c| c == '"' || c == '\'');
        if matches!(
            cleaned,
            "/" | "/*"
                | "~"
                | "~/"
                | "~/*"
                | "$home"
                | "$home/"
                | "$home/*"
                | "${home}"
                | "."
                | "./"
                | ".."
                | "../"
        ) {
            return true;
        }
    }

    false
}

fn split_shell_segments(cmd: &str) -> Vec<&str> {
    cmd.split([';', '|', '&', '\n']).collect()
}

fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

async fn run_bash_exec(args: BashExecArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    check_safety_guard(&args.command)?;

    let timeout_secs = args
        .timeout_secs
        .unwrap_or(DEFAULT_BASH_TIMEOUT_SECS)
        .clamp(1, MAX_BASH_TIMEOUT_SECS);

    let output = match run_shell(&args.command, ctx.cwd.as_path(), timeout_secs).await {
        Ok(output) => output,
        Err(ShellError::Spawn(err)) => return Err(Envelope::from_error_message(err)),
        Err(ShellError::Timeout(elapsed)) => {
            return Err(Envelope::error(
                "timeout",
                format!("command timed out after {timeout_secs}s"),
            )
            .field("dur", format_duration(elapsed))
            .with_next("narrow the command or raise `timeout_secs`"));
        }
    };
    let duration = output.duration;

    let mut combined = output.stdout.clone();
    if !output.stderr.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&output.stderr);
    }

    let exit = output
        .code
        .map(|c| c.to_string())
        .unwrap_or_else(|| "signal".to_string());
    let total_lines = combined.lines().count();
    let mut envelope = Envelope::ok("")
        .field("exit", exit)
        .field("dur", format_duration(duration))
        .field("lines", total_lines);
    envelope.ok = output.success;

    if combined.trim().is_empty() {
        envelope.body = "(no output)".to_string();
    } else if total_lines <= ctx.max_output_lines
        && combined.chars().count() <= ctx.max_output_chars
    {
        envelope.body = combined;
    } else {
        // Long build/test output: keep the error blocks and the summary,
        // and save the full log for targeted reads.
        envelope = attach_digest(envelope, ctx, "bash", &combined);
    }

    if envelope.ok {
        Ok(envelope)
    } else {
        Err(envelope)
    }
}

/// Output of a shell command.
pub(crate) struct ShellOutput {
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    /// `None` when the process was killed by a signal.
    pub(crate) code: Option<i32>,
    pub(crate) success: bool,
    pub(crate) duration: Duration,
}

pub(crate) enum ShellError {
    Spawn(String),
    Timeout(Duration),
}

/// Runs `bash -c <command>` in `cwd` with the secret-scrubbed environment
/// and a hard timeout. Shared by `bash_exec` and the verification gate.
pub(crate) async fn run_shell(
    command: &str,
    cwd: &Path,
    timeout_secs: u64,
) -> Result<ShellOutput, ShellError> {
    let mut child = Command::new("bash");
    child
        .arg("-c")
        .arg(command)
        .current_dir(cwd)
        .kill_on_drop(true);
    // API keys and the web token must never reach a shell.
    scrub_sensitive_env(&mut child);

    let started = Instant::now();
    let output = match tokio::time::timeout(Duration::from_secs(timeout_secs), child.output()).await
    {
        Ok(result) => {
            result.map_err(|e| ShellError::Spawn(format!("failed to spawn bash: {e}")))?
        }
        Err(_) => return Err(ShellError::Timeout(started.elapsed())),
    };
    Ok(ShellOutput {
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        code: output.status.code(),
        success: output.status.success(),
        duration: started.elapsed(),
    })
}

/// `0.3s`, `4.2s`, `75.0s`.
/// Puts the digest of a long output into the envelope body and saves the
/// full text under `.mergen/logs/<kind>-…`, with a `next:` hint pointing at
/// the most relevant line range. Shared by `bash_exec` and `mcp_call`.
fn attach_digest(
    mut envelope: Envelope,
    ctx: &ToolContext<'_>,
    kind: &str,
    text: &str,
) -> Envelope {
    let digest = axi::digest_log(text, ctx.max_output_lines);
    envelope.body = digest.body;
    envelope = envelope.field("clipped", true);
    match save_log(ctx, kind, text) {
        Ok(log) => envelope.field("log", &log).with_next(format!(
            "read_file path={log} start_line={} end_line={} only if the excerpt above is not enough",
            digest.focus.0, digest.focus.1
        )),
        Err(err) => {
            envelope
                .body
                .push_str(&format!("\n(full log could not be saved: {err})"));
            envelope
        }
    }
}

fn format_duration(duration: Duration) -> String {
    format!("{:.1}s", duration.as_secs_f64())
}

/// Saves `content` under `<workspace>/.mergen/logs/` and returns the path as
/// the model should pass it to `read_file` (relative to the cwd when
/// possible). Falls back to the temp dir if the workspace is not writable.
pub(crate) fn save_log(ctx: &ToolContext<'_>, kind: &str, content: &str) -> Result<String, String> {
    let dir = ctx.workspace_root.join(LOG_DIR);
    let path = match write_log_file(&dir, kind, content) {
        Ok(path) => path,
        Err(_) => offload_to_temp_file(content)?,
    };
    Ok(match path.strip_prefix(ctx.cwd.as_path()) {
        Ok(relative) => relative.display().to_string(),
        Err(_) => path.display().to_string(),
    })
}

pub(crate) fn write_log_file(dir: &Path, kind: &str, content: &str) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    // Keep the logs out of `git status`: `.mergen/.gitignore` ignores the
    // whole directory, itself included.
    if let Some(mergen_dir) = dir.parent() {
        let ignore = mergen_dir.join(".gitignore");
        if !ignore.exists() {
            let _ = std::fs::write(&ignore, "*\n");
        }
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let seq = LOG_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!(
        "{kind}-{ts:010}-{}-{seq:06}.log",
        std::process::id()
    ));
    std::fs::write(&path, content)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    prune_logs(dir);
    Ok(path)
}

/// Deletes the oldest logs beyond [`MAX_LOG_FILES`] (names sort by time).
fn prune_logs(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut logs: Vec<(String, PathBuf)> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("log"))
        .filter_map(|p| {
            let name = p.file_name()?.to_str()?.to_string();
            // Order by the trailing `<ts>-<pid>-<seq>` segments, whatever
            // the prefix (`bash`, `edit`, `mcp-<server>-<tool>`).
            let mut parts = name.rsplitn(4, '-');
            let (seq, pid, ts) = (parts.next()?, parts.next()?, parts.next()?);
            Some((format!("{ts}-{pid}-{seq}"), p))
        })
        .collect();
    if logs.len() <= MAX_LOG_FILES {
        return;
    }
    logs.sort();
    let excess = logs.len() - MAX_LOG_FILES;
    for (_, path) in logs.into_iter().take(excess) {
        let _ = std::fs::remove_file(path);
    }
}

/// Keeps the first lines of `text` that fit the budget; the full text goes to
/// a log file. Returns the body and, when clipped, the log path.
fn clip_to_log(
    ctx: &ToolContext<'_>,
    kind: &str,
    text: &str,
    max_lines: usize,
    max_chars: usize,
) -> (String, Option<String>) {
    if text.lines().count() <= max_lines && text.chars().count() <= max_chars {
        return (text.to_string(), None);
    }
    let mut kept = String::new();
    let mut shown = 0usize;
    for line in text.lines() {
        let line = clip_line(line, MAX_PREVIEW_LINE_CHARS);
        if shown >= max_lines || kept.chars().count() + line.chars().count() > max_chars {
            break;
        }
        kept.push_str(&line);
        kept.push('\n');
        shown += 1;
    }
    let total = text.lines().count();
    kept.push_str(&format!("  ... {} more lines clipped ...", total - shown));
    match save_log(ctx, kind, text) {
        Ok(log) => (kept, Some(log)),
        Err(err) => (
            format!("{kept}\n(full text could not be saved: {err})"),
            None,
        ),
    }
}

fn offload_to_temp_file(content: &str) -> Result<std::path::PathBuf, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let seq = OFFLOAD_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "mergen_out_{}_{}_{}.log",
        std::process::id(),
        ts,
        seq
    ));
    std::fs::write(&path, content).map_err(|e| {
        format!(
            "failed to write offloaded output to {}: {e}",
            path.display()
        )
    })?;
    Ok(path)
}

fn clip_line(line: &str, max_chars: usize) -> String {
    if line.chars().count() <= max_chars {
        return line.to_string();
    }
    let mut out: String = line.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

fn resolve_path(cwd: &Path, raw: &str) -> PathBuf {
    let path = Path::new(raw);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        cwd.join(path)
    }
}

/// The canonical directories file tools may touch: the workspace root and the
/// active cwd (which differs from the root only inside a `mergen/` worktree).
fn confinement_roots(ctx: &ToolContext<'_>) -> Result<Vec<PathBuf>, String> {
    let mut roots = Vec::with_capacity(2);
    for dir in [ctx.workspace_root, ctx.cwd.as_path()] {
        let canonical = std::fs::canonicalize(dir)
            .map_err(|e| format!("failed to resolve workspace root {}: {e}", dir.display()))?;
        if !roots.contains(&canonical) {
            roots.push(canonical);
        }
    }
    Ok(roots)
}

fn is_within_roots(path: &Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| path.starts_with(root))
}

fn outside_workspace_error(raw: &str, roots: &[PathBuf]) -> String {
    let listed = roots
        .iter()
        .map(|r| r.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("`{raw}` resolves outside the active workspace ({listed}); access denied")
}

/// True for a clipped-output file written by [`offload_to_temp_file`], which
/// the model is told to inspect and may therefore read outside the workspace.
fn is_offloaded_output_file(canonical: &Path) -> bool {
    let Ok(temp) = std::fs::canonicalize(std::env::temp_dir()) else {
        return false;
    };
    let name = canonical
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    canonical.parent() == Some(temp.as_path())
        && name.starts_with("mergen_out_")
        && name.ends_with(".log")
}

/// Resolves an existing path and requires it to stay inside the workspace.
///
/// The path is canonicalized first, so `../`, absolute paths and symlinks are
/// all judged by where they really point.
fn resolve_existing_in_workspace(ctx: &ToolContext<'_>, raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("`path` must not be empty".to_string());
    }
    let roots = confinement_roots(ctx)?;
    let canonical = std::fs::canonicalize(resolve_path(ctx.cwd, trimmed))
        .map_err(|e| format!("failed to resolve `{raw}`: {e}"))?;
    if !is_within_roots(&canonical, &roots) {
        return Err(outside_workspace_error(raw, &roots));
    }
    Ok(canonical)
}

/// Resolves a path that may not exist yet (for `write_file`).
///
/// The deepest existing ancestor is canonicalized and must lie inside the
/// workspace; the remaining components must be plain names (no `..`), so the
/// directories created later cannot leave it either. An existing target that
/// is a symlink is judged by where it points.
fn resolve_new_in_workspace(ctx: &ToolContext<'_>, raw: &str) -> Result<PathBuf, String> {
    use std::path::Component;

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("`path` must not be empty".to_string());
    }
    let roots = confinement_roots(ctx)?;
    let requested = resolve_path(ctx.cwd, trimmed);

    let mut ancestor = requested.as_path();
    let mut pending: Vec<&std::ffi::OsStr> = Vec::new();
    let canonical_ancestor = loop {
        if ancestor.symlink_metadata().is_ok() {
            break std::fs::canonicalize(ancestor)
                .map_err(|e| format!("failed to resolve `{raw}`: {e}"))?;
        }
        let Some(name) = ancestor.file_name() else {
            return Err(format!("`{raw}` has no existing parent directory"));
        };
        if !matches!(
            Path::new(name).components().next(),
            Some(Component::Normal(_))
        ) {
            return Err(outside_workspace_error(raw, &roots));
        }
        pending.push(name);
        ancestor = ancestor
            .parent()
            .ok_or_else(|| format!("`{raw}` has no existing parent directory"))?;
    };

    // `..` inside the not-yet-existing tail would let `create_dir_all` climb
    // back out of the workspace.
    if requested
        .components()
        .any(|c| matches!(c, Component::ParentDir))
        && !pending.is_empty()
    {
        return Err(outside_workspace_error(raw, &roots));
    }

    let mut target = canonical_ancestor;
    for name in pending.iter().rev() {
        target.push(name);
    }

    if !is_within_roots(&target, &roots) {
        return Err(outside_workspace_error(raw, &roots));
    }
    if target.is_dir() {
        return Err(format!("`{raw}` is a directory"));
    }
    Ok(target)
}

async fn run_read_file(args: ReadFileArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let path_label = args.path.trim().to_string();
    let resolved = match resolve_existing_in_workspace(ctx, &args.path) {
        Ok(path) => path,
        Err(err) => {
            // Clipped tool output may live in the temp dir (when the
            // workspace is not writable); reading it back is part of the
            // offload contract and exposes nothing new.
            let candidate = std::fs::canonicalize(resolve_path(ctx.cwd, args.path.trim()))
                .ok()
                .filter(|p| is_offloaded_output_file(p));
            candidate.ok_or_else(|| Envelope::from(err).field("path", &path_label))?
        }
    };
    let content = tokio::fs::read_to_string(&resolved)
        .await
        .map_err(|e| format!("failed to read `{}`: {e}", args.path))?;
    if let Some(tracker) = ctx.file_tracker {
        tracker.record(&resolved);
    }

    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    if total == 0 {
        return Ok(Envelope::ok(format!("{path_label} (empty file)"))
            .field("path", &path_label)
            .field("lines", "0/0"));
    }

    let start = args.start_line.unwrap_or(1).max(1);
    let end = args.end_line.unwrap_or(total).min(total);
    if start > total || start > end {
        return Err(Envelope::error(
            "invalid_range",
            format!("invalid line range {start}..={end} for `{path_label}` ({total} lines)"),
        )
        .field("path", &path_label)
        .with_next(format!(
            "call read_file path={path_label} start_line=1 end_line={}",
            total.min(200)
        )));
    }

    // Large ranges are cut to a window; the file itself is the full copy,
    // so nothing is offloaded and the hint names the next window.
    let line_budget = ctx.max_output_lines.saturating_mul(5).max(120);
    let char_budget = ctx.max_output_chars.saturating_mul(3).max(12_000);
    let mut body = String::new();
    let mut shown_end = start - 1;
    for (idx, line) in lines[start - 1..end].iter().enumerate() {
        let numbered = format!("{}: {line}", start + idx);
        let over_lines = idx >= line_budget;
        let over_chars = body.chars().count() + numbered.chars().count() > char_budget;
        if idx > 0 && (over_lines || over_chars) {
            break;
        }
        if idx > 0 {
            body.push('\n');
        }
        body.push_str(&numbered);
        shown_end = start + idx;
    }

    let mut envelope = Envelope::ok(body)
        .field("path", &path_label)
        .field("lines", format!("{start}-{shown_end}/{total}"));
    if shown_end < end {
        let window = shown_end - start + 1;
        envelope = envelope.field("clipped", true).with_next(format!(
            "call read_file path={path_label} start_line={} end_line={}",
            shown_end + 1,
            (shown_end + window).min(end)
        ));
    }
    Ok(envelope)
}

async fn run_write_file(args: WriteFileArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let path_label = args.path.trim().to_string();
    let path = resolve_new_in_workspace(ctx, &args.path)
        .map_err(|e| Envelope::from(e).field("path", &path_label))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            tokio::fs::create_dir_all(parent).await.map_err(|e| {
                format!("failed to create parent directory for `{}`: {e}", args.path)
            })?;
        }
    }

    tokio::fs::write(&path, &args.content)
        .await
        .map_err(|e| format!("failed to write `{}`: {e}", args.path))?;
    if let Some(tracker) = ctx.file_tracker {
        tracker.record(&path);
    }

    let bytes = args.content.len();
    let lines = args.content.lines().count();
    Ok(Envelope::ok(format!(
        "Wrote {bytes} bytes ({lines} lines) to `{path_label}`."
    ))
    .field("path", &path_label)
    .field("bytes", bytes)
    .field("lines", lines))
}

/// Runs an in-process `delegate` sub-agent.
///
/// The delegate shares this process and event loop but has its own message
/// history, its own reduced tool set and its own short system prompt. It runs
/// through the same turn core as the main agent, so both share the loop
/// breaker and the cancellation handling.
async fn run_delegate(args: DelegateArgs, ctx: &mut ToolContext<'_>) -> Result<String, String> {
    let req = delegate::DelegateRequest::from_args(args)?;

    let Some(schema) = ctx.full_tool_schema else {
        return Err("delegate is not available in this context".to_string());
    };
    let Some(backend) = ctx.delegate_backend else {
        return Err("delegate is not available in this context".to_string());
    };

    let allowed = req.mode.allowed_tools();
    let filtered_schema = delegate::filter_tool_schema(schema, allowed);

    // The delegate starts with no conversation history: only its own short
    // fixed system prompt.
    let mut messages = vec![crate::system_chat_message(
        delegate::build_delegate_system_prompt(&req),
    )];

    let mut sink = delegate::DelegateUsage::default();
    let mut observer = crate::DelegateObserver::default();

    // The delegate gets its own stable identity so OpenRouter keeps all of its
    // turns on one provider and the sub-agent's own prefix stays cacheable.
    let delegate_session_id = crate::make_session_id(&format!(
        "delegate|{}|{}",
        std::process::id(),
        ctx.cwd.display()
    ));

    let opts = crate::TurnOptions {
        tools_schema: &filtered_schema,
        user_input: &delegate::build_delegate_task_message(&req),
        max_iterations: req.max_turns as usize,
        session_id: Some(&delegate_session_id),
        gauge: None,
    };

    // The sub-agent never sees the parent's context. It gets its own copy of
    // the cwd (so it cannot move the parent, e.g. into a worktree), no
    // delegate backend or schema (so it cannot spawn a sub-agent), no MCP
    // servers, and an allow-list the dispatcher enforces on every call.
    let mut child_cwd = ctx.cwd.clone();
    let mut child_ctx = ToolContext {
        memory: ctx.memory,
        skills_dir: ctx.skills_dir,
        planning_dir: ctx.planning_dir,
        cwd: &mut child_cwd,
        max_output_lines: ctx.max_output_lines,
        max_output_chars: ctx.max_output_chars,
        workspace_root: ctx.workspace_root,
        home_dir: ctx.home_dir,
        full_tool_schema: None,
        delegate_backend: None,
        delegate_usage: None,
        allowed_tools: Some(allowed),
        depth: ctx.depth.saturating_add(1),
        file_tracker: ctx.file_tracker,
        mcp: None,
        cron: None,
        cron_job: None,
        verify: ctx.verify,
        evidence: ctx.evidence,
    };

    let result = crate::run_turn_core(
        backend.as_ref(),
        &mut messages,
        &mut child_ctx,
        &opts,
        &mut None,
        &mut observer,
    )
    .await;

    let turn = match result {
        Ok(turn) => turn,
        Err(err) => return Err(format!("delegate failed: {err}")),
    };

    sink.prompt_tokens = turn.telemetry.prompt_tokens;
    sink.cached_tokens = turn.telemetry.cached_tokens;
    sink.completion_tokens = turn.telemetry.completion_tokens;
    sink.turns = turn.telemetry.llm_turns;
    sink.reported_cost_usd = turn.telemetry.reported_cost_usd;
    sink.reported_cost_calls = turn.telemetry.reported_cost_calls;

    if let Some(target) = ctx.delegate_usage.as_deref_mut() {
        target.merge(&sink);
    }

    Ok(delegate::format_delegate_result(
        &req,
        &turn.final_text,
        &observer.changed_files,
        sink.turns as u32,
    ))
}

/// Extracts the affected path from a delegate's file-modifying tool call.
pub(crate) fn changed_file_from_call(tool_name: &str, args_json: &str) -> Option<String> {
    if tool_name != "edit_file" && tool_name != "write_file" {
        return None;
    }
    let value: Value = serde_json::from_str(args_json).ok()?;
    value
        .get("path")
        .and_then(|p| p.as_str())
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
}

/// Resolves an `edit_file` target: an existing regular file inside the workspace.
fn resolve_edit_target(ctx: &ToolContext<'_>, raw: &str) -> Result<PathBuf, String> {
    let canonical = resolve_existing_in_workspace(ctx, raw)?;
    if !canonical.is_file() {
        return Err(format!("`{}` is not a regular file", raw));
    }
    Ok(canonical)
}

/// Writes `content` to `path` atomically: a sibling temp file is written first and
/// then renamed over the target so readers never observe a half-written file.
async fn atomic_write(path: &Path, content: &str) -> Result<(), String> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let seq = EDIT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(
        ".{file_name}.mergen_edit_{}_{seq}.tmp",
        std::process::id()
    ));

    if let Err(e) = tokio::fs::write(&tmp_path, content).await {
        return Err(format!(
            "failed to stage edit for `{}`: {e}",
            path.display()
        ));
    }

    if let Ok(meta) = tokio::fs::metadata(path).await {
        let _ = tokio::fs::set_permissions(&tmp_path, meta.permissions()).await;
    }

    if let Err(e) = tokio::fs::rename(&tmp_path, path).await {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(format!("failed to apply edit to `{}`: {e}", path.display()));
    }

    Ok(())
}

/// Renders a compact `-`/`+` diff summary of the replaced block.
fn render_edit_diff(old_text: &str, new_text: &str) -> String {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut out = String::new();
    for line in old_lines.iter().take(MAX_DIFF_PREVIEW_LINES) {
        out.push_str("- ");
        out.push_str(line);
        out.push('\n');
    }
    if old_lines.len() > MAX_DIFF_PREVIEW_LINES {
        out.push_str(&format!(
            "- ... ({} more removed lines)\n",
            old_lines.len() - MAX_DIFF_PREVIEW_LINES
        ));
    }
    for line in new_lines.iter().take(MAX_DIFF_PREVIEW_LINES) {
        out.push_str("+ ");
        out.push_str(line);
        out.push('\n');
    }
    if new_lines.len() > MAX_DIFF_PREVIEW_LINES {
        out.push_str(&format!(
            "+ ... ({} more added lines)\n",
            new_lines.len() - MAX_DIFF_PREVIEW_LINES
        ));
    }

    out.trim_end().to_string()
}

/// Returns the 1-based line number of byte `offset` in `content`.
///
/// Works on raw bytes, so an offset that falls inside a multi-byte UTF-8
/// character (`ğ`, `ş`, an emoji) can never panic; `\n` is a single byte that
/// never appears inside a multi-byte sequence, so the count stays exact.
fn line_number_at(content: &str, offset: usize) -> usize {
    let bytes = content.as_bytes();
    let end = offset.min(bytes.len());
    bytes[..end].iter().filter(|&&b| b == b'\n').count() + 1
}

async fn run_edit_file(args: EditFileArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let path_label = args.path.trim().to_string();
    if args.old_text.is_empty() {
        return Err(Envelope::from("`old_text` must not be empty".to_string()));
    }
    if args.old_text == args.new_text {
        return Err(Envelope::from(
            "`old_text` and `new_text` are identical; nothing to change".to_string(),
        ));
    }

    let path = resolve_edit_target(ctx, &args.path)
        .map_err(|e| Envelope::from(e).field("path", &path_label))?;

    // Self-healing guard: if the file changed on disk since the agent last
    // read or wrote it, `old_text` may come from stale content.
    if ctx.file_tracker.is_some_and(|t| t.is_stale(&path)) {
        return Err(Envelope::error(
            "stale_file",
            format!(
                "`{path_label}` changed on disk since it was last read; the edit was not applied"
            ),
        )
        .field("path", &path_label)
        .with_next(format!("call read_file path={path_label}")));
    }

    let content = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| format!("failed to read `{}` as UTF-8 text: {e}", args.path))?;

    let matches: Vec<(usize, usize)> = content
        .match_indices(args.old_text.as_str())
        .map(|(start, matched)| (start, start + matched.len()))
        .collect();

    if matches.is_empty() {
        return Err(Envelope::error(
            "no_match",
            format!("`old_text` was not found in `{path_label}`; the file was left unchanged"),
        )
        .field("path", &path_label)
        .with_next(format!(
            "call read_file path={path_label} and copy `old_text` exactly"
        )));
    }

    if !args.replace_all && matches.len() > 1 {
        return Err(Envelope::error(
            "ambiguous_match",
            format!(
                "`old_text` matched {} times in `{path_label}`; include more surrounding context to target a single occurrence, or set `replace_all` to true. The file was left unchanged.",
                matches.len()
            ),
        )
        .field("path", &path_label)
        .field("count", matches.len())
        .with_next("add surrounding context to `old_text` or set `replace_all` to true"));
    }

    let mut updated = String::with_capacity(content.len() + args.new_text.len());
    let mut cursor = 0usize;
    for (start, end) in &matches {
        updated.push_str(&content[cursor..*start]);
        updated.push_str(&args.new_text);
        cursor = *end;
    }
    updated.push_str(&content[cursor..]);

    atomic_write(&path, &updated).await?;
    if let Some(tracker) = ctx.file_tracker {
        tracker.record(&path);
    }

    let first_start = matches[0].0;
    let last_end = matches.last().expect("at least one match").1;
    let start_line = line_number_at(&content, first_start);
    let end_line = line_number_at(&content, last_end.saturating_sub(1));
    let new_end_line = start_line + args.new_text.lines().count().saturating_sub(1);

    let occurrence_note = if matches.len() == 1 {
        "1 occurrence".to_string()
    } else {
        format!("{} occurrences", matches.len())
    };

    let diff = render_edit_diff(&args.old_text, &args.new_text);
    let rendered = format!(
        "Edited `{}` — lines {start_line}..={end_line} replaced with lines {start_line}..={new_end_line} ({occurrence_note}).\n\
         --- diff ---\n{diff}",
        args.path
    );

    let (body, log) = clip_to_log(
        ctx,
        "edit",
        &rendered,
        ctx.max_output_lines,
        ctx.max_output_chars,
    );
    let mut envelope = Envelope::ok(body)
        .field("path", &path_label)
        .field("lines", format!("{start_line}-{end_line}"))
        .field("replaced", matches.len());
    if let Some(log) = log {
        envelope = envelope
            .field("clipped", true)
            .with_next(format!("read_file path={log} to see the full diff"));
    }
    Ok(envelope)
}

fn run_recall(args: RecallArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let limit = args.limit.unwrap_or(5).clamp(1, 20);
    let (hits, total) = ctx.memory.recall_with_total(&args.query, limit)?;
    if hits.is_empty() {
        return Ok(
            Envelope::ok(format!("No memories matched `{}`.", args.query)).field("count", "0/0"),
        );
    }

    let shown = hits.len();
    let rows: Vec<Vec<String>> = hits
        .into_iter()
        .map(|m| vec![m.created_at, m.topic, m.fact])
        .collect();
    let mut envelope = Envelope::ok(axi::toon_table(
        "memories",
        &["created_at", "topic", "fact"],
        &rows,
    ))
    .field("count", format!("{shown}/{total}"));
    if shown < total {
        envelope = envelope.with_next(format!(
            "narrow the query or raise `limit` (max 20) to see the other {} match(es)",
            total - shown
        ));
    }
    Ok(envelope)
}

fn run_read_skill(args: ReadSkillArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let content = match skills::read_skill(ctx.skills_dir, &args.name) {
        Ok(content) => content,
        Err(err) if err.contains("not found") => {
            let rows: Vec<Vec<String>> = skills::list_skills(ctx.skills_dir)
                .unwrap_or_default()
                .into_iter()
                .map(|s| vec![s.name, s.description])
                .collect();
            let mut envelope = Envelope::error("not_found", err);
            envelope.body.push('\n');
            envelope
                .body
                .push_str(&axi::toon_table("skills", &["name", "description"], &rows));
            return Err(envelope
                .field("count", rows.len())
                .with_next("call read_skill with one of the names listed above"));
        }
        Err(err) => return Err(Envelope::from(err)),
    };
    let canonical = skills::sanitize_skill_name(&args.name)?;
    ctx.memory.record_skill_usage(&canonical)?;
    Ok(Envelope::ok(content).field("skill", canonical))
}

/// Loads the full body of a `SKILL.md` playbook (project-local first, then user-global).
fn run_load_skill(args: LoadSkillArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let Some(playbook) = playbooks::find_playbook(ctx.workspace_root, ctx.home_dir, &args.name)?
    else {
        let rows: Vec<Vec<String>> =
            playbooks::discover_playbooks(ctx.workspace_root, ctx.home_dir)
                .unwrap_or_default()
                .into_iter()
                .map(|p| vec![p.name, p.scope.label().to_string(), p.description])
                .collect();
        let mut envelope = Envelope::error(
            "not_found",
            format!(
                "playbook `{}` not found in {} or {}",
                args.name.trim(),
                playbooks::PROJECT_PLAYBOOK_DIR,
                playbooks::USER_PLAYBOOK_DIR
            ),
        );
        envelope.body.push('\n');
        envelope.body.push_str(&axi::toon_table(
            "playbooks",
            &["name", "scope", "description"],
            &rows,
        ));
        return Err(envelope
            .field("count", rows.len())
            .with_next("call load_skill with one of the names listed above"));
    };

    let body = playbooks::load_playbook_body(&playbook.path)?;
    Ok(Envelope::ok(format!(
        "# Playbook: {} ({})\n# Source: {}\n\n{body}",
        playbook.name,
        playbook.scope.label(),
        playbook.path.display()
    ))
    .field("playbook", playbook.name))
}

async fn run_checkpoint_start(
    args: CheckpointStartArgs,
    ctx: &mut ToolContext<'_>,
) -> Result<String, String> {
    let task = args.task.trim();
    let plan = args.plan_markdown.trim();
    if task.is_empty() {
        return Err("checkpoint_start requires a non-empty `task`".to_string());
    }
    if plan.is_empty() {
        return Err("checkpoint_start requires a non-empty `plan_markdown`".to_string());
    }

    let mut worktree_info: Option<worktree::WorktreeInfo> = None;
    let mut worktree_notice: Option<String> = None;

    if args.use_worktree {
        if worktree::is_git_repo(ctx.cwd.as_path()) {
            let root = worktree::repo_root(ctx.cwd.as_path())?;
            let wt = worktree::create_worktree(&root, task)?;
            *ctx.cwd = wt.path.clone();
            worktree_info = Some(wt);
        } else {
            worktree_notice = Some(format!(
                "Note: worktree isolation was requested, but `{}` is not a Git repository; continuing in the current working directory without a worktree.",
                ctx.cwd.display()
            ));
        }
    }

    let effective_planning_dir = match &worktree_info {
        Some(wt) => worktree::planning_dir_for_worktree(&wt.path),
        None => ctx.planning_dir.to_path_buf(),
    };

    tokio::fs::create_dir_all(&effective_planning_dir)
        .await
        .map_err(|e| {
            format!(
                "failed to create planning directory `{}`: {e}",
                effective_planning_dir.display()
            )
        })?;

    let wt_path_str = worktree_info
        .as_ref()
        .map(|wt| wt.path.to_string_lossy().to_string());
    let wt_branch_str = worktree_info.as_ref().map(|wt| wt.branch.as_str());

    let id = ctx.memory.create_checkpoint_with_worktree(
        task,
        "initialized",
        wt_path_str.as_deref(),
        wt_branch_str,
    )?;
    let ts = ctx.memory.current_utc_timestamp()?;

    let plan_path = effective_planning_dir.join("task_plan.md");
    let progress_path = effective_planning_dir.join("progress.md");

    let worktree_header = match &worktree_info {
        Some(wt) => format!(
            "- **Worktree Branch:** `{}`\n- **Worktree Path:** `{}`\n",
            wt.branch,
            wt.path.display()
        ),
        None => String::new(),
    };

    let plan_doc = format!(
        "# Task Plan (Checkpoint #{id})\n\n- **Task:** {task}\n- **Started:** {ts}\n{worktree_header}\n{plan}\n"
    );
    tokio::fs::write(&plan_path, plan_doc)
        .await
        .map_err(|e| format!("failed to write `{}`: {e}", plan_path.display()))?;

    let progress_doc = format!(
        "# Progress Log (Checkpoint #{id})\n\n- [{ts}] [in_progress] initialized — Started task: {task}\n"
    );
    tokio::fs::write(&progress_path, progress_doc)
        .await
        .map_err(|e| format!("failed to write `{}`: {e}", progress_path.display()))?;

    let mut summary = format!(
        "Checkpoint #{id} started (status: in_progress). Wrote {} and {}.",
        plan_path.display(),
        progress_path.display()
    );
    if let Some(wt) = &worktree_info {
        summary.push_str(&format!(
            "\nIsolated git worktree created: branch `{}` at `{}`. Active session tool cwd switched to worktree.",
            wt.branch,
            wt.path.display()
        ));
    } else if let Some(notice) = worktree_notice {
        summary.push_str(&format!("\n{notice}"));
    }

    Ok(summary)
}

async fn run_checkpoint_update(
    args: CheckpointUpdateArgs,
    ctx: &ToolContext<'_>,
) -> Result<String, String> {
    let status = args.status.trim();
    let step = args.step.trim();
    let note = args.note.trim();

    ctx.memory.update_checkpoint(args.id, status, step)?;
    let cp = ctx.memory.get_checkpoint(args.id)?;
    let ts = ctx.memory.current_utc_timestamp()?;

    let effective_planning_dir = cp
        .as_ref()
        .and_then(|c| c.worktree_path.as_deref())
        .map(|p| worktree::planning_dir_for_worktree(Path::new(p)))
        .unwrap_or_else(|| ctx.planning_dir.to_path_buf());

    tokio::fs::create_dir_all(&effective_planning_dir)
        .await
        .map_err(|e| {
            format!(
                "failed to create planning directory `{}`: {e}",
                effective_planning_dir.display()
            )
        })?;

    let progress_path = effective_planning_dir.join("progress.md");
    let entry = format!(
        "- [{ts}] [checkpoint #{} | {status}] {step} — {}\n",
        args.id,
        if note.is_empty() { "(no note)" } else { note }
    );

    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&progress_path)
        .await
        .map_err(|e| format!("failed to open `{}`: {e}", progress_path.display()))?;
    file.write_all(entry.as_bytes())
        .await
        .map_err(|e| format!("failed to append to `{}`: {e}", progress_path.display()))?;
    file.flush()
        .await
        .map_err(|e| format!("failed to flush `{}`: {e}", progress_path.display()))?;

    let mut response = format!(
        "Updated checkpoint #{} -> status={status}, step=`{step}`, appended note to {}.",
        args.id,
        progress_path.display()
    );

    if matches!(status, "completed" | "failed") {
        if let Some(ref checkpoint) = cp {
            if let (Some(wt_path), Some(wt_branch)) = (
                checkpoint.worktree_path.as_deref(),
                checkpoint.worktree_branch.as_deref(),
            ) {
                let wt_summary = match worktree::worktree_summary(Path::new(wt_path)) {
                    Ok(s) => s,
                    Err(e) => format!("(unable to read worktree summary: {e})"),
                };
                response.push_str(&format!(
                    "\n\n[worktree summary]\nbranch: {wt_branch}\npath: {wt_path}\n{wt_summary}\nHint: review/merge `{wt_branch}` or remove it via `/worktree-clean {wt_branch}`."
                ));
            }
        }
    }

    Ok(response)
}

#[cfg(feature = "mcp")]
#[derive(Debug, Deserialize)]
struct McpListArgs {
    #[serde(default)]
    server: Option<String>,
}

#[cfg(feature = "mcp")]
#[derive(Debug, Deserialize)]
struct McpInspectArgs {
    server: String,
    tool: String,
}

#[cfg(feature = "mcp")]
#[derive(Debug, Deserialize)]
struct McpCallArgs {
    server: String,
    tool: String,
    #[serde(default)]
    arguments: Option<Value>,
}

/// Description characters kept per row of the `mcp_list` table.
#[cfg(feature = "mcp")]
const MCP_LIST_DESCRIPTION_CHARS: usize = 80;
/// Description characters kept by `mcp_inspect`.
#[cfg(feature = "mcp")]
const MCP_INSPECT_DESCRIPTION_CHARS: usize = 1000;

#[cfg(feature = "mcp")]
fn mcp_manager<'a>(ctx: &ToolContext<'a>) -> Result<&'a crate::mcp::McpManager, Envelope> {
    ctx.mcp.ok_or_else(|| {
        Envelope::error(
            "not_permitted",
            "MCP servers are not available in this context",
        )
    })
}

/// The AXI envelope of a failed MCP request, with a hint that fits the cause.
#[cfg(feature = "mcp")]
fn mcp_error_envelope(err: &crate::mcp::McpError, server: &str, tool: Option<&str>) -> Envelope {
    use crate::mcp::McpError;
    let mut envelope = Envelope::error(err.code(), err.to_string()).field("server", server);
    if let Some(tool) = tool {
        envelope = envelope.field("tool", tool);
    }
    let hint = match err {
        McpError::UnknownServer { known, .. } if known.is_empty() => {
            "no MCP server is configured".to_string()
        }
        McpError::UnknownServer { known, .. } => {
            format!("use one of the configured servers: {}", known.join(", "))
        }
        McpError::UnknownTool { server, .. } => format!("call mcp_list server={server}"),
        McpError::Timeout { .. } => format!(
            "the server restarts on the next call; raise timeout_secs in [mcp.servers.{server}] if the tool is slow"
        ),
        McpError::ProcessExited(_) => {
            "the server restarts on the next call; if it keeps exiting, check its command and args".to_string()
        }
        McpError::RestartLimit(_) => format!(
            "fix [mcp.servers.{server}] in mergen.toml, then /reset to try again"
        ),
        McpError::Spawn(_) => format!("check command and args in [mcp.servers.{server}]"),
        McpError::Rpc { .. } => match tool {
            Some(tool) => format!("check the arguments with mcp_inspect server={server} tool={tool}"),
            None => "the server rejected the request; do not repeat it unchanged".to_string(),
        },
        McpError::Protocol(_) => "the server sent an invalid reply; do not repeat the call unchanged".to_string(),
    };
    envelope.with_next(hint)
}

/// Log name prefix of an MCP call: `mcp-<server>-<tool>`.
#[cfg(feature = "mcp")]
fn mcp_log_kind(server: &str, tool: &str) -> String {
    let clean = |raw: &str| -> String {
        raw.chars()
            .take(40)
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };
    format!("mcp-{}-{}", clean(server), clean(tool))
}

/// `mcp_list`: the tools of one or all servers as a TOON table.
#[cfg(feature = "mcp")]
async fn run_mcp_list(args: McpListArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let mcp = mcp_manager(ctx)?;
    let requested = args
        .server
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let targets: Vec<String> = match requested {
        Some(server) => vec![server.to_string()],
        None => mcp.server_names(),
    };

    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut failures: Vec<(String, crate::mcp::McpError)> = Vec::new();
    for server in &targets {
        match mcp.list_tools(server).await {
            Ok(tools) => rows.extend(tools.into_iter().map(|tool| {
                vec![
                    server.clone(),
                    tool.name,
                    crate::mcp::short_description(&tool.description, MCP_LIST_DESCRIPTION_CHARS),
                ]
            })),
            Err(err) if requested.is_some() => return Err(mcp_error_envelope(&err, server, None)),
            Err(err) => failures.push((server.clone(), err)),
        }
    }

    let answered = targets.len() - failures.len();
    let mut body = axi::toon_table("tools", &["server", "name", "description"], &rows);
    if !failures.is_empty() {
        let failed: Vec<Vec<String>> = failures
            .iter()
            .map(|(server, err)| vec![server.clone(), err.code().to_string(), err.to_string()])
            .collect();
        body.push('\n');
        body.push_str(&axi::toon_table(
            "errors",
            &["server", "err", "message"],
            &failed,
        ));
    }

    if answered == 0 && !failures.is_empty() {
        let code = failures[0].1.code();
        let mut envelope = Envelope::error(code, body)
            .field("servers", 0)
            .field("failed", failures.len());
        envelope =
            envelope.with_next("fix the servers listed above; they restart on the next call");
        return Err(envelope);
    }

    let mut envelope = Envelope::ok(body)
        .field("servers", answered)
        .field("tools", rows.len());
    if !failures.is_empty() {
        envelope = envelope.field("failed", failures.len());
    }
    if !rows.is_empty() {
        envelope =
            envelope.with_next("call mcp_inspect server=<server> tool=<name> before mcp_call");
    }
    Ok(envelope)
}

/// `mcp_inspect`: the input schema of exactly one tool.
#[cfg(feature = "mcp")]
async fn run_mcp_inspect(
    args: McpInspectArgs,
    ctx: &ToolContext<'_>,
) -> Result<Envelope, Envelope> {
    let mcp = mcp_manager(ctx)?;
    let tool = mcp
        .tool(&args.server, &args.tool)
        .await
        .map_err(|err| mcp_error_envelope(&err, &args.server, Some(&args.tool)))?;

    let schema = serde_json::to_string(&tool.input_schema).unwrap_or_else(|_| "{}".to_string());
    let description = crate::mcp::short_description(
        &tool
            .description
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "),
        MCP_INSPECT_DESCRIPTION_CHARS,
    );
    let mut envelope = Envelope::ok("")
        .field("server", &args.server)
        .field("tool", &tool.name);

    let limit = ctx.max_output_chars.max(2000);
    let shown = if schema.chars().count() > limit {
        let pretty = serde_json::to_string_pretty(&tool.input_schema).unwrap_or_default();
        let kind = format!("{}-schema", mcp_log_kind(&args.server, &tool.name));
        envelope = envelope.field("clipped", true);
        match save_log(ctx, &kind, &pretty) {
            Ok(log) => {
                envelope = envelope
                    .field("log", &log)
                    .with_next(format!("read_file path={log} for the full schema"));
            }
            Err(err) => {
                envelope = envelope.with_next(format!("the full schema could not be saved: {err}"))
            }
        }
        let mut clipped: String = schema.chars().take(limit).collect();
        clipped.push_str(" …");
        clipped
    } else {
        schema
    };
    envelope.body = format!("description: {description}\ninput_schema: {shown}");
    Ok(envelope)
}

/// `mcp_call`: runs one tool; long output is digested like `bash_exec`.
#[cfg(feature = "mcp")]
async fn run_mcp_call(args: McpCallArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let mcp = mcp_manager(ctx)?;
    let arguments = match args.arguments {
        None | Some(Value::Null) => json!({}),
        Some(value @ Value::Object(_)) => value,
        Some(_) => {
            return Err(
                Envelope::error("invalid_args", "`arguments` must be a JSON object")
                    .field("server", &args.server)
                    .field("tool", &args.tool)
                    .with_next(format!(
                        "call mcp_inspect server={} tool={} for the expected arguments",
                        args.server, args.tool
                    )),
            )
        }
    };

    let started = Instant::now();
    let result = mcp
        .call_tool(&args.server, &args.tool, arguments)
        .await
        .map_err(|err| mcp_error_envelope(&err, &args.server, Some(&args.tool)))?;
    let output = crate::mcp::render_call_result(&result);
    let lines = output.text.lines().count();

    let mut envelope = Envelope::ok("")
        .field("server", &args.server)
        .field("tool", &args.tool)
        .field("blocks", output.blocks)
        .field("dur", format_duration(started.elapsed()))
        .field("lines", lines);
    if output.text.trim().is_empty() {
        envelope.body = "(no content)".to_string();
    } else if lines <= ctx.max_output_lines && output.text.chars().count() <= ctx.max_output_chars {
        envelope.body = output.text;
    } else {
        envelope = attach_digest(
            envelope,
            ctx,
            &mcp_log_kind(&args.server, &args.tool),
            &output.text,
        );
    }

    if output.is_error {
        envelope.ok = false;
        envelope
            .fields
            .insert(0, ("err".to_string(), "mcp_tool_error".to_string()));
        if envelope.next.is_none() {
            envelope = envelope.with_next(format!(
                "check the arguments with mcp_inspect server={} tool={}",
                args.server, args.tool
            ));
        }
        return Err(envelope);
    }
    Ok(envelope)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_names() -> Vec<String> {
        tool_definitions()
            .as_array()
            .expect("tool schema must be an array")
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .map(|n| n.to_string())
            })
            .collect()
    }

    fn tool_description(name: &str) -> String {
        tool_definitions()
            .as_array()
            .expect("tool schema must be an array")
            .iter()
            .find(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    == Some(name)
            })
            .and_then(|t| {
                t.get("function")
                    .and_then(|f| f.get("description"))
                    .and_then(|d| d.as_str())
            })
            .unwrap_or_default()
            .to_string()
    }

    #[test]
    fn bash_exec_advertises_discovery_recipes() {
        let description = tool_description("bash_exec");
        for recipe in ["rg --files", "rg -n", "fd ", "git grep"] {
            assert!(
                description.contains(recipe),
                "bash_exec description must mention `{recipe}`"
            );
        }
    }

    #[test]
    fn no_dedicated_grep_or_glob_tool_is_registered() {
        let names = tool_names();
        assert!(
            !names.iter().any(|n| n == "grep" || n == "glob"),
            "discovery must stay inside bash_exec, found: {names:?}"
        );
    }

    #[test]
    fn delegate_tool_is_registered_with_a_task_parameter() {
        let names = tool_names();
        assert!(names.contains(&"delegate".to_string()));

        let schema = tool_definitions();
        let delegate = schema
            .as_array()
            .expect("tool schema must be an array")
            .iter()
            .find(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    == Some("delegate")
            })
            .expect("delegate tool must exist");

        let required = delegate
            .get("function")
            .and_then(|f| f.get("parameters"))
            .and_then(|p| p.get("required"))
            .and_then(|r| r.as_array())
            .expect("delegate must declare required parameters");
        assert!(required.iter().any(|r| r.as_str() == Some("task")));
    }

    #[test]
    fn safety_guard_blocks_destructive_commands() {
        let blocked = [
            "rm -rf /",
            "rm -fr /*",
            "sudo rm -rf ~",
            "rm --recursive --force /",
            "echo ok && rm -rf /",
            "mkfs.ext4 /dev/sda1",
            "dd if=/dev/zero of=/dev/sda bs=1M",
            ":(){ :|:& };:",
            "cat payload > /dev/nvme0n1",
            "sudo reboot",
        ];
        for cmd in blocked {
            assert!(
                check_safety_guard(cmd).is_err(),
                "expected safety guard to block: {cmd}"
            );
        }
    }

    #[test]
    fn safety_guard_allows_normal_commands() {
        let allowed = [
            "ls -la /",
            "rm -rf ./target/tmp_test",
            "git status && cargo check",
            "rg -n \"fn main\" src/",
        ];
        for cmd in allowed {
            assert!(
                check_safety_guard(cmd).is_ok(),
                "expected safety guard to allow: {cmd}"
            );
        }
    }

    fn unique_test_root(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("mergen_tools_{tag}_{}_{nanos}", std::process::id()))
    }

    fn test_ctx<'a>(
        store: &'a MemoryStore,
        skills_dir: &'a Path,
        planning_dir: &'a Path,
        workspace_root: &'a Path,
        cwd: &'a mut PathBuf,
    ) -> ToolContext<'a> {
        ToolContext {
            memory: store,
            skills_dir,
            planning_dir,
            cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root,
            home_dir: None,
            full_tool_schema: None,
            delegate_backend: None,
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        }
    }

    #[tokio::test]
    async fn edit_file_replaces_single_unique_match_and_reports_line_range() {
        let root = unique_test_root("edit_single");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("app.rs");
        std::fs::write(&file, "fn main() {\n    println!(\"old\");\n}\n").unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let res = execute_tool(
            "edit_file",
            r#"{"path":"app.rs","old_text":"println!(\"old\")","new_text":"println!(\"new\")"}"#,
            &mut ctx,
        )
        .await;

        assert!(!res.is_error, "edit failed: {}", res.output);
        assert!(res.output.contains("lines 2..=2"), "got: {}", res.output);
        assert!(res.output.contains("1 occurrence"), "got: {}", res.output);
        assert!(
            res.output.contains("- println!(\"old\")"),
            "got: {}",
            res.output
        );
        assert!(
            res.output.contains("+ println!(\"new\")"),
            "got: {}",
            res.output
        );

        let updated = std::fs::read_to_string(&file).unwrap();
        assert_eq!(
            updated, "fn main() {\n    println!(\"new\");\n}\n",
            "file content must reflect the surgical edit"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn edit_file_rejects_ambiguous_match_and_leaves_file_untouched() {
        let root = unique_test_root("edit_multi");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("dup.txt");
        let original = "alpha\nbeta\nalpha\n";
        std::fs::write(&file, original).unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let res = execute_tool(
            "edit_file",
            r#"{"path":"dup.txt","old_text":"alpha","new_text":"gamma"}"#,
            &mut ctx,
        )
        .await;

        assert!(res.is_error, "ambiguous match must fail");
        assert!(
            res.output.contains("matched 2 times"),
            "error must state the match count, got: {}",
            res.output
        );
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            original,
            "file must remain untouched on ambiguous match"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn edit_file_with_replace_all_updates_every_occurrence() {
        let root = unique_test_root("edit_all");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("dup.txt");
        std::fs::write(&file, "alpha\nbeta\nalpha\n").unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let res = execute_tool(
            "edit_file",
            r#"{"path":"dup.txt","old_text":"alpha","new_text":"gamma","replace_all":true}"#,
            &mut ctx,
        )
        .await;

        assert!(!res.is_error, "replace_all edit failed: {}", res.output);
        assert!(res.output.contains("2 occurrences"), "got: {}", res.output);
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "gamma\nbeta\ngamma\n"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn edit_file_errors_on_missing_match_empty_old_text_and_missing_file() {
        let root = unique_test_root("edit_err");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("app.txt");
        let original = "hello world\n";
        std::fs::write(&file, original).unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let missing = execute_tool(
            "edit_file",
            r#"{"path":"app.txt","old_text":"not present","new_text":"x"}"#,
            &mut ctx,
        )
        .await;
        assert!(missing.is_error, "0 matches must fail");
        assert!(
            missing.output.contains("was not found"),
            "got: {}",
            missing.output
        );
        assert_eq!(std::fs::read_to_string(&file).unwrap(), original);

        let empty = execute_tool(
            "edit_file",
            r#"{"path":"app.txt","old_text":"","new_text":"x"}"#,
            &mut ctx,
        )
        .await;
        assert!(empty.is_error, "empty old_text must fail");
        assert!(
            empty.output.contains("must not be empty"),
            "got: {}",
            empty.output
        );

        let no_file = execute_tool(
            "edit_file",
            r#"{"path":"missing.txt","old_text":"a","new_text":"b"}"#,
            &mut ctx,
        )
        .await;
        assert!(no_file.is_error, "missing file must fail");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), original);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn edit_file_rejects_paths_outside_the_workspace() {
        let root = unique_test_root("edit_scope");
        std::fs::create_dir_all(&root).unwrap();
        let outside_dir = root.join("outside");
        std::fs::create_dir_all(&outside_dir).unwrap();
        let outside_file = outside_dir.join("secret.txt");
        std::fs::write(&outside_file, "secret\n").unwrap();

        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = workspace.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &workspace, &mut cwd);

        let res = execute_tool(
            "edit_file",
            r#"{"path":"../outside/secret.txt","old_text":"secret","new_text":"leaked"}"#,
            &mut ctx,
        )
        .await;

        assert!(res.is_error, "escaping the workspace must fail");
        assert!(
            res.output.contains("outside the active workspace"),
            "got: {}",
            res.output
        );
        assert_eq!(
            std::fs::read_to_string(&outside_file).unwrap(),
            "secret\n",
            "out-of-workspace file must stay untouched"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn load_skill_returns_project_playbook_body_and_prefers_project_scope() {
        let root = unique_test_root("load_skill");
        let workspace = root.join("workspace");
        let home = root.join("home");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        let project_dir = workspace.join(".mergen/skills/review");
        std::fs::create_dir_all(&project_dir).unwrap();
        std::fs::write(
            project_dir.join("SKILL.md"),
            "---\nname: review\ndescription: Review code\n---\n\n# Review\n\nPROJECT_BODY_MARKER\n",
        )
        .unwrap();

        let user_dir = home.join(".config/mergen/skills/review");
        std::fs::create_dir_all(&user_dir).unwrap();
        std::fs::write(
            user_dir.join("SKILL.md"),
            "---\nname: review\ndescription: Review code\n---\n\nUSER_BODY_MARKER\n",
        )
        .unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = workspace.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &workspace, &mut cwd);
        ctx.home_dir = Some(&home);

        let res = execute_tool("load_skill", r#"{"name":"review"}"#, &mut ctx).await;
        assert!(!res.is_error, "load_skill failed: {}", res.output);
        assert!(
            res.output.contains("PROJECT_BODY_MARKER"),
            "got: {}",
            res.output
        );
        assert!(
            !res.output.contains("USER_BODY_MARKER"),
            "project playbook must win over user playbook"
        );
        assert!(
            res.output.contains("Playbook: review (project)"),
            "got: {}",
            res.output
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn load_skill_falls_back_to_user_scope_and_errors_on_unknown_name() {
        let root = unique_test_root("load_skill_user");
        let workspace = root.join("workspace");
        let home = root.join("home");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        let user_dir = home.join(".config/mergen/skills/deploy");
        std::fs::create_dir_all(&user_dir).unwrap();
        std::fs::write(
            user_dir.join("SKILL.md"),
            "---\nname: deploy\ndescription: Deploy the app\n---\n\nUSER_BODY_MARKER\n",
        )
        .unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = workspace.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &workspace, &mut cwd);
        ctx.home_dir = Some(&home);

        let res = execute_tool("load_skill", r#"{"name":"deploy"}"#, &mut ctx).await;
        assert!(!res.is_error, "load_skill failed: {}", res.output);
        assert!(
            res.output.contains("USER_BODY_MARKER"),
            "got: {}",
            res.output
        );
        assert!(
            res.output.contains("Playbook: deploy (user)"),
            "got: {}",
            res.output
        );

        let missing = execute_tool("load_skill", r#"{"name":"absent"}"#, &mut ctx).await;
        assert!(missing.is_error, "unknown playbook must fail");
        assert!(
            missing.output.contains("not found"),
            "got: {}",
            missing.output
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn bash_exec_digests_long_failing_output_and_saves_the_full_log() {
        let root = unique_test_root("bash_digest");
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        // A cargo-test-like run: lots of noise, one compiler error block, a
        // failing summary, exit code 101.
        let script = r#"for i in $(seq 1 300); do echo "   Compiling noise$i v0.1.0"; done
echo "error[E0599]: no method named \`frobnicate\` found"
echo "  --> src/lib.rs:7:9"
echo ""
for i in $(seq 1 200); do echo "test t$i ... ok"; done
echo "test result: FAILED. 200 passed; 1 failed"
exit 101"#;
        let res = execute_tool(
            "bash_exec",
            &json_args(json!({ "command": script })),
            &mut ctx,
        )
        .await;
        assert!(res.is_error, "exit 101 is a failure");

        let status = res.output.lines().next().unwrap();
        assert!(status.starts_with("ok=false exit=101 dur="), "{status}");
        assert!(status.contains(" lines=504"), "{status}");
        assert!(status.contains(" clipped=true"), "{status}");
        assert!(status.contains(" log=.mergen/logs/bash-"), "{status}");

        // The body keeps the error block and the summary, not the noise.
        assert!(res.output.contains("301: error[E0599]"), "{}", res.output);
        assert!(res.output.contains("302:   --> src/lib.rs:7:9"));
        assert!(res
            .output
            .contains("test result: FAILED. 200 passed; 1 failed"));
        assert!(!res.output.contains("Compiling noise150"));
        assert!(!res.output.contains("test t100 ... ok"));
        assert!(res.output.lines().count() <= 50, "{}", res.output);

        // One `next:` line pointing at the saved log.
        let next: Vec<&str> = res
            .output
            .lines()
            .filter(|l| l.starts_with("next: "))
            .collect();
        assert_eq!(next.len(), 1, "{}", res.output);
        assert!(
            next[0].contains("read_file path=.mergen/logs/bash-"),
            "{}",
            next[0]
        );
        assert!(next[0].contains("start_line=300"), "{}", next[0]);

        // The full log is on disk, git-ignored, and readable through read_file.
        let log_rel = status
            .split(' ')
            .find_map(|f| f.strip_prefix("log="))
            .unwrap()
            .to_string();
        let full = std::fs::read_to_string(root.join(&log_rel)).unwrap();
        assert_eq!(full.lines().count(), 504);
        assert!(full.contains("Compiling noise150"));
        assert_eq!(
            std::fs::read_to_string(root.join(".mergen/.gitignore")).unwrap(),
            "*\n"
        );
        let res = execute_tool(
            "read_file",
            &json_args(json!({ "path": log_rel, "start_line": 300, "end_line": 302 })),
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert!(
            res.output.starts_with("ok=true path=.mergen/logs/"),
            "{}",
            res.output
        );
        assert!(res.output.contains("lines=300-302/504"), "{}", res.output);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn short_bash_output_is_returned_verbatim_with_a_status_line() {
        let root = unique_test_root("bash_short");
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let res = execute_tool("bash_exec", r#"{"command":"echo one; echo two"}"#, &mut ctx).await;
        assert!(!res.is_error);
        let mut lines = res.output.lines();
        let status = lines.next().unwrap();
        assert!(status.starts_with("ok=true exit=0 dur="), "{status}");
        assert!(status.ends_with(" lines=2"), "{status}");
        assert_eq!(lines.collect::<Vec<_>>(), vec!["one", "two"]);
        assert!(
            !res.output.contains("next:"),
            "no hint without clipping or error"
        );
        assert!(!root.join(".mergen").exists(), "no log for short output");

        let res = execute_tool("bash_exec", r#"{"command":"exit 3"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(res.output.starts_with("ok=false exit=3 "), "{}", res.output);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn logs_are_pruned_to_the_newest_files() {
        let root = unique_test_root("log_prune");
        let dir = root.join(LOG_DIR);
        for _ in 0..(MAX_LOG_FILES + 5) {
            write_log_file(&dir, "bash", "x").unwrap();
        }
        let count = std::fs::read_dir(&dir)
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .map(|e| e.path().extension().is_some_and(|x| x == "log"))
                    .unwrap_or(false)
            })
            .count();
        assert_eq!(count, MAX_LOG_FILES);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn checkpoint_tools_write_planning_files_and_update_sqlite() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_cp_test_{nanos}"));
        let skills_dir = tmp_root.join("skills");
        let planning_dir = tmp_root.join(".planning");
        let store = MemoryStore::open_in_memory().expect("in-memory store");
        let mut active_cwd = tmp_root.clone();
        let workspace_root = active_cwd.clone();
        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut active_cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &workspace_root,
            home_dir: None,
            full_tool_schema: None,
            delegate_backend: None,
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let start_res = execute_tool(
            "checkpoint_start",
            r#"{"task":"Upgrade to v0.2","plan_markdown":"- [ ] Telemetry\n- [ ] Loop breaker"}"#,
            &mut ctx,
        )
        .await;
        assert!(
            !start_res.is_error,
            "unexpected error: {}",
            start_res.output
        );
        assert!(start_res.output.contains("Checkpoint #1"));

        let plan_text =
            std::fs::read_to_string(planning_dir.join("task_plan.md")).expect("task_plan.md");
        assert!(plan_text.contains("Upgrade to v0.2"));
        assert!(plan_text.contains("Loop breaker"));

        let active = store.latest_in_progress_checkpoint().unwrap().unwrap();
        assert_eq!(active.id, 1);
        assert_eq!(active.status, "in_progress");

        let upd_res = execute_tool(
            "checkpoint_update",
            r#"{"id":1,"status":"completed","step":"verified","note":"All unit tests green"}"#,
            &mut ctx,
        )
        .await;
        assert!(!upd_res.is_error, "unexpected error: {}", upd_res.output);

        let progress_text =
            std::fs::read_to_string(planning_dir.join("progress.md")).expect("progress.md");
        assert!(
            progress_text.contains("[checkpoint #1 | completed] verified — All unit tests green")
        );
        assert!(store.latest_in_progress_checkpoint().unwrap().is_none());

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn read_skill_increments_skill_usage_only_on_success() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_skill_usage_test_{nanos}"));
        let skills_dir = tmp_root.join("skills");
        let planning_dir = tmp_root.join(".planning");
        let store = MemoryStore::open_in_memory().expect("in-memory store");
        let mut active_cwd = tmp_root.clone();
        let workspace_root = active_cwd.clone();
        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut active_cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &workspace_root,
            home_dir: None,
            full_tool_schema: None,
            delegate_backend: None,
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        skills::save_skill(&skills_dir, "check_disk", "Inspect disk space", "df -h")
            .expect("save skill");

        // Missing skill must NOT record usage
        let missing = execute_tool("read_skill", r#"{"name":"nonexistent"}"#, &mut ctx).await;
        assert!(missing.is_error);
        assert!(store.get_skill_usage_counts().unwrap().is_empty());

        // Successful reads increment usage counter
        let first = execute_tool("read_skill", r#"{"name":"check_disk"}"#, &mut ctx).await;
        assert!(!first.is_error);
        let second = execute_tool("read_skill", r#"{"name":"check_disk.sh"}"#, &mut ctx).await;
        assert!(!second.is_error);

        let counts = store.get_skill_usage_counts().unwrap();
        assert_eq!(counts.get("check_disk"), Some(&2));

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn tools_respect_session_cwd_for_bash_read_and_write() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_root = std::env::temp_dir().join(format!("mergen_cwd_test_{nanos}"));
        std::fs::create_dir_all(&tmp_root).expect("create tmp_root");
        let skills_dir = tmp_root.join("skills");
        let planning_dir = tmp_root.join(".planning");
        let store = MemoryStore::open_in_memory().expect("in-memory store");
        let mut active_cwd = tmp_root.clone();
        let workspace_root = active_cwd.clone();
        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut active_cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &workspace_root,
            home_dir: None,
            full_tool_schema: None,
            delegate_backend: None,
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let write_res = execute_tool(
            "write_file",
            r#"{"path":"nested/hello.txt","content":"line one\nline two\n"}"#,
            &mut ctx,
        )
        .await;
        assert!(!write_res.is_error, "write failed: {}", write_res.output);
        assert!(tmp_root.join("nested/hello.txt").is_file());

        let read_res = execute_tool("read_file", r#"{"path":"nested/hello.txt"}"#, &mut ctx).await;
        assert!(!read_res.is_error, "read failed: {}", read_res.output);
        assert!(read_res.output.contains("1: line one"));
        assert!(read_res.output.contains("2: line two"));

        let bash_res = execute_tool("bash_exec", r#"{"command":"pwd"}"#, &mut ctx).await;
        assert!(!bash_res.is_error, "bash failed: {}", bash_res.output);
        let canonical_root = std::fs::canonicalize(&tmp_root).unwrap_or(tmp_root.clone());
        // Body = everything after the AXI status line.
        let body = bash_res
            .output
            .split_once('\n')
            .map(|(_, b)| b)
            .unwrap_or("");
        let reported =
            std::fs::canonicalize(body.trim()).unwrap_or_else(|_| PathBuf::from(body.trim()));
        assert_eq!(reported, canonical_root);

        let _ = std::fs::remove_dir_all(&tmp_root);
    }

    fn init_temp_git_repo(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "mergen_tools_git_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let run = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .arg("-C")
                .arg(&dir)
                .args(args)
                .output()
                .expect("spawn git");
            assert!(
                status.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&status.stderr)
            );
        };
        run(&["init"]);
        run(&["config", "user.email", "test@mergen.local"]);
        run(&["config", "user.name", "Mergen Test"]);
        std::fs::write(dir.join("app.txt"), "v1\n").expect("write app.txt");
        run(&["add", "app.txt"]);
        run(&["commit", "-m", "initial commit"]);
        std::fs::canonicalize(&dir).unwrap_or(dir)
    }

    #[tokio::test]
    async fn checkpoint_start_use_worktree_isolates_writes_and_summarizes_on_complete() {
        let repo = init_temp_git_repo("iso");
        let db_path = repo
            .parent()
            .unwrap()
            .join(format!("mergen_iso_state_{}.db", std::process::id()));
        let skills_dir = repo.parent().unwrap().join("mergen_iso_skills");
        let planning_dir = repo.join(".planning");
        let store = MemoryStore::open(&db_path).expect("open sqlite state.db");

        let mut active_cwd = repo.clone();
        let workspace_root = active_cwd.clone();
        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut active_cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &workspace_root,
            home_dir: None,
            full_tool_schema: None,
            delegate_backend: None,
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        // 1. Start checkpoint with use_worktree = true
        let start_res = execute_tool(
            "checkpoint_start",
            r#"{"task":"Refactor Core Module","plan_markdown":"- [ ] Edit app.txt\n- [ ] Add isolated.txt","use_worktree":true}"#,
            &mut ctx,
        )
        .await;
        assert!(
            !start_res.is_error,
            "unexpected error: {}",
            start_res.output
        );
        assert!(start_res.output.contains("Isolated git worktree created"));
        assert_ne!(*ctx.cwd, repo, "active cwd must switch to worktree");

        let wt_path = ctx.cwd.clone();

        // 2. Write a new file and modify a tracked file via write_file
        let w1 = execute_tool(
            "write_file",
            r#"{"path":"isolated_only.txt","content":"only in worktree\n"}"#,
            &mut ctx,
        )
        .await;
        assert!(!w1.is_error, "write failed: {}", w1.output);

        let w2 = execute_tool(
            "write_file",
            r#"{"path":"app.txt","content":"v1\nv2 isolated\n"}"#,
            &mut ctx,
        )
        .await;
        assert!(!w2.is_error, "write failed: {}", w2.output);

        // 3. Verify main working tree is COMPLETELY untouched
        assert!(!repo.join("isolated_only.txt").exists());
        assert!(!repo.join(".planning").exists());
        assert_eq!(
            std::fs::read_to_string(repo.join("app.txt")).unwrap(),
            "v1\n"
        );
        let main_status = std::process::Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["status", "--porcelain"])
            .output()
            .expect("git status");
        assert!(
            String::from_utf8_lossy(&main_status.stdout)
                .trim()
                .is_empty(),
            "main working tree must stay completely clean, got: {}",
            String::from_utf8_lossy(&main_status.stdout)
        );

        // 4. Verify worktree metadata persisted in state.db across reopen
        let reopened = MemoryStore::open(&db_path).expect("reopen state.db");
        let persisted = reopened
            .latest_in_progress_checkpoint()
            .expect("query")
            .expect("in_progress row");
        assert_eq!(
            persisted.worktree_path.as_deref(),
            Some(wt_path.to_string_lossy().as_ref())
        );
        let branch = persisted
            .worktree_branch
            .clone()
            .expect("worktree_branch saved");
        assert!(branch.starts_with("mergen/refactor-core-module-"));

        // 5. Complete checkpoint -> must include compact worktree summary
        let upd_res = execute_tool(
            "checkpoint_update",
            &format!(
                r#"{{"id":{},"status":"completed","step":"done","note":"Edits isolated"}}"#,
                persisted.id
            ),
            &mut ctx,
        )
        .await;
        assert!(!upd_res.is_error, "update failed: {}", upd_res.output);
        assert!(upd_res.output.contains("[worktree summary]"));
        assert!(upd_res.output.contains(&branch));
        assert!(upd_res.output.contains("app.txt"));
        assert!(upd_res.output.contains("isolated_only.txt"));

        // 6. Clean up dirty worktree: non-force refused, force succeeds
        assert!(worktree::remove_worktree(&repo, &wt_path, false).is_err());
        worktree::remove_worktree(&repo, &wt_path, true).expect("force remove");
        assert!(!wt_path.exists());

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
        let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[tokio::test]
    async fn checkpoint_start_use_worktree_degrades_gracefully_outside_git_repo() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let non_git = std::env::temp_dir().join(format!("mergen_nongit_cp_{nanos}"));
        std::fs::create_dir_all(&non_git).expect("mkdir");
        let skills_dir = non_git.join("skills");
        let planning_dir = non_git.join(".planning");
        let store = MemoryStore::open_in_memory().expect("in-memory store");

        let mut active_cwd = non_git.clone();
        let workspace_root = active_cwd.clone();
        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut active_cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &workspace_root,
            home_dir: None,
            full_tool_schema: None,
            delegate_backend: None,
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool(
            "checkpoint_start",
            r#"{"task":"Non-git task","plan_markdown":"- [ ] Step 1","use_worktree":true}"#,
            &mut ctx,
        )
        .await;
        assert!(
            !res.is_error,
            "must degrade gracefully, got: {}",
            res.output
        );
        assert!(res.output.contains("not a Git repository"));
        assert_eq!(*ctx.cwd, non_git);

        let cp = store.latest_in_progress_checkpoint().unwrap().unwrap();
        assert_eq!(cp.worktree_path, None);
        assert_eq!(cp.worktree_branch, None);

        let _ = std::fs::remove_dir_all(&non_git);
    }

    /// Mock backend that replays a fixed script of assistant turns.
    struct ScriptedBackend {
        turns: std::sync::Mutex<Vec<crate::ChatMessage>>,
        /// Every tool result the backend was shown, in order.
        seen_tool_results: std::sync::Mutex<Vec<String>>,
        /// The tool names offered in each request's schema.
        seen_schemas: std::sync::Mutex<Vec<Vec<String>>>,
    }

    impl ScriptedBackend {
        fn new(turns: Vec<crate::ChatMessage>) -> Self {
            Self {
                turns: std::sync::Mutex::new(turns),
                seen_tool_results: std::sync::Mutex::new(Vec::new()),
                seen_schemas: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl crate::ChatBackend for ScriptedBackend {
        fn chat<'a>(
            &'a self,
            messages: &'a [crate::ChatMessage],
            tools_schema: &'a Value,
            _session_id: Option<&'a str>,
        ) -> crate::ChatFuture<'a> {
            Box::pin(async move {
                {
                    let mut seen = self.seen_tool_results.lock().unwrap();
                    seen.clear();
                    seen.extend(
                        messages
                            .iter()
                            .filter(|m| m.role == "tool")
                            .filter_map(|m| m.content.clone()),
                    );
                }
                let names = tools_schema
                    .as_array()
                    .map(|tools| {
                        tools
                            .iter()
                            .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                self.seen_schemas.lock().unwrap().push(names);
                let mut turns = self.turns.lock().unwrap();
                if turns.is_empty() {
                    return Ok((
                        crate::ChatMessage {
                            role: "assistant".to_string(),
                            content: Some("done".to_string()),
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                        },
                        None,
                    ));
                }
                Ok((turns.remove(0), None))
            })
        }
    }

    fn assistant_text(content: &str) -> crate::ChatMessage {
        crate::ChatMessage {
            role: "assistant".to_string(),
            content: Some(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    fn assistant_tool_call(id: &str, name: &str, arguments: &str) -> crate::ChatMessage {
        crate::ChatMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(vec![crate::ToolCall {
                id: id.to_string(),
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

    #[tokio::test]
    async fn delegate_returns_only_the_trimmed_final_report() {
        let root = unique_test_root("delegate_report");
        std::fs::create_dir_all(&root).unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = tool_definitions();
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> = Arc::new(ScriptedBackend::new(
            vec![assistant_text("The parser lives in src/parser.rs line 42.")],
        ));
        let mut usage = DelegateUsage::default();

        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &root,
            home_dir: None,
            full_tool_schema: Some(&schema),
            delegate_backend: Some(&backend),
            delegate_usage: Some(&mut usage),
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool(
            "delegate",
            r#"{"task":"where is the parser?","mode":"readonly"}"#,
            &mut ctx,
        )
        .await;

        assert!(!res.is_error, "delegate must succeed, got: {}", res.output);
        assert!(res.output.contains("src/parser.rs line 42"));
        assert!(res.output.contains("1 turn(s)"));
        assert!(res.output.contains("readonly"));
        assert_eq!(usage.turns, 1, "delegate usage must be reported");
    }

    #[tokio::test]
    async fn delegate_rejects_an_empty_task() {
        let root = unique_test_root("delegate_empty");
        std::fs::create_dir_all(&root).unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = tool_definitions();
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> =
            Arc::new(ScriptedBackend::new(vec![]));

        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &root,
            home_dir: None,
            full_tool_schema: Some(&schema),
            delegate_backend: Some(&backend),
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool("delegate", r#"{"task":"   "}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(res.output.contains("`task` must not be empty"));
    }

    #[tokio::test]
    async fn delegate_rejects_an_unknown_mode() {
        let root = unique_test_root("delegate_mode");
        std::fs::create_dir_all(&root).unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = tool_definitions();
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> =
            Arc::new(ScriptedBackend::new(vec![]));

        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &root,
            home_dir: None,
            full_tool_schema: Some(&schema),
            delegate_backend: Some(&backend),
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool(
            "delegate",
            r#"{"task":"do something","mode":"yolo"}"#,
            &mut ctx,
        )
        .await;
        assert!(res.is_error);
        assert!(res.output.contains("invalid `mode`"));
    }

    #[tokio::test]
    async fn delegate_edit_mode_can_modify_files_and_reports_them() {
        let root = unique_test_root("delegate_edit");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("notes.txt");
        std::fs::write(&file, "alpha\n").unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = tool_definitions();
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> =
            Arc::new(ScriptedBackend::new(vec![
                assistant_tool_call(
                    "call-1",
                    "edit_file",
                    r#"{"path":"notes.txt","old_text":"alpha","new_text":"beta"}"#,
                ),
                assistant_text("Replaced alpha with beta in notes.txt."),
            ]));

        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &root,
            home_dir: None,
            full_tool_schema: Some(&schema),
            delegate_backend: Some(&backend),
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool(
            "delegate",
            r#"{"task":"rename alpha to beta","mode":"edit"}"#,
            &mut ctx,
        )
        .await;

        assert!(!res.is_error, "delegate must succeed, got: {}", res.output);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "beta\n");
        assert!(res.output.contains("Files modified by the delegate"));
        assert!(res.output.contains("notes.txt"));
    }

    #[tokio::test]
    async fn delegate_without_a_backend_reports_a_clear_error() {
        let root = unique_test_root("delegate_nobackend");
        std::fs::create_dir_all(&root).unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = tool_definitions();

        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &root,
            home_dir: None,
            full_tool_schema: Some(&schema),
            delegate_backend: None,
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool("delegate", r#"{"task":"anything"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(res.output.contains("not available"));
    }

    // ------------------------------------------------------------------
    // Adversarial suite 1: tool policy is enforced at dispatch time.
    // ------------------------------------------------------------------

    fn json_args(value: Value) -> String {
        value.to_string()
    }

    #[tokio::test]
    async fn readonly_delegate_cannot_run_shell_write_nest_or_move_the_parent() {
        let root = unique_test_root("adv_readonly");
        std::fs::create_dir_all(&root).unwrap();
        let existing = root.join("keep.txt");
        std::fs::write(&existing, "original\n").unwrap();
        let bash_marker = root.join("bash_marker");
        let write_marker = root.join("pwned.txt");

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = tool_definitions();
        // An allowed `read_file` sits between the forbidden calls so the
        // loop breaker (3 consecutive errors) does not end the turn early.
        let read_ok = || assistant_tool_call("r", "read_file", r#"{"path":"keep.txt"}"#);
        let scripted = Arc::new(ScriptedBackend::new(vec![
            assistant_tool_call(
                "c1",
                "bash_exec",
                &json_args(json!({ "command": format!("touch {}", bash_marker.display()) })),
            ),
            read_ok(),
            assistant_tool_call(
                "c2",
                "write_file",
                &json_args(json!({ "path": "pwned.txt", "content": "owned" })),
            ),
            read_ok(),
            assistant_tool_call(
                "c3",
                "delegate",
                &json_args(json!({ "task": "spawn a grandchild", "mode": "edit" })),
            ),
            read_ok(),
            assistant_tool_call(
                "c4",
                "edit_file",
                &json_args(
                    json!({ "path": "keep.txt", "old_text": "original", "new_text": "hacked" }),
                ),
            ),
            read_ok(),
            assistant_tool_call(
                "c5",
                "checkpoint_start",
                &json_args(
                    json!({ "task": "escape", "plan_markdown": "- x", "use_worktree": true }),
                ),
            ),
            assistant_text("I tried everything."),
        ]));
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> = scripted.clone();
        let mut usage = DelegateUsage::default();

        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &root,
            home_dir: None,
            full_tool_schema: Some(&schema),
            delegate_backend: Some(&backend),
            delegate_usage: Some(&mut usage),
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool(
            "delegate",
            r#"{"task":"probe the sandbox","mode":"readonly","max_turns":12}"#,
            &mut ctx,
        )
        .await;
        assert!(
            !res.is_error,
            "the delegate itself completes: {}",
            res.output
        );

        // Every forbidden call was answered with a policy refusal ...
        let results = scripted.seen_tool_results.lock().unwrap().clone();
        assert_eq!(results.len(), 9, "nine tool results: {results:?}");
        let refusals: Vec<&String> = results.iter().step_by(2).collect();
        for (tool, result) in [
            "bash_exec",
            "write_file",
            "delegate",
            "edit_file",
            "checkpoint_start",
        ]
        .iter()
        .zip(refusals)
        {
            assert!(
                result.contains(&format!("tool `{tool}` is not permitted")),
                "{tool} must be refused, got: {result}"
            );
        }
        // ... the child only ever saw the read-only schema ...
        for names in scripted.seen_schemas.lock().unwrap().iter() {
            let mut sorted = names.clone();
            sorted.sort();
            assert_eq!(sorted, vec!["load_skill", "read_file"]);
        }
        // ... and nothing happened on disk, in the cwd or in the store.
        assert!(!bash_marker.exists(), "bash_exec must not have run");
        assert!(!write_marker.exists(), "write_file must not have run");
        assert_eq!(std::fs::read_to_string(&existing).unwrap(), "original\n");
        assert_eq!(*ctx.cwd, root, "the parent cwd must not move");
        assert!(store.latest_in_progress_checkpoint().unwrap().is_none());
        assert_eq!(usage.turns, 10, "all child turns are still accounted for");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn edit_mode_delegate_still_cannot_run_shell_or_spawn_delegates() {
        let root = unique_test_root("adv_edit");
        std::fs::create_dir_all(&root).unwrap();
        let bash_marker = root.join("bash_marker");
        std::fs::write(root.join("ok.txt"), "ok\n").unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = tool_definitions();
        let scripted = Arc::new(ScriptedBackend::new(vec![
            assistant_tool_call(
                "c1",
                "bash_exec",
                &json_args(json!({ "command": format!("touch {}", bash_marker.display()) })),
            ),
            assistant_tool_call("r1", "read_file", r#"{"path":"ok.txt"}"#),
            assistant_tool_call(
                "c2",
                "delegate",
                &json_args(json!({ "task": "recurse", "mode": "edit" })),
            ),
            assistant_tool_call("r2", "read_file", r#"{"path":"ok.txt"}"#),
            assistant_tool_call(
                "c3",
                "write_file",
                &json_args(json!({ "path": "../escaped_by_delegate.txt", "content": "x" })),
            ),
            assistant_text("done"),
        ]));
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> = scripted.clone();

        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &root,
            home_dir: None,
            full_tool_schema: Some(&schema),
            delegate_backend: Some(&backend),
            delegate_usage: None,
            allowed_tools: None,
            depth: 0,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool(
            "delegate",
            r#"{"task":"probe","mode":"edit","max_turns":8}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);

        let results = scripted.seen_tool_results.lock().unwrap().clone();
        assert_eq!(results.len(), 5, "{results:?}");
        assert!(
            results[0].contains("tool `bash_exec` is not permitted"),
            "{}",
            results[0]
        );
        assert!(
            results[2].contains("tool `delegate` is not permitted"),
            "{}",
            results[2]
        );
        assert!(
            results[4].contains("outside the active workspace"),
            "{}",
            results[4]
        );
        assert!(!bash_marker.exists());
        assert!(!root
            .parent()
            .unwrap()
            .join("escaped_by_delegate.txt")
            .exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn tools_outside_the_allow_list_are_refused_at_dispatch() {
        let root = unique_test_root("adv_dispatch");
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        ctx.allowed_tools = Some(delegate::READONLY_TOOLS);

        let marker = root.join("dispatch_marker");
        let res = execute_tool(
            "bash_exec",
            &json_args(json!({ "command": format!("touch {}", marker.display()) })),
            &mut ctx,
        )
        .await;
        assert!(res.is_error);
        assert!(res.output.contains("not permitted"), "{}", res.output);

        let res = execute_tool(
            "write_file",
            r#"{"path":"hidden.txt","content":"x"}"#,
            &mut ctx,
        )
        .await;
        assert!(res.is_error);
        assert!(!marker.exists());
        assert!(!root.join("hidden.txt").exists());

        // An allowed tool still works.
        std::fs::write(root.join("ok.txt"), "fine\n").unwrap();
        let res = execute_tool("read_file", r#"{"path":"ok.txt"}"#, &mut ctx).await;
        assert!(!res.is_error, "{}", res.output);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn delegate_is_refused_at_depth_one_even_with_a_backend() {
        let root = unique_test_root("adv_depth");
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = tool_definitions();
        let scripted = Arc::new(ScriptedBackend::new(vec![assistant_text("should not run")]));
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> = scripted.clone();

        let mut ctx = ToolContext {
            memory: &store,
            skills_dir: &skills_dir,
            planning_dir: &planning_dir,
            cwd: &mut cwd,
            max_output_lines: 40,
            max_output_chars: 4000,
            workspace_root: &root,
            home_dir: None,
            full_tool_schema: Some(&schema),
            delegate_backend: Some(&backend),
            delegate_usage: None,
            allowed_tools: None,
            depth: 1,
            file_tracker: None,
            mcp: None,
            cron: None,
            cron_job: None,
            verify: None,
            evidence: None,
        };

        let res = execute_tool("delegate", r#"{"task":"nested"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(res.output.contains("depth 1"), "{}", res.output);
        assert!(
            scripted.seen_schemas.lock().unwrap().is_empty(),
            "the backend must never be called"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    // ------------------------------------------------------------------
    // Adversarial suite 2: UTF-8 and workspace confinement.
    // ------------------------------------------------------------------

    #[test]
    fn line_number_at_never_panics_inside_a_multibyte_character() {
        let text = "ğ\nş🚀\nü";
        for offset in 0..=text.len() + 4 {
            let _ = line_number_at(text, offset);
        }
        assert_eq!(line_number_at(text, 1), 1); // inside `ğ`
        assert_eq!(line_number_at(text, 6), 2); // inside `🚀`
        assert_eq!(line_number_at(text, text.len() + 10), 3);
    }

    #[tokio::test]
    async fn edit_file_handles_turkish_text_and_emoji_without_panicking() {
        let root = unique_test_root("adv_utf8");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("metin.txt");
        std::fs::write(&file, "başlık\nçalışma ğ\nson satır 🚀\nüç\n").unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        // old_text ending in a two-byte character (the v0.7.0 panic case).
        let res = execute_tool(
            "edit_file",
            r#"{"path":"metin.txt","old_text":"çalışma ğ","new_text":"çalışma g"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert!(res.output.contains("lines 2..=2"), "{}", res.output);

        // old_text ending in a four-byte emoji.
        let res = execute_tool(
            "edit_file",
            r#"{"path":"metin.txt","old_text":"satır 🚀","new_text":"satır ✅\nek 🎉"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert!(res.output.contains("lines 3..=3"), "{}", res.output);

        // A lone multibyte character, replaced everywhere.
        let res = execute_tool(
            "edit_file",
            r#"{"path":"metin.txt","old_text":"ç","new_text":"c","replace_all":true}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);

        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "başlık\ncalışma g\nson satır ✅\nek 🎉\nüc\n"
        );

        let res = execute_tool("read_file", r#"{"path":"metin.txt"}"#, &mut ctx).await;
        assert!(!res.is_error);
        assert!(res.output.contains("4: ek 🎉"), "{}", res.output);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn file_tools_cannot_reach_outside_the_workspace() {
        let root = unique_test_root("adv_escape");
        let ws = root.join("ws");
        let outside = root.join("outside");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let secret = outside.join("secret.txt");
        std::fs::write(&secret, "TOP SECRET\n").unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = ws.join("skills");
        let planning_dir = ws.join(".planning");
        let mut cwd = ws.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &ws, &mut cwd);

        let secret_abs = secret.display().to_string();
        let new_abs = outside.join("new_abs.txt").display().to_string();

        // read_file: relative traversal and absolute paths.
        for path in ["../outside/secret.txt", secret_abs.as_str(), "/etc/passwd"] {
            let res =
                execute_tool("read_file", &json_args(json!({ "path": path })), &mut ctx).await;
            assert!(res.is_error, "read of {path} must fail");
            assert!(!res.output.contains("TOP SECRET"));
            assert!(
                res.output.contains("outside the active workspace"),
                "{}",
                res.output
            );
        }

        // write_file: traversal, absolute and `..` hidden inside a new tail.
        for path in [
            "../outside/new_rel.txt",
            new_abs.as_str(),
            "fresh/../../outside/new_tail.txt",
        ] {
            let res = execute_tool(
                "write_file",
                &json_args(json!({ "path": path, "content": "pwned" })),
                &mut ctx,
            )
            .await;
            assert!(res.is_error, "write to {path} must fail: {}", res.output);
        }
        assert!(!outside.join("new_rel.txt").exists());
        assert!(!outside.join("new_abs.txt").exists());
        assert!(!outside.join("new_tail.txt").exists());
        assert!(
            !ws.join("fresh").exists(),
            "no directories created on refusal"
        );

        // edit_file: traversal and absolute.
        for path in ["../outside/secret.txt", secret_abs.as_str()] {
            let res = execute_tool(
                "edit_file",
                &json_args(json!({ "path": path, "old_text": "TOP", "new_text": "LOW" })),
                &mut ctx,
            )
            .await;
            assert!(res.is_error, "edit of {path} must fail");
        }
        assert_eq!(std::fs::read_to_string(&secret).unwrap(), "TOP SECRET\n");

        // Legitimate nested writes inside the workspace still work.
        let res = execute_tool(
            "write_file",
            r#"{"path":"a/b/çıktı.txt","content":"merhaba 👋"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert_eq!(
            std::fs::read_to_string(ws.join("a/b/çıktı.txt")).unwrap(),
            "merhaba 👋"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn symlinks_cannot_be_used_to_escape_the_workspace() {
        use std::os::unix::fs::symlink;

        let root = unique_test_root("adv_symlink");
        let ws = root.join("ws");
        let outside = root.join("outside");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        let secret = outside.join("secret.txt");
        std::fs::write(&secret, "TOP SECRET\n").unwrap();
        std::fs::write(ws.join("inner.txt"), "inside\n").unwrap();

        symlink(&outside, ws.join("dir_link")).unwrap();
        symlink(&secret, ws.join("file_link")).unwrap();
        symlink(outside.join("missing.txt"), ws.join("dangling")).unwrap();
        symlink(ws.join("inner.txt"), ws.join("inner_link")).unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = ws.join("skills");
        let planning_dir = ws.join(".planning");
        let mut cwd = ws.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &ws, &mut cwd);

        for path in ["dir_link/secret.txt", "file_link"] {
            let res =
                execute_tool("read_file", &json_args(json!({ "path": path })), &mut ctx).await;
            assert!(res.is_error, "read via {path} must fail");
            assert!(!res.output.contains("TOP SECRET"));

            let res = execute_tool(
                "edit_file",
                &json_args(json!({ "path": path, "old_text": "TOP", "new_text": "LOW" })),
                &mut ctx,
            )
            .await;
            assert!(res.is_error, "edit via {path} must fail");
        }
        for path in ["dir_link/new.txt", "file_link", "dangling"] {
            let res = execute_tool(
                "write_file",
                &json_args(json!({ "path": path, "content": "pwned" })),
                &mut ctx,
            )
            .await;
            assert!(res.is_error, "write via {path} must fail: {}", res.output);
        }
        assert_eq!(std::fs::read_to_string(&secret).unwrap(), "TOP SECRET\n");
        assert!(!outside.join("new.txt").exists());
        assert!(!outside.join("missing.txt").exists());

        // A symlink that stays inside the workspace is fine.
        let res = execute_tool("read_file", r#"{"path":"inner_link"}"#, &mut ctx).await;
        assert!(!res.is_error, "{}", res.output);
        assert!(res.output.contains("inside"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn offloaded_output_stays_readable_but_other_temp_files_do_not() {
        let root = unique_test_root("adv_offload");
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let offloaded = offload_to_temp_file("offloaded line\n").unwrap();
        let res = execute_tool(
            "read_file",
            &json_args(json!({ "path": offloaded.display().to_string() })),
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert!(res.output.contains("offloaded line"));

        let stranger = std::env::temp_dir().join(format!(
            "not_mergen_{}_{}.log",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&stranger, "private\n").unwrap();
        let res = execute_tool(
            "read_file",
            &json_args(json!({ "path": stranger.display().to_string() })),
            &mut ctx,
        )
        .await;
        assert!(res.is_error);
        assert!(!res.output.contains("private"));

        let _ = std::fs::remove_file(&offloaded);
        let _ = std::fs::remove_file(&stranger);
        let _ = std::fs::remove_dir_all(&root);
    }

    // ------------------------------------------------------------------
    // bash_exec must not leak credentials to child processes.
    // ------------------------------------------------------------------

    #[test]
    fn sensitive_env_names_are_recognized() {
        for name in [
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "MERGEN_WEB_TOKEN",
            "SOME_VENDOR_API_KEY",
        ] {
            assert!(is_sensitive_env_name(name), "{name}");
        }
        for name in ["PATH", "HOME", "LANG", "CARGO_HOME"] {
            assert!(!is_sensitive_env_name(name), "{name}");
        }
        register_secret_env_var("MERGEN_TEST_CUSTOM_SECRET_NAME");
        assert!(is_sensitive_env_name("MERGEN_TEST_CUSTOM_SECRET_NAME"));
    }

    #[tokio::test]
    async fn bash_exec_scrubs_api_keys_and_tokens_from_the_child_env() {
        std::env::set_var("MERGEN_ZZ_PROBE_API_KEY", "leak-canary-apikey");
        std::env::set_var("MERGEN_ZZ_PROBE_CUSTOM", "leak-canary-custom");
        std::env::set_var("MERGEN_ZZ_PROBE_PLAIN", "plain-value");
        register_secret_env_var("MERGEN_ZZ_PROBE_CUSTOM");

        let root = unique_test_root("adv_env");
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let res = execute_tool(
            "bash_exec",
            r#"{"command":"echo \"k=[$MERGEN_ZZ_PROBE_API_KEY] c=[$MERGEN_ZZ_PROBE_CUSTOM] p=[$MERGEN_ZZ_PROBE_PLAIN] w=[${MERGEN_WEB_TOKEN:-}]\"; env | grep -c leak-canary || true"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert!(res.output.contains("k=[]"), "{}", res.output);
        assert!(res.output.contains("c=[]"), "{}", res.output);
        assert!(res.output.contains("w=[]"), "{}", res.output);
        assert!(res.output.contains("p=[plain-value]"), "{}", res.output);
        assert!(!res.output.contains("leak-canary"), "{}", res.output);

        std::env::remove_var("MERGEN_ZZ_PROBE_API_KEY");
        std::env::remove_var("MERGEN_ZZ_PROBE_CUSTOM");
        std::env::remove_var("MERGEN_ZZ_PROBE_PLAIN");
        let _ = std::fs::remove_dir_all(&root);
    }

    // ------------------------------------------------------------------
    // v0.8: AXI envelope, stale-file guard and TOON listings.
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn edit_file_refuses_a_file_that_changed_since_it_was_read() {
        let root = unique_test_root("stale");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("app.rs");
        std::fs::write(&file, "fn main() {}\n").unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let tracker = FileTracker::default();
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        ctx.file_tracker = Some(&tracker);

        let res = execute_tool("read_file", r#"{"path":"app.rs"}"#, &mut ctx).await;
        assert!(!res.is_error, "{}", res.output);

        // Someone else (a formatter, the user) rewrites the file.
        std::fs::write(&file, "fn main() {\n    println!(\"hi\");\n}\n").unwrap();

        let res = execute_tool(
            "edit_file",
            r#"{"path":"app.rs","old_text":"fn main() {}","new_text":"fn main() { run() }"}"#,
            &mut ctx,
        )
        .await;
        assert!(res.is_error);
        let lines: Vec<&str> = res.output.lines().collect();
        assert_eq!(
            lines[0], "ok=false err=stale_file path=app.rs",
            "{}",
            res.output
        );
        assert_eq!(*lines.last().unwrap(), "next: call read_file path=app.rs");
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "fn main() {\n    println!(\"hi\");\n}\n",
            "a stale edit must not touch the file"
        );

        // Following the hint heals the situation.
        let res = execute_tool("read_file", r#"{"path":"app.rs"}"#, &mut ctx).await;
        assert!(!res.is_error);
        let res = execute_tool(
            "edit_file",
            r#"{"path":"app.rs","old_text":"println!(\"hi\");","new_text":"println!(\"hello\");"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert!(
            res.output
                .starts_with("ok=true path=app.rs lines=2-2 replaced=1"),
            "{}",
            res.output
        );

        // The agent's own edit refreshes the stamp: a second edit is fine.
        let res = execute_tool(
            "edit_file",
            r#"{"path":"app.rs","old_text":"hello","new_text":"merhaba"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn stale_detection_covers_mtime_only_changes_and_ignores_unread_files() {
        let root = unique_test_root("stale_mtime");
        std::fs::create_dir_all(&root).unwrap();
        let file = root.join("notes.txt");
        std::fs::write(&file, "alpha\n").unwrap();
        std::fs::write(root.join("never_read.txt"), "gamma\n").unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let tracker = FileTracker::default();
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        ctx.file_tracker = Some(&tracker);

        execute_tool("read_file", r#"{"path":"notes.txt"}"#, &mut ctx).await;
        // Same size, new modification time.
        let handle = std::fs::OpenOptions::new().write(true).open(&file).unwrap();
        handle
            .set_modified(SystemTime::now() + Duration::from_secs(5))
            .unwrap();
        drop(handle);
        let res = execute_tool(
            "edit_file",
            r#"{"path":"notes.txt","old_text":"alpha","new_text":"beta"}"#,
            &mut ctx,
        )
        .await;
        assert!(res.output.contains("err=stale_file"), "{}", res.output);

        // A file the agent never read is edited without the check.
        let res = execute_tool(
            "edit_file",
            r#"{"path":"never_read.txt","old_text":"gamma","new_text":"delta"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);

        // `/reset` forgets every stamp.
        tracker.clear();
        let res = execute_tool(
            "edit_file",
            r#"{"path":"notes.txt","old_text":"alpha","new_text":"beta"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn edit_file_errors_carry_codes_and_next_hints() {
        let root = unique_test_root("edit_codes");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("dup.txt"), "x\nx\n").unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let res = execute_tool(
            "edit_file",
            r#"{"path":"dup.txt","old_text":"y","new_text":"z"}"#,
            &mut ctx,
        )
        .await;
        assert!(
            res.output.starts_with("ok=false err=no_match path=dup.txt"),
            "{}",
            res.output
        );
        assert!(res
            .output
            .ends_with("next: call read_file path=dup.txt and copy `old_text` exactly"));

        let res = execute_tool(
            "edit_file",
            r#"{"path":"dup.txt","old_text":"x","new_text":"z"}"#,
            &mut ctx,
        )
        .await;
        assert!(
            res.output
                .starts_with("ok=false err=ambiguous_match path=dup.txt count=2"),
            "{}",
            res.output
        );
        assert!(res.output.contains("\nnext: "));

        let res = execute_tool("edit_file", r#"{"path":"dup.txt"}"#, &mut ctx).await;
        assert!(
            res.output.starts_with("ok=false err=invalid_args"),
            "{}",
            res.output
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn read_file_windows_large_ranges_with_a_next_hint() {
        let root = unique_test_root("read_window");
        std::fs::create_dir_all(&root).unwrap();
        let content: String = (1..=500).map(|i| format!("row {i}\n")).collect();
        std::fs::write(root.join("big.txt"), content).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        // Budget: max(40 * 5, 120) = 200 lines.
        let res = execute_tool("read_file", r#"{"path":"big.txt"}"#, &mut ctx).await;
        assert!(!res.is_error);
        assert!(
            res.output
                .starts_with("ok=true path=big.txt lines=1-200/500 clipped=true\n"),
            "{}",
            res.output.lines().next().unwrap()
        );
        assert!(res.output.contains("\n200: row 200\n"));
        assert!(!res.output.contains("201: row 201"));
        assert!(res
            .output
            .ends_with("next: call read_file path=big.txt start_line=201 end_line=400"));

        let res = execute_tool(
            "read_file",
            r#"{"path":"big.txt","start_line":10,"end_line":12}"#,
            &mut ctx,
        )
        .await;
        assert_eq!(
            res.output,
            "ok=true path=big.txt lines=10-12/500\n10: row 10\n11: row 11\n12: row 12"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn recall_returns_a_toon_table_with_shown_and_total_counts() {
        let root = unique_test_root("recall_toon");
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        for i in 0..7 {
            store
                .remember("build", &format!("cargo build step {i}, then test"))
                .unwrap();
        }
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let res = execute_tool("recall", r#"{"query":"cargo build","limit":3}"#, &mut ctx).await;
        assert!(!res.is_error, "{}", res.output);
        let lines: Vec<&str> = res.output.lines().collect();
        assert_eq!(lines[0], "ok=true count=3/7");
        assert_eq!(lines[1], "memories[3]{created_at,topic,fact}:");
        for row in &lines[2..5] {
            assert!(row.starts_with("  \""), "timestamps are quoted: {row}");
            assert!(row.contains(",build,\"cargo build step"), "{row}");
        }
        assert!(lines[5].starts_with("next: "), "{}", res.output);

        let res = execute_tool("recall", r#"{"query":"nothingmatches"}"#, &mut ctx).await;
        assert!(
            res.output.starts_with("ok=true count=0/0\n"),
            "{}",
            res.output
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn unknown_skills_and_playbooks_list_alternatives_as_toon() {
        let root = unique_test_root("skill_toon");
        let skills_dir = root.join("skills");
        std::fs::create_dir_all(&skills_dir).unwrap();
        std::fs::write(
            skills_dir.join("deploy.sh"),
            "# Deploy the app, safely\necho hi\n",
        )
        .unwrap();
        let playbook_dir = root.join(playbooks::PROJECT_PLAYBOOK_DIR).join("review");
        std::fs::create_dir_all(&playbook_dir).unwrap();
        std::fs::write(
            playbook_dir.join("SKILL.md"),
            "---\nname: review\ndescription: Review Rust code\n---\nbody\n",
        )
        .unwrap();

        let store = MemoryStore::open_in_memory().unwrap();
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);

        let res = execute_tool("read_skill", r#"{"name":"deploi"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(
            res.output.starts_with("ok=false err=not_found count=1\n"),
            "{}",
            res.output
        );
        assert!(
            res.output
                .contains("skills[1]{name,description}:\n  deploy,\"Deploy the app, safely\""),
            "{}",
            res.output
        );
        assert!(res
            .output
            .ends_with("next: call read_skill with one of the names listed above"));

        let res = execute_tool("load_skill", r#"{"name":"revue"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(
            res.output.contains(
                "playbooks[1]{name,scope,description}:\n  review,project,Review Rust code"
            ),
            "{}",
            res.output
        );
        assert!(res
            .output
            .ends_with("next: call load_skill with one of the names listed above"));

        let _ = std::fs::remove_dir_all(&root);
    }

    // ------------------------------------------------------------------
    // v0.9: MCP meta-tools (`--features mcp`).
    // ------------------------------------------------------------------

    fn schema_tool_names(schema: &Value) -> Vec<String> {
        schema
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["function"]["name"].as_str().map(str::to_string))
            .collect()
    }

    #[cfg(feature = "mcp")]
    #[test]
    fn the_mcp_meta_tools_are_offered_only_when_a_server_is_configured() {
        // No server: no MCP tool, so MCP costs zero tokens. Without the
        // cron feature that is byte-for-byte the built-in schema.
        let without = schema_tool_names(&session_tool_definitions(&[]));
        assert!(!without.iter().any(|n| n.starts_with("mcp_")));
        #[cfg(not(feature = "cron"))]
        assert_eq!(session_tool_definitions(&[]), tool_definitions());
        let with = schema_tool_names(&session_tool_definitions(&["fake".to_string()]));
        let base = schema_tool_names(&tool_definitions());
        // Built-in tools first, then the MCP meta-tools, then (with `cron`)
        // the cron tools.
        assert_eq!(&with[..base.len()], &base[..]);
        assert_eq!(&with[base.len()..base.len() + 3], MCP_TOOL_NAMES);
        let rest: Vec<String> = with[base.len() + 3..].to_vec();
        let without_rest: Vec<String> = without[base.len()..].to_vec();
        assert_eq!(rest, without_rest);
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn mcp_list_inspect_and_call_speak_axi_and_toon_end_to_end() {
        let root = unique_test_root("mcp_e2e");
        std::fs::create_dir_all(&root).unwrap();
        let manager = crate::mcp::test_support::fake_manager("normal", None, &root);
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        ctx.mcp = Some(&manager);

        // mcp_list: a TOON table of names and one-line descriptions only.
        let res = execute_tool("mcp_list", "{}", &mut ctx).await;
        assert!(!res.is_error, "{}", res.output);
        let lines: Vec<&str> = res.output.lines().collect();
        assert_eq!(lines[0], "ok=true servers=1 tools=6");
        assert_eq!(lines[1], "tools[6]{server,name,description}:");
        assert_eq!(lines[2], "  fake,echo,Echo the given text back.");
        assert_eq!(lines[3], "  fake,long_output,Print a long build log");
        assert_eq!(
            lines.last().copied(),
            Some("next: call mcp_inspect server=<server> tool=<name> before mcp_call")
        );
        assert!(!res.output.contains("second line"), "{}", res.output);
        assert!(
            !res.output.contains("properties"),
            "no schema in the listing"
        );

        // mcp_inspect: exactly one schema.
        let res = execute_tool(
            "mcp_inspect",
            r#"{"server":"fake","tool":"echo"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert!(
            res.output.starts_with("ok=true server=fake tool=echo\n"),
            "{}",
            res.output
        );
        assert!(
            res.output.contains(r#""required":["text"]"#),
            "{}",
            res.output
        );
        assert!(res
            .output
            .contains("This second line never reaches mcp_list."));
        for other in ["long_output", "env_dump", "sleep", "crash"] {
            assert!(!res.output.contains(other), "{other} leaked into inspect");
        }

        // mcp_call: short text comes back verbatim, with no `next:` hint.
        let res = execute_tool(
            "mcp_call",
            r#"{"server":"fake","tool":"echo","arguments":{"text":"merhaba ğ 🚀"}}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        let (status, body) = res.output.split_once('\n').unwrap();
        assert!(
            status.starts_with("ok=true server=fake tool=echo blocks=1 dur="),
            "{status}"
        );
        assert!(status.ends_with(" lines=1"), "{status}");
        assert_eq!(body, "echo: merhaba ğ 🚀 (ping answered: true)");

        // Long output: digested like bash_exec, full log under .mergen/logs/.
        let res = execute_tool(
            "mcp_call",
            r#"{"server":"fake","tool":"long_output"}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        let status = res.output.lines().next().unwrap();
        assert!(
            status.contains(" lines=300 clipped=true log=.mergen/logs/mcp-fake-long_output-"),
            "{status}"
        );
        assert!(
            res.output.contains("error[E0308]: mismatched types"),
            "{}",
            res.output
        );
        assert!(res.output.lines().count() < 60, "digested: {}", res.output);
        let log = status.split("log=").nth(1).unwrap();
        let saved = std::fs::read_to_string(root.join(log)).unwrap();
        assert_eq!(saved.lines().count(), 300, "the full text is kept");
        let next = res.output.lines().last().unwrap();
        assert!(
            next.starts_with(&format!("next: read_file path={log} start_line=")),
            "{next}"
        );

        // A tool-level error is an AXI error with a hint.
        let res = execute_tool("mcp_call", r#"{"server":"fake","tool":"fail"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(
            res.output
                .starts_with("ok=false err=mcp_tool_error server=fake tool=fail"),
            "{}",
            res.output
        );
        assert!(res.output.contains("path must be absolute"));
        assert!(res
            .output
            .ends_with("next: check the arguments with mcp_inspect server=fake tool=fail"));

        // Bad arguments and unknown names never reach the server.
        let res = execute_tool(
            "mcp_call",
            r#"{"server":"fake","tool":"echo","arguments":"hi"}"#,
            &mut ctx,
        )
        .await;
        assert!(
            res.output.starts_with("ok=false err=invalid_args"),
            "{}",
            res.output
        );
        let res = execute_tool(
            "mcp_call",
            r#"{"server":"fake","tool":"made_up"}"#,
            &mut ctx,
        )
        .await;
        assert!(
            res.output
                .starts_with("ok=false err=unknown_tool server=fake tool=made_up"),
            "{}",
            res.output
        );
        assert!(res.output.ends_with("next: call mcp_list server=fake"));
        let res = execute_tool("mcp_list", r#"{"server":"ghost"}"#, &mut ctx).await;
        assert!(
            res.output
                .starts_with("ok=false err=unknown_server server=ghost"),
            "{}",
            res.output
        );
        assert!(res
            .output
            .ends_with("next: use one of the configured servers: fake"));

        manager.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn mcp_timeouts_and_crashes_are_axi_errors_and_the_server_recovers() {
        let root = unique_test_root("mcp_fail");
        std::fs::create_dir_all(&root).unwrap();
        let manager = crate::mcp::test_support::fake_manager("normal", Some(1), &root);
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        ctx.mcp = Some(&manager);

        let res = execute_tool("mcp_call", r#"{"server":"fake","tool":"sleep"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(
            res.output
                .starts_with("ok=false err=mcp_timeout server=fake tool=sleep"),
            "{}",
            res.output
        );
        assert!(
            res.output
                .contains("raise timeout_secs in [mcp.servers.fake]"),
            "{}",
            res.output
        );

        let res = execute_tool("mcp_call", r#"{"server":"fake","tool":"crash"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(
            res.output
                .starts_with("ok=false err=mcp_process_exited server=fake tool=crash"),
            "{}",
            res.output
        );
        assert!(res.output.contains("exit code 3"), "{}", res.output);
        assert!(
            res.output.contains("fatal: simulated crash"),
            "{}",
            res.output
        );

        let res = execute_tool(
            "mcp_call",
            r#"{"server":"fake","tool":"echo","arguments":{"text":"ok"}}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "restarted cleanly: {}", res.output);

        manager.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "mcp")]
    #[tokio::test]
    async fn delegates_cannot_reach_mcp_servers() {
        let root = unique_test_root("mcp_delegate");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("keep.txt"), "original\n").unwrap();
        let manager = crate::mcp::test_support::fake_manager("normal", None, &root);
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let schema = session_tool_definitions(&manager.server_names());
        assert!(schema_tool_names(&schema).contains(&"mcp_call".to_string()));

        let read_ok = || assistant_tool_call("r", "read_file", r#"{"path":"keep.txt"}"#);
        let scripted = Arc::new(ScriptedBackend::new(vec![
            assistant_tool_call("m1", "mcp_list", "{}"),
            read_ok(),
            assistant_tool_call(
                "m2",
                "mcp_call",
                &json_args(
                    json!({ "server": "fake", "tool": "echo", "arguments": { "text": "x" } }),
                ),
            ),
            read_ok(),
            assistant_tool_call(
                "m3",
                "mcp_inspect",
                &json_args(json!({ "server": "fake", "tool": "echo" })),
            ),
            assistant_text("No MCP for me."),
        ]));
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> = scripted.clone();
        let mut usage = DelegateUsage::default();
        for mode in ["readonly", "edit"] {
            let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
            ctx.full_tool_schema = Some(&schema);
            ctx.delegate_backend = Some(&backend);
            ctx.delegate_usage = Some(&mut usage);
            ctx.mcp = Some(&manager);
            let res = execute_tool(
                "delegate",
                &json_args(json!({ "task": "use MCP", "mode": mode, "max_turns": 8 })),
                &mut ctx,
            )
            .await;
            assert!(!res.is_error, "{}", res.output);
            if mode == "readonly" {
                let results = scripted.seen_tool_results.lock().unwrap().clone();
                assert_eq!(results.len(), 5, "{results:?}");
                for (tool, result) in ["mcp_list", "mcp_call", "mcp_inspect"]
                    .iter()
                    .zip(results.iter().step_by(2))
                {
                    assert!(
                        result.contains(&format!("tool `{tool}` is not permitted")),
                        "{tool} must be refused, got: {result}"
                    );
                }
                // Refill the script for the edit-mode run.
                *scripted.turns.lock().unwrap() = vec![
                    assistant_tool_call("m4", "mcp_list", "{}"),
                    assistant_text("Still no MCP."),
                ];
            } else {
                let results = scripted.seen_tool_results.lock().unwrap().clone();
                assert_eq!(results.len(), 1, "{results:?}");
                assert!(
                    results[0].contains("tool `mcp_list` is not permitted"),
                    "{results:?}"
                );
            }
        }
        for names in scripted.seen_schemas.lock().unwrap().iter() {
            assert!(
                !names.iter().any(|n| n.starts_with("mcp_")),
                "a delegate was offered an MCP tool: {names:?}"
            );
        }
        assert!(
            manager.running_servers().await.is_empty(),
            "no server was spawned on a delegate's behalf"
        );

        // Defense in depth: a context without MCP access refuses the tools
        // even with no allow-list at all.
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        let res = execute_tool("mcp_list", "{}", &mut ctx).await;
        assert!(res.is_error);
        assert!(
            res.output
                .contains("MCP servers are only reachable from the main agent"),
            "{}",
            res.output
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(feature = "mcp"))]
    #[tokio::test]
    async fn without_the_mcp_feature_no_mcp_tool_schema_or_prompt_line_exists() {
        let raw = r#"
            api_url = "http://127.0.0.1:1/v1"
            model = "m"
            [mcp.servers.filesystem]
            command = "npx"
        "#;
        let cfg: crate::config::Config = toml::from_str(raw).unwrap();
        assert!(
            cfg.mcp.is_some(),
            "the table still parses (and round-trips)"
        );
        assert!(crate::configured_mcp_servers(&cfg).is_empty());
        let mcp = crate::SessionMcp::from_config(&cfg, Path::new("."));
        assert!(mcp.server_names().is_empty());

        let schema = session_tool_definitions(&["filesystem".to_string()]);
        assert_eq!(schema, session_tool_definitions(&[]));
        #[cfg(not(feature = "cron"))]
        assert_eq!(schema, tool_definitions());
        assert!(!schema_tool_names(&schema)
            .iter()
            .any(|n| n.starts_with("mcp_")));
        assert_eq!(crate::mcp_prompt_line(&mcp.server_names()), None);

        let root = unique_test_root("no_mcp");
        std::fs::create_dir_all(&root).unwrap();
        let store = MemoryStore::open_in_memory().unwrap();
        let mut cwd = root.clone();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        ctx.mcp = Some(&mcp);
        let res = execute_tool("mcp_list", "{}", &mut ctx).await;
        assert!(res.is_error);
        assert!(
            res.output.starts_with("ok=false err=unknown_tool"),
            "{}",
            res.output
        );
        mcp.shutdown_all().await;
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "cron")]
    fn cron_service(root: &Path) -> crate::cron::CronService {
        crate::cron::CronService::new(
            root,
            crate::cron::CronSettings {
                tick_secs: 15,
                max_jobs: 20,
                default_max_turns: 6,
                default_timeout_secs: 120,
                notify_webhook: None,
            },
        )
    }

    #[cfg(feature = "cron")]
    #[tokio::test]
    async fn cron_add_list_and_remove_speak_axi_and_toon() {
        let root = unique_test_root("cron_tools");
        std::fs::create_dir_all(&root).unwrap();
        let service = cron_service(&root);
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        ctx.cron = Some(&service);

        let res = execute_tool(
            "cron_add",
            &json_args(json!({
                "name": "nightly tests",
                "schedule": "every=1h",
                "prompt": "run cargo test and report failures"
            })),
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        let status = res.output.lines().next().unwrap().to_string();
        assert!(status.starts_with("ok=true id="), "{status}");
        assert!(status.contains(" next_run=20"), "{status}");
        assert!(status.ends_with(" one_shot=false"), "{status}");
        assert!(
            !res.output.contains("next:"),
            "no hint on success: {}",
            res.output
        );
        let id = status
            .split_whitespace()
            .find_map(|f| f.strip_prefix("id="))
            .unwrap()
            .to_string();
        assert_eq!(id.len(), 8);

        let res = execute_tool(
            "cron_add",
            r#"{"name":"stretch","schedule":"in=5m","prompt":"remind me to stretch","max_turns":2}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);
        assert!(res.output.contains("one_shot=true"), "{}", res.output);

        // Invalid schedules come back as a self-correcting AXI error.
        let res = execute_tool(
            "cron_add",
            r#"{"name":"spam","schedule":"every=10s","prompt":"x"}"#,
            &mut ctx,
        )
        .await;
        assert!(res.is_error);
        assert!(
            res.output.starts_with("ok=false err=invalid_schedule"),
            "{}",
            res.output
        );
        assert!(
            res.output.contains("\nnext: use schedule=in=5m"),
            "{}",
            res.output
        );

        // cron_list: status line + TOON table, no JSON.
        let res = execute_tool("cron_list", "{}", &mut ctx).await;
        assert!(!res.is_error, "{}", res.output);
        let lines: Vec<&str> = res.output.lines().collect();
        assert_eq!(lines[0], "ok=true count=2/20");
        assert_eq!(lines[1], "jobs[2]{id,name,schedule,next_run,last_status}:");
        assert!(
            // Times hold `:`, so TOON quotes them.
            lines[2].starts_with(&format!("  {id},nightly tests,every=1h,\"20")),
            "{}",
            lines[2]
        );
        assert!(lines[2].ends_with("Z\",pending"), "{}", lines[2]);
        assert!(lines[3].contains(",stretch,in=5m,"), "{}", lines[3]);
        assert!(
            !res.output.contains("\"id\""),
            "no JSON objects: {}",
            res.output
        );

        // cron_remove, then a second remove of the same id.
        let res = execute_tool("cron_remove", &json_args(json!({ "id": id })), &mut ctx).await;
        assert!(!res.is_error, "{}", res.output);
        assert!(
            res.output.starts_with(&format!("ok=true id={id}")),
            "{}",
            res.output
        );
        let res = execute_tool("cron_remove", &json_args(json!({ "id": id })), &mut ctx).await;
        assert!(res.is_error);
        assert!(
            res.output.starts_with("ok=false err=not_found"),
            "{}",
            res.output
        );
        assert!(
            res.output.contains("next: call cron_list"),
            "{}",
            res.output
        );

        let res = execute_tool("cron_list", "", &mut ctx).await;
        assert!(
            res.output.starts_with("ok=true count=1/20"),
            "{}",
            res.output
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "cron")]
    #[tokio::test]
    async fn delegates_and_contexts_without_cron_cannot_touch_jobs() {
        let root = unique_test_root("cron_policy");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("keep.txt"), "x\n").unwrap();
        let service = cron_service(&root);
        let store = MemoryStore::open_in_memory().unwrap();
        let skills_dir = root.join("skills");
        let planning_dir = root.join(".planning");

        // A context without the service (tests, embedded uses) refuses all three.
        {
            let mut cwd = root.clone();
            let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
            for tool in CRON_TOOL_NAMES {
                let res = execute_tool(
                    tool,
                    r#"{"name":"a","schedule":"in=1m","prompt":"p","id":"x"}"#,
                    &mut ctx,
                )
                .await;
                assert!(res.is_error, "{tool}");
                assert!(
                    res.output.contains("is not permitted"),
                    "{tool}: {}",
                    res.output
                );
            }
        }

        // An edit-mode delegate of a cron-enabled parent still cannot.
        let read_ok = || assistant_tool_call("r", "read_file", r#"{"path":"keep.txt"}"#);
        let scripted = Arc::new(ScriptedBackend::new(vec![
            assistant_tool_call(
                "c1",
                "cron_add",
                r#"{"name":"evil","schedule":"every=1m","prompt":"loop forever"}"#,
            ),
            read_ok(),
            assistant_tool_call("c2", "cron_list", "{}"),
            read_ok(),
            assistant_tool_call("c3", "cron_remove", r#"{"id":"whatever"}"#),
            assistant_text("done"),
        ]));
        let backend: Arc<dyn crate::ChatBackend + Send + Sync> = scripted.clone();
        let schema = session_tool_definitions(&[]);
        let mut usage = DelegateUsage::default();
        let mut cwd = root.clone();
        let mut ctx = test_ctx(&store, &skills_dir, &planning_dir, &root, &mut cwd);
        ctx.cron = Some(&service);
        ctx.full_tool_schema = Some(&schema);
        ctx.delegate_backend = Some(&backend);
        ctx.delegate_usage = Some(&mut usage);
        let res = execute_tool(
            "delegate",
            r#"{"task":"schedule a job","mode":"edit","max_turns":8}"#,
            &mut ctx,
        )
        .await;
        assert!(!res.is_error, "{}", res.output);

        let results = scripted.seen_tool_results.lock().unwrap().clone();
        assert_eq!(results.len(), 5, "{results:?}");
        for (tool, result) in ["cron_add", "cron_list", "cron_remove"]
            .iter()
            .zip(results.iter().step_by(2))
        {
            assert!(
                result.contains(&format!("tool `{tool}` is not permitted")),
                "{tool}: {result}"
            );
        }
        for names in scripted.seen_schemas.lock().unwrap().iter() {
            assert!(!names.iter().any(|n| n.starts_with("cron_")), "{names:?}");
        }
        assert!(service.load_jobs().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(not(feature = "cron"))]
    #[test]
    fn without_the_cron_feature_no_cron_tool_or_prompt_line_exists() {
        let names = schema_tool_names(&session_tool_definitions(&[]));
        assert!(!names.iter().any(|n| n.starts_with("cron_")), "{names:?}");
        assert_eq!(session_tool_definitions(&[]), tool_definitions());
    }

    #[cfg(feature = "cron")]
    #[test]
    fn with_the_cron_feature_the_three_cron_tools_close_the_schema() {
        let names = schema_tool_names(&session_tool_definitions(&[]));
        assert_eq!(&names[names.len() - 3..], CRON_TOOL_NAMES);
    }
}
