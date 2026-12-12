use crate::delegate::{self, DelegateArgs, DelegateUsage};
use crate::memory::MemoryStore;
use crate::playbooks;
use crate::skills;
use crate::worktree;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

const HEAD_PREVIEW_LINES: usize = 15;
const TAIL_PREVIEW_LINES: usize = 15;
const MAX_PREVIEW_LINE_CHARS: usize = 240;
const DEFAULT_BASH_TIMEOUT_SECS: u64 = 60;
const MAX_BASH_TIMEOUT_SECS: u64 = 300;
const MAX_DIFF_PREVIEW_LINES: usize = 20;

static OFFLOAD_COUNTER: AtomicU64 = AtomicU64::new(0);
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
}

#[derive(Debug, Clone)]
pub struct ToolExecution {
    pub output: String,
    pub is_error: bool,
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
    if name == "bash_exec" {
        return match serde_json::from_str::<BashExecArgs>(args_json) {
            Ok(args) => match run_bash_exec(args, ctx).await {
                Ok(exec) => exec,
                Err(err) => ToolExecution {
                    output: format!("ERROR: {err}"),
                    is_error: true,
                },
            },
            Err(e) => ToolExecution {
                output: format!("ERROR: invalid arguments for bash_exec: {e}"),
                is_error: true,
            },
        };
    }

    let result = match name {
        "read_file" => match serde_json::from_str::<ReadFileArgs>(args_json) {
            Ok(args) => run_read_file(args, ctx).await,
            Err(e) => Err(format!("invalid arguments for read_file: {e}")),
        },
        "write_file" => match serde_json::from_str::<WriteFileArgs>(args_json) {
            Ok(args) => run_write_file(args, ctx).await,
            Err(e) => Err(format!("invalid arguments for write_file: {e}")),
        },
        "edit_file" => match serde_json::from_str::<EditFileArgs>(args_json) {
            Ok(args) => run_edit_file(args, ctx).await,
            Err(e) => Err(format!("invalid arguments for edit_file: {e}")),
        },
        "remember" => match serde_json::from_str::<RememberArgs>(args_json) {
            Ok(args) => ctx.memory.remember(&args.topic, &args.fact),
            Err(e) => Err(format!("invalid arguments for remember: {e}")),
        },
        "recall" => match serde_json::from_str::<RecallArgs>(args_json) {
            Ok(args) => run_recall(args, ctx),
            Err(e) => Err(format!("invalid arguments for recall: {e}")),
        },
        "save_skill" => match serde_json::from_str::<SaveSkillArgs>(args_json) {
            Ok(args) => {
                skills::save_skill(ctx.skills_dir, &args.name, &args.description, &args.script)
            }
            Err(e) => Err(format!("invalid arguments for save_skill: {e}")),
        },
        "read_skill" => match serde_json::from_str::<ReadSkillArgs>(args_json) {
            Ok(args) => run_read_skill(args, ctx),
            Err(e) => Err(format!("invalid arguments for read_skill: {e}")),
        },
        "load_skill" => match serde_json::from_str::<LoadSkillArgs>(args_json) {
            Ok(args) => run_load_skill(args, ctx),
            Err(e) => Err(format!("invalid arguments for load_skill: {e}")),
        },
        "delegate" => match serde_json::from_str::<DelegateArgs>(args_json) {
            Ok(args) => run_delegate(args, ctx).await,
            Err(e) => Err(format!("invalid arguments for delegate: {e}")),
        },
        "checkpoint_start" => match serde_json::from_str::<CheckpointStartArgs>(args_json) {
            Ok(args) => run_checkpoint_start(args, ctx).await,
            Err(e) => Err(format!("invalid arguments for checkpoint_start: {e}")),
        },
        "checkpoint_update" => match serde_json::from_str::<CheckpointUpdateArgs>(args_json) {
            Ok(args) => run_checkpoint_update(args, ctx).await,
            Err(e) => Err(format!("invalid arguments for checkpoint_update: {e}")),
        },
        other => Err(format!("unknown tool `{other}`")),
    };

    match result {
        Ok(output) => ToolExecution {
            output,
            is_error: false,
        },
        Err(err) => ToolExecution {
            output: format!("ERROR: {err}"),
            is_error: true,
        },
    }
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

async fn run_bash_exec(args: BashExecArgs, ctx: &ToolContext<'_>) -> Result<ToolExecution, String> {
    check_safety_guard(&args.command)?;

    let timeout_secs = args
        .timeout_secs
        .unwrap_or(DEFAULT_BASH_TIMEOUT_SECS)
        .clamp(1, MAX_BASH_TIMEOUT_SECS);

    let mut child = Command::new("bash");
    child
        .arg("-c")
        .arg(&args.command)
        .current_dir(ctx.cwd.as_path())
        .kill_on_drop(true);

    let output = tokio::time::timeout(Duration::from_secs(timeout_secs), child.output())
        .await
        .map_err(|_| format!("command timed out after {timeout_secs}s"))?
        .map_err(|e| format!("failed to spawn bash: {e}"))?;

    let is_error = !output.status.success();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    let mut combined = String::new();
    if is_error {
        let code = output
            .status
            .code()
            .map(|c| c.to_string())
            .unwrap_or_else(|| "signal".to_string());
        combined.push_str(&format!("[exit_code={code}]\n"));
    }
    combined.push_str(&stdout);
    if !stderr.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&stderr);
    }

    if combined.trim().is_empty() {
        return Ok(ToolExecution {
            output: "(no output)".to_string(),
            is_error,
        });
    }

    let rendered = clip_or_offload_output(&combined, ctx.max_output_lines, ctx.max_output_chars)?;
    Ok(ToolExecution {
        output: rendered,
        is_error,
    })
}

/// Clips stdout+stderr when it exceeds `max_lines` (default 40) or `max_chars` (default 4000):
/// writes full output to a temp file and returns only the first 15 lines, last 15 lines, and path.
pub fn clip_or_offload_output(
    output: &str,
    max_lines: usize,
    max_chars: usize,
) -> Result<String, String> {
    let lines: Vec<&str> = output.lines().collect();
    let total_lines = lines.len();
    let total_chars = output.chars().count();

    if total_lines <= max_lines && total_chars <= max_chars {
        return Ok(output.to_string());
    }

    let temp_path = offload_to_temp_file(output)?;

    if total_lines <= HEAD_PREVIEW_LINES + TAIL_PREVIEW_LINES {
        let preview = lines
            .iter()
            .map(|l| clip_line(l, MAX_PREVIEW_LINE_CHARS))
            .collect::<Vec<_>>()
            .join("\n");
        return Ok(format!(
            "[output clipped: {total_lines} lines, {total_chars} chars exceeded budget; full output saved to {}]\n{preview}",
            temp_path.display()
        ));
    }

    let head = lines[..HEAD_PREVIEW_LINES]
        .iter()
        .map(|l| clip_line(l, MAX_PREVIEW_LINE_CHARS))
        .collect::<Vec<_>>()
        .join("\n");
    let tail = lines[total_lines - TAIL_PREVIEW_LINES..]
        .iter()
        .map(|l| clip_line(l, MAX_PREVIEW_LINE_CHARS))
        .collect::<Vec<_>>()
        .join("\n");
    let omitted = total_lines - HEAD_PREVIEW_LINES - TAIL_PREVIEW_LINES;

    Ok(format!(
        "[output clipped: {total_lines} lines, {total_chars} chars; full output saved to {}]\n\
         --- first {HEAD_PREVIEW_LINES} lines ---\n\
         {head}\n\
         --- {omitted} lines omitted (inspect full output at {}) ---\n\
         --- last {TAIL_PREVIEW_LINES} lines ---\n\
         {tail}",
        temp_path.display(),
        temp_path.display()
    ))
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

async fn run_read_file(args: ReadFileArgs, ctx: &ToolContext<'_>) -> Result<String, String> {
    let resolved = resolve_path(ctx.cwd, &args.path);
    let content = tokio::fs::read_to_string(&resolved)
        .await
        .map_err(|e| format!("failed to read `{}`: {e}", args.path))?;

    let lines: Vec<&str> = content.lines().collect();
    let total = lines.len();
    if total == 0 {
        return Ok(format!("{} (empty file)", args.path));
    }

    let start = args.start_line.unwrap_or(1).max(1);
    let end = args.end_line.unwrap_or(total).min(total);
    if start > total || start > end {
        return Err(format!(
            "invalid line range {start}..={end} for `{}` ({total} lines)",
            args.path
        ));
    }

    let numbered = lines[start - 1..end]
        .iter()
        .enumerate()
        .map(|(idx, line)| format!("{}: {line}", start + idx))
        .collect::<Vec<_>>()
        .join("\n");

    let line_budget = ctx.max_output_lines.saturating_mul(5).max(120);
    let char_budget = ctx.max_output_chars.saturating_mul(3).max(12_000);
    if numbered.lines().count() > line_budget || numbered.chars().count() > char_budget {
        clip_or_offload_output(&numbered, line_budget, char_budget)
    } else {
        Ok(numbered)
    }
}

async fn run_write_file(args: WriteFileArgs, ctx: &ToolContext<'_>) -> Result<String, String> {
    let path = resolve_path(ctx.cwd, &args.path);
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

    let bytes = args.content.len();
    let lines = args.content.lines().count();
    Ok(format!(
        "Wrote {bytes} bytes ({lines} lines) to `{}`.",
        args.path
    ))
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

    // Depth = 1: a delegate's own tool list never contains `delegate`, so it
    // cannot spawn a further sub-agent.
    debug_assert!(!allowed.contains(&"delegate"));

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
    };

    let result = crate::run_turn_core(
        backend.as_ref(),
        &mut messages,
        ctx,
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

/// Resolves an `edit_file` target against the active workspace/worktree cwd.
/// Relative paths may not escape the workspace root; absolute paths are allowed
/// but must resolve to an existing regular file.
fn resolve_edit_target(cwd: &Path, raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("`path` must not be empty".to_string());
    }

    let requested = Path::new(trimmed);
    let resolved = resolve_path(cwd, trimmed);
    let canonical = std::fs::canonicalize(&resolved)
        .map_err(|e| format!("failed to resolve `{}`: {e}", raw))?;

    if !canonical.is_file() {
        return Err(format!("`{}` is not a regular file", raw));
    }

    if requested.is_relative() {
        let root = std::fs::canonicalize(cwd)
            .map_err(|e| format!("failed to resolve workspace root {}: {e}", cwd.display()))?;
        if !canonical.starts_with(&root) {
            return Err(format!(
                "`{}` resolves outside the active workspace ({})",
                raw,
                root.display()
            ));
        }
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

/// Counts how many lines precede `offset` in `content` (1-based line number).
fn line_number_at(content: &str, offset: usize) -> usize {
    content[..offset].matches('\n').count() + 1
}

async fn run_edit_file(args: EditFileArgs, ctx: &ToolContext<'_>) -> Result<String, String> {
    if args.old_text.is_empty() {
        return Err("`old_text` must not be empty".to_string());
    }
    if args.old_text == args.new_text {
        return Err("`old_text` and `new_text` are identical; nothing to change".to_string());
    }

    let path = resolve_edit_target(ctx.cwd, &args.path)?;
    let content = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| format!("failed to read `{}` as UTF-8 text: {e}", args.path))?;

    let matches: Vec<(usize, usize)> = content
        .match_indices(args.old_text.as_str())
        .map(|(start, matched)| (start, start + matched.len()))
        .collect();

    if matches.is_empty() {
        return Err(format!(
            "`old_text` was not found in `{}`; the file was left unchanged",
            args.path
        ));
    }

    if !args.replace_all && matches.len() > 1 {
        return Err(format!(
            "`old_text` matched {} times in `{}`; include more surrounding context to target a single occurrence, or set `replace_all` to true. The file was left unchanged.",
            matches.len(),
            args.path
        ));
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

    clip_or_offload_output(&rendered, ctx.max_output_lines, ctx.max_output_chars)
}

fn run_recall(args: RecallArgs, ctx: &ToolContext<'_>) -> Result<String, String> {
    let limit = args.limit.unwrap_or(5);
    let hits = ctx.memory.recall(&args.query, limit)?;
    if hits.is_empty() {
        return Ok(format!("No memories matched `{}`.", args.query));
    }

    let formatted = hits
        .into_iter()
        .map(|m| format!("[{} | {}] {}", m.created_at, m.topic, m.fact))
        .collect::<Vec<_>>()
        .join("\n");
    Ok(formatted)
}

fn run_read_skill(args: ReadSkillArgs, ctx: &ToolContext<'_>) -> Result<String, String> {
    let content = skills::read_skill(ctx.skills_dir, &args.name)?;
    let canonical = skills::sanitize_skill_name(&args.name)?;
    ctx.memory.record_skill_usage(&canonical)?;
    Ok(content)
}

/// Loads the full body of a `SKILL.md` playbook (project-local first, then user-global).
fn run_load_skill(args: LoadSkillArgs, ctx: &ToolContext<'_>) -> Result<String, String> {
    let playbook = playbooks::find_playbook(ctx.workspace_root, ctx.home_dir, &args.name)?
        .ok_or_else(|| {
            format!(
                "playbook `{}` not found in {} or {}",
                args.name.trim(),
                playbooks::PROJECT_PLAYBOOK_DIR,
                playbooks::USER_PLAYBOOK_DIR
            )
        })?;

    let body = playbooks::load_playbook_body(&playbook.path)?;
    Ok(format!(
        "# Playbook: {} ({})\n# Source: {}\n\n{body}",
        playbook.name,
        playbook.scope.label(),
        playbook.path.display()
    ))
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

    #[test]
    fn output_clipping_and_offloading_works() {
        let short = "line 1\nline 2\nline 3";
        assert_eq!(clip_or_offload_output(short, 40, 4000).unwrap(), short);

        let long = (1..=100)
            .map(|i| format!("output line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let clipped = clip_or_offload_output(&long, 40, 4000).unwrap();
        assert!(clipped.contains("output line 1"));
        assert!(clipped.contains("output line 15"));
        assert!(!clipped.contains("output line 50"));
        assert!(clipped.contains("output line 86"));
        assert!(clipped.contains("output line 100"));
        assert!(clipped.contains("full output saved to "));

        let marker = "full output saved to ";
        let start = clipped.find(marker).unwrap() + marker.len();
        let end = clipped[start..].find(']').unwrap() + start;
        let saved_path = &clipped[start..end];
        let full = std::fs::read_to_string(saved_path).expect("temp file readable");
        assert_eq!(full, long);
        let _ = std::fs::remove_file(saved_path);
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
        let reported = std::fs::canonicalize(bash_res.output.trim())
            .unwrap_or_else(|_| PathBuf::from(bash_res.output.trim()));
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
    }

    impl ScriptedBackend {
        fn new(turns: Vec<crate::ChatMessage>) -> Self {
            Self {
                turns: std::sync::Mutex::new(turns),
            }
        }
    }

    impl crate::ChatBackend for ScriptedBackend {
        fn chat<'a>(
            &'a self,
            _messages: &'a [crate::ChatMessage],
            _tools_schema: &'a Value,
            _session_id: Option<&'a str>,
        ) -> crate::ChatFuture<'a> {
            Box::pin(async move {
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
        };

        let res = execute_tool("delegate", r#"{"task":"anything"}"#, &mut ctx).await;
        assert!(res.is_error);
        assert!(res.output.contains("not available"));
    }
}
