use crate::memory::MemoryStore;
use crate::skills;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::process::Command;

const HEAD_PREVIEW_LINES: usize = 15;
const TAIL_PREVIEW_LINES: usize = 15;
const MAX_PREVIEW_LINE_CHARS: usize = 240;
const DEFAULT_BASH_TIMEOUT_SECS: u64 = 60;
const MAX_BASH_TIMEOUT_SECS: u64 = 300;

static OFFLOAD_COUNTER: AtomicU64 = AtomicU64::new(0);

pub struct ToolContext<'a> {
    pub memory: &'a MemoryStore,
    pub skills_dir: &'a Path,
    pub max_output_lines: usize,
    pub max_output_chars: usize,
}

/// OpenAI-compatible function tool definitions exposed to the model.
pub fn tool_definitions() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "bash_exec",
                "description": "Execute a bash command. Batch related read-only commands together to minimize round-trips. Long output (> max_output_lines or > 4000 chars) is offloaded to a temp file.",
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

pub async fn execute_tool(name: &str, args_json: &str, ctx: &ToolContext<'_>) -> String {
    let result = match name {
        "bash_exec" => match serde_json::from_str::<BashExecArgs>(args_json) {
            Ok(args) => run_bash_exec(args, ctx).await,
            Err(e) => Err(format!("invalid arguments for bash_exec: {e}")),
        },
        "read_file" => match serde_json::from_str::<ReadFileArgs>(args_json) {
            Ok(args) => run_read_file(args, ctx).await,
            Err(e) => Err(format!("invalid arguments for read_file: {e}")),
        },
        "write_file" => match serde_json::from_str::<WriteFileArgs>(args_json) {
            Ok(args) => run_write_file(args).await,
            Err(e) => Err(format!("invalid arguments for write_file: {e}")),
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
            Ok(args) => skills::save_skill(ctx.skills_dir, &args.name, &args.description, &args.script),
            Err(e) => Err(format!("invalid arguments for save_skill: {e}")),
        },
        "read_skill" => match serde_json::from_str::<ReadSkillArgs>(args_json) {
            Ok(args) => skills::read_skill(ctx.skills_dir, &args.name),
            Err(e) => Err(format!("invalid arguments for read_skill: {e}")),
        },
        other => Err(format!("unknown tool `{other}`")),
    };

    match result {
        Ok(output) => output,
        Err(err) => format!("ERROR: {err}"),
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
        (">/dev/sd", "direct write to block device `/dev/sd*` is blocked"),
        ("> /dev/sd", "direct write to block device `/dev/sd*` is blocked"),
        (">/dev/nvme", "direct write to block device `/dev/nvme*` is blocked"),
        ("> /dev/nvme", "direct write to block device `/dev/nvme*` is blocked"),
        (">/dev/hd", "direct write to block device `/dev/hd*` is blocked"),
        ("> /dev/hd", "direct write to block device `/dev/hd*` is blocked"),
        (">/dev/vd", "direct write to block device `/dev/vd*` is blocked"),
        ("> /dev/vd", "direct write to block device `/dev/vd*` is blocked"),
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

        if cmd == "rm" {
            if is_destructive_rm(&tokens[1..]) {
                return Err(
                    "blocked by runtime safety guard: destructive recursive `rm` on root/home/current directory is not allowed"
                        .to_string(),
                );
            }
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
            "/" | "/*" | "~" | "~/" | "~/*" | "$home" | "$home/" | "$home/*" | "${home}" | "." | "./" | ".." | "../"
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

async fn run_bash_exec(args: BashExecArgs, ctx: &ToolContext<'_>) -> Result<String, String> {
    check_safety_guard(&args.command)?;

    let timeout_secs = args
        .timeout_secs
        .unwrap_or(DEFAULT_BASH_TIMEOUT_SECS)
        .clamp(1, MAX_BASH_TIMEOUT_SECS);

    let mut child = Command::new("bash");
    child.arg("-c").arg(&args.command).kill_on_drop(true);

    let output = tokio::time::timeout(Duration::from_secs(timeout_secs), child.output())
        .await
        .map_err(|_| format!("command timed out after {timeout_secs}s"))?
        .map_err(|e| format!("failed to spawn bash: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    let mut combined = String::new();
    if !output.status.success() {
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
        return Ok("(no output)".to_string());
    }

    clip_or_offload_output(&combined, ctx.max_output_lines, ctx.max_output_chars)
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
        "zerohermes_out_{}_{}_{}.log",
        std::process::id(),
        ts,
        seq
    ));
    std::fs::write(&path, content)
        .map_err(|e| format!("failed to write offloaded output to {}: {e}", path.display()))?;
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

async fn run_read_file(args: ReadFileArgs, ctx: &ToolContext<'_>) -> Result<String, String> {
    let content = tokio::fs::read_to_string(&args.path)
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

async fn run_write_file(args: WriteFileArgs) -> Result<String, String> {
    let path = Path::new(&args.path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| format!("failed to create parent directory for `{}`: {e}", args.path))?;
        }
    }

    tokio::fs::write(path, &args.content)
        .await
        .map_err(|e| format!("failed to write `{}`: {e}", args.path))?;

    let bytes = args.content.len();
    let lines = args.content.lines().count();
    Ok(format!("Wrote {bytes} bytes ({lines} lines) to `{}`.", args.path))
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
