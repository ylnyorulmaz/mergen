//! Append-only evidence trail ("black box").
//!
//! With `[evidence]` configured, every step of a session or cron run is
//! appended as one JSON line to `<dir>/<run_id>.jsonl` and flushed at once:
//! tool calls, file edits, verification hooks, delegate exits and cron runs.
//! The trail lives entirely outside the model's context: nothing here is
//! ever put into the system prompt or the message history, so it costs no
//! tokens and cannot disturb the prompt cache.
//!
//! Long outputs are not copied: a record keeps a 64-bit FNV-1a hash and a
//! short preview, and points at the `.mergen/logs/` file the AXI envelope
//! already wrote (`log_path`).

use std::fs::File;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::config::Config;

/// Default trace directory, relative to the workspace.
pub(crate) const DEFAULT_DIR: &str = ".mergen/traces";
/// Characters kept from each end of an output in `output_preview`.
const PREVIEW_CHARS: usize = 200;

/// 64-bit FNV-1a, as 16 lowercase hex digits. Deterministic across runs,
/// platforms and builds (unlike `std`'s randomly seeded hasher).
pub(crate) fn fnv1a64_hex(data: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in data {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The whole text when it is short; otherwise its first and last
/// [`PREVIEW_CHARS`] characters around a `…` marker.
pub(crate) fn preview(text: &str) -> String {
    let count = text.chars().count();
    if count <= PREVIEW_CHARS * 2 {
        return text.to_string();
    }
    let head: String = text.chars().take(PREVIEW_CHARS).collect();
    let tail: String = text.chars().skip(count - PREVIEW_CHARS).collect();
    format!("{head} … {tail}")
}

/// What happened in one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum EvidenceKind {
    ToolCall,
    FileEdit,
    VerifyHook,
    DelegateExit,
    /// A whole scheduled job run (`--features cron`).
    #[cfg(feature = "cron")]
    CronRun,
}

/// One line of a trace file.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct EvidenceRecord {
    pub(crate) run_id: String,
    pub(crate) step: u32,
    pub(crate) timestamp_ms: u64,
    pub(crate) kind: EvidenceKind,
    pub(crate) command_or_tool: String,
    pub(crate) exit_code: Option<i32>,
    pub(crate) diff_stat: Option<String>,
    pub(crate) output_hash: String,
    pub(crate) output_preview: String,
    pub(crate) log_path: Option<String>,
    pub(crate) tokens_used: u64,
}

/// The caller's part of a record; the log adds run id, step and time.
#[derive(Debug, Clone)]
pub(crate) struct Step {
    pub(crate) kind: EvidenceKind,
    pub(crate) command_or_tool: String,
    pub(crate) exit_code: Option<i32>,
    pub(crate) diff_stat: Option<String>,
    /// The raw output: hashed and previewed, never stored whole.
    pub(crate) output: String,
    pub(crate) log_path: Option<String>,
    pub(crate) tokens_used: u64,
}

impl Step {
    pub(crate) fn new(
        kind: EvidenceKind,
        command_or_tool: impl Into<String>,
        output: &str,
    ) -> Self {
        Self {
            kind,
            command_or_tool: command_or_tool.into(),
            exit_code: None,
            diff_stat: None,
            output: output.to_string(),
            log_path: None,
            tokens_used: 0,
        }
    }
}

struct RunState {
    run_id: String,
    step: u32,
    /// Opened on the first record, so a run without steps leaves no file.
    file: Option<File>,
    /// Set after a write error, so the error is reported once per run.
    failed: bool,
}

/// The trace of the current run. Shared by a session, its delegates and
/// its verification hooks; `rotate` starts a new run (and file).
pub(crate) struct EvidenceLog {
    dir: PathBuf,
    state: Mutex<RunState>,
}

impl std::fmt::Debug for EvidenceLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EvidenceLog")
            .field("dir", &self.dir)
            .field("run_id", &self.run_id())
            .finish()
    }
}

impl EvidenceLog {
    /// The trail configured by `[evidence]`, or `None` when the table is
    /// absent or `enabled = false`.
    pub(crate) fn from_config(cfg: &Config, workspace_root: &Path, prefix: &str) -> Option<Self> {
        let dir = trace_dir(cfg, workspace_root)?;
        Some(Self::new(dir, new_run_id(prefix)))
    }

    pub(crate) fn new(dir: PathBuf, run_id: String) -> Self {
        Self {
            dir,
            state: Mutex::new(RunState {
                run_id,
                step: 0,
                file: None,
                failed: false,
            }),
        }
    }

    pub(crate) fn run_id(&self) -> String {
        self.state
            .lock()
            .map(|s| s.run_id.clone())
            .unwrap_or_default()
    }

    /// The file of the current run (it may not exist yet).
    pub(crate) fn path(&self) -> PathBuf {
        self.dir.join(format!("{}.jsonl", self.run_id()))
    }

    /// Starts a new run with a fresh id. The previous file is kept.
    pub(crate) fn rotate(&self, prefix: &str) -> String {
        let run_id = new_run_id(prefix);
        if let Ok(mut state) = self.state.lock() {
            *state = RunState {
                run_id: run_id.clone(),
                step: 0,
                file: None,
                failed: false,
            };
        }
        run_id
    }

    /// Appends one record and flushes it. Errors are reported once on
    /// stderr and never interrupt the agent.
    pub(crate) fn record(&self, step: Step) -> Option<EvidenceRecord> {
        let mut state = self.state.lock().ok()?;
        state.step += 1;
        let record = EvidenceRecord {
            run_id: state.run_id.clone(),
            step: state.step,
            timestamp_ms: now_ms(),
            kind: step.kind,
            command_or_tool: step.command_or_tool,
            exit_code: step.exit_code,
            diff_stat: step.diff_stat,
            output_hash: fnv1a64_hex(step.output.as_bytes()),
            output_preview: preview(&step.output),
            log_path: step.log_path,
            tokens_used: step.tokens_used,
        };
        let line = match serde_json::to_string(&record) {
            Ok(line) => line,
            Err(err) => {
                eprintln!("[evidence] failed to encode a record: {err}");
                return None;
            }
        };
        if let Err(err) = self.append(&mut state, &line) {
            if !state.failed {
                eprintln!("[evidence] {err}; this run's trail is incomplete");
            }
            state.failed = true;
        }
        Some(record)
    }

    fn append(&self, state: &mut RunState, line: &str) -> Result<(), String> {
        if state.file.is_none() {
            std::fs::create_dir_all(&self.dir)
                .map_err(|e| format!("failed to create {}: {e}", self.dir.display()))?;
            ignore_mergen_dir(&self.dir);
            let path = self.dir.join(format!("{}.jsonl", state.run_id));
            let file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
                .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
            state.file = Some(file);
        }
        let Some(file) = state.file.as_mut() else {
            return Err("trace file is not open".to_string());
        };
        writeln!(file, "{line}")
            .and_then(|()| file.flush())
            .map_err(|e| format!("failed to append to the trace: {e}"))
    }
}

/// Records one executed tool call: `file_edit` (with a numstat summary)
/// for a successful `write_file` / `edit_file`, `delegate_exit` for a
/// delegate, `tool_call` otherwise. `exit_code` and `log_path` come from
/// the AXI status line (`exit=…`, `log=…`), so the log file the envelope
/// already wrote is referenced instead of copied.
pub(crate) async fn record_tool_step(
    log: &EvidenceLog,
    ctx: &crate::tools::ToolContext<'_>,
    call: &crate::ToolCall,
    exec: &crate::tools::ToolExecution,
    tokens_used: u64,
) {
    let (depth, cwd) = (ctx.depth, ctx.cwd.as_path());
    let (tool, args_json) = (
        call.function.name.as_str(),
        call.function.arguments.as_str(),
    );
    let (output, is_error) = (exec.output.as_str(), exec.is_error);
    let args: serde_json::Value = serde_json::from_str(args_json).unwrap_or_default();
    let arg = |key: &str| args.get(key).and_then(|v| v.as_str()).unwrap_or_default();
    let kind = match tool {
        "write_file" | "edit_file" if !is_error => EvidenceKind::FileEdit,
        "delegate" => EvidenceKind::DelegateExit,
        _ => EvidenceKind::ToolCall,
    };
    let label = match tool {
        "bash_exec" => format!("bash_exec: {}", arg("command")),
        "read_file" | "write_file" | "edit_file" => format!("{tool} {}", arg("path")),
        "delegate" => format!(
            "delegate ({})",
            args.get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("readonly")
        ),
        "mcp_call" => format!("mcp_call {}/{}", arg("server"), arg("tool")),
        "load_skill" | "read_skill" => format!("{tool} {}", arg("name")),
        _ => tool.to_string(),
    };
    let label = if depth > 0 {
        format!("delegate/{label}")
    } else {
        label
    };
    let label: String = if label.chars().count() > 200 {
        label
            .chars()
            .take(199)
            .chain(std::iter::once('…'))
            .collect()
    } else {
        label
    };
    let status = output.lines().next().unwrap_or_default();
    let mut step = Step::new(kind, label, output);
    step.exit_code = status_field(status, "exit").and_then(|v| v.parse().ok());
    step.log_path = status_field(status, "log");
    step.tokens_used = tokens_used;
    if kind == EvidenceKind::FileEdit {
        step.diff_stat = crate::verify::diff_stat(cwd, arg("path")).await;
    }
    log.record(step);
}

/// The value of `key=value` on an AXI status line (quotes removed).
fn status_field(status: &str, key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    let start = status
        .match_indices(&prefix)
        .find(|(i, _)| *i == 0 || status.as_bytes()[i - 1] == b' ')
        .map(|(i, _)| i + prefix.len())?;
    let rest = &status[start..];
    let value = if let Some(quoted) = rest.strip_prefix('"') {
        let end = quoted.find('"').unwrap_or(quoted.len());
        &quoted[..end]
    } else {
        rest.split_whitespace().next().unwrap_or_default()
    };
    (!value.is_empty()).then(|| value.to_string())
}

/// The configured trace directory, or `None` when evidence is off.
pub(crate) fn trace_dir(cfg: &Config, workspace_root: &Path) -> Option<PathBuf> {
    let section = cfg.evidence.as_ref()?;
    if section.enabled == Some(false) {
        return None;
    }
    let dir = section
        .dir
        .as_deref()
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .unwrap_or(DEFAULT_DIR);
    let dir = Path::new(dir);
    Some(if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        workspace_root.join(dir)
    })
}

/// Inside `.mergen/`, make sure the directory stays out of `git status`.
fn ignore_mergen_dir(dir: &Path) {
    for ancestor in dir.ancestors() {
        if ancestor.file_name().and_then(|n| n.to_str()) == Some(".mergen") {
            let ignore = ancestor.join(".gitignore");
            if !ignore.exists() {
                let _ = std::fs::write(ignore, "*\n");
            }
            return;
        }
    }
}

/// `<prefix>-20261213T110000Z-3f9a0c1e`: sortable by time, unique per process.
pub(crate) fn new_run_id(prefix: &str) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(now.as_nanos());
    hasher.write_u32(std::process::id());
    let stamp = format_utc(now.as_secs()).replace(['-', ':'], "");
    format!("{prefix}-{stamp}-{:08x}", hasher.finish() as u32)
}

pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// `2026-12-13T09:05:00Z`.
pub(crate) fn format_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        (rem % 3_600) / 60,
        rem % 60
    )
}

/// Days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's
/// `civil_from_days`).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mergen-evidence-{label}-{nanos}"));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn fnv1a_matches_the_reference_vectors_and_is_deterministic() {
        // Published FNV-1a 64-bit test vectors.
        assert_eq!(fnv1a64_hex(b""), "cbf29ce484222325");
        assert_eq!(fnv1a64_hex(b"a"), "af63dc4c8601ec8c");
        assert_eq!(fnv1a64_hex(b"foobar"), "85944171f73967e8");
        let output = "ok=true exit=0\nall green";
        assert_eq!(
            fnv1a64_hex(output.as_bytes()),
            fnv1a64_hex(output.as_bytes())
        );
        assert_ne!(fnv1a64_hex(b"exit=0"), fnv1a64_hex(b"exit=1"));
    }

    #[test]
    fn previews_keep_both_ends_of_long_output() {
        assert_eq!(preview("short"), "short");
        let long: String = (0..1000)
            .map(|i| char::from(b'a' + (i % 26) as u8))
            .collect();
        let p = preview(&long);
        assert!(p.starts_with(&long[..200]));
        assert!(p.ends_with(&long[800..]));
        assert!(p.contains(" … "));
        // Multi-byte text never splits a character.
        let turkish = "ğüşiöç".repeat(200);
        assert!(preview(&turkish).chars().count() <= 403);
    }

    #[test]
    fn records_are_appended_flushed_and_rotated_into_new_files() {
        let dir = temp_dir("append").join(".mergen/traces");
        let log = EvidenceLog::new(dir.clone(), new_run_id("session"));
        let first_id = log.run_id();
        assert!(!log.path().exists(), "no file before the first step");

        let mut step = Step::new(
            EvidenceKind::ToolCall,
            "bash_exec: ls",
            "ok=true exit=0\na\nb",
        );
        step.exit_code = Some(0);
        step.tokens_used = 1_234;
        let first = log.record(step).unwrap();
        assert_eq!(first.step, 1);
        let mut edit = Step::new(EvidenceKind::FileEdit, "edit_file", "ok=true path=src/a.rs");
        edit.diff_stat = Some("src/a.rs +2 -1".to_string());
        edit.log_path = Some(".mergen/logs/edit-1.log".to_string());
        log.record(edit);

        // Flushed at once: the file is complete while the log is still open.
        let text = std::fs::read_to_string(log.path()).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["run_id"], first_id.as_str());
        assert_eq!(lines[0]["step"], 1);
        assert_eq!(lines[0]["kind"], "tool_call");
        assert_eq!(lines[0]["exit_code"], 0);
        assert_eq!(lines[0]["tokens_used"], 1_234);
        assert_eq!(
            lines[0]["output_hash"],
            fnv1a64_hex("ok=true exit=0\na\nb".as_bytes()).as_str()
        );
        assert_eq!(lines[1]["step"], 2);
        assert_eq!(lines[1]["kind"], "file_edit");
        assert_eq!(lines[1]["diff_stat"], "src/a.rs +2 -1");
        assert_eq!(lines[1]["log_path"], ".mergen/logs/edit-1.log");
        for key in [
            "run_id",
            "step",
            "timestamp_ms",
            "kind",
            "command_or_tool",
            "exit_code",
            "diff_stat",
            "output_hash",
            "output_preview",
            "log_path",
            "tokens_used",
        ] {
            assert!(lines[0].get(key).is_some(), "missing {key}");
        }
        assert!(dir.parent().unwrap().join(".gitignore").exists());

        // A new run never truncates the old file.
        let old_path = log.path();
        let second_id = log.rotate("session");
        assert_ne!(second_id, first_id);
        assert!(second_id.starts_with("session-20"));
        log.record(Step::new(EvidenceKind::VerifyHook, "cargo check", "ok"));
        assert_eq!(std::fs::read_to_string(&old_path).unwrap(), text);
        let new_text = std::fs::read_to_string(log.path()).unwrap();
        assert_eq!(new_text.lines().count(), 1);
        assert!(new_text.contains("\"step\":1"), "steps restart: {new_text}");

        // Reopening the same run id appends instead of overwriting.
        let again = EvidenceLog::new(dir.clone(), second_id);
        again.record(Step::new(EvidenceKind::ToolCall, "recall", "done"));
        assert_eq!(
            std::fs::read_to_string(log.path()).unwrap().lines().count(),
            2
        );
        let _ = std::fs::remove_dir_all(dir.parent().unwrap().parent().unwrap());
    }

    #[test]
    fn evidence_is_off_unless_configured() {
        let root = Path::new("/work");
        let mut cfg: Config = toml::from_str("model = \"m\"")
            .unwrap_or_else(|_| toml::from_str("api_url = \"http://x\"\nmodel = \"m\"").unwrap());
        assert!(trace_dir(&cfg, root).is_none());
        cfg.evidence = Some(crate::config::EvidenceConfig::default());
        assert_eq!(trace_dir(&cfg, root), Some(root.join(".mergen/traces")));
        cfg.evidence = Some(crate::config::EvidenceConfig {
            enabled: Some(false),
            dir: None,
        });
        assert!(trace_dir(&cfg, root).is_none());
        cfg.evidence = Some(crate::config::EvidenceConfig {
            enabled: Some(true),
            dir: Some("audit".to_string()),
        });
        assert_eq!(trace_dir(&cfg, root), Some(root.join("audit")));
    }

    #[test]
    fn utc_formatting_matches_known_dates() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(format_utc(1_797_159_600), "2026-12-13T11:00:00Z");
    }
}
