//! Deterministic verification gate.
//!
//! With `[verify]` configured, a turn that changed files is not finished
//! when the model says so: Mergen first checks it itself.
//!
//! 1. **Scope hook** (`allowed_paths`): every file the turn changed must sit
//!    under one of the allowed prefixes.
//! 2. **Command hook** (`command`): the command must exit 0. It runs like
//!    `bash_exec` (secret-scrubbed environment, hard timeout), in the
//!    agent's cwd.
//!
//! A pass costs nothing: no message is added and the model is not called
//! again. A failure is fed back as one short `[VERIFY_FAILED] ...` message
//! (error lines only, the full log under `.mergen/logs/`) and the model
//! gets another round, at most `max_retries` times; then the turn ends as
//! `verify_failed`.
//!
//! "Changed files" means a successful `write_file` / `edit_file`, an
//! edit-mode `delegate`, or a new entry in `git status --porcelain`. The
//! porcelain snapshot is only taken before a tool that can change files
//! behind Mergen's back (`bash_exec`, `delegate`, `mcp_call`), so chat and
//! read-only turns never spawn a process and never run the gate.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

use crate::config::Config;
use crate::tools::{self, ShellError, ToolContext};

/// Default wall-clock limit of the verify command.
pub(crate) const DEFAULT_TIMEOUT_SECS: u64 = 60;
const MAX_TIMEOUT_SECS: u64 = 1_800;
/// Default number of failures fed back before the turn stops.
pub(crate) const DEFAULT_MAX_RETRIES: u32 = 2;
const MAX_RETRIES_CAP: u32 = 10;
/// Lines kept when no error line is recognised.
const TAIL_LINES: usize = 15;
/// Upper bound of the error summary (about 100 tokens).
const SUMMARY_CHARS: usize = 400;
/// Directories Mergen itself writes to; changes there never trigger or
/// fail the gate.
const IGNORED_PREFIXES: &[&str] = &[".mergen/", ".planning/"];
/// Tools that can change files without Mergen knowing which ones.
const OPAQUE_TOOLS: &[&str] = &["bash_exec", "delegate", "mcp_call", "checkpoint_start"];

/// `[verify]`, resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VerifyGate {
    pub(crate) command: Option<String>,
    pub(crate) timeout_secs: u64,
    pub(crate) max_retries: u32,
    /// Normalised prefixes (`src/`), or exact files (`Cargo.toml`).
    pub(crate) allowed_paths: Vec<String>,
    /// Extra directory to ignore (the evidence trail, when it lives in the
    /// repository), relative to the workspace.
    pub(crate) ignored_dir: Option<String>,
}

impl VerifyGate {
    /// The gate of `cfg`, or `None` when it has neither a command nor a
    /// path scope.
    pub(crate) fn from_config(cfg: &Config, workspace_root: &Path) -> Option<Self> {
        let section = cfg.verify.as_ref()?;
        let command = section
            .command
            .as_deref()
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(str::to_string);
        let allowed_paths: Vec<String> = section
            .allowed_paths
            .iter()
            .flatten()
            .map(|p| normalize_rel(p))
            .filter(|p| !p.is_empty())
            .collect();
        if command.is_none() && allowed_paths.is_empty() {
            return None;
        }
        let ignored_dir = crate::evidence::trace_dir(cfg, workspace_root).and_then(|dir| {
            dir.strip_prefix(workspace_root)
                .ok()
                .map(|rel| format!("{}/", normalize_rel(&rel.display().to_string())))
        });
        Some(Self {
            command,
            timeout_secs: section
                .timeout_secs
                .unwrap_or(DEFAULT_TIMEOUT_SECS)
                .clamp(1, MAX_TIMEOUT_SECS),
            max_retries: section
                .max_retries
                .unwrap_or(DEFAULT_MAX_RETRIES)
                .min(MAX_RETRIES_CAP),
            allowed_paths,
            ignored_dir,
        })
    }

    fn ignored(&self, path: &str) -> bool {
        IGNORED_PREFIXES.iter().any(|p| path.starts_with(p))
            || self
                .ignored_dir
                .as_deref()
                .is_some_and(|dir| path.starts_with(dir))
    }

    fn allowed(&self, path: &str) -> bool {
        self.allowed_paths.iter().any(|allowed| {
            if allowed.ends_with('/') {
                path.starts_with(allowed.as_str()) || format!("{path}/") == *allowed
            } else {
                path == allowed || path.starts_with(&format!("{allowed}/"))
            }
        })
    }
}

/// `git status --porcelain` at some moment, relative to the repository root.
#[derive(Debug, Clone, PartialEq, Eq)]
struct GitSnapshot {
    toplevel: PathBuf,
    entries: BTreeSet<String>,
}

/// What one turn did, as far as the gate is concerned.
#[derive(Debug, Default)]
pub(crate) struct GateState {
    /// Porcelain before the first opaque tool (`None`: none ran yet, or the
    /// cwd is not a git repository).
    before: Option<GitSnapshot>,
    snapshot_taken: bool,
    /// Absolute paths written by `write_file` / `edit_file`.
    written: BTreeSet<PathBuf>,
    /// A tool reported a change. Sticky: after a failed check the next
    /// "done" is verified again even if nothing else changed.
    modified: bool,
    /// Failed checks so far in this turn.
    pub(crate) failures: u32,
}

impl GateState {
    /// Called before each tool: takes the porcelain snapshot before the
    /// first tool that can change files without telling Mergen which.
    pub(crate) async fn before_tool(&mut self, tool: &str, cwd: &Path) {
        if self.snapshot_taken || !OPAQUE_TOOLS.contains(&tool) {
            return;
        }
        self.snapshot_taken = true;
        self.before = git_snapshot(cwd).await;
    }

    /// Called after each tool that ran without error.
    pub(crate) fn after_tool(&mut self, tool: &str, args_json: &str, cwd: &Path) {
        match tool {
            "write_file" | "edit_file" => {
                self.modified = true;
                if let Some(path) = arg_str(args_json, "path") {
                    let path = Path::new(&path);
                    self.written.insert(if path.is_absolute() {
                        path.to_path_buf()
                    } else {
                        cwd.join(path)
                    });
                }
            }
            "delegate" if arg_str(args_json, "mode").as_deref() == Some("edit") => {
                self.modified = true;
            }
            _ => {}
        }
    }
}

/// The result of one check.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Verdict {
    /// Nothing changed: the gate did not run.
    Skipped,
    Passed(Check),
    Failed(Check),
}

/// One run of the hooks.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Check {
    /// `cargo check`, or `scope:allowed_paths`.
    pub(crate) hook: String,
    pub(crate) exit_code: Option<i32>,
    /// Raw output (command output, or the list of out-of-scope files).
    pub(crate) output: String,
    /// Full log under `.mergen/logs/`, for a failed command.
    pub(crate) log_path: Option<String>,
    /// The `[VERIFY_FAILED] ...` message for the model (empty on a pass).
    pub(crate) feedback: String,
    pub(crate) duration: Duration,
}

/// What a surface shows the user about a check.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct VerifyEvent {
    pub(crate) passed: bool,
    /// 1-based number of this check in the turn.
    pub(crate) attempt: u32,
    pub(crate) max_retries: u32,
    /// `true` when the turn stops here with `verify_failed`.
    pub(crate) gave_up: bool,
    pub(crate) hook: String,
    pub(crate) message: String,
}

impl VerifyGate {
    /// Runs the hooks if the turn changed files.
    pub(crate) async fn check(&self, state: &mut GateState, ctx: &ToolContext<'_>) -> Verdict {
        let cwd = ctx.cwd.as_path();
        // No file tool ran and no opaque tool was preceded by a snapshot:
        // nothing can have changed, and no process is spawned.
        if state.before.is_none() && !state.modified {
            return Verdict::Skipped;
        }
        let after = git_snapshot(cwd).await;
        let mut changed: BTreeSet<String> = BTreeSet::new();
        if let (Some(before), Some(after)) = (&state.before, &after) {
            changed.extend(
                after
                    .entries
                    .difference(&before.entries)
                    .filter_map(|line| porcelain_path(line)),
            );
        }
        let base = after
            .as_ref()
            .map(|a| a.toplevel.clone())
            .unwrap_or_else(|| ctx.workspace_root.to_path_buf());
        changed.extend(state.written.iter().map(|path| relative_to(path, &base)));
        changed.retain(|path| !self.ignored(path));

        if !state.modified && changed.is_empty() {
            return Verdict::Skipped;
        }
        state.modified = true;

        let outside: Vec<&String> = if self.allowed_paths.is_empty() {
            Vec::new()
        } else {
            changed.iter().filter(|p| !self.allowed(p)).collect()
        };
        if !outside.is_empty() {
            let files = outside
                .iter()
                .map(|p| p.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Verdict::Failed(Check {
                hook: "scope:allowed_paths".to_string(),
                exit_code: None,
                output: files.clone(),
                log_path: None,
                feedback: format!(
                    "[VERIFY_FAILED] out-of-scope file modified: {files} (allowed: {}). Revert those changes and retry.",
                    self.allowed_paths.join(", ")
                ),
                duration: Duration::ZERO,
            });
        }

        let Some(command) = &self.command else {
            return Verdict::Passed(Check {
                hook: "scope:allowed_paths".to_string(),
                exit_code: None,
                output: changed.into_iter().collect::<Vec<_>>().join("\n"),
                log_path: None,
                feedback: String::new(),
                duration: Duration::ZERO,
            });
        };

        match tools::run_shell(command, cwd, self.timeout_secs).await {
            Ok(output) => {
                let mut text = output.stdout;
                if !output.stderr.is_empty() {
                    if !text.is_empty() && !text.ends_with('\n') {
                        text.push('\n');
                    }
                    text.push_str(&output.stderr);
                }
                if output.success {
                    return Verdict::Passed(Check {
                        hook: command.clone(),
                        exit_code: output.code,
                        output: text,
                        log_path: None,
                        feedback: String::new(),
                        duration: output.duration,
                    });
                }
                let code = output
                    .code
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "a signal".to_string());
                let (log_path, feedback) =
                    failure_feedback(ctx, command, &format!("exited with {code}"), &text);
                Verdict::Failed(Check {
                    hook: command.clone(),
                    exit_code: output.code,
                    output: text,
                    log_path,
                    feedback,
                    duration: output.duration,
                })
            }
            Err(ShellError::Timeout(elapsed)) => {
                let text = format!("verify command timed out after {}s", self.timeout_secs);
                let (log_path, feedback) = failure_feedback(
                    ctx,
                    command,
                    &format!("timed out after {}s", self.timeout_secs),
                    &text,
                );
                Verdict::Failed(Check {
                    hook: command.clone(),
                    exit_code: None,
                    output: text,
                    log_path,
                    feedback,
                    duration: elapsed,
                })
            }
            Err(ShellError::Spawn(err)) => Verdict::Failed(Check {
                hook: command.clone(),
                exit_code: None,
                output: err.clone(),
                log_path: None,
                feedback: format!("[VERIFY_FAILED] {command} could not start: {err}."),
                duration: Duration::ZERO,
            }),
        }
    }
}

/// Saves the full output and builds the short message for the model.
fn failure_feedback(
    ctx: &ToolContext<'_>,
    command: &str,
    what: &str,
    output: &str,
) -> (Option<String>, String) {
    let log = tools::save_log(ctx, "verify", output).ok();
    let summary = compact_errors(output);
    let log_part = log
        .as_deref()
        .map(|path| format!(" Full log: {path}."))
        .unwrap_or_default();
    (
        log,
        format!("[VERIFY_FAILED] {command} {what}. Errors: {summary}.{log_part} Fix and retry."),
    )
}

/// The error lines of a build/test log (plus `-->` locations), or its last
/// [`TAIL_LINES`] lines, on one line of at most [`SUMMARY_CHARS`] characters.
pub(crate) fn compact_errors(output: &str) -> String {
    let lines: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let mut picked: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| crate::axi::is_error_line(l) || l.starts_with("-->"))
        .collect();
    if picked.is_empty() {
        picked = lines[lines.len().saturating_sub(TAIL_LINES)..].to_vec();
    }
    picked.dedup();
    let joined = picked.join(" | ");
    let joined = joined.trim_end_matches('.');
    if joined.is_empty() {
        return "(no output)".to_string();
    }
    if joined.chars().count() <= SUMMARY_CHARS {
        return joined.to_string();
    }
    let mut short: String = joined.chars().take(SUMMARY_CHARS - 1).collect();
    short.push('…');
    short
}

/// `git diff --numstat` of one file as `path +added -removed`, or
/// `path (untracked)`. `None` outside a git repository.
pub(crate) async fn diff_stat(cwd: &Path, path: &str) -> Option<String> {
    let numstat = git(cwd, &["diff", "--numstat", "--", path]).await?;
    if let Some(line) = numstat.lines().next() {
        let mut parts = line.split('\t');
        let (added, removed, file) = (parts.next()?, parts.next()?, parts.next()?);
        return Some(format!("{file} +{added} -{removed}"));
    }
    let status = git(cwd, &["status", "--porcelain", "--", path]).await?;
    let line = status.lines().next()?;
    let file = porcelain_path(line)?;
    Some(if line.starts_with("??") {
        format!("{file} (untracked)")
    } else {
        format!("{file} (staged)")
    })
}

async fn git_snapshot(cwd: &Path) -> Option<GitSnapshot> {
    let toplevel = git(cwd, &["rev-parse", "--show-toplevel"]).await?;
    let status = git(cwd, &["status", "--porcelain=v1", "--untracked-files=all"]).await?;
    Some(GitSnapshot {
        toplevel: PathBuf::from(toplevel.trim()),
        entries: status.lines().map(str::to_string).collect(),
    })
}

/// Runs a read-only git command; `None` on any failure.
async fn git(cwd: &Path, args: &[&str]) -> Option<String> {
    let output = tokio::process::Command::new("git")
        .args(args)
        .current_dir(cwd)
        .kill_on_drop(true)
        .output()
        .await
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The path of a porcelain line (`XY path`, `XY old -> new`, quoted when
/// it holds special characters).
fn porcelain_path(line: &str) -> Option<String> {
    let rest = line.get(3..)?;
    let path = rest.rsplit(" -> ").next()?;
    let path = path.trim().trim_matches('"');
    (!path.is_empty()).then(|| path.to_string())
}

/// `path` relative to `base` (both canonicalised when possible), with `/`.
fn relative_to(path: &Path, base: &Path) -> String {
    let canonical = |p: &Path| {
        std::fs::canonicalize(p).unwrap_or_else(|_| {
            // A deleted file: canonicalise its directory.
            match (p.parent(), p.file_name()) {
                (Some(dir), Some(name)) => std::fs::canonicalize(dir)
                    .map(|d| d.join(name))
                    .unwrap_or_else(|_| p.to_path_buf()),
                _ => p.to_path_buf(),
            }
        })
    };
    let path = canonical(path);
    let base = canonical(base);
    let rel = path.strip_prefix(&base).unwrap_or(&path);
    normalize_rel(&rel.display().to_string())
}

/// `./src\\x/` -> `src/x/`: forward slashes, no leading `./`.
fn normalize_rel(path: &str) -> String {
    let path = path.trim().replace('\\', "/");
    let mut path = path.as_str();
    while let Some(rest) = path.strip_prefix("./") {
        path = rest;
    }
    path.to_string()
}

fn arg_str(args_json: &str, key: &str) -> Option<String> {
    serde_json::from_str::<Value>(args_json)
        .ok()?
        .get(key)?
        .as_str()
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_errors_keeps_error_lines_and_locations_only() {
        let log = "   Compiling demo v0.1.0\nwarning: unused import\nerror[E0308]: mismatched types\n --> src/main.rs:3:18\n  |\n3 |     let x: u8 = \"a\";\n  |                 ^^^ expected `u8`\nerror: could not compile `demo` due to 1 previous error\n";
        assert_eq!(
            compact_errors(log),
            "error[E0308]: mismatched types | --> src/main.rs:3:18 | error: could not compile `demo` due to 1 previous error"
        );
        // No recognisable error: the last 15 lines.
        let plain: String = (1..=40).map(|i| format!("line {i}\n")).collect();
        let summary = compact_errors(&plain);
        assert!(summary.starts_with("line 26 | "), "{summary}");
        assert!(summary.ends_with("line 40"), "{summary}");
        // Bounded, whatever the log.
        let noisy = "error: boom\n".repeat(500) + &"error: x".repeat(300);
        assert!(compact_errors(&noisy).chars().count() <= SUMMARY_CHARS);
        assert_eq!(compact_errors(""), "(no output)");
    }

    #[test]
    fn porcelain_paths_and_scopes_are_normalised() {
        assert_eq!(porcelain_path(" M src/a.rs").as_deref(), Some("src/a.rs"));
        assert_eq!(
            porcelain_path("?? new file.txt").as_deref(),
            Some("new file.txt")
        );
        assert_eq!(
            porcelain_path("R  old.rs -> src/new.rs").as_deref(),
            Some("src/new.rs")
        );
        assert_eq!(
            porcelain_path("?? \"sp ace.rs\"").as_deref(),
            Some("sp ace.rs")
        );

        let gate = VerifyGate {
            command: None,
            timeout_secs: 1,
            max_retries: 2,
            allowed_paths: vec!["src/".into(), "Cargo.toml".into(), "tests".into()],
            ignored_dir: Some("audit/".into()),
        };
        assert!(gate.allowed("src/main.rs"));
        assert!(gate.allowed("src/a/b.rs"));
        assert!(gate.allowed("Cargo.toml"));
        assert!(gate.allowed("tests/it.rs"));
        assert!(!gate.allowed("srcx/main.rs"));
        assert!(!gate.allowed("Cargo.lock"));
        assert!(!gate.allowed("README.md"));
        assert!(gate.ignored(".mergen/logs/x.log"));
        assert!(gate.ignored("audit/run.jsonl"));
        assert!(!gate.ignored("src/main.rs"));
        assert_eq!(normalize_rel("./src\\x/"), "src/x/");
    }
}
