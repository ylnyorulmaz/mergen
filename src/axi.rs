//! AXI: the three-layer envelope every tool result is wrapped in.
//!
//! ```text
//! ok=false exit=101 dur=4.2s lines=1840 clipped=true      <- 1. status line
//! --- 2 error block(s) in 1840 lines ---                  <- 2. compact body
//! 1203: error[E0308]: mismatched types
//! ...
//! next: read_file path=.mergen/logs/bash-....log start_line=1190 end_line=1260   <- 3. hint
//! ```
//!
//! 1. The status line always comes first: `ok=true|false` plus a few
//!    counters (`exit=`, `dur=`, `lines=`, `count=shown/total`) or, on
//!    failure, a machine-readable `err=<code>`.
//! 2. The body is kept compact: long logs are reduced to their error blocks
//!    (the full log is saved under `.mergen/logs/`), and lists are rendered as
//!    TOON tables (`name[N]{col1,col2}:` followed by one comma-separated row
//!    per line) instead of JSON arrays.
//! 3. A single `next:` line is added only when data was clipped or an error
//!    occurred, telling the model the most useful next step.

use std::fmt::Display;

/// Lines always kept from the end of a long log (summaries live there).
const DIGEST_TAIL_LINES: usize = 6;
/// Lines kept from the start/end of a long log that has no error blocks.
const DIGEST_HEAD_LINES: usize = 15;
/// Context lines kept after an error line (until a blank line).
const ERROR_BLOCK_MAX_LINES: usize = 12;
/// Characters kept from a single log line.
const DIGEST_LINE_CHARS: usize = 240;

/// A tool result: status fields, a compact body and an optional hint.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Envelope {
    pub(crate) ok: bool,
    pub(crate) fields: Vec<(String, String)>,
    pub(crate) body: String,
    pub(crate) next: Option<String>,
}

impl Envelope {
    /// A successful result.
    pub(crate) fn ok(body: impl Into<String>) -> Self {
        Self {
            ok: true,
            fields: Vec::new(),
            body: body.into(),
            next: None,
        }
    }

    /// A failed result with an explicit error code.
    pub(crate) fn error(code: &str, message: impl Into<String>) -> Self {
        Self {
            ok: false,
            fields: vec![("err".to_string(), code.to_string())],
            body: message.into(),
            next: None,
        }
    }

    /// A failed result whose code and hint are derived from the message.
    pub(crate) fn from_error_message(message: impl Into<String>) -> Self {
        let message = message.into();
        let (code, hint) = classify_error(&message);
        Self::error(code, message).with_next_opt(hint.map(str::to_string))
    }

    /// Adds a `key=value` counter to the status line.
    pub(crate) fn field(mut self, key: &str, value: impl Display) -> Self {
        self.fields.push((key.to_string(), value.to_string()));
        self
    }

    /// Sets the `next:` hint.
    pub(crate) fn with_next(mut self, hint: impl Into<String>) -> Self {
        self.next = Some(hint.into());
        self
    }

    fn with_next_opt(mut self, hint: Option<String>) -> Self {
        self.next = hint;
        self
    }

    /// Renders the envelope as the text the model sees.
    pub(crate) fn render(&self) -> String {
        let mut out = format!("ok={}", self.ok);
        for (key, value) in &self.fields {
            out.push(' ');
            out.push_str(key);
            out.push('=');
            out.push_str(&quote_field(value));
        }
        let body = self.body.trim_end();
        if !body.is_empty() {
            out.push('\n');
            out.push_str(body);
        }
        if let Some(next) = &self.next {
            out.push_str("\nnext: ");
            out.push_str(next.trim());
        }
        out
    }
}

/// `String` errors (the `?` operator) become error envelopes.
impl From<String> for Envelope {
    fn from(message: String) -> Self {
        Envelope::from_error_message(message)
    }
}

/// Status-line values stay single tokens: anything with spaces, quotes or
/// `=` is quoted.
fn quote_field(value: &str) -> String {
    let needs_quotes = value.is_empty()
        || value
            .chars()
            .any(|c| c.is_whitespace() || c == '"' || c == '=' || c.is_control());
    if needs_quotes {
        format!("\"{}\"", escape(value))
    } else {
        value.to_string()
    }
}

fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Maps a tool error message to a stable code and, when one helps, a hint.
pub(crate) fn classify_error(message: &str) -> (&'static str, Option<&'static str>) {
    let lower = message.to_ascii_lowercase();
    if lower.contains("is not permitted") {
        (
            "not_permitted",
            Some("use one of the allowed tools listed above"),
        )
    } else if lower.contains("outside the active workspace") {
        ("outside_workspace", Some("use a path inside the workspace"))
    } else if lower.contains("invalid arguments") {
        (
            "invalid_args",
            Some("resend the call with arguments that match the tool schema"),
        )
    } else if lower.contains("timed out") {
        (
            "timeout",
            Some("narrow the command or raise `timeout_secs`"),
        )
    } else if lower.contains("is blocked") {
        ("blocked", Some("use a narrower, non-destructive command"))
    } else if lower.contains("unknown tool") {
        ("unknown_tool", Some("call one of the tools in the schema"))
    } else if lower.contains("not found") || lower.contains("no such file") {
        (
            "not_found",
            Some("check the name or path, e.g. with bash_exec `ls`"),
        )
    } else {
        (
            "failed",
            Some("fix the cause shown above instead of repeating the same call"),
        )
    }
}

/// Renders rows as a TOON table:
///
/// ```text
/// memories[2]{topic,fact}:
///   build,uses cargo
///   style,"tabs, not spaces"
/// ```
///
/// Values are quoted when they contain the delimiter, quotes, structural
/// characters, control characters or edge whitespace, or are empty.
pub(crate) fn toon_table(name: &str, columns: &[&str], rows: &[Vec<String>]) -> String {
    let mut out = format!("{name}[{}]{{{}}}:", rows.len(), columns.join(","));
    for row in rows {
        out.push_str("\n  ");
        let cells: Vec<String> = row.iter().map(|cell| toon_value(cell)).collect();
        out.push_str(&cells.join(","));
    }
    out
}

fn toon_value(value: &str) -> String {
    let needs_quotes = value.is_empty()
        || value.trim() != value
        || value
            .chars()
            .any(|c| matches!(c, ',' | '"' | '\\' | ':' | '[' | ']' | '{' | '}') || c.is_control());
    if needs_quotes {
        format!("\"{}\"", escape(value))
    } else {
        value.to_string()
    }
}

/// A long log reduced to what matters.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LogDigest {
    /// Line-numbered excerpts.
    pub(crate) body: String,
    /// Number of error blocks found (0 means head + tail were kept instead).
    pub(crate) error_blocks: usize,
    /// 1-based inclusive line range worth reading next in the full log.
    pub(crate) focus: (usize, usize),
}

/// Heuristic: does this line start an error report (compiler, test runner,
/// panic, stack trace, package manager)?
pub(crate) fn is_error_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("error")
        || lower.starts_with("fatal")
        || lower.starts_with("traceback")
        || lower.starts_with("failures:")
        || lower.contains(": error:")
        || lower.contains(": error ")
        || lower.contains("exception:")
        || (lower.contains("assertion") && lower.contains("failed"))
        || trimmed.contains("panicked at")
        || trimmed.contains("FAILED")
        || trimmed.starts_with("FAIL ")
        || trimmed.contains("npm ERR!")
}

/// Reduces a long log to its error blocks (plus the last lines, where test
/// runners print their summary), or to head + tail when no error is found.
/// Every kept line carries its 1-based line number so the model can read a
/// precise range of the full log.
pub(crate) fn digest_log(output: &str, budget_lines: usize) -> LogDigest {
    let lines: Vec<&str> = output.lines().collect();
    let total = lines.len();
    let budget = budget_lines.max(DIGEST_TAIL_LINES + 10);

    // Error blocks: the error line, one line of context before it, and the
    // lines after it up to a blank line.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let tail_start = total.saturating_sub(DIGEST_TAIL_LINES);
    for (idx, line) in lines.iter().enumerate() {
        if idx >= tail_start || !is_error_line(line) {
            continue;
        }
        let start = idx.saturating_sub(1);
        let mut end = idx;
        while end + 1 < tail_start
            && end - idx < ERROR_BLOCK_MAX_LINES
            && !lines[end + 1].trim().is_empty()
        {
            end += 1;
        }
        match blocks.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => blocks.push((start, end)),
        }
    }

    let render = |range: (usize, usize)| -> String {
        (range.0..=range.1)
            .map(|i| format!("{}: {}", i + 1, clip_line(lines[i], DIGEST_LINE_CHARS)))
            .collect::<Vec<_>>()
            .join("\n")
    };

    if blocks.is_empty() {
        let head = (0, DIGEST_HEAD_LINES.min(total).saturating_sub(1));
        let tail_from = total.saturating_sub(DIGEST_HEAD_LINES).max(head.1 + 1);
        let mut body = format!("--- no error lines found; first and last lines of {total} ---\n");
        body.push_str(&render(head));
        if tail_from < total {
            let omitted = tail_from - head.1 - 1;
            if omitted > 0 {
                body.push_str(&format!("\n  ... {omitted} lines omitted ..."));
            }
            body.push('\n');
            body.push_str(&render((tail_from, total - 1)));
        }
        let focus_start = (head.1 + 2).min(total.max(1));
        return LogDigest {
            body,
            error_blocks: 0,
            focus: (focus_start, (focus_start + 59).min(total.max(1))),
        };
    }

    let tail = (tail_start, total - 1);
    let mut remaining = budget.saturating_sub(tail.1 - tail.0 + 1);
    let mut shown: Vec<(usize, usize)> = Vec::new();
    for &(start, end) in &blocks {
        if remaining == 0 {
            break;
        }
        let len = (end - start + 1).min(remaining);
        shown.push((start, start + len - 1));
        remaining -= len;
    }
    let hidden_blocks = blocks.len() - shown.len();

    let mut body = format!(
        "--- {} error block(s) in {total} lines (line-numbered excerpts) ---",
        blocks.len()
    );
    let mut cursor = 0usize;
    for &range in shown.iter().chain(std::iter::once(&tail)) {
        if range.0 > cursor {
            body.push_str(&format!("\n  ... {} lines omitted ...", range.0 - cursor));
        }
        body.push('\n');
        body.push_str(&render((range.0.max(cursor), range.1)));
        cursor = range.1 + 1;
    }
    if hidden_blocks > 0 {
        body.push_str(&format!(
            "\n  (+{hidden_blocks} more error block(s) only in the full log)"
        ));
    }

    let first = blocks[0];
    LogDigest {
        body,
        error_blocks: blocks.len(),
        focus: (first.0 + 1, (first.0 + 60).min(total)),
    }
}

fn clip_line(line: &str, max_chars: usize) -> String {
    if line.chars().count() <= max_chars {
        return line.to_string();
    }
    let mut out: String = line.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_renders_status_body_and_hint_in_order() {
        let env = Envelope::ok("hello\n")
            .field("exit", 0)
            .field("dur", "0.3s")
            .field("path", "my file.txt");
        assert_eq!(
            env.render(),
            "ok=true exit=0 dur=0.3s path=\"my file.txt\"\nhello"
        );

        let env = Envelope::error("stale_file", "changed on disk")
            .field("path", "src/a.rs")
            .with_next("call read_file path=src/a.rs");
        assert_eq!(
            env.render(),
            "ok=false err=stale_file path=src/a.rs\nchanged on disk\nnext: call read_file path=src/a.rs"
        );
    }

    #[test]
    fn errors_get_stable_codes_and_hints() {
        let env = Envelope::from("tool `bash_exec` is not permitted in this context".to_string());
        assert!(env.render().starts_with("ok=false err=not_permitted\n"));
        assert!(env.render().contains("\nnext: "));
        assert_eq!(
            classify_error("`../x` resolves outside the active workspace").0,
            "outside_workspace"
        );
        assert_eq!(classify_error("command timed out after 5s").0, "timeout");
        assert_eq!(
            classify_error("invalid arguments for read_file: x").0,
            "invalid_args"
        );
        assert_eq!(
            classify_error("recursive root deletion is blocked").0,
            "blocked"
        );
        assert_eq!(classify_error("skill `x` not found at y").0, "not_found");
        assert_eq!(classify_error("disk on fire").0, "failed");
    }

    #[test]
    fn toon_tables_have_a_typed_header_and_comma_rows() {
        let table = toon_table(
            "memories",
            &["topic", "fact"],
            &[
                vec!["build".to_string(), "uses cargo".to_string()],
                vec!["style".to_string(), "tabs, not spaces".to_string()],
                vec!["time".to_string(), "10:30 \"sharp\"".to_string()],
                vec!["".to_string(), "  padded".to_string()],
            ],
        );
        assert_eq!(
            table,
            "memories[4]{topic,fact}:\n  build,uses cargo\n  style,\"tabs, not spaces\"\n  time,\"10:30 \\\"sharp\\\"\"\n  \"\",\"  padded\""
        );
        assert_eq!(toon_table("items", &["a"], &[]), "items[0]{a}:");
    }

    fn cargo_like_log() -> String {
        let mut log = String::new();
        for i in 0..300 {
            log.push_str(&format!("   Compiling crate{i} v0.1.0\n"));
        }
        log.push_str("error[E0308]: mismatched types\n");
        log.push_str("  --> src/main.rs:10:5\n");
        log.push_str("   |\n");
        log.push_str("10 |     let x: u32 = \"a\";\n");
        log.push('\n');
        for i in 0..200 {
            log.push_str(&format!("test t{i} ... ok\n"));
        }
        log.push_str("thread 'it_works' panicked at src/lib.rs:3:5:\n");
        log.push_str("assertion failed: false\n");
        log.push('\n');
        for i in 0..100 {
            log.push_str(&format!("noise {i}\n"));
        }
        log.push_str("failures:\n    it_works\n\ntest result: FAILED. 200 passed; 1 failed\n");
        log
    }

    #[test]
    fn digest_keeps_error_blocks_and_the_summary_tail() {
        let log = cargo_like_log();
        let digest = digest_log(&log, 40);
        assert_eq!(digest.error_blocks, 2, "{}", digest.body);
        assert!(
            digest.body.contains("301: error[E0308]: mismatched types"),
            "{}",
            digest.body
        );
        assert!(digest.body.contains("302:   --> src/main.rs:10:5"));
        assert!(digest.body.contains("panicked at src/lib.rs:3:5"));
        assert!(digest
            .body
            .contains("test result: FAILED. 200 passed; 1 failed"));
        assert!(
            !digest.body.contains("Compiling crate150"),
            "noise must be dropped"
        );
        assert!(digest.body.contains("lines omitted"));
        assert_eq!(digest.focus.0, 300, "focus starts at the first block");
        assert!(digest.body.lines().count() <= 45, "{}", digest.body);
    }

    #[test]
    fn digest_without_errors_keeps_head_and_tail() {
        let log: String = (1..=500).map(|i| format!("line {i}\n")).collect();
        let digest = digest_log(&log, 40);
        assert_eq!(digest.error_blocks, 0);
        assert!(digest.body.contains("1: line 1\n"));
        assert!(digest.body.contains("500: line 500"));
        assert!(digest.body.contains("470 lines omitted"));
        assert_eq!(digest.focus, (16, 75));
    }

    #[test]
    fn many_error_blocks_respect_the_line_budget() {
        let log: String = (0..400)
            .map(|i| format!("error: problem {i}\n  detail {i}\n\n"))
            .collect();
        let digest = digest_log(&log, 40);
        assert!(digest.body.lines().count() <= 48, "{}", digest.body);
        assert!(digest
            .body
            .contains("more error block(s) only in the full log"));
    }
}
