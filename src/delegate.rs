//! In-process `delegate` sub-agent (elephant + goldfish isolation).
//!
//! The delegate runs in the same process and the same event loop as the parent
//! agent, but with its own conversation history, its own reduced tool set and a
//! short fixed system prompt. The parent only ever sees the trimmed final
//! report, so the parent's context stays small.

use serde::Deserialize;
use serde_json::Value;

/// Accumulates token usage and turn counts spent inside delegate sub-agents.
///
/// Kept separate from the session telemetry so the tool context can hand the
/// delegate a mutable sink without borrowing the whole telemetry struct.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct DelegateUsage {
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) turns: u64,
    /// Provider-reported cost of the delegate's calls, and how many had one.
    pub(crate) reported_cost_usd: f64,
    pub(crate) reported_cost_calls: u64,
}

impl DelegateUsage {
    pub(crate) fn merge(&mut self, other: &DelegateUsage) {
        self.prompt_tokens += other.prompt_tokens;
        self.cached_tokens += other.cached_tokens;
        self.completion_tokens += other.completion_tokens;
        self.turns += other.turns;
        self.reported_cost_usd += other.reported_cost_usd;
        self.reported_cost_calls += other.reported_cost_calls;
    }
}

/// Default number of agent turns a delegate may consume.
pub(crate) const DEFAULT_DELEGATE_MAX_TURNS: u32 = 6;

/// Hard ceiling on delegate turns; requests above this are clamped.
pub(crate) const MAX_DELEGATE_MAX_TURNS: u32 = 12;

/// Maximum sub-agent nesting depth. The main agent runs at depth 0 and may
/// delegate; a delegate runs at depth 1 and may not.
pub(crate) const MAX_DELEGATE_DEPTH: u8 = 1;

/// Maximum characters of the delegate's final report returned to the parent.
const MAX_REPORT_CHARS: usize = 4_000;

/// Tools a `readonly` delegate may call.
pub(crate) const READONLY_TOOLS: &[&str] = &["read_file", "load_skill"];

/// Tools an `edit` delegate may call.
///
/// `bash_exec` stays closed in every profile: running builds or commands is the
/// parent's job, which keeps the sub-agent deterministic and sandboxed.
pub(crate) const EDIT_TOOLS: &[&str] = &["read_file", "load_skill", "edit_file", "write_file"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DelegateMode {
    ReadOnly,
    Edit,
}

impl DelegateMode {
    pub(crate) fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "readonly" | "read_only" | "read-only" => Ok(Self::ReadOnly),
            "edit" | "write" => Ok(Self::Edit),
            other => Err(format!(
                "invalid `mode` `{other}`: expected `readonly` or `edit`"
            )),
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::ReadOnly => "readonly",
            Self::Edit => "edit",
        }
    }

    pub(crate) fn allowed_tools(self) -> &'static [&'static str] {
        match self {
            Self::ReadOnly => READONLY_TOOLS,
            Self::Edit => EDIT_TOOLS,
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct DelegateArgs {
    pub(crate) task: String,
    #[serde(default)]
    pub(crate) mode: Option<String>,
    #[serde(default)]
    pub(crate) max_turns: Option<u32>,
    #[serde(default)]
    pub(crate) focus_paths: Option<Vec<String>>,
}

/// Normalized delegate request after validation and clamping.
#[derive(Debug, Clone)]
pub(crate) struct DelegateRequest {
    pub(crate) task: String,
    pub(crate) mode: DelegateMode,
    pub(crate) max_turns: u32,
    pub(crate) focus_paths: Vec<String>,
}

impl DelegateRequest {
    pub(crate) fn from_args(args: DelegateArgs) -> Result<Self, String> {
        let task = args.task.trim().to_string();
        if task.is_empty() {
            return Err("`task` must not be empty".to_string());
        }

        let mode = match args.mode.as_deref() {
            Some(raw) => DelegateMode::parse(raw)?,
            None => DelegateMode::ReadOnly,
        };

        let requested_turns = args.max_turns.unwrap_or(DEFAULT_DELEGATE_MAX_TURNS);
        let max_turns = requested_turns.clamp(1, MAX_DELEGATE_MAX_TURNS);

        let focus_paths = args
            .focus_paths
            .unwrap_or_default()
            .into_iter()
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();

        Ok(Self {
            task,
            mode,
            max_turns,
            focus_paths,
        })
    }
}

/// Builds the delegate's own fixed system prompt.
///
/// The prompt is identical for every delegate except for its mode, so it stays
/// a small, stable prefix that the provider can cache. The task itself is
/// delivered as the first user message, not baked into the system prompt.
pub(crate) fn build_delegate_system_prompt(req: &DelegateRequest) -> String {
    let mut prompt = String::from(
        "You are a focused sub-agent spawned by the main Mergen agent to complete one narrow task.\n\
         You have no conversation history and you cannot ask questions: finish autonomously and answer with a concise report.\n\
         Use only the tools you were given. Cite concrete file paths and line numbers in your report.\n",
    );

    prompt.push_str(&format!("Mode: {}.\n", req.mode.label()));

    match req.mode {
        DelegateMode::ReadOnly => {
            prompt.push_str(
                "This is a read-only investigation: do not attempt to modify any file.\n",
            );
        }
        DelegateMode::Edit => {
            prompt.push_str(
                "This is an editing task: make the requested changes, then report every file you modified.\n",
            );
        }
    }

    prompt.push_str(
        "End with a short report (at most ~15 lines) describing what you found or changed. \
         Do not repeat file contents verbatim.\n",
    );

    prompt
}

/// Builds the delegate's first user message: the task plus any path hints.
pub(crate) fn build_delegate_task_message(req: &DelegateRequest) -> String {
    let mut message = req.task.clone();

    if !req.focus_paths.is_empty() {
        message.push_str(&format!(
            "\n\nStart with these likely-relevant paths: {}",
            req.focus_paths.join(", ")
        ));
    }

    message
}

/// Trims the delegate's final answer to a bounded report for the parent.
pub(crate) fn trim_report(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "(delegate returned an empty report)".to_string();
    }

    if trimmed.chars().count() <= MAX_REPORT_CHARS {
        return trimmed.to_string();
    }

    let mut out: String = trimmed.chars().take(MAX_REPORT_CHARS).collect();
    out.push_str("\n\n[delegate report truncated]");
    out
}

/// Filters a full tool schema down to the names a delegate profile may call.
///
/// Depth = 1 by construction: `delegate` is never part of a delegate's tool
/// list, so a sub-agent can never spawn another sub-agent.
pub(crate) fn filter_tool_schema(full_schema: &Value, allowed: &[&str]) -> Value {
    let Some(tools) = full_schema.as_array() else {
        return Value::Array(Vec::new());
    };

    let filtered: Vec<Value> = tools
        .iter()
        .filter(|tool| {
            tool.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .map(|name| allowed.contains(&name))
                .unwrap_or(false)
        })
        .cloned()
        .collect();

    Value::Array(filtered)
}

/// Renders the delegate result for the parent agent.
pub(crate) fn format_delegate_result(
    req: &DelegateRequest,
    report: &str,
    changed_files: &[String],
    turns: u32,
) -> String {
    let mut out = format!(
        "Delegate finished in {turns} turn(s) (mode: {}, max_turns: {}).\n\n{}",
        req.mode.label(),
        req.max_turns,
        trim_report(report)
    );

    if !changed_files.is_empty() {
        out.push_str("\n\nFiles modified by the delegate:\n");
        for file in changed_files {
            out.push_str(&format!("- {file}\n"));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn full_schema() -> Value {
        json!([
            {"type": "function", "function": {"name": "read_file"}},
            {"type": "function", "function": {"name": "load_skill"}},
            {"type": "function", "function": {"name": "edit_file"}},
            {"type": "function", "function": {"name": "write_file"}},
            {"type": "function", "function": {"name": "bash_exec"}},
            {"type": "function", "function": {"name": "delegate"}},
        ])
    }

    #[test]
    fn readonly_profile_excludes_write_and_shell_tools() {
        let filtered = filter_tool_schema(&full_schema(), DelegateMode::ReadOnly.allowed_tools());
        let names: Vec<&str> = filtered
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
            })
            .collect();
        assert_eq!(names, vec!["read_file", "load_skill"]);
        assert!(!names.contains(&"bash_exec"));
    }

    #[test]
    fn edit_profile_adds_write_tools_but_never_shell_or_delegate() {
        let filtered = filter_tool_schema(&full_schema(), DelegateMode::Edit.allowed_tools());
        let names: Vec<&str> = filtered
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
            })
            .collect();
        assert_eq!(
            names,
            vec!["read_file", "load_skill", "edit_file", "write_file"]
        );
        assert!(!names.contains(&"bash_exec"));
        assert!(!names.contains(&"delegate"));
    }

    #[test]
    fn delegate_never_appears_in_any_delegate_tool_list() {
        for mode in [DelegateMode::ReadOnly, DelegateMode::Edit] {
            let filtered = filter_tool_schema(&full_schema(), mode.allowed_tools());
            let names: Vec<&str> = filtered
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                })
                .collect();
            assert!(
                !names.contains(&"delegate"),
                "depth=1 violation: delegate is reachable from a {mode:?} sub-agent"
            );
        }
    }

    #[test]
    fn max_turns_defaults_to_six_and_is_capped_at_twelve() {
        let default_req = DelegateRequest::from_args(DelegateArgs {
            task: "inspect the parser".to_string(),
            mode: None,
            max_turns: None,
            focus_paths: None,
        })
        .expect("default request");
        assert_eq!(default_req.max_turns, DEFAULT_DELEGATE_MAX_TURNS);
        assert_eq!(default_req.max_turns, 6);

        let capped = DelegateRequest::from_args(DelegateArgs {
            task: "inspect the parser".to_string(),
            mode: None,
            max_turns: Some(999),
            focus_paths: None,
        })
        .expect("capped request");
        assert_eq!(capped.max_turns, MAX_DELEGATE_MAX_TURNS);
        assert_eq!(capped.max_turns, 12);

        let floored = DelegateRequest::from_args(DelegateArgs {
            task: "inspect the parser".to_string(),
            mode: None,
            max_turns: Some(0),
            focus_paths: None,
        })
        .expect("floored request");
        assert_eq!(floored.max_turns, 1);
    }

    #[test]
    fn mode_defaults_to_readonly_and_rejects_unknown_values() {
        let default_req = DelegateRequest::from_args(DelegateArgs {
            task: "find the bug".to_string(),
            mode: None,
            max_turns: None,
            focus_paths: None,
        })
        .expect("default mode");
        assert_eq!(default_req.mode, DelegateMode::ReadOnly);

        let edit_req = DelegateRequest::from_args(DelegateArgs {
            task: "fix the bug".to_string(),
            mode: Some("edit".to_string()),
            max_turns: None,
            focus_paths: None,
        })
        .expect("edit mode");
        assert_eq!(edit_req.mode, DelegateMode::Edit);

        assert!(DelegateRequest::from_args(DelegateArgs {
            task: "fix the bug".to_string(),
            mode: Some("yolo".to_string()),
            max_turns: None,
            focus_paths: None,
        })
        .is_err());
    }

    #[test]
    fn empty_task_is_rejected() {
        assert!(DelegateRequest::from_args(DelegateArgs {
            task: "   ".to_string(),
            mode: None,
            max_turns: None,
            focus_paths: None,
        })
        .is_err());
    }

    #[test]
    fn delegate_prompt_is_short_and_names_the_mode() {
        let req = DelegateRequest::from_args(DelegateArgs {
            task: "summarize the parser".to_string(),
            mode: Some("readonly".to_string()),
            max_turns: None,
            focus_paths: Some(vec!["src/parser.rs".to_string()]),
        })
        .expect("request");
        let prompt = build_delegate_system_prompt(&req);
        assert!(prompt.contains("readonly"));
        assert!(
            prompt.chars().count() < 1_200,
            "delegate prompt must stay small, got {} chars",
            prompt.chars().count()
        );
    }

    #[test]
    fn delegate_system_prompt_is_fixed_and_excludes_the_task() {
        let a = DelegateRequest::from_args(DelegateArgs {
            task: "alpha task".to_string(),
            mode: Some("readonly".to_string()),
            max_turns: None,
            focus_paths: None,
        })
        .expect("request a");
        let b = DelegateRequest::from_args(DelegateArgs {
            task: "a completely different beta task".to_string(),
            mode: Some("readonly".to_string()),
            max_turns: None,
            focus_paths: Some(vec!["src/lib.rs".to_string()]),
        })
        .expect("request b");

        // The system prompt is a stable prefix: it must not embed the task.
        assert_eq!(
            build_delegate_system_prompt(&a),
            build_delegate_system_prompt(&b)
        );
        assert!(!build_delegate_system_prompt(&a).contains("alpha task"));
        assert!(!build_delegate_system_prompt(&a).contains("beta task"));

        // The task travels in the user message instead.
        let task_message = build_delegate_task_message(&b);
        assert!(task_message.contains("a completely different beta task"));
        assert!(task_message.contains("src/lib.rs"));
    }

    #[test]
    fn delegate_system_prompt_differs_only_by_mode() {
        let readonly = DelegateRequest::from_args(DelegateArgs {
            task: "t".to_string(),
            mode: Some("readonly".to_string()),
            max_turns: None,
            focus_paths: None,
        })
        .expect("readonly");
        let edit = DelegateRequest::from_args(DelegateArgs {
            task: "t".to_string(),
            mode: Some("edit".to_string()),
            max_turns: None,
            focus_paths: None,
        })
        .expect("edit");

        assert_ne!(
            build_delegate_system_prompt(&readonly),
            build_delegate_system_prompt(&edit)
        );
        assert!(build_delegate_system_prompt(&edit).contains("edit"));
    }

    #[test]
    fn report_is_trimmed_to_a_bounded_size() {
        let long = "x".repeat(MAX_REPORT_CHARS + 500);
        let trimmed = trim_report(&long);
        assert!(trimmed.chars().count() <= MAX_REPORT_CHARS + 40);
        assert!(trimmed.ends_with("[delegate report truncated]"));
    }

    #[test]
    fn empty_report_gets_a_placeholder() {
        assert_eq!(trim_report("   "), "(delegate returned an empty report)");
    }
}
