mod memory;
mod skills;
mod tools;

use memory::{Checkpoint, MemoryStore};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{self, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tools::ToolContext;

const DEFAULT_CONFIG_PATH: &str = "zerohermes.toml";
const DEFAULT_MAX_OUTPUT_LINES: usize = 40;
const DEFAULT_MAX_OUTPUT_CHARS: usize = 4000;
const DEFAULT_MAX_TOOL_ITERATIONS: usize = 20;
const DEFAULT_PLANNING_DIR: &str = ".planning";
const RESUME_PROGRESS_TAIL_LINES: usize = 20;

#[derive(Debug, Deserialize)]
struct Config {
    api_url: String,
    #[serde(default)]
    api_key_env: String,
    model: String,
    #[serde(default = "default_max_output_lines")]
    max_output_lines: usize,
    #[serde(default = "default_max_output_chars")]
    max_output_chars: usize,
    #[serde(default = "default_max_tool_iterations")]
    max_tool_iterations: usize,
    #[serde(default = "default_db_path")]
    db_path: String,
    #[serde(default = "default_skills_dir")]
    skills_dir: String,
    #[serde(default = "default_soul_path")]
    soul_path: String,
    #[serde(default = "default_memory_path")]
    memory_path: String,
}

fn default_max_output_lines() -> usize {
    DEFAULT_MAX_OUTPUT_LINES
}

fn default_max_output_chars() -> usize {
    DEFAULT_MAX_OUTPUT_CHARS
}

fn default_max_tool_iterations() -> usize {
    DEFAULT_MAX_TOOL_ITERATIONS
}

fn default_db_path() -> String {
    "state.db".to_string()
}

fn default_skills_dir() -> String {
    "skills".to_string()
}

fn default_soul_path() -> String {
    "SOUL.md".to_string()
}

fn default_memory_path() -> String {
    "MEMORY.md".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ToolCall {
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FunctionCall {
    name: String,
    arguments: String,
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    tools: &'a Value,
    tool_choice: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: ChatMessage,
}

#[derive(Debug, Default, Clone, Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    cached_tokens: u64,
}

#[derive(Debug, Default, Clone, Deserialize)]
struct Usage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    #[serde(default)]
    prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)]
    cached_tokens: Option<u64>,
    #[serde(default)]
    cache_read_input_tokens: Option<u64>,
}

impl Usage {
    fn cached_input_tokens(&self) -> u64 {
        if let Some(details) = &self.prompt_tokens_details {
            if details.cached_tokens > 0 {
                return details.cached_tokens;
            }
        }
        if let Some(c) = self.cached_tokens {
            if c > 0 {
                return c;
            }
        }
        if let Some(c) = self.cache_read_input_tokens {
            if c > 0 {
                return c;
            }
        }
        0
    }
}

#[derive(Debug, Default, Clone)]
struct TurnTelemetry {
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    llm_turns: u64,
}

impl TurnTelemetry {
    fn record(&mut self, usage: Option<&Usage>) {
        self.llm_turns += 1;
        if let Some(u) = usage {
            self.prompt_tokens += u.prompt_tokens;
            self.cached_tokens += u.cached_input_tokens();
            self.completion_tokens += u.completion_tokens;
        }
    }

    fn format_summary(&self) -> String {
        format!(
            "[telemetry] in: {} (cached: {}) | out: {} | turns: {}",
            self.prompt_tokens, self.cached_tokens, self.completion_tokens, self.llm_turns
        )
    }
}

#[derive(Debug, Default, Clone)]
struct SessionTelemetry {
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    llm_turns: u64,
    user_turns: u64,
}

impl SessionTelemetry {
    fn add_turn(&mut self, turn: &TurnTelemetry) {
        self.prompt_tokens += turn.prompt_tokens;
        self.cached_tokens += turn.cached_tokens;
        self.completion_tokens += turn.completion_tokens;
        self.llm_turns += turn.llm_turns;
        self.user_turns += 1;
    }

    fn cache_hit_ratio_pct(&self) -> f64 {
        if self.prompt_tokens == 0 {
            0.0
        } else {
            (self.cached_tokens as f64 / self.prompt_tokens as f64) * 100.0
        }
    }

    fn format_stats(&self) -> String {
        format!(
            "Session Telemetry:\n\
             - User turns:        {}\n\
             - Total LLM turns:   {}\n\
             - Prompt tokens:     {} (cached: {})\n\
             - Completion tokens: {}\n\
             - Total tokens:      {}\n\
             - Cache hit ratio:   {:.1}%",
            self.user_turns,
            self.llm_turns,
            self.prompt_tokens,
            self.cached_tokens,
            self.completion_tokens,
            self.prompt_tokens + self.completion_tokens,
            self.cache_hit_ratio_pct()
        )
    }
}

#[derive(Debug, Default)]
struct LoopBreaker {
    consecutive_errors: usize,
    last_failed_signature: Option<(String, String)>,
    consecutive_identical_errors: usize,
}

#[derive(Debug, PartialEq, Eq)]
enum LoopBreakerTripped {
    RepeatedIdenticalCall {
        tool_name: String,
        arguments: String,
        error_preview: String,
    },
    ConsecutiveErrors {
        count: usize,
        tool_name: String,
        error_preview: String,
    },
}

impl LoopBreakerTripped {
    fn diagnostic_message(&self) -> String {
        match self {
            LoopBreakerTripped::RepeatedIdenticalCall {
                tool_name,
                arguments,
                error_preview,
            } => format!(
                "[loop-breaker] Aborted turn: tool `{tool_name}` failed 2 times in a row with identical arguments ({arguments}). Last error: {error_preview}"
            ),
            LoopBreakerTripped::ConsecutiveErrors {
                count,
                tool_name,
                error_preview,
            } => format!(
                "[loop-breaker] Aborted turn: {count} consecutive tool errors (last tool: `{tool_name}`). Last error: {error_preview}"
            ),
        }
    }
}

impl LoopBreaker {
    const MAX_IDENTICAL_FAILURES: usize = 2;
    const MAX_CONSECUTIVE_ERRORS: usize = 3;

    fn record_success(&mut self) {
        self.consecutive_errors = 0;
        self.last_failed_signature = None;
        self.consecutive_identical_errors = 0;
    }

    fn record_error(
        &mut self,
        tool_name: &str,
        arguments: &str,
        error_output: &str,
    ) -> Option<LoopBreakerTripped> {
        self.consecutive_errors += 1;
        let sig = (tool_name.to_string(), normalize_tool_args(arguments));
        if self.last_failed_signature.as_ref() == Some(&sig) {
            self.consecutive_identical_errors += 1;
        } else {
            self.last_failed_signature = Some(sig);
            self.consecutive_identical_errors = 1;
        }

        let preview = first_line_preview(error_output, 200);
        if self.consecutive_identical_errors >= Self::MAX_IDENTICAL_FAILURES {
            return Some(LoopBreakerTripped::RepeatedIdenticalCall {
                tool_name: tool_name.to_string(),
                arguments: first_line_preview(arguments.trim(), 160),
                error_preview: preview,
            });
        }
        if self.consecutive_errors >= Self::MAX_CONSECUTIVE_ERRORS {
            return Some(LoopBreakerTripped::ConsecutiveErrors {
                count: self.consecutive_errors,
                tool_name: tool_name.to_string(),
                error_preview: preview,
            });
        }

        None
    }
}

fn normalize_tool_args(arguments: &str) -> String {
    let trimmed = arguments.trim();
    match serde_json::from_str::<Value>(trimmed) {
        Ok(val) => serde_json::to_string(&val).unwrap_or_else(|_| trimmed.to_string()),
        Err(_) => trimmed.to_string(),
    }
}

fn first_line_preview(text: &str, max_chars: usize) -> String {
    let first = text
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("(empty)")
        .trim();
    if first.chars().count() <= max_chars {
        return first.to_string();
    }
    let mut out: String = first.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

struct LlmClient {
    http: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
    model: String,
}

impl LlmClient {
    fn from_config(cfg: &Config) -> Result<Self, String> {
        let api_key = if cfg.api_key_env.trim().is_empty() {
            None
        } else {
            let env_name = cfg.api_key_env.trim();
            let val = std::env::var(env_name).map_err(|_| {
                format!(
                    "environment variable `{env_name}` (configured in `api_key_env`) is not set"
                )
            })?;
            if val.trim().is_empty() {
                return Err(format!("environment variable `{env_name}` is empty"));
            }
            Some(val)
        };

        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .map_err(|e| format!("failed to build HTTP client: {e}"))?;

        Ok(Self {
            http,
            endpoint: chat_completions_url(&cfg.api_url),
            api_key,
            model: cfg.model.clone(),
        })
    }

    async fn chat(
        &self,
        messages: &[ChatMessage],
        tools_schema: &Value,
    ) -> Result<(ChatMessage, Option<Usage>), String> {
        let body = ChatCompletionRequest {
            model: &self.model,
            messages,
            tools: tools_schema,
            tool_choice: "auto",
        };

        let mut req = self.http.post(&self.endpoint).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| format!("HTTP request to {} failed: {e}", self.endpoint))?;

        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("failed to read HTTP response body: {e}"))?;

        if !status.is_success() {
            let preview: String = text.chars().take(500).collect();
            return Err(format!("LLM API error ({status}): {preview}"));
        }

        let parsed: ChatCompletionResponse = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse LLM JSON response: {e}"))?;

        let message = parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message)
            .ok_or_else(|| "LLM returned empty `choices` array".to_string())?;

        Ok((message, parsed.usage))
    }
}

fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

fn load_config(path: &Path) -> Result<Config, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "failed to read config `{}`: {e}\nHint: copy `zerohermes.toml.example` to `zerohermes.toml`.",
            path.display()
        )
    })?;
    toml::from_str(&raw).map_err(|e| format!("failed to parse `{}`: {e}", path.display()))
}

/// Assembles the immutable, cache-friendly system prompt prefix:
/// 1. `SOUL.md`
/// 2. `MEMORY.md` (hot memory, capped at ~60 lines)
/// 3. Deterministic 1-line-per-skill `skills/` index
/// No timestamps or dynamic counters are included so LLM prefix prompt caching stays intact.
fn build_fixed_system_prompt(soul_path: &Path, memory_path: &Path, skills_dir: &Path) -> String {
    let soul = std::fs::read_to_string(soul_path)
        .unwrap_or_else(|_| "You are ZeroHermes, a concise terminal AI agent.".to_string());
    let hot_memory = memory::read_hot_memory(memory_path);
    let skills_index = skills::build_skills_index(skills_dir)
        .unwrap_or_else(|e| format!("(failed to index skills: {e})"));

    format!(
        "{}\n\n---\n\n# Hot Memory (MEMORY.md)\n{}\n\n---\n\n# Skills Index (use `read_skill` before executing an unfamiliar skill)\n{}",
        soul.trim(),
        hot_memory.trim(),
        skills_index.trim()
    )
}

fn build_resume_prompt(cp: &Checkpoint, planning_dir: &Path) -> String {
    let plan_path = planning_dir.join("task_plan.md");
    let progress_path = planning_dir.join("progress.md");

    let plan_content = std::fs::read_to_string(&plan_path).unwrap_or_else(|_| {
        format!(
            "(no plan file found at {}; continue from checkpoint metadata below)",
            plan_path.display()
        )
    });

    let progress_tail = std::fs::read_to_string(&progress_path)
        .ok()
        .map(|content| {
            let lines: Vec<&str> = content.lines().collect();
            let start = lines.len().saturating_sub(RESUME_PROGRESS_TAIL_LINES);
            lines[start..].join("\n")
        })
        .unwrap_or_else(|| "(no progress log recorded yet)".to_string());

    format!(
        "Resume interrupted multi-step task from crash-safe checkpoint.\n\n\
         Checkpoint ID: #{}\n\
         Task: {}\n\
         Last recorded step: {}\n\
         Last updated: {}\n\n\
         --- {} ---\n\
         {}\n\n\
         --- {} (recent) ---\n\
         {}\n\n\
         Pick up from the last recorded step and call `checkpoint_update` for checkpoint #{} as you make progress or complete/fail the task.",
        cp.id,
        cp.task,
        cp.step,
        cp.updated_at,
        plan_path.display(),
        plan_content.trim(),
        progress_path.display(),
        progress_tail.trim(),
        cp.id
    )
}

async fn run_agent_turn(
    client: &LlmClient,
    messages: &mut Vec<ChatMessage>,
    tools_schema: &Value,
    tool_ctx: &ToolContext<'_>,
    user_input: &str,
    max_iterations: usize,
    session_telemetry: &mut SessionTelemetry,
) -> Result<(), String> {
    messages.push(ChatMessage {
        role: "user".to_string(),
        content: Some(user_input.to_string()),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    let mut turn_telemetry = TurnTelemetry::default();
    let mut loop_breaker = LoopBreaker::default();

    for _iter in 1..=max_iterations {
        let (assistant_msg, usage) = client.chat(messages, tools_schema).await?;
        turn_telemetry.record(usage.as_ref());

        let pending_calls = assistant_msg.tool_calls.clone().unwrap_or_default();
        messages.push(assistant_msg.clone());

        if pending_calls.is_empty() {
            let reply = assistant_msg.content.unwrap_or_default();
            println!("\n{reply}");
            session_telemetry.add_turn(&turn_telemetry);
            eprintln!("{}", turn_telemetry.format_summary());
            return Ok(());
        }

        let mut tripped: Option<LoopBreakerTripped> = None;
        let total_calls = pending_calls.len();

        for (idx, call) in pending_calls.into_iter().enumerate() {
            if tripped.is_some() {
                // Keep OpenAI tool_call_id history balanced if an earlier call in this batch tripped the breaker.
                messages.push(ChatMessage {
                    role: "tool".to_string(),
                    content: Some("SKIPPED: aborted by loop breaker".to_string()),
                    tool_calls: None,
                    tool_call_id: Some(call.id),
                    name: Some(call.function.name),
                });
                continue;
            }

            eprintln!("[tool] {} ...", call.function.name);
            let exec =
                tools::execute_tool(&call.function.name, &call.function.arguments, tool_ctx).await;

            if exec.is_error {
                tripped = loop_breaker.record_error(
                    &call.function.name,
                    &call.function.arguments,
                    &exec.output,
                );
            } else {
                loop_breaker.record_success();
            }

            messages.push(ChatMessage {
                role: "tool".to_string(),
                content: Some(exec.output),
                tool_calls: None,
                tool_call_id: Some(call.id),
                name: Some(call.function.name),
            });

            if tripped.is_some() && idx + 1 == total_calls {
                break;
            }
        }

        if let Some(reason) = tripped {
            eprintln!("{}", reason.diagnostic_message());
            session_telemetry.add_turn(&turn_telemetry);
            eprintln!("{}", turn_telemetry.format_summary());
            return Ok(());
        }
    }

    session_telemetry.add_turn(&turn_telemetry);
    eprintln!("{}", turn_telemetry.format_summary());
    Err(format!(
        "reached max tool iterations ({max_iterations}) without final response"
    ))
}

#[tokio::main]
async fn main() {
    if let Err(err) = run().await {
        eprintln!("zerohermes error: {err}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    let config_path = std::env::var("ZEROHERMES_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_CONFIG_PATH));

    let cfg = load_config(&config_path)?;
    let client = LlmClient::from_config(&cfg)?;
    let memory_store = MemoryStore::open(Path::new(&cfg.db_path))?;

    let soul_path = PathBuf::from(&cfg.soul_path);
    let memory_path = PathBuf::from(&cfg.memory_path);
    let skills_dir = PathBuf::from(&cfg.skills_dir);
    let planning_dir = PathBuf::from(DEFAULT_PLANNING_DIR);

    let tools_schema = tools::tool_definitions();
    let tool_ctx = ToolContext {
        memory: &memory_store,
        skills_dir: &skills_dir,
        planning_dir: &planning_dir,
        max_output_lines: cfg.max_output_lines.max(1),
        max_output_chars: cfg.max_output_chars.max(256),
    };

    let system_prompt = build_fixed_system_prompt(&soul_path, &memory_path, &skills_dir);
    let mut messages = vec![ChatMessage {
        role: "system".to_string(),
        content: Some(system_prompt),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    }];
    let mut session_telemetry = SessionTelemetry::default();

    // Optional one-shot CLI mode: `zerohermes "your prompt here"`
    let cli_args: Vec<String> = std::env::args().skip(1).collect();
    if !cli_args.is_empty() {
        let prompt = cli_args.join(" ");
        return run_agent_turn(
            &client,
            &mut messages,
            &tools_schema,
            &tool_ctx,
            &prompt,
            cfg.max_tool_iterations,
            &mut session_telemetry,
        )
        .await;
    }

    eprintln!(
        "ZeroHermes v0.2 | model={} | max_output_lines={} | commands: /stats /resume /skills /checkpoints /reset /exit",
        cfg.model, cfg.max_output_lines
    );

    if let Ok(active_checkpoints) = memory_store.in_progress_checkpoints() {
        if !active_checkpoints.is_empty() {
            let plan_path = planning_dir.join("task_plan.md");
            eprintln!(
                "[recovery] Found {} in_progress checkpoint(s):",
                active_checkpoints.len()
            );
            for cp in &active_checkpoints {
                eprintln!(
                    "  - #{}: `{}` | last step: {} | plan: {}",
                    cp.id,
                    cp.task,
                    cp.step,
                    plan_path.display()
                );
            }
            eprintln!("[recovery] Run `/resume` to pick up the latest in_progress task.");
        }
    }

    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin).lines();
    let mut stdout = io::stdout();

    loop {
        stdout
            .write_all(b"\n> ")
            .await
            .map_err(|e| format!("stdout error: {e}"))?;
        stdout
            .flush()
            .await
            .map_err(|e| format!("stdout flush error: {e}"))?;

        let Some(line) = reader
            .next_line()
            .await
            .map_err(|e| format!("stdin read error: {e}"))?
        else {
            break;
        };

        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        match input {
            "/exit" | "/quit" => break,
            "/stats" => {
                println!("{}", session_telemetry.format_stats());
            }
            "/resume" => match memory_store.latest_in_progress_checkpoint() {
                Ok(Some(cp)) => {
                    let resume_prompt = build_resume_prompt(&cp, &planning_dir);
                    eprintln!(
                        "[resume] Loading checkpoint #{}: `{}` (last step: {}) into user turn...",
                        cp.id, cp.task, cp.step
                    );
                    if let Err(err) = run_agent_turn(
                        &client,
                        &mut messages,
                        &tools_schema,
                        &tool_ctx,
                        &resume_prompt,
                        cfg.max_tool_iterations,
                        &mut session_telemetry,
                    )
                    .await
                    {
                        eprintln!("[error] {err}");
                    }
                }
                Ok(None) => println!("(no in_progress checkpoints found to resume)"),
                Err(e) => eprintln!("[resume error] {e}"),
            },
            "/reset" => {
                let fresh_prefix =
                    build_fixed_system_prompt(&soul_path, &memory_path, &skills_dir);
                messages.clear();
                messages.push(ChatMessage {
                    role: "system".to_string(),
                    content: Some(fresh_prefix),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                });
                eprintln!("[reset] conversation cleared and fixed system prompt rebuilt.");
            }
            "/skills" => {
                let counts = memory_store.get_skill_usage_counts().unwrap_or_default();
                match skills::format_skills_with_usage(&skills_dir, &counts) {
                    Ok(idx) => println!("{idx}"),
                    Err(e) => eprintln!("[skills error] {e}"),
                }
            }
            "/checkpoints" => match memory_store.recent_checkpoints(10) {
                Ok(list) if list.is_empty() => println!("(no checkpoints recorded yet)"),
                Ok(list) => {
                    for cp in list {
                        println!(
                            "#{} [{}] {} | step={} | task={}",
                            cp.id, cp.status, cp.updated_at, cp.step, cp.task
                        );
                    }
                }
                Err(e) => eprintln!("[checkpoints error] {e}"),
            },
            _ => {
                if let Err(err) = run_agent_turn(
                    &client,
                    &mut messages,
                    &tools_schema,
                    &tool_ctx,
                    input,
                    cfg.max_tool_iterations,
                    &mut session_telemetry,
                )
                .await
                {
                    eprintln!("[error] {err}");
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_completions_url_normalizes_trailing_slash() {
        assert_eq!(
            chat_completions_url("https://openrouter.ai/api/v1"),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("https://openrouter.ai/api/v1/"),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            chat_completions_url("http://127.0.0.1:8000/v1/chat/completions"),
            "http://127.0.0.1:8000/v1/chat/completions"
        );
    }

    #[test]
    fn fixed_system_prompt_keeps_order_soul_memory_skills() {
        let prompt = build_fixed_system_prompt(
            Path::new("SOUL.md"),
            Path::new("MEMORY.md"),
            Path::new("skills"),
        );
        let soul_idx = prompt.find("ZeroHermes").expect("soul present");
        let mem_idx = prompt.find("# Hot Memory (MEMORY.md)").expect("memory present");
        let skills_idx = prompt.find("# Skills Index").expect("skills present");
        assert!(soul_idx < mem_idx && mem_idx < skills_idx);
    }

    #[test]
    fn telemetry_parses_nested_and_top_level_and_missing_cache_fields() {
        // Nested prompt_tokens_details.cached_tokens (OpenAI / OpenRouter style)
        let nested_json = r#"{
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 150,
                "prompt_tokens_details": { "cached_tokens": 900 }
            }
        }"#;
        let resp: ChatCompletionResponse =
            serde_json::from_str(nested_json).expect("parse nested usage");
        let u = resp.usage.expect("usage present");
        assert_eq!(u.prompt_tokens, 1200);
        assert_eq!(u.completion_tokens, 150);
        assert_eq!(u.cached_input_tokens(), 900);

        // Top-level cached_tokens
        let top_cached: Usage = serde_json::from_str(
            r#"{"prompt_tokens": 500, "completion_tokens": 50, "cached_tokens": 300}"#,
        )
        .expect("parse top-level cached_tokens");
        assert_eq!(top_cached.cached_input_tokens(), 300);

        // Top-level cache_read_input_tokens (Anthropic-style proxy)
        let anthropic_cached: Usage = serde_json::from_str(
            r#"{"prompt_tokens": 800, "completion_tokens": 80, "cache_read_input_tokens": 640}"#,
        )
        .expect("parse cache_read_input_tokens");
        assert_eq!(anthropic_cached.cached_input_tokens(), 640);

        // Missing usage / missing cached fields default to 0
        let missing_json = r#"{
            "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            "usage": {"prompt_tokens": 200}
        }"#;
        let resp_missing: ChatCompletionResponse =
            serde_json::from_str(missing_json).expect("parse missing fields");
        let u_missing = resp_missing.usage.expect("usage present");
        assert_eq!(u_missing.prompt_tokens, 200);
        assert_eq!(u_missing.completion_tokens, 0);
        assert_eq!(u_missing.cached_input_tokens(), 0);

        let no_usage_json =
            r#"{"choices": [{"message": {"role": "assistant", "content": "hi"}}]}"#;
        let resp_none: ChatCompletionResponse =
            serde_json::from_str(no_usage_json).expect("parse without usage");
        assert!(resp_none.usage.is_none());

        // Turn summary + Session accumulation
        let mut turn = TurnTelemetry::default();
        turn.record(Some(&u));
        turn.record(Some(&u_missing));
        assert_eq!(
            turn.format_summary(),
            "[telemetry] in: 1400 (cached: 900) | out: 150 | turns: 2"
        );

        let mut session = SessionTelemetry::default();
        session.add_turn(&turn);
        assert_eq!(session.llm_turns, 2);
        assert_eq!(session.user_turns, 1);
        assert!((session.cache_hit_ratio_pct() - (900.0 / 1400.0 * 100.0)).abs() < 0.01);
    }

    #[test]
    fn loop_breaker_trips_on_two_identical_or_three_consecutive_errors() {
        // Case 1: exact same (tool_name, arguments) fails twice in a row -> trips on 2nd
        let mut lb = LoopBreaker::default();
        assert!(lb
            .record_error("read_file", r#"{"path": "missing.txt"}"#, "ERROR: not found")
            .is_none());
        let tripped = lb
            .record_error("read_file", r#"{"path":"missing.txt"}"#, "ERROR: not found")
            .expect("must trip on 2nd identical failure");
        assert!(matches!(
            tripped,
            LoopBreakerTripped::RepeatedIdenticalCall { ref tool_name, .. } if tool_name == "read_file"
        ));
        assert!(tripped.diagnostic_message().contains("failed 2 times in a row"));

        // Case 2: 3 consecutive errors across distinct tool calls -> trips on 3rd
        let mut lb2 = LoopBreaker::default();
        assert!(lb2
            .record_error("read_file", r#"{"path":"a"}"#, "ERROR: missing a")
            .is_none());
        assert!(lb2
            .record_error("bash_exec", r#"{"command":"false"}"#, "[exit_code=1]")
            .is_none());
        let tripped3 = lb2
            .record_error("read_skill", r#"{"name":"nope"}"#, "ERROR: skill not found")
            .expect("must trip on 3rd consecutive error");
        assert!(matches!(
            tripped3,
            LoopBreakerTripped::ConsecutiveErrors { count: 3, ref tool_name, .. } if tool_name == "read_skill"
        ));

        // Case 3: success resets streak
        let mut lb3 = LoopBreaker::default();
        assert!(lb3
            .record_error("read_file", r#"{"path":"a"}"#, "ERROR: missing a")
            .is_none());
        lb3.record_success();
        assert!(lb3
            .record_error("read_file", r#"{"path":"a"}"#, "ERROR: missing a")
            .is_none());
    }

    #[test]
    fn resume_prompt_includes_checkpoint_and_plan_without_mutating_system_prefix() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let planning_dir = std::env::temp_dir().join(format!("zerohermes_resume_test_{nanos}"));
        std::fs::create_dir_all(&planning_dir).expect("mkdir");
        std::fs::write(
            planning_dir.join("task_plan.md"),
            "# Plan\n- [x] Step 1\n- [ ] Step 2\n",
        )
        .expect("write plan");

        let cp = Checkpoint {
            id: 7,
            task: "Deploy service".to_string(),
            status: "in_progress".to_string(),
            step: "Step 1 complete".to_string(),
            updated_at: "2026-12-12T03:45:00Z".to_string(),
        };
        let prompt = build_resume_prompt(&cp, &planning_dir);
        assert!(prompt.contains("Checkpoint ID: #7"));
        assert!(prompt.contains("Deploy service"));
        assert!(prompt.contains("Step 1 complete"));
        assert!(prompt.contains("- [ ] Step 2"));

        let _ = std::fs::remove_dir_all(&planning_dir);
    }
}
