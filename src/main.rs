mod memory;
mod skills;
mod tools;

use memory::MemoryStore;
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

#[derive(Debug, Deserialize)]
struct Usage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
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

async fn run_agent_turn(
    client: &LlmClient,
    messages: &mut Vec<ChatMessage>,
    tools_schema: &Value,
    tool_ctx: &ToolContext<'_>,
    user_input: &str,
    max_iterations: usize,
) -> Result<(), String> {
    let checkpoint_id = tool_ctx
        .memory
        .create_checkpoint(user_input, "prompt_received")?;

    messages.push(ChatMessage {
        role: "user".to_string(),
        content: Some(user_input.to_string()),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });

    for iter in 1..=max_iterations {
        let (assistant_msg, usage) = match client.chat(messages, tools_schema).await {
            Ok(res) => res,
            Err(err) => {
                let _ = tool_ctx
                    .memory
                    .update_checkpoint(checkpoint_id, "failed", &err);
                return Err(err);
            }
        };

        let pending_calls = assistant_msg.tool_calls.clone().unwrap_or_default();
        messages.push(assistant_msg.clone());

        if pending_calls.is_empty() {
            let reply = assistant_msg.content.unwrap_or_default();
            println!("\n{reply}");
            if let Some(u) = usage {
                eprintln!(
                    "[tokens: prompt={} completion={}]",
                    u.prompt_tokens, u.completion_tokens
                );
            }
            let _ = tool_ctx.memory.update_checkpoint(
                checkpoint_id,
                "completed",
                &format!("final_response (iter {iter})"),
            );
            return Ok(());
        }

        let tool_names: Vec<&str> = pending_calls
            .iter()
            .map(|c| c.function.name.as_str())
            .collect();
        let _ = tool_ctx.memory.update_checkpoint(
            checkpoint_id,
            "running",
            &format!("iter {iter}: {}", tool_names.join(",")),
        );

        for call in pending_calls {
            eprintln!("[tool] {} ...", call.function.name);
            let result =
                tools::execute_tool(&call.function.name, &call.function.arguments, tool_ctx).await;

            messages.push(ChatMessage {
                role: "tool".to_string(),
                content: Some(result),
                tool_calls: None,
                tool_call_id: Some(call.id),
                name: Some(call.function.name),
            });
        }
    }

    let msg = format!("reached max tool iterations ({max_iterations}) without final response");
    let _ = tool_ctx
        .memory
        .update_checkpoint(checkpoint_id, "failed", &msg);
    Err(msg)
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

    let tools_schema = tools::tool_definitions();
    let tool_ctx = ToolContext {
        memory: &memory_store,
        skills_dir: &skills_dir,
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
        )
        .await;
    }

    eprintln!(
        "ZeroHermes v0.1 | model={} | max_output_lines={} | commands: /skills /checkpoints /reset /exit",
        cfg.model, cfg.max_output_lines
    );

    if let Ok(recent) = memory_store.recent_checkpoints(1) {
        if let Some(cp) = recent.first() {
            if cp.status == "running" {
                eprintln!(
                    "[recovery] unfinished checkpoint #{}: `{}` (last step: {})",
                    cp.id, cp.task, cp.step
                );
            }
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
            "/skills" => match skills::build_skills_index(&skills_dir) {
                Ok(idx) => println!("{idx}"),
                Err(e) => eprintln!("[skills error] {e}"),
            },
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
}
