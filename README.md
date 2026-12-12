# ZeroHermes

An ultra-lightweight, single-binary Rust AI agent harness designed around strict token economy, transparent two-tier memory, progressive-disclosure skills, and crash-safe SQLite checkpointing—with zero external runtime dependencies.

## Thesis

Most agent frameworks trade away speed, cost efficiency, and inspectability for heavy runtimes (Python/Node/Docker/vector databases) and bloated system prompts. **ZeroHermes** compiles down to a single stripped Rust binary (~a few MB) backed by plain Markdown files and an embedded SQLite database (`rusqlite` with bundled FTS5):

- **Token Economy & Telemetry (v0.2):**
  - **Cache-Friendly Fixed Prefix:** `SOUL.md`, `MEMORY.md`, and a deterministic 1-line-per-skill index (with no volatile timestamps or usage counters) are assembled once at the top of the system prompt, keeping LLM prompt caching intact across Reason → Act → Observe iterations.
  - **Prompt Cache Telemetry:** Parses `prompt_tokens`, `completion_tokens`, and cached input tokens (`prompt_tokens_details.cached_tokens`, `cached_tokens`, or `cache_read_input_tokens`) from OpenAI-compatible responses, prints `[telemetry] in: <prompt> (cached: <cached>) | out: <completion> | turns: <n>` after each turn, and tracks cumulative session stats via `/stats`.
  - **Batch-First Exploration:** Agent identity instructs batching inspection commands to cut round-trips.
  - **Output Clipping & Offloading:** `bash_exec` automatically offloads outputs exceeding `max_output_lines` (default `40`) or `4000` chars to a temp file and returns only the first 15 lines, last 15 lines, and the temp file path.
- **Transparent Two-Tier Memory:**
  - **Hot Memory (`MEMORY.md`):** Human-editable Markdown capped at ~60 lines, always loaded in the fixed prompt prefix.
  - **Cold Memory (`state.db` FTS5):** Full-text searchable `memories(topic, fact, created_at)` virtual table accessed on demand via `remember` and `recall`.
- **Progressive-Disclosure Self-Evolving Skills & Usage Tracking (v0.2):**
  - Executable bash scripts under `skills/` are indexed by their first `# <description>` comment only. Full script bodies are loaded lazily via `read_skill`.
  - `save_skill` enforces filename sanitization (no path traversal), executable header structure, and `bash -n` syntax validation before accepting a skill.
  - Successful `read_skill` calls increment `skill_usage(name, use_count, last_used_at)` in `state.db`, displayed by `/skills` without mutating the cache-friendly system prompt prefix.
- **Crash-Safe Multi-Step Planning & Recovery (v0.2):**
  - Multi-step or long-running tasks use `checkpoint_start(task, plan_markdown)` and `checkpoint_update(id, status, step, note)` to persist `.planning/task_plan.md`, timestamped `.planning/progress.md`, and SQLite `checkpoints` rows (`in_progress | completed | failed`).
  - On interactive startup, `state.db` is checked for `in_progress` checkpoints and prints a concise recovery notice; `/resume` loads the latest `in_progress` checkpoint + `.planning/task_plan.md` into the user turn without mutating the fixed system prompt prefix.
- **Loop Breaker / Repeated Error Guard (v0.2):**
  - Inside the Reason → Act → Observe loop, if the exact same `(tool_name, arguments)` fails 2 times in a row OR any tool returns an error 3 times consecutively, execution aborts immediately with a diagnostic message instead of burning tokens.
- **Agent Client Protocol (ACP v1) Stdio Mode (v0.3):**
  - Run `zerohermes --acp` to speak newline-delimited JSON-RPC 2.0 over stdio (`initialize`, `session/new`, `session/prompt`, `session/cancel`, plus `session/update` notifications for `available_commands_update`, `tool_call`, `tool_call_update`, and `agent_message_chunk`).
  - Strict stdout hygiene: only valid JSON-RPC 2.0 frames are emitted to `stdout`; all diagnostics go to `stderr`.
  - Session-scoped `cwd` for `bash_exec`, `read_file`, `write_file`, and `.planning/` checkpoints, sharing the exact same Reason → Act → Observe engine as CLI mode.
- **Runtime Safety Guard:**
  - Destructive shell commands (e.g., `rm -rf /`, `mkfs`, `dd if=`, block device overwrites, fork bombs) are blocked in Rust before `bash` is ever spawned.

## Architecture

```text
zerohermes/
├── Cargo.toml               # Single-binary deps + LTO/strip/opt-level="z" release profile
├── zerohermes.toml.example  # Endpoint, API key env var, model, clipping budget
├── SOUL.md                  # Agent identity, token-economy, and multi-step checkpoint rules
├── MEMORY.md                # Hot memory template (~60 lines cap)
├── skills/                  # Self-evolving executable bash skills (indexed by 1-line # comment)
├── .planning/               # Runtime task_plan.md & progress.md for multi-step tasks (gitignored)
└── src/
    ├── main.rs              # Config discovery, OpenAI client, shared turn runner, telemetry, loop breaker, CLI + --acp entry
    ├── acp.rs               # ACP v1 stdio JSON-RPC 2.0 server (sessions, slash commands, tool_call updates, cancel)
    ├── memory.rs            # MEMORY.md reader + SQLite WAL/FTS5 memories, checkpoints & skill_usage store
    ├── skills.rs            # 1-line skill indexer, usage-annotated /skills formatter, sanitized save_skill (bash -n)
    └── tools.rs             # CWD-scoped tool schemas & executors (bash/file/memory/skills/checkpoints) + safety guard + clipping
```

## Quickstart

1. **Configure:**
   ```bash
   cp zerohermes.toml.example zerohermes.toml
   export OPENROUTER_API_KEY="your_api_key_here"
   ```
   Edit `zerohermes.toml` to point to any OpenAI-compatible `/chat/completions` endpoint (OpenRouter, DeepSeek, NVIDIA NIM, Ollama, vLLM, etc.).

2. **Build & Run:**
   ```bash
   cargo build --release
   ./target/release/zerohermes
   ```
   Or run a single one-shot prompt:
   ```bash
   ./target/release/zerohermes "Inspect this repo and summarize its architecture"
   ```

3. **Interactive Commands:**
   - `/stats` — Display cumulative session token usage, cache hit ratio, and total LLM turns
   - `/resume` — Load the latest `in_progress` checkpoint + `.planning/task_plan.md` into the user turn (system prompt prefix untouched)
   - `/skills` — Print the `skills/` index alongside per-skill usage counts (e.g. `check_disk.sh (uses: 3) — ...`)
   - `/checkpoints` — Show recent task checkpoints from `state.db`
   - `/reset` — Clear conversation history and rebuild the fixed system prompt
   - `/exit` or `/quit` — Exit the CLI

## Using with T3 Code (Local ACP)

ZeroHermes can be attached directly as a **Local ACP** provider in [T3 Code](https://t3.chat) (or any ACP v1 compatible client such as Zed):

1. **Build the release binary** and place `zerohermes.toml` in `~/.config/zerohermes/zerohermes.toml` (or alongside the binary / in the workspace):
   ```bash
   cargo build --release
   mkdir -p ~/.config/zerohermes
   cp zerohermes.toml.example ~/.config/zerohermes/zerohermes.toml
   ```
   ZeroHermes resolves `zerohermes.toml` automatically in order: `ZEROHERMES_CONFIG` → `./zerohermes.toml` → `<binary-dir>/zerohermes.toml` → `~/.config/zerohermes/zerohermes.toml`.

2. **Add a Local ACP provider in T3 Code:**
   - **Binary Path:** `/path/to/zerohermes/target/release/zerohermes` (e.g. `/home/yalin/repos/zerohermes/target/release/zerohermes`)
   - **Arguments:** `--acp`
   - **Environment Variables:**
     - `OPENROUTER_API_KEY=<your_api_key>` *(or whichever variable `api_key_env` references in `zerohermes.toml`)*
     - Optional overrides: `ZEROHERMES_CONFIG`, `ZEROHERMES_API_URL`, `ZEROHERMES_MODEL`, `ZEROHERMES_API_KEY_ENV`, `ZEROHERMES_API_KEY`

3. **In-session slash commands** advertised automatically via `available_commands_update`: `/stats`, `/skills`, `/checkpoints`, `/resume`, `/reset`.
