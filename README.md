# ZeroHermes

An ultra-lightweight, single-binary Rust AI agent harness designed around strict token economy, transparent two-tier memory, progressive-disclosure skills, and crash-safe SQLite checkpointing—with zero external runtime dependencies.

## Thesis

Most agent frameworks trade away speed, cost efficiency, and inspectability for heavy runtimes (Python/Node/Docker/vector databases) and bloated system prompts. **ZeroHermes** compiles down to a single stripped Rust binary (~a few MB) backed by plain Markdown files and an embedded SQLite database (`rusqlite` with bundled FTS5):

- **Token Economy:**
  - **Cache-Friendly Fixed Prefix:** `SOUL.md`, `MEMORY.md`, and a 1-line-per-skill index are assembled once at the top of the system prompt with no volatile timestamps or counters, keeping LLM prompt caching intact across Reason → Act → Observe iterations.
  - **Batch-First Exploration:** Agent identity instructs batching inspection commands to cut round-trips.
  - **Output Clipping & Offloading:** `bash_exec` automatically offloads outputs exceeding `max_output_lines` (default `40`) or `4000` chars to a temp file and returns only the first 15 lines, last 15 lines, and the temp file path.
- **Transparent Two-Tier Memory:**
  - **Hot Memory (`MEMORY.md`):** Human-editable Markdown capped at ~60 lines, always loaded in the fixed prompt prefix.
  - **Cold Memory (`state.db` FTS5):** Full-text searchable `memories(topic, fact, created_at)` virtual table accessed on demand via `remember` and `recall`.
- **Progressive-Disclosure Self-Evolving Skills:**
  - Executable bash scripts under `skills/` are indexed by their first `# <description>` comment only. Full script bodies are loaded lazily via `read_skill`.
  - `save_skill` enforces filename sanitization (no path traversal), executable header structure, and `bash -n` syntax validation before accepting a skill.
- **Crash-Safe Checkpointing:**
  - Every task lifecycle (`running`, `completed`, `failed`) and tool step is checkpointed in SQLite (`checkpoints` table in `state.db` with WAL mode).
- **Runtime Safety Guard:**
  - Destructive shell commands (e.g., `rm -rf /`, `mkfs`, `dd if=`, block device overwrites, fork bombs) are blocked in Rust before `bash` is ever spawned.

## Architecture

```text
zerohermes/
├── Cargo.toml               # Single-binary deps + LTO/strip/opt-level="z" release profile
├── zerohermes.toml.example  # Endpoint, API key env var, model, clipping budget
├── SOUL.md                  # Agent identity & token-economy rules
├── MEMORY.md                # Hot memory template (~60 lines cap)
├── skills/                  # Self-evolving executable bash skills (indexed by 1-line # comment)
└── src/
    ├── main.rs              # Config loader, OpenAI-compatible client, fixed prefix, CLI + tool loop
    ├── memory.rs            # MEMORY.md reader + SQLite WAL/FTS5 memories & checkpoints store
    ├── skills.rs            # 1-line skill indexer, sanitized save_skill (bash -n), read_skill
    └── tools.rs             # Tool schemas & executors + safety guard + output clipping/offloading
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
   - `/skills` — Print the current 1-line `skills/` index
   - `/checkpoints` — Show recent task checkpoints from `state.db`
   - `/reset` — Clear conversation history and rebuild the fixed system prompt
   - `/exit` or `/quit` — Exit the CLI
