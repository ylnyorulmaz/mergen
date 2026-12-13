# Mergen

*Inspired by Mergen, the Turkic deity of wisdom and archery — "one shot, zero wasted tokens."*

An ultra-lightweight, single-binary Rust AI agent harness designed around strict token economy, transparent two-tier memory, progressive-disclosure skills, and crash-safe SQLite checkpointing—with zero external runtime dependencies.

## Thesis

Most agent frameworks trade away speed, cost efficiency, and inspectability for heavy runtimes (Python/Node/Docker/vector databases) and bloated system prompts. **Mergen** compiles down to a single stripped Rust binary (~a few MB) backed by plain Markdown files and an embedded SQLite database (`rusqlite` with bundled FTS5):

- **Token Economy & Telemetry (v0.2):**
  - **Cache-Friendly Fixed Prefix:** `SOUL.md`, `MEMORY.md`, and a deterministic 1-line-per-skill index (with no volatile timestamps or usage counters) are assembled once at the top of the system prompt, keeping LLM prompt caching intact across Reason → Act → Observe iterations.
  - **Prompt Cache Telemetry:** Parses `prompt_tokens`, `completion_tokens`, and cached input tokens (`prompt_tokens_details.cached_tokens`, `cached_tokens`, or `cache_read_input_tokens`) from OpenAI-compatible responses, prints `[telemetry] in: <prompt> (cached: <cached>) | out: <completion> | turns: <n>` after each turn, and tracks cumulative session stats via `/stats`.
  - **Batch-First Exploration:** Agent identity instructs batching inspection commands to cut round-trips.
  - **Output Clipping & Log Digests:** when `bash_exec` output exceeds `max_output_lines` (default `40`) or `max_output_chars` (default `4000`), the full log is saved under `.mergen/logs/` and only a digest (error blocks first, then the tail) is returned (see v0.8 below).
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
  - Run `mergen --acp` to speak newline-delimited JSON-RPC 2.0 over stdio (`initialize`, `session/new`, `session/prompt`, `session/cancel`, plus `session/update` notifications for `available_commands_update`, `tool_call`, `tool_call_update`, and `agent_message_chunk`).
  - Strict stdout hygiene: only valid JSON-RPC 2.0 frames are emitted to `stdout`; all diagnostics go to `stderr`.
  - Session-scoped `cwd` for `bash_exec`, `read_file`, `write_file`, and `.planning/` checkpoints, sharing the exact same Reason → Act → Observe engine as CLI mode.
- **Optional Git Worktree Task Isolation (v0.4):**
  - For multi-file or risky code modifications inside a Git repository, `checkpoint_start(task, plan_markdown, use_worktree: true)` creates an isolated branch (`mergen/<sanitized-slug>-<short-id>`) checked out under `<temp_dir>/mergen-worktrees/<repo_name>-<short-id>` and switches active tool execution (`bash_exec`, `read_file`, `write_file`) to that worktree, leaving the user's primary branch (`main`/`master`) and working tree untouched.
  - Worktree metadata (`worktree_path`, `worktree_branch`) is persisted in SQLite `checkpoints` (with backward-compatible automatic migration for existing `state.db` files).
  - Marking a worktree-backed checkpoint `completed` or `failed` via `checkpoint_update` returns a compact `git status --short` + `git diff --stat` summary along with the branch name and path for easy review/merge or cleanup.
  - `/resume` automatically re-attaches the session's `cwd` to the checkpoint's worktree if it still exists on disk; non-Git directories degrade gracefully with a clear notice.
- **Runtime Safety Guard:**
  - Destructive shell commands (e.g., `rm -rf /`, `mkfs`, `dd if=`, block device overwrites, fork bombs) are blocked in Rust before `bash` is ever spawned.
  - The guard is a best-effort pattern filter, not a sandbox: an obfuscated command (`bash -c`, `eval`, absolute binary paths) can slip past it. Run Mergen in a container or VM when the model is untrusted.
- **Enforced boundaries (v0.7.2):**
  - **Tool policy at dispatch.** Every tool call is checked against the context's allow-list before it runs, whether or not the tool appeared in the schema. A `delegate` sub-agent gets its own context with no delegate backend, no full schema, a read-only (`read_file`, `load_skill`) or edit (`+ edit_file`, `write_file`) allow-list and its own copy of the `cwd`, so it can neither run `bash_exec`, nor spawn another delegate (depth limit 1), nor move the parent into a worktree.
  - **Workspace confinement.** `read_file`, `write_file` and `edit_file` canonicalize every path and refuse anything outside the workspace root and the active worktree: `../` traversal, absolute paths and symlinks pointing outside are all rejected. New files are checked through their deepest existing parent. The only exception is reading back Mergen's own clipped-output files (`mergen_out_*.log`) in the temp directory.
  - **No secrets in child processes.** `bash_exec` removes provider API keys (`*_API_KEY`, the configured `api_key_env`) and `MERGEN_WEB_TOKEN` from the environment of the shell it spawns.
  - **Resilient LLM client.** `429`, `408`, `5xx` and network failures are retried up to 4 attempts with jittered exponential backoff (honoring `Retry-After`, capped at 30 s); `400`/`401`/`403` and other client errors are never retried. Connecting may take at most 15 s and the response may go silent for at most 120 s, so long generations are not cut off.

- **AXI tool envelope & fuel gauge (v0.8):**
  - **One envelope for every tool.** A result has three layers: a status line (`ok=true exit=0 dur=1.2s lines=18`, `ok=true count=3/47`, `ok=false err=stale_file path=src/lib.rs`), a compact body, and a `next:` hint that appears only when data was clipped or an error occurred (`next: call read_file path=src/lib.rs`).
  - **Log digests.** Long `bash_exec` output (e.g. a failing `cargo test`) is reduced to its line-numbered error blocks (`error[...]`, `panicked at`, `FAILED`, `npm ERR!`, ...) plus the last lines, while the full log goes to `.mergen/logs/<kind>-<ts>-<pid>-<seq>.log` (the newest 100 are kept, and `.mergen/` gets its own `.gitignore`). The `next:` hint gives the exact `read_file` line range to open if the digest is not enough.
  - **TOON tables.** List-shaped results (`recall`, the alternatives offered for an unknown skill or playbook) use `name[N]{col1,col2}:` followed by one comma-separated row per line instead of JSON arrays; values with commas, quotes, colons, brackets or edge whitespace are quoted.
  - **Stale-file guard.** `read_file`, `write_file` and `edit_file` record each file's mtime and size. If a file changed on disk since Mergen last saw it (a formatter, another editor, a `bash_exec` command), `edit_file` refuses with `err=stale_file` and `next: call read_file path=...` instead of patching outdated text.
  - **Fuel gauge.** The last line of every tool result is `[gauge turn=6 ctx=42.1k/200k(21%) cache=78% cost=$0.04 elapsed=48s]`: LLM calls so far, the latest context size against `context_window` (default 200k), the session's cache hit ratio, the estimated cost and the active (non-idle) time. The gauge rides only on `tool` messages, which are append-only history, so the system prompt prefix stays byte-for-byte identical across turns and prompt caching is untouched. Delegate sub-agents get no gauge.
  - **Cost.** With a `[pricing]` table in `mergen.toml` (USD per million input, cached input and output tokens), cost is computed from the token totals, delegates included. Without it, the provider-reported `usage.cost` (e.g. OpenRouter) is summed. If neither is available, it shows `cost=n/a`.
  - **`/reset` clears everything.** In the CLI, ACP and the web UI, `/reset` now also zeroes every telemetry counter (tokens, cache hits, turns, delegate turns, cost, active time) and forgets the stale-file stamps. The web TELEMETRY card shows the zeroed values as soon as the reply arrives.

## Architecture

```text
mergen/
├── Cargo.toml               # Single-binary deps + LTO/strip/opt-level="z" release profile
├── mergen.toml.example      # Endpoint, API key env var, model, clipping budget
├── SOUL.md                  # Agent identity, token-economy, and multi-step checkpoint rules
├── MEMORY.md                # Hot memory template (~60 lines cap)
├── skills/                  # Self-evolving executable bash skills (indexed by 1-line # comment)
├── .planning/               # Runtime task_plan.md & progress.md for multi-step tasks (gitignored)
└── src/
    ├── main.rs              # OpenAI client, shared turn runner, telemetry, loop breaker, CLI + --acp entry
    ├── config.rs            # Config discovery (mergen.toml + legacy fallback) & MERGEN_* env overrides
    ├── acp.rs               # ACP v1 stdio JSON-RPC 2.0 server (sessions, slash commands, tool_call updates, cancel)
    ├── memory.rs            # MEMORY.md reader + SQLite WAL/FTS5 memories, checkpoints (with worktree migration) & skill_usage store
    ├── skills.rs            # 1-line skill indexer, usage-annotated /skills formatter, sanitized save_skill (bash -n)
    ├── tools.rs             # CWD-scoped tool schemas & executors (bash/file/memory/skills/checkpoints) + safety guard + log digests
    ├── axi.rs               # AXI envelope (status line / body / next hint), TOON tables, log digests
    ├── gauge.rs             # FuelGauge telemetry line appended to tool results
    ├── mcp.rs               # (--features mcp) stdio JSON-RPC MCP client: lazy spawn, env isolation, timeouts
    ├── cron.rs              # (--features cron) persistent jobs in .mergen/cron.json, scheduler, webhook
    ├── verify.rs            # Verification gate: scope + command hooks on turns that changed files
    ├── evidence.rs          # Append-only JSONL evidence trail (FNV-1a hashes, previews, log links)
    └── worktree.rs          # Optional Git worktree manager (sanitized mergen/* branches, summaries, safe cleanup)
```

## Quickstart

1. **Configure:**
   ```bash
   cp mergen.toml.example mergen.toml
   export OPENROUTER_API_KEY="your_api_key_here"
   ```
   Edit `mergen.toml` to point to any OpenAI-compatible `/chat/completions` endpoint (OpenRouter, DeepSeek, NVIDIA NIM, Ollama, vLLM, etc.).

2. **Build & Run:**
   ```bash
   cargo build --release
   ./target/release/mergen
   ```
   Or run a single one-shot prompt:
   ```bash
   ./target/release/mergen "Inspect this repo and summarize its architecture"
   ```

3. **Interactive Commands:**
   - `/stats` — Display cumulative session token usage, cache hit ratio, total LLM turns, estimated cost and active time
   - `/resume` — Load the latest `in_progress` checkpoint + `task_plan.md` into the user turn (system prompt prefix untouched) and automatically re-attach the session's `cwd` to its Git worktree if present
   - `/skills` — Print the `skills/` index alongside per-skill usage counts (e.g. `check_disk.sh (uses: 3) — ...`)
   - `/checkpoints` — Show recent task checkpoints from `state.db` (including attached `mergen/*` worktree branch when used)
   - `/worktrees` — List active `mergen/*` Git worktrees with branch name and path
   - `/worktree-clean <path-or-branch> [--force]` — Safely remove a finished or discarded `mergen/*` worktree (refuses dirty worktrees unless `--force` is passed; never touches `main`/`master`)
   - `/reset` — Clear conversation history, reset `cwd` to the base workspace, rebuild the fixed system prompt and zero all session telemetry
   - `/exit` or `/quit` — Exit the CLI

## Embedded Web UI (v0.7, optional)

Mergen ships an optional, dependency-free web UI. It is **off by default**: without `--web` no socket is opened, no port is bound, and no extra memory is used. The UI is a single embedded HTML file (`assets/ui.html`, ~18 KB) served over a minimal HTTP/1.1 + Server-Sent Events server built directly on `tokio::net::TcpListener` — no web framework is pulled in.

The web module is opt-in at **compile time** as well (v0.7.2): build it with `cargo build --release --features web`. The default build is headless.

```bash
# Loopback only (default host 127.0.0.1, default port 8080)
mergen --web

# Another address or port
mergen --web --host 0.0.0.0 --port 9000
```

**VPS safety lock.** Binding outside the loopback interface (`127.0.0.1`, `localhost`, `::1`) requires `MERGEN_WEB_TOKEN`. Without it the server refuses to start:

```bash
export MERGEN_WEB_TOKEN=$(openssl rand -hex 24)
mergen --web --host 0.0.0.0
```

**A token is always required (v0.7.2).** On loopback without `MERGEN_WEB_TOKEN`, Mergen generates a random 256-bit session token at startup and prints a ready-to-open link (`http://127.0.0.1:8080/#token=...`). The token travels in the URL fragment, which browsers never send to the server; the UI moves it into `localStorage` and strips it from the address bar. Every API endpoint requires `Authorization: Bearer <token>`. The HTML shell itself stays reachable so the token prompt can be shown. The token cannot be changed or cleared through the API.

**Hardening (v0.7.2).**
- Every request must carry a `Host` header naming the bound address (or a loopback name when bound to loopback), which blocks DNS-rebinding attacks.
- `POST`/`PUT`/`DELETE` requests with a cross-origin `Origin` header are rejected with `403`, and so are requests whose `Content-Type` is not `application/json` (no `text/plain` "simple request" CSRF).
- Requests must arrive within 10 seconds (slowloris protection), at most 64 connections are served at once (the rest get `503`), bodies are capped at 1 MiB, and a failing `accept()` (e.g. `EMFILE`) is logged instead of stopping the server.
- All SSE `data:` payloads are JSON-encoded.

**Features**
- Live chat over SSE, with tool calls and their output rendered as collapsible `<details>` blocks
- The existing slash commands (`/skills`, `/stats`, `/reset`, `/checkpoints`, `/worktrees`) work straight from the chat box
- Live telemetry panel: tokens in, cached tokens, cache hit ratio, tokens out, turns, delegate turns
- Session panel with the active model and `subagent_model`, plus an in-session model override (the config file is never modified)
- Loaded `SKILL.md` playbooks and the skill index
- Active `mergen/*` Git worktrees
- **Settings panel (v0.7.1):** edit the provider, base URL, model, subagent model and API key, or edit the raw `mergen.toml` directly. Changes are written to the config file atomically (mode `0600`) and hot-reloaded into the running session — no restart needed.

**Settings panel (v0.7.1).** The `settings` button in the header opens a panel with two tabs:

- **general** — provider preset, base URL, model, subagent model and the API key
- **raw mergen.toml** — the configuration file verbatim, for anything the form does not cover

The API key is **write-only**: the server never sends it back to the browser. The panel only shows whether a key is configured, where it comes from (`env` or `config`) and a masked hint with the last four characters. The raw TOML view masks the `api_key` value as well, and saving it back keeps the stored key instead of overwriting it with the mask.

**API.** The panel is a thin client over two endpoints, both protected by the same `MERGEN_WEB_TOKEN` bearer auth as the rest of the API:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/config` | active provider, base URL, model, subagent model, config path, masked key info |
| `POST` | `/api/config` | update the configuration (`provider`/`base_url`/`model`/`subagent_model`/`api_key`, or `raw_config` with TOML text) |

A malformed `raw_config` is rejected with `400` and the file is left untouched. An empty `api_key` keeps the current key.

**Feature flag.** The web code lives behind the `web` Cargo feature, which is **off by default** since v0.7.2. The default build is a pure headless binary with no web code linked in at all:

```bash
cargo build --release                 # headless
cargo build --release --features web  # with the embedded web UI
```

## MCP Servers (v0.9, optional)

Mergen can use tools from [Model Context Protocol](https://modelcontextprotocol.io) servers over stdio. Like the web UI, the client is opt-in at compile time and adds no crate (it uses the existing `tokio` and `serde_json`):

```bash
cargo build --release --features mcp        # headless + MCP
cargo build --release --features web,mcp    # web UI + MCP
```

Declare servers in `mergen.toml`:

```toml
[mcp.servers.filesystem]
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
env = { NODE_ENV = "production" }
timeout_secs = 30
```

**Lazy discovery, zero idle cost.** Server tools are never put into the tool schema or the system prompt. With at least one server configured the model gets three fixed meta-tools, plus a single static line at the end of the system prompt (`Configured MCP servers (lazy): filesystem. Use mcp_list -> mcp_inspect -> mcp_call.`). With no server configured, neither the tools nor the line exist.

| Tool | What it returns |
|---|---|
| `mcp_list(server?)` | `ok=true servers=1 tools=14` + a TOON table `tools[14]{server,name,description}:` with one-line descriptions, then `next: call mcp_inspect ...` |
| `mcp_inspect(server, tool)` | the description and `inputSchema` of that one tool only |
| `mcp_call(server, tool, arguments?)` | the `content` blocks (text verbatim, images/resources as one-line summaries) in the AXI envelope; long output is digested like `bash_exec`, with the full text in `.mergen/logs/mcp-<server>-<tool>-….log` |

Because the system prompt only ever names the servers, the prefix stays byte-for-byte identical across turns and the prompt cache keeps hitting, however many tools the servers expose.

**Process model and safety.**
- **Lazy start.** A server is spawned in the workspace root on its first use, and `initialize` / `notifications/initialized` run then. Tool lists are cached until `/reset` or a `notifications/tools/list_changed`.
- **Environment isolation.** The child starts from an empty environment and only gets `PATH`, `HOME`, `LANG`, `TMPDIR` and its own `env` table. LLM API keys and `MERGEN_WEB_TOKEN` never reach it.
- **Timeouts and crashes.**
  - `initialize`, `tools/list` and `tools/call` each run under `timeout_secs` (default 30).
  - A timeout returns `err=mcp_timeout` and stops the server.
  - A crash returns `err=mcp_process_exited` with the exit code and the tail of the server's stderr.
  - Either way, the next call starts the server afresh, at most 3 times per session; after that, fix the config and `/reset`.
  - Messages are capped at 16 MiB.
- **Clean shutdown.** `/reset` (CLI, web, ACP) and the end of a session close the servers' stdin and kill whatever is still running.
- **No MCP for sub-agents.** `delegate` sub-agents never see the meta-tools, and the dispatcher refuses them in any context without MCP access.
- **Secrets in the settings panel.** Credential-like `env` values (`*TOKEN*`, `*KEY*`, `*SECRET*`, …) are masked in the web raw config editor, and saving the masked text keeps the stored values.

The `[mcp]` table is parsed and preserved by every build, so saving settings from a binary without `--features mcp` never drops it. Such a binary prints one warning and ignores the servers.

## Scheduled Jobs (v0.10, optional)

Mergen can run prompts later: once (`in=5m`) or on a repeat (`every=15m`). Like MCP and the web UI, this is opt-in at compile time and adds no crate (it uses the existing `tokio`, `serde_json` and `reqwest`):

```bash
cargo build --release --features cron          # headless + cron
cargo build --release --features web,cron      # web UI + cron (the usual pairing)
```

The model gets three tools, and the system prompt gets one fixed line at its end (`Cron tools available: cron_add (in=5m / every=15m), cron_list, cron_remove.`). Nothing about the jobs themselves ever enters the prompt, so the prefix stays byte-for-byte identical however jobs are added, run or removed.

| Tool | What it returns |
|---|---|
| `cron_add(name, schedule, prompt, max_turns?)` | `ok=true id=3f9a0c1e next_run="2026-12-13T10:15:00Z" one_shot=false` |
| `cron_list()` | `ok=true count=2/20` + a TOON table `jobs[2]{id,name,schedule,next_run,last_status}:` |
| `cron_remove(id)` | `ok=true id=...`, or `err=not_found` with `next: call cron_list ...` |

A bad schedule returns `err=invalid_schedule` with a `next:` example. Durations are `<n>s|m|h|d`; `every=` must be at least `1m`, and both kinds are capped at `365d`.

**Where jobs run.** Jobs are stored in `.mergen/cron.json` in the workspace, so a job added from the CLI, ACP or the web UI is the same job. They run while a scheduler is up:

```bash
mergen --web          # the web server always runs the scheduler (with --features cron)
mergen cron run       # or a headless scheduler in the foreground
mergen cron list      # print the jobs and exit
```

Run one scheduler per workspace. Two schedulers would not run a job twice (see below), but they would race for due jobs.

**How a run works.**
- **Isolated session.** Each run starts from the fixed system prompt and an empty history, with the workspace root as its cwd.
- **Hard budget.** A run is capped at `max_turns` tool rounds (default 6, at most 20) and `timeout_secs` wall-clock seconds (default 120). Hitting either ends the run with `max_turns` or `timeout`.
- **No overlap.** A job is marked `running` when the scheduler claims it. A due job that is still running is skipped.
- **One-shot jobs delete themselves** after their run. A repeating job records `last_run_at`, `last_status`, `last_summary` and `last_log_path`, and is scheduled again.
- **Full transcript in a log.** Every run writes `.mergen/logs/cron-<id>-….log` with the prompt, each tool call and the answer; a one-line summary goes to the store.
- **Restart safe.** Writes go to a temp file renamed over `cron.json`, under a lock file shared with other Mergen processes. A scheduler that starts clears `running` flags left by a crash and marks those jobs `interrupted`. A corrupt store is reported and never overwritten.

**Safety.**
- **No chains.** A running job may call `cron_list`, but `cron_add` and `cron_remove` return `err=cron_nested_forbidden`, so a job cannot reschedule itself. Its schema does not even list them.
- **No sub-agent access.** `delegate` sub-agents never see the cron tools, and the dispatcher refuses them outside a session.
- **No MCP in jobs.** Jobs run without MCP servers.
- **Limits.** `max_jobs` (default 20) caps the store.
- **A job has the main agent's other tools,** `bash_exec` included, and runs unattended. Only schedule prompts you would run yourself.

**Notifications.** With `notify_webhook` set, each finished run (success or failure) is POSTed as JSON: `text` and `content` hold a one-line summary (the fields Telegram, Slack and Discord read), next to `job_id`, `name`, `status`, `summary`, `finished_at`, `duration_secs` and `log`. Delivery is best effort: a failure is logged on stderr, without the URL, and never affects the run. In the web UI, the **Cron** card in the right panel lists the jobs and the latest runs (`GET /api/cron`, token required).

```toml
[cron]
tick_secs = 15
max_jobs = 20
default_max_turns = 6
default_timeout_secs = 120
# notify_webhook = "https://api.telegram.org/bot<TOKEN>/sendMessage?chat_id=<CHAT_ID>"
```

The web settings editor masks `notify_webhook` like an API key, and saving the masked text keeps the stored URL. `/reset` clears the conversation and the telemetry but never the jobs: remove them with `cron_remove`. The `[cron]` table is parsed and preserved by every build; a binary without `--features cron` prints one warning and ignores it.

## Verification Gate & Evidence Trail (v0.11)

Both are part of every build (no feature flag, no crate) and do nothing until configured.

### Verification gate (`[verify]`)

```toml
[verify]
command = "cargo check"        # must exit 0
timeout_secs = 60
max_retries = 2
# allowed_paths = ["src/", "tests/"]   # optional scope, relative to the repository root
```

When the agent ends a turn that **changed files**, Mergen checks the work itself before the turn counts as done. A turn changed files when one of these happened:
- a successful `write_file` or `edit_file`;
- an edit-mode `delegate`;
- a new entry in `git status --porcelain`.

Chat turns and read-only turns never trigger the gate. They spawn no process and add no latency and no tokens. The porcelain snapshot is only taken before a tool that can change files without Mergen knowing which ones (`bash_exec`, `delegate`, `mcp_call`).

1. **Scope hook.** With `allowed_paths`, every changed file must sit under one of the prefixes (or match an exact file such as `Cargo.toml`). Otherwise the check fails:
   `[VERIFY_FAILED] out-of-scope file modified: notes.txt (allowed: src/). Revert those changes and retry.`
2. **Command hook.** `command` runs like `bash_exec`: in the agent's cwd, with API keys and the web token scrubbed from its environment, under `timeout_secs`.
   - **Exit 0:** the turn ends normally. Nothing is added to the conversation and the model is not called again, so a pass costs **0 tokens**.
   - **Non-zero exit:** the full output goes to `.mergen/logs/verify-….log`. The model gets one short user message built from the error lines (with `-->` locations), or the last 15 lines when no error line is recognised, capped at about 100 tokens:
     `[VERIFY_FAILED] cargo check exited with 101. Errors: error[E0425]: cannot find value `x` in this scope | --> src/lib.rs:2:5. Full log: .mergen/logs/verify-….log. Fix and retry.`

**Retry lock.** After `max_retries` fed-back failures, the next failure ends the turn as `verify_failed`. The CLI, the web UI and ACP report this with the last summary; a cron run records it as its status. One write plus `max_retries + 1` checks is the most a turn can spend on the gate.

**Delegates and cron.** An edit-mode `delegate` runs the gate inside its own loop, so the sub-agent fixes its own breakage before reporting back; the parent then checks again. Cron jobs that change files are verified the same way.

**Settings.** The gate is read per turn in the web UI, so a `[verify]` change saved in Settings applies to the next message. The CLI and ACP read it at startup. The feedback is appended like any user message, so the cached prefix never changes.

### Evidence trail (`[evidence]`)

```toml
[evidence]
enabled = true                 # on whenever the table exists, unless false
dir = ".mergen/traces"
```

Every session (CLI, web, ACP) and every cron run writes one append-only file, `<dir>/<run_id>.jsonl`. Each step is one JSON line, flushed immediately:

| Field | Meaning |
|---|---|
| `run_id`, `step`, `timestamp_ms` | Which run, which step (1, 2, …), when |
| `kind` | `tool_call`, `file_edit`, `verify_hook`, `delegate_exit` or `cron_run` |
| `command_or_tool` | `bash_exec: cargo test`, `edit_file src/lib.rs`, `delegate (edit)`, `cargo check`; sub-agent steps are prefixed `delegate/` |
| `exit_code` | From the AXI status line (`exit=…`) or the verify command |
| `diff_stat` | For file edits: `src/lib.rs +3 -1` from `git diff --numstat`, or `(untracked)` |
| `output_hash` | 64-bit FNV-1a of the raw output, in hex. Deterministic, implemented in-tree |
| `output_preview` | The first and last 200 characters |
| `log_path` | The `.mergen/logs/…` file the AXI envelope or the gate already wrote. Logs are linked, never copied |
| `tokens_used` | Prompt + completion tokens of the LLM call that requested the step (plus the sub-agent's usage for `delegate_exit`); 0 for verify hooks |

The trail lives entirely outside the model's context. It never enters the system prompt or the message history, so it costs no tokens and the prompt cache is untouched. `/reset` starts a new `run_id` (and file) and keeps the old file as an audit record. Files inside `.mergen/` are git-ignored automatically.

## Git Worktree Isolation Workflow (v0.4)

When tackling a multi-file refactor or risky edit inside a Git repository, Mergen can isolate all file and shell mutations in a dedicated Git worktree:

1. **Start isolated checkpoint:** The agent calls `checkpoint_start(task, plan_markdown, use_worktree: true)`. Mergen shells out directly to the system `git` binary (via `Command::arg`, never `sh -c`) to create branch `mergen/<sanitized-slug>-<short-id>` checked out under `<temp_dir>/mergen-worktrees/<repo_name>-<short-id>`, persists `worktree_path` and `worktree_branch` in `state.db`, and switches session tool execution (`bash_exec`, `read_file`, `write_file`) to that directory. Your primary branch (`main`/`master`) and uncommitted files stay untouched.
2. **Finish & review:** When `checkpoint_update` marks the checkpoint `completed` or `failed`, its output includes a compact `git status --short` + `git diff --stat` summary, branch name, and path.
3. **Resume across restarts:** Running `/resume` (in CLI or ACP mode) loads the latest `in_progress` checkpoint and automatically re-attaches the session's `cwd` to the saved worktree directory.
4. **Inspect or clean up:**
   - `/worktrees` lists all active `mergen/*` worktrees for the current repository.
   - `/worktree-clean <path-or-branch>` removes a clean worktree safely; pass `--force` to discard uncommitted changes in a `mergen/*` worktree.
   - Outside a Git repository, worktree requests and commands degrade gracefully with a clear notice without crashing.

## Using with T3 Code (Local ACP)

Mergen can be attached directly as a **Local ACP** provider in [T3 Code](https://t3.chat) (or any ACP v1 compatible client such as Zed):

1. **Build the release binary** and place `mergen.toml` in `~/.config/mergen/mergen.toml` (or alongside the binary / in the workspace):
   ```bash
   cargo build --release
   mkdir -p ~/.config/mergen
   cp mergen.toml.example ~/.config/mergen/mergen.toml
   ```
   Mergen resolves `mergen.toml` automatically in order: `MERGEN_CONFIG` → `./mergen.toml` → `<binary-dir>/mergen.toml` → `~/.config/mergen/mergen.toml`.
   *(Backward compatibility: if no `mergen.toml` is found, Mergen falls back to legacy `zerohermes.toml` / `ZEROHERMES_*` environment variables with a deprecation notice on `stderr`.)*

2. **Add a Local ACP provider in T3 Code:**
   - **Binary Path:** `/path/to/mergen/target/release/mergen`
   - **Arguments:** `--acp`
   - **Environment Variables:**
     - `OPENROUTER_API_KEY=<your_api_key>` *(or whichever variable `api_key_env` references in `mergen.toml`)*
     - Optional overrides: `MERGEN_CONFIG`, `MERGEN_API_URL`, `MERGEN_MODEL`, `MERGEN_API_KEY_ENV`, `MERGEN_API_KEY`

3. **In-session slash commands** advertised automatically via `available_commands_update`: `/stats`, `/skills`, `/checkpoints`, `/worktrees`, `/worktree-clean`, `/resume`, `/reset`.
