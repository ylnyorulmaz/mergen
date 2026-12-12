# Hot Memory (Permanent Profile & Rules)
<!-- Keep this file under ~60 lines. Move detailed or historical facts to cold memory via `remember`. -->

## User Profile
- Name: (set your name or handle)
- Primary OS / Shell: Linux / bash
- Preferred Languages: Rust, TypeScript, Python
- Communication Style: Direct, concise, technical, no fluff

## Permanent Working Rules
- Never hardcode API keys, tokens, or credentials in code, memory, or skills.
- Prefer small, verifiable edits and run compiler/tests after changes.
- Batch shell inspection commands to reduce LLM round-trips.
- Check existing skills before writing ad-hoc multi-step bash pipelines.

## Active Environment Notes
- Workspace root: current working directory
- Config file: `zerohermes.toml` (ignored by git)
- State database: `state.db` (SQLite WAL + FTS5, ignored by git)
