use rusqlite::{params, Connection, OptionalExtension};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

pub const HOT_MEMORY_MAX_LINES: usize = 60;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryEntry {
    pub topic: String,
    pub fact: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    pub id: i64,
    pub task: String,
    pub status: String,
    pub step: String,
    pub updated_at: String,
    pub worktree_path: Option<String>,
    pub worktree_branch: Option<String>,
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillUsage {
    pub name: String,
    pub use_count: i64,
    pub last_used_at: String,
}

/// Reads `MEMORY.md` (hot memory) and caps it at ~60 lines to keep the fixed prompt prefix lean.
pub fn read_hot_memory(path: &Path) -> String {
    match std::fs::read_to_string(path) {
        Ok(content) => cap_hot_memory(&content, HOT_MEMORY_MAX_LINES),
        Err(_) => "No MEMORY.md found yet.".to_string(),
    }
}

fn cap_hot_memory(content: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() <= max_lines {
        return content.trim().to_string();
    }
    let mut kept = lines[..max_lines].join("\n");
    kept.push_str(&format!(
        "\n\n[MEMORY.md truncated to {max_lines} lines; move older details to cold memory via `remember`.]"
    ));
    kept
}

/// Thread-safe SQLite store backing cold FTS5 memory (`memories`) and crash-safe `checkpoints`.
pub struct MemoryStore {
    conn: Mutex<Connection>,
}

impl MemoryStore {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create state db directory: {e}"))?;
            }
        }

        let conn = Connection::open(path)
            .map_err(|e| format!("failed to open SQLite state db {}: {e}", path.display()))?;

        Self::init_connection(conn)
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("failed to open in-memory SQLite db: {e}"))?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;

             CREATE VIRTUAL TABLE IF NOT EXISTS memories USING fts5(
                 topic,
                 fact,
                 created_at
             );

             CREATE TABLE IF NOT EXISTS checkpoints (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 task TEXT NOT NULL,
                 status TEXT NOT NULL,
                 step TEXT NOT NULL,
                 updated_at TEXT NOT NULL,
                 worktree_path TEXT,
                 worktree_branch TEXT
             );

             CREATE TABLE IF NOT EXISTS skill_usage (
                 name TEXT PRIMARY KEY,
                 use_count INTEGER NOT NULL,
                 last_used_at TEXT NOT NULL
             );",
        )
        .map_err(|e| format!("failed to initialize SQLite schema: {e}"))?;

        Self::migrate_checkpoints_schema(&conn)?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn migrate_checkpoints_schema(conn: &Connection) -> Result<(), String> {
        let mut stmt = conn
            .prepare("PRAGMA table_info(checkpoints)")
            .map_err(|e| format!("failed to inspect checkpoints schema: {e}"))?;
        let cols: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(1))
            .map_err(|e| format!("failed to read checkpoints schema info: {e}"))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("failed to decode checkpoints column info: {e}"))?;

        if !cols.iter().any(|c| c == "worktree_path") {
            conn.execute("ALTER TABLE checkpoints ADD COLUMN worktree_path TEXT", [])
                .map_err(|e| format!("failed to migrate checkpoints.worktree_path: {e}"))?;
        }
        if !cols.iter().any(|c| c == "worktree_branch") {
            conn.execute(
                "ALTER TABLE checkpoints ADD COLUMN worktree_branch TEXT",
                [],
            )
            .map_err(|e| format!("failed to migrate checkpoints.worktree_branch: {e}"))?;
        }

        Ok(())
    }

    pub fn current_utc_timestamp(&self) -> Result<String, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;
        conn.query_row("SELECT strftime('%Y-%m-%dT%H:%M:%SZ', 'now')", [], |row| {
            row.get(0)
        })
        .map_err(|e| format!("failed to compute UTC timestamp: {e}"))
    }

    pub fn remember(&self, topic: &str, fact: &str) -> Result<String, String> {
        let topic = topic.trim();
        let fact = fact.trim();
        if topic.is_empty() || fact.is_empty() {
            return Err("both `topic` and `fact` must be non-empty".to_string());
        }

        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        let created_at: String = conn
            .query_row("SELECT strftime('%Y-%m-%dT%H:%M:%SZ', 'now')", [], |row| {
                row.get(0)
            })
            .map_err(|e| format!("failed to compute UTC timestamp: {e}"))?;

        conn.execute(
            "INSERT INTO memories (topic, fact, created_at) VALUES (?1, ?2, ?3)",
            params![topic, fact, created_at],
        )
        .map_err(|e| format!("failed to store memory: {e}"))?;

        Ok(format!(
            "Saved memory under topic `{topic}` at {created_at}."
        ))
    }

    pub fn recall(&self, query: &str, limit: usize) -> Result<Vec<MemoryEntry>, String> {
        let limit = limit.clamp(1, 20) as i64;
        let tokens = tokenize_query(query);
        if tokens.is_empty() {
            return Err("`query` must contain at least one search term".to_string());
        }

        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        // Try strict AND match first for high precision, then fall back to OR for broader recall.
        let and_query = tokens.join(" AND ");
        let mut results = run_fts_query(&conn, &and_query, limit)?;
        if results.is_empty() && tokens.len() > 1 {
            let or_query = tokens.join(" OR ");
            results = run_fts_query(&conn, &or_query, limit)?;
        }

        Ok(results)
    }

    /// Like [`recall`](Self::recall), plus the total number of matches (so a
    /// caller can report `count=shown/total`).
    pub fn recall_with_total(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<(Vec<MemoryEntry>, usize), String> {
        let results = self.recall(query, limit)?;
        if results.is_empty() {
            return Ok((results, 0));
        }
        let tokens = tokenize_query(query);
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;
        // Count with the same expression `recall` settled on.
        let and_total = count_fts_matches(&conn, &tokens.join(" AND "))?;
        let total = if and_total > 0 {
            and_total
        } else {
            count_fts_matches(&conn, &tokens.join(" OR "))?
        };
        let shown = results.len();
        Ok((results, total.max(shown)))
    }

    #[cfg(test)]
    pub fn create_checkpoint(&self, task: &str, step: &str) -> Result<i64, String> {
        self.create_checkpoint_with_worktree(task, step, None, None)
    }

    pub fn create_checkpoint_with_worktree(
        &self,
        task: &str,
        step: &str,
        worktree_path: Option<&str>,
        worktree_branch: Option<&str>,
    ) -> Result<i64, String> {
        let task = task.trim();
        let step = step.trim();
        if task.is_empty() {
            return Err("checkpoint `task` must be non-empty".to_string());
        }
        let step_val = if step.is_empty() { "initialized" } else { step };

        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        conn.execute(
            "INSERT INTO checkpoints (task, status, step, updated_at, worktree_path, worktree_branch)
             VALUES (?1, 'in_progress', ?2, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'), ?3, ?4)",
            params![
                truncate_summary(task, 240),
                truncate_summary(step_val, 160),
                worktree_path,
                worktree_branch,
            ],
        )
        .map_err(|e| format!("failed to create checkpoint: {e}"))?;

        Ok(conn.last_insert_rowid())
    }

    pub fn get_checkpoint(&self, id: i64) -> Result<Option<Checkpoint>, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        conn.query_row(
            "SELECT id, task, status, step, updated_at, worktree_path, worktree_branch
             FROM checkpoints
             WHERE id = ?1",
            params![id],
            Self::decode_checkpoint_row,
        )
        .optional()
        .map_err(|e| format!("failed to query checkpoint #{id}: {e}"))
    }

    fn decode_checkpoint_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Checkpoint> {
        Ok(Checkpoint {
            id: row.get(0)?,
            task: row.get(1)?,
            status: row.get(2)?,
            step: row.get(3)?,
            updated_at: row.get(4)?,
            worktree_path: row.get(5)?,
            worktree_branch: row.get(6)?,
        })
    }

    pub fn update_checkpoint(&self, id: i64, status: &str, step: &str) -> Result<(), String> {
        let status = status.trim();
        if !matches!(status, "in_progress" | "completed" | "failed") {
            return Err(format!(
                "invalid checkpoint status `{status}`: must be one of `in_progress`, `completed`, `failed`"
            ));
        }
        let step = step.trim();
        if step.is_empty() {
            return Err("checkpoint `step` must be non-empty".to_string());
        }

        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        let rows = conn
            .execute(
                "UPDATE checkpoints
                 SET status = ?1, step = ?2, updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                 WHERE id = ?3",
                params![status, truncate_summary(step, 160), id],
            )
            .map_err(|e| format!("failed to update checkpoint #{id}: {e}"))?;

        if rows == 0 {
            return Err(format!("checkpoint #{id} not found"));
        }

        Ok(())
    }

    pub fn in_progress_checkpoints(&self) -> Result<Vec<Checkpoint>, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        let mut stmt = conn
            .prepare(
                "SELECT id, task, status, step, updated_at, worktree_path, worktree_branch
                 FROM checkpoints
                 WHERE status = 'in_progress'
                 ORDER BY id DESC",
            )
            .map_err(|e| format!("failed to prepare in_progress checkpoint query: {e}"))?;

        let rows = stmt
            .query_map([], Self::decode_checkpoint_row)
            .map_err(|e| format!("failed to query in_progress checkpoints: {e}"))?;

        let mut items = Vec::new();
        for row in rows {
            items.push(row.map_err(|e| format!("failed to read checkpoint row: {e}"))?);
        }
        Ok(items)
    }

    pub fn latest_in_progress_checkpoint(&self) -> Result<Option<Checkpoint>, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        conn.query_row(
            "SELECT id, task, status, step, updated_at, worktree_path, worktree_branch
             FROM checkpoints
             WHERE status = 'in_progress'
             ORDER BY id DESC
             LIMIT 1",
            [],
            Self::decode_checkpoint_row,
        )
        .optional()
        .map_err(|e| format!("failed to query latest in_progress checkpoint: {e}"))
    }

    pub fn recent_checkpoints(&self, limit: usize) -> Result<Vec<Checkpoint>, String> {
        let limit = limit.clamp(1, 50) as i64;
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        let mut stmt = conn
            .prepare(
                "SELECT id, task, status, step, updated_at, worktree_path, worktree_branch
                 FROM checkpoints
                 ORDER BY id DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("failed to prepare checkpoint query: {e}"))?;

        let rows = stmt
            .query_map(params![limit], Self::decode_checkpoint_row)
            .map_err(|e| format!("failed to query checkpoints: {e}"))?;

        let mut items = Vec::new();
        for row in rows {
            items.push(row.map_err(|e| format!("failed to read checkpoint row: {e}"))?);
        }
        Ok(items)
    }

    pub fn record_skill_usage(&self, name: &str) -> Result<i64, String> {
        let canonical = normalize_skill_key(name);
        if canonical.is_empty() {
            return Err("skill name cannot be empty".to_string());
        }

        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        conn.execute(
            "INSERT INTO skill_usage (name, use_count, last_used_at)
             VALUES (?1, 1, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
             ON CONFLICT(name) DO UPDATE SET
                 use_count = use_count + 1,
                 last_used_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')",
            params![canonical],
        )
        .map_err(|e| format!("failed to record skill usage for `{canonical}`: {e}"))?;

        conn.query_row(
            "SELECT use_count FROM skill_usage WHERE name = ?1",
            params![canonical],
            |row| row.get(0),
        )
        .map_err(|e| format!("failed to read updated skill usage for `{canonical}`: {e}"))
    }

    pub fn get_skill_usage_counts(&self) -> Result<HashMap<String, i64>, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        let mut stmt = conn
            .prepare("SELECT name, use_count FROM skill_usage")
            .map_err(|e| format!("failed to prepare skill_usage query: {e}"))?;

        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })
            .map_err(|e| format!("failed to query skill_usage: {e}"))?;

        let mut counts = HashMap::new();
        for row in rows {
            let (name, count) =
                row.map_err(|e| format!("failed to decode skill_usage row: {e}"))?;
            counts.insert(name, count);
        }
        Ok(counts)
    }

    #[cfg(test)]
    pub fn get_skill_usage(&self, name: &str) -> Result<Option<SkillUsage>, String> {
        let canonical = normalize_skill_key(name);
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        conn.query_row(
            "SELECT name, use_count, last_used_at FROM skill_usage WHERE name = ?1",
            params![canonical],
            |row| {
                Ok(SkillUsage {
                    name: row.get(0)?,
                    use_count: row.get(1)?,
                    last_used_at: row.get(2)?,
                })
            },
        )
        .optional()
        .map_err(|e| format!("failed to query skill usage: {e}"))
    }
}

fn normalize_skill_key(name: &str) -> &str {
    let trimmed = name.trim();
    trimmed.strip_suffix(".sh").unwrap_or(trimmed)
}

fn count_fts_matches(conn: &Connection, fts_expr: &str) -> Result<usize, String> {
    conn.query_row(
        "SELECT count(*) FROM memories WHERE memories MATCH ?1",
        params![fts_expr],
        |row| row.get::<_, i64>(0),
    )
    .map(|n| n.max(0) as usize)
    .map_err(|e| format!("failed to count FTS5 matches: {e}"))
}

fn run_fts_query(
    conn: &Connection,
    fts_expr: &str,
    limit: i64,
) -> Result<Vec<MemoryEntry>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT topic, fact, created_at
             FROM memories
             WHERE memories MATCH ?1
             ORDER BY bm25(memories)
             LIMIT ?2",
        )
        .map_err(|e| format!("failed to prepare FTS5 recall query: {e}"))?;

    let rows = stmt
        .query_map(params![fts_expr, limit], |row| {
            Ok(MemoryEntry {
                topic: row.get(0)?,
                fact: row.get(1)?,
                created_at: row.get(2)?,
            })
        })
        .map_err(|e| format!("failed to execute FTS5 recall query: {e}"))?;

    let mut entries = Vec::new();
    for row in rows {
        entries.push(row.map_err(|e| format!("failed to decode memory row: {e}"))?);
    }
    Ok(entries)
}

/// Quotes each search token so punctuation like `-`, `/`, `:` never triggers an FTS5 syntax error.
fn tokenize_query(raw: &str) -> Vec<String> {
    raw.split_whitespace()
        .filter_map(|part| {
            let cleaned = part.replace('"', "").trim().to_string();
            if cleaned.is_empty() {
                None
            } else {
                Some(format!("\"{cleaned}\""))
            }
        })
        .collect()
}

fn truncate_summary(input: &str, max_chars: usize) -> String {
    let single_line = input.replace(['\r', '\n'], " ");
    let trimmed = single_line.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fts5_remember_and_recall_handles_punctuation() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");
        store
            .remember(
                "http-client",
                "Use reqwest with rustls-tls and default-features = false in src/main.rs",
            )
            .expect("remember");
        store
            .remember("database", "SQLite WAL mode with FTS5 bundled in rusqlite")
            .expect("remember");

        let hits = store
            .recall("rustls-tls src/main.rs", 5)
            .expect("recall punctuation");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].topic, "http-client");

        let fallback_hits = store
            .recall("rusqlite nonexistentterm", 5)
            .expect("recall OR fallback");
        assert_eq!(fallback_hits.len(), 1);
        assert_eq!(fallback_hits[0].topic, "database");
    }

    #[test]
    fn checkpoints_lifecycle_and_in_progress_recovery() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");
        let id1 = store
            .create_checkpoint("migrate database schema", "step 1: backup")
            .expect("create cp1");
        let id2 = store
            .create_checkpoint("build release binary", "step 1: cargo check")
            .expect("create cp2");

        let active = store.in_progress_checkpoints().expect("in_progress query");
        assert_eq!(active.len(), 2);
        assert_eq!(active[0].id, id2);
        assert_eq!(active[0].status, "in_progress");
        assert_eq!(active[1].id, id1);

        // Reject invalid status
        assert!(store.update_checkpoint(id2, "unknown", "bad").is_err());

        // Complete cp2 -> only cp1 remains in_progress
        store
            .update_checkpoint(id2, "completed", "cargo build --release passed")
            .expect("complete cp2");

        let latest = store
            .latest_in_progress_checkpoint()
            .expect("latest in_progress")
            .expect("cp1 should still be in_progress");
        assert_eq!(latest.id, id1);
        assert_eq!(latest.task, "migrate database schema");
        assert_eq!(latest.step, "step 1: backup");

        let list = store.recent_checkpoints(5).expect("list");
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].id, id2);
        assert_eq!(list[0].status, "completed");
        assert_eq!(list[0].step, "cargo build --release passed");
    }

    #[test]
    fn skill_usage_increments_and_normalizes_suffix() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");
        assert_eq!(store.record_skill_usage("check_disk").expect("1st use"), 1);
        assert_eq!(
            store.record_skill_usage("check_disk.sh").expect("2nd use"),
            2
        );
        assert_eq!(store.record_skill_usage("check_disk").expect("3rd use"), 3);

        let usage = store
            .get_skill_usage("check_disk")
            .expect("query")
            .expect("usage row present");
        assert_eq!(usage.name, "check_disk");
        assert_eq!(usage.use_count, 3);
        assert!(!usage.last_used_at.is_empty());

        let counts = store.get_skill_usage_counts().expect("counts map");
        assert_eq!(counts.get("check_disk"), Some(&3));
    }

    #[test]
    fn hot_memory_caps_at_sixty_lines() {
        let long_doc = (1..=80)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let capped = cap_hot_memory(&long_doc, HOT_MEMORY_MAX_LINES);
        assert!(capped.contains("line 60"));
        assert!(!capped.contains("line 61"));
        assert!(capped.contains("truncated to 60 lines"));
    }

    #[test]
    fn legacy_checkpoints_table_migrates_cleanly_with_worktree_columns() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let db_path = std::env::temp_dir().join(format!("mergen_legacy_migrate_{nanos}.db"));

        // Create a pre-v0.4 database without worktree_path / worktree_branch columns
        {
            let conn = Connection::open(&db_path).expect("open legacy db");
            conn.execute_batch(
                "CREATE TABLE checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    step TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO checkpoints (task, status, step, updated_at)
                VALUES ('legacy task', 'in_progress', 'step 1', '2026-12-12T00:00:00Z');",
            )
            .expect("seed legacy db");
        }

        // Open with MemoryStore -> must migrate cleanly and preserve existing rows
        let store = MemoryStore::open(&db_path).expect("open & migrate");
        let existing = store
            .latest_in_progress_checkpoint()
            .expect("query migrated")
            .expect("legacy row preserved");
        assert_eq!(existing.task, "legacy task");
        assert_eq!(existing.worktree_path, None);
        assert_eq!(existing.worktree_branch, None);

        // Insert new row with worktree metadata
        let id = store
            .create_checkpoint_with_worktree(
                "isolated task",
                "initialized",
                Some("/tmp/mergen-worktrees/repo-1234abcd"),
                Some("mergen/isolated-task-1234abcd"),
            )
            .expect("create worktree checkpoint");
        let fetched = store.get_checkpoint(id).expect("get").expect("present");
        assert_eq!(
            fetched.worktree_path.as_deref(),
            Some("/tmp/mergen-worktrees/repo-1234abcd")
        );
        assert_eq!(
            fetched.worktree_branch.as_deref(),
            Some("mergen/isolated-task-1234abcd")
        );

        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
        let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
    }
}
