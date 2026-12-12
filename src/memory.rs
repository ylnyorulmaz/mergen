use rusqlite::{params, Connection};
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
                 updated_at TEXT NOT NULL
             );",
        )
        .map_err(|e| format!("failed to initialize SQLite schema: {e}"))?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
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

    pub fn create_checkpoint(&self, task: &str, step: &str) -> Result<i64, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        conn.execute(
            "INSERT INTO checkpoints (task, status, step, updated_at)
             VALUES (?1, 'running', ?2, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))",
            params![truncate_summary(task, 240), truncate_summary(step, 160)],
        )
        .map_err(|e| format!("failed to create checkpoint: {e}"))?;

        Ok(conn.last_insert_rowid())
    }

    pub fn update_checkpoint(&self, id: i64, status: &str, step: &str) -> Result<(), String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        conn.execute(
            "UPDATE checkpoints
             SET status = ?1, step = ?2, updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
             WHERE id = ?3",
            params![status, truncate_summary(step, 160), id],
        )
        .map_err(|e| format!("failed to update checkpoint #{id}: {e}"))?;

        Ok(())
    }

    pub fn recent_checkpoints(&self, limit: usize) -> Result<Vec<Checkpoint>, String> {
        let limit = limit.clamp(1, 50) as i64;
        let conn = self
            .conn
            .lock()
            .map_err(|_| "memory database lock poisoned".to_string())?;

        let mut stmt = conn
            .prepare(
                "SELECT id, task, status, step, updated_at
                 FROM checkpoints
                 ORDER BY id DESC
                 LIMIT ?1",
            )
            .map_err(|e| format!("failed to prepare checkpoint query: {e}"))?;

        let rows = stmt
            .query_map(params![limit], |row| {
                Ok(Checkpoint {
                    id: row.get(0)?,
                    task: row.get(1)?,
                    status: row.get(2)?,
                    step: row.get(3)?,
                    updated_at: row.get(4)?,
                })
            })
            .map_err(|e| format!("failed to query checkpoints: {e}"))?;

        let mut items = Vec::new();
        for row in rows {
            items.push(row.map_err(|e| format!("failed to read checkpoint row: {e}"))?);
        }
        Ok(items)
    }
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
    fn checkpoints_lifecycle() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");
        let id = store
            .create_checkpoint("build release binary", "init")
            .expect("create");
        store
            .update_checkpoint(id, "completed", "cargo check passed")
            .expect("update");

        let list = store.recent_checkpoints(5).expect("list");
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].id, id);
        assert_eq!(list[0].status, "completed");
        assert_eq!(list[0].step, "cargo check passed");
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
}
