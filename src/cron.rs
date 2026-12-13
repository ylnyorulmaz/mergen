//! Persistent scheduled jobs and one-shot reminders (`--features cron`).
//!
//! Jobs live in `<workspace>/.mergen/cron.json` and survive restarts. A
//! scheduler (inside `mergen --web`, or `mergen cron run`) wakes every
//! `tick_secs`, claims the jobs that are due and runs each one as an
//! isolated agent turn with a hard `max_turns` and `timeout_secs` budget.
//!
//! Safety rules enforced here and by the tool dispatcher:
//! - a running job may call `cron_list` but never `cron_add` or
//!   `cron_remove`, so a job cannot reschedule itself into a chain;
//! - delegates never see the cron tools;
//! - jobs get no MCP servers;
//! - a job that is still running is never started a second time.
//!
//! Every read-modify-write of `cron.json` holds `cron.json.lock` (created
//! with `create_new`), so a CLI session adding a job and a scheduler in
//! another process never lose each other's changes. Writes go to a temp file
//! that is renamed over the store, so a reader never sees half a file.

use std::collections::VecDeque;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::axi::{self, Envelope};
use crate::config::{Config, ResolvedConfig};
use crate::evidence::format_utc;
use crate::memory::MemoryStore;
use crate::tools::{self, ToolContext};
use crate::{ChatBackend, ChatMessage, TurnObserver, TurnOptions, TurnOutcome};

/// The job store, relative to the workspace root.
pub(crate) const CRON_FILE: &str = ".mergen/cron.json";
/// Shortest allowed `every=` interval: protects against spam and runaway cost.
pub(crate) const MIN_EVERY_SECS: u64 = 60;
/// Longest allowed delay or interval (one year).
const MAX_SCHEDULE_SECS: u64 = 365 * 86_400;
/// Upper bound for a job's `max_turns`, whatever the config says.
pub(crate) const MAX_TURNS_CAP: usize = 20;
/// Upper bound for a job's timeout.
const MAX_TIMEOUT_SECS: u64 = 3_600;
/// Finished runs kept in memory for `/api/cron`.
const MAX_EVENTS: usize = 20;
/// How long a writer waits for the store lock.
const LOCK_WAIT: Duration = Duration::from_secs(2);
/// A lock file older than this was left by a crashed process.
const LOCK_STALE: Duration = Duration::from_secs(30);
/// Longest name and prompt a job may have.
const MAX_NAME_CHARS: usize = 80;
const MAX_PROMPT_CHARS: usize = 8_000;
/// Longest `last_summary` kept in the store.
const MAX_SUMMARY_CHARS: usize = 280;
const WEBHOOK_TIMEOUT: Duration = Duration::from_secs(10);

/// Tools only a normal session may call: a running job may not schedule or
/// cancel jobs.
pub(crate) const MUTATING_TOOLS: &[&str] = &["cron_add", "cron_remove"];

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Schedules
// ---------------------------------------------------------------------------

/// A parsed `in=<duration>` or `every=<duration>` schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Schedule {
    pub(crate) one_shot: bool,
    pub(crate) secs: u64,
}

const SCHEDULE_HINT: &str =
    "use schedule=in=5m (once) or schedule=every=15m (repeating, at least every=1m); units s, m, h, d";

fn invalid_schedule(message: impl Into<String>) -> Envelope {
    Envelope::error("invalid_schedule", message).with_next(SCHEDULE_HINT)
}

/// Parses `in=30s`, `in=5m`, `in=2h`, `every=15m`, `every=1d`.
///
/// `every=` must be at least [`MIN_EVERY_SECS`]; both are capped at a year.
pub(crate) fn parse_schedule(spec: &str) -> Result<Schedule, Envelope> {
    let spec = spec.trim();
    let Some((kind, duration)) = spec.split_once('=') else {
        return Err(invalid_schedule(format!(
            "schedule `{spec}` must look like in=<duration> or every=<duration>"
        )));
    };
    let one_shot = match kind.trim() {
        "in" => true,
        "every" => false,
        other => {
            return Err(invalid_schedule(format!(
                "unknown schedule kind `{other}`: expected `in` or `every`"
            )))
        }
    };
    let secs = parse_duration(duration.trim()).ok_or_else(|| {
        invalid_schedule(format!(
            "invalid duration `{}`: expected a positive number followed by s, m, h or d",
            duration.trim()
        ))
    })?;
    if secs > MAX_SCHEDULE_SECS {
        return Err(invalid_schedule(format!(
            "duration `{}` is longer than the 365d limit",
            duration.trim()
        )));
    }
    if !one_shot && secs < MIN_EVERY_SECS {
        return Err(invalid_schedule(format!(
            "every={} is shorter than the {MIN_EVERY_SECS}s minimum for repeating jobs",
            duration.trim()
        )));
    }
    Ok(Schedule { one_shot, secs })
}

fn parse_duration(text: &str) -> Option<u64> {
    let unit = text.chars().last()?;
    let multiplier = match unit {
        's' => 1,
        'm' => 60,
        'h' => 3_600,
        'd' => 86_400,
        _ => return None,
    };
    let digits = &text[..text.len() - unit.len_utf8()];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let value: u64 = digits.parse().ok()?;
    if value == 0 {
        return None;
    }
    value.checked_mul(multiplier)
}

// ---------------------------------------------------------------------------
// Settings and store
// ---------------------------------------------------------------------------

/// `[cron]` from `mergen.toml`, with defaults applied and values clamped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CronSettings {
    pub(crate) tick_secs: u64,
    pub(crate) max_jobs: usize,
    pub(crate) default_max_turns: usize,
    pub(crate) default_timeout_secs: u64,
    pub(crate) notify_webhook: Option<String>,
}

impl CronSettings {
    pub(crate) fn from_config(cfg: &Config) -> Self {
        let section = cfg.cron.clone().unwrap_or_default();
        Self {
            tick_secs: section.tick_secs.unwrap_or(15).clamp(1, 3_600),
            max_jobs: section.max_jobs.unwrap_or(20).clamp(1, 1_000),
            default_max_turns: section
                .default_max_turns
                .unwrap_or(6)
                .clamp(1, MAX_TURNS_CAP),
            default_timeout_secs: section
                .default_timeout_secs
                .unwrap_or(120)
                .clamp(10, MAX_TIMEOUT_SECS),
            notify_webhook: section
                .notify_webhook
                .map(|url| url.trim().to_string())
                .filter(|url| !url.is_empty()),
        }
    }
}

/// One scheduled job as stored in `.mergen/cron.json`. Times are Unix
/// seconds (UTC).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct CronJob {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) schedule: String,
    pub(crate) one_shot: bool,
    pub(crate) prompt: String,
    pub(crate) max_turns: usize,
    pub(crate) timeout_secs: u64,
    pub(crate) created_at: u64,
    pub(crate) next_run_at: u64,
    #[serde(default)]
    pub(crate) last_run_at: Option<u64>,
    #[serde(default)]
    pub(crate) last_status: Option<String>,
    #[serde(default)]
    pub(crate) last_summary: Option<String>,
    #[serde(default)]
    pub(crate) last_log_path: Option<String>,
    #[serde(default)]
    pub(crate) running: bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct StoreFile {
    #[serde(default)]
    version: u32,
    #[serde(default)]
    jobs: Vec<CronJob>,
}

/// Exclusive hold on `cron.json.lock`; removed on drop.
struct StoreLock {
    path: PathBuf,
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn acquire_lock(path: &Path) -> Result<StoreLock, String> {
    let deadline = Instant::now() + LOCK_WAIT;
    loop {
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
        {
            Ok(mut file) => {
                let _ = write!(file, "{}", std::process::id());
                return Ok(StoreLock {
                    path: path.to_path_buf(),
                });
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                let stale = std::fs::metadata(path)
                    .and_then(|m| m.modified())
                    .ok()
                    .and_then(|modified| modified.elapsed().ok())
                    .is_some_and(|age| age > LOCK_STALE);
                if stale {
                    let _ = std::fs::remove_file(path);
                    continue;
                }
                if Instant::now() >= deadline {
                    return Err(format!(
                        "cron store is locked by another process ({}); try again",
                        path.display()
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => return Err(format!("failed to lock {}: {err}", path.display())),
        }
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// A finished run, shown in the web UI and sent to `notify_webhook`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct CronEvent {
    pub(crate) job_id: String,
    pub(crate) name: String,
    pub(crate) status: String,
    pub(crate) summary: String,
    pub(crate) finished_at: String,
    pub(crate) duration_secs: f64,
    pub(crate) log: Option<String>,
    pub(crate) one_shot: bool,
}

impl CronEvent {
    /// One line a human reads in a chat notification.
    fn headline(&self) -> String {
        format!(
            "[mergen cron] {} ({}) {}: {}",
            self.name, self.job_id, self.status, self.summary
        )
    }

    fn webhook_payload(&self) -> Value {
        let text = self.headline();
        json!({
            // `text` is what Telegram's sendMessage and Slack webhooks read,
            // `content` what Discord reads.
            "text": text,
            "content": text,
            "job_id": self.job_id,
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
            "finished_at": self.finished_at,
            "duration_secs": self.duration_secs,
            "log": self.log,
        })
    }
}

// ---------------------------------------------------------------------------
// Service
// ---------------------------------------------------------------------------

/// The jobs of one workspace: store access, tools and the scheduler.
#[derive(Debug)]
pub(crate) struct CronService {
    root: PathBuf,
    settings: CronSettings,
    events: Mutex<VecDeque<CronEvent>>,
}

/// What a job run needs from its host (web server or `mergen cron run`).
pub(crate) struct CronEnv {
    pub(crate) client: Arc<dyn ChatBackend + Send + Sync>,
    pub(crate) delegate: Arc<dyn ChatBackend + Send + Sync>,
    pub(crate) memory: Arc<MemoryStore>,
    /// The fixed system prompt of every job, built once.
    pub(crate) system_prompt: String,
    /// The session schema without `cron_add`, `cron_remove` and MCP tools.
    pub(crate) tools_schema: Value,
    pub(crate) skills_dir: PathBuf,
    pub(crate) planning_dir: PathBuf,
    pub(crate) home_dir: Option<PathBuf>,
    pub(crate) max_output_lines: usize,
    pub(crate) max_output_chars: usize,
    /// `[verify]`: a job that changes files is verified like a session turn.
    pub(crate) verify: Option<crate::verify::VerifyGate>,
    /// Trace directory when `[evidence]` is on; each run gets its own file.
    pub(crate) evidence_dir: Option<PathBuf>,
}

impl CronEnv {
    pub(crate) fn new(
        resolved: &ResolvedConfig,
        workspace_root: &Path,
        client: Arc<dyn ChatBackend + Send + Sync>,
        delegate: Arc<dyn ChatBackend + Send + Sync>,
        memory: Arc<MemoryStore>,
    ) -> Self {
        // Jobs have no MCP servers, so their prefix is the one a session
        // without MCP gets: the same bytes for every run.
        let system_prompt = crate::build_fixed_system_prompt(
            &resolved.soul_path,
            &resolved.memory_path,
            &resolved.skills_dir,
            workspace_root,
            resolved.home_dir.as_deref(),
            &[],
        );
        Self {
            client,
            delegate,
            memory,
            system_prompt,
            tools_schema: job_tool_schema(&tools::session_tool_definitions(&[])),
            skills_dir: resolved.skills_dir.clone(),
            planning_dir: workspace_root.join(crate::DEFAULT_PLANNING_DIR),
            home_dir: resolved.home_dir.clone(),
            max_output_lines: resolved.cfg.max_output_lines.max(1),
            max_output_chars: resolved.cfg.max_output_chars.max(256),
            verify: crate::verify::VerifyGate::from_config(&resolved.cfg, workspace_root),
            evidence_dir: crate::evidence::trace_dir(&resolved.cfg, workspace_root),
        }
    }
}

/// Result of one job run, before it is written back to the store.
struct RunReport {
    status: &'static str,
    summary: String,
    log: Option<String>,
    duration: Duration,
}

impl CronService {
    pub(crate) fn from_config(cfg: &Config, workspace_root: &Path) -> Self {
        Self::new(workspace_root, CronSettings::from_config(cfg))
    }

    pub(crate) fn new(workspace_root: &Path, settings: CronSettings) -> Self {
        Self {
            root: workspace_root.to_path_buf(),
            settings,
            events: Mutex::new(VecDeque::new()),
        }
    }

    pub(crate) fn settings(&self) -> &CronSettings {
        &self.settings
    }

    pub(crate) fn store_path(&self) -> PathBuf {
        self.root.join(CRON_FILE)
    }

    /// Reads the jobs without taking the lock (writes are atomic renames).
    pub(crate) fn load_jobs(&self) -> Result<Vec<CronJob>, String> {
        read_store(&self.store_path()).map(|store| store.jobs)
    }

    /// Runs `f` on the stored jobs under the lock and saves them when it
    /// returns `dirty = true`.
    fn update<R>(&self, f: impl FnOnce(&mut Vec<CronJob>) -> (R, bool)) -> Result<R, String> {
        let path = self.store_path();
        let dir = path
            .parent()
            .ok_or_else(|| "cron store has no parent directory".to_string())?;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
        ensure_gitignore(dir);
        let _lock = acquire_lock(&path.with_extension("json.lock"))?;
        let mut store = read_store(&path)?;
        let (result, dirty) = f(&mut store.jobs);
        if dirty {
            store.version = 1;
            write_store(&path, &store)?;
        }
        Ok(result)
    }

    /// Adds a job after validating it and enforcing `max_jobs`.
    pub(crate) fn add(
        &self,
        name: &str,
        schedule: &str,
        prompt: &str,
        max_turns: Option<usize>,
        now: u64,
    ) -> Result<CronJob, Envelope> {
        let parsed = parse_schedule(schedule)?;
        let name = single_line(name);
        if name.is_empty() {
            return Err(Envelope::error(
                "invalid_arguments",
                "name must not be empty",
            ));
        }
        if name.chars().count() > MAX_NAME_CHARS {
            return Err(Envelope::error(
                "invalid_arguments",
                format!("name is longer than {MAX_NAME_CHARS} characters"),
            ));
        }
        let prompt = prompt.trim();
        if prompt.is_empty() {
            return Err(Envelope::error(
                "invalid_arguments",
                "prompt must not be empty",
            ));
        }
        if prompt.chars().count() > MAX_PROMPT_CHARS {
            return Err(Envelope::error(
                "invalid_arguments",
                format!("prompt is longer than {MAX_PROMPT_CHARS} characters"),
            ));
        }
        let max_turns = match max_turns {
            None => self.settings.default_max_turns,
            Some(turns) if (1..=MAX_TURNS_CAP).contains(&turns) => turns,
            Some(turns) => {
                return Err(Envelope::error(
                    "invalid_arguments",
                    format!("max_turns must be between 1 and {MAX_TURNS_CAP}, got {turns}"),
                ))
            }
        };
        let max_jobs = self.settings.max_jobs;
        let timeout_secs = self.settings.default_timeout_secs;
        let schedule = schedule.trim().to_string();
        let prompt = prompt.to_string();

        let outcome = self.update(|jobs| {
            if jobs.len() >= max_jobs {
                return (Err(jobs.len()), false);
            }
            let job = CronJob {
                id: new_job_id(jobs),
                name,
                schedule,
                one_shot: parsed.one_shot,
                prompt,
                max_turns,
                timeout_secs,
                created_at: now,
                next_run_at: now.saturating_add(parsed.secs),
                last_run_at: None,
                last_status: None,
                last_summary: None,
                last_log_path: None,
                running: false,
            };
            jobs.push(job.clone());
            (Ok(job), true)
        });
        match outcome {
            Ok(Ok(job)) => Ok(job),
            Ok(Err(count)) => Err(Envelope::error(
                "max_jobs",
                format!("{count} jobs are scheduled; the limit is {max_jobs}"),
            )
            .with_next("call cron_list and cron_remove a job you no longer need")),
            Err(err) => Err(Envelope::error("cron_store", err)),
        }
    }

    /// Removes a job by id.
    pub(crate) fn remove(&self, id: &str) -> Result<CronJob, Envelope> {
        let id = id.trim();
        let outcome = self.update(|jobs| match jobs.iter().position(|job| job.id == id) {
            Some(index) => (Some(jobs.remove(index)), true),
            None => (None, false),
        });
        match outcome {
            Ok(Some(job)) => Ok(job),
            Ok(None) => Err(
                Envelope::error("not_found", format!("no cron job with id `{id}`"))
                    .with_next("call cron_list to see the job ids"),
            ),
            Err(err) => Err(Envelope::error("cron_store", err)),
        }
    }

    /// Clears `running` flags left by a scheduler that stopped mid-run.
    /// Called once when a scheduler starts; returns how many were cleared.
    pub(crate) fn recover(&self, now: u64) -> Result<usize, String> {
        self.update(|jobs| {
            let mut cleared = 0;
            for job in jobs.iter_mut().filter(|job| job.running) {
                job.running = false;
                job.last_status = Some("interrupted".to_string());
                job.last_summary = Some("the scheduler stopped while this job was running".into());
                if job.next_run_at < now && !job.one_shot {
                    job.next_run_at = now;
                }
                cleared += 1;
            }
            (cleared, cleared > 0)
        })
    }

    /// Marks every due job that is not already running as running and
    /// returns them. A due job that is still running is skipped: the
    /// overlap lock.
    pub(crate) fn claim_due(&self, now: u64) -> Result<Vec<CronJob>, String> {
        self.update(|jobs| {
            let mut claimed = Vec::new();
            for job in jobs.iter_mut() {
                if job.running || job.next_run_at > now {
                    continue;
                }
                job.running = true;
                job.last_run_at = Some(now);
                if !job.one_shot {
                    let interval = parse_schedule(&job.schedule)
                        .map(|s| s.secs)
                        .unwrap_or(MIN_EVERY_SECS);
                    job.next_run_at = now.saturating_add(interval);
                }
                claimed.push(job.clone());
            }
            let dirty = !claimed.is_empty();
            (claimed, dirty)
        })
    }

    /// Writes a run's result back. A one-shot job is deleted; a repeating
    /// job is released for its next run. A job removed while it ran stays
    /// removed.
    fn finish(&self, job: &CronJob, report: &RunReport, now: u64) -> Result<(), String> {
        self.update(|jobs| {
            let Some(index) = jobs.iter().position(|stored| stored.id == job.id) else {
                return ((), false);
            };
            if jobs[index].one_shot {
                jobs.remove(index);
                return ((), true);
            }
            let stored = &mut jobs[index];
            stored.running = false;
            stored.last_status = Some(report.status.to_string());
            stored.last_summary = Some(report.summary.clone());
            stored.last_log_path = report.log.clone();
            if stored.next_run_at <= now {
                let interval = parse_schedule(&stored.schedule)
                    .map(|s| s.secs)
                    .unwrap_or(MIN_EVERY_SECS);
                stored.next_run_at = now.saturating_add(interval);
            }
            ((), true)
        })
    }

    /// The most recent finished runs, newest first (web UI and tests).
    #[cfg(any(test, feature = "web"))]
    pub(crate) fn recent_events(&self) -> Vec<CronEvent> {
        self.events
            .lock()
            .map(|events| events.iter().rev().cloned().collect())
            .unwrap_or_default()
    }

    fn push_event(&self, event: CronEvent) {
        if let Ok(mut events) = self.events.lock() {
            if events.len() >= MAX_EVENTS {
                events.pop_front();
            }
            events.push_back(event);
        }
    }

    /// Claims the due jobs and starts each in its own task. The handles let
    /// tests (and the CLI) wait for the runs.
    pub(crate) fn tick(
        self: &Arc<Self>,
        env: &Arc<CronEnv>,
        now: u64,
    ) -> Result<Vec<tokio::task::JoinHandle<()>>, String> {
        let due = self.claim_due(now)?;
        Ok(due
            .into_iter()
            .map(|job| {
                let service = Arc::clone(self);
                let env = Arc::clone(env);
                tokio::spawn(async move {
                    service.execute(job, &env, now).await;
                })
            })
            .collect())
    }

    /// Recovers interrupted jobs, then ticks forever.
    pub(crate) async fn run_scheduler(self: Arc<Self>, env: Arc<CronEnv>) {
        match self.recover(now_secs()) {
            Ok(0) => {}
            Ok(count) => eprintln!("[cron] cleared {count} interrupted job(s)"),
            Err(err) => eprintln!("[cron] {err}"),
        }
        let mut interval = tokio::time::interval(Duration::from_secs(self.settings.tick_secs));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            if let Err(err) = self.tick(&env, now_secs()) {
                eprintln!("[cron] {err}");
            }
        }
    }

    /// Runs one claimed job and records its outcome.
    /// Times come from the tick's clock plus the run's duration, so the
    /// whole schedule follows one clock (the wall clock in production).
    async fn execute(&self, job: CronJob, env: &CronEnv, started_at: u64) {
        let report = self.run_job(&job, env, started_at).await;
        let now = started_at.saturating_add(report.duration.as_secs());
        if let Err(err) = self.finish(&job, &report, now) {
            eprintln!("[cron] failed to record job {}: {err}", job.id);
        }
        let event = CronEvent {
            job_id: job.id.clone(),
            name: job.name.clone(),
            status: report.status.to_string(),
            summary: report.summary.clone(),
            finished_at: format_utc(now),
            duration_secs: (report.duration.as_secs_f64() * 10.0).round() / 10.0,
            log: report.log.clone(),
            one_shot: job.one_shot,
        };
        eprintln!("{}", event.headline());
        self.notify(&event).await;
        self.push_event(event);
    }

    /// One isolated agent turn: fresh history, the workspace root as cwd,
    /// no MCP, and the job's turn and time budget.
    async fn run_job(&self, job: &CronJob, env: &CronEnv, started_at: u64) -> RunReport {
        let started = Instant::now();
        let mut messages = vec![crate::system_chat_message(env.system_prompt.clone())];
        let mut cwd = self.root.clone();
        let file_tracker = tools::FileTracker::default();
        let mut delegate_usage = crate::delegate::DelegateUsage::default();
        let input = job_input(job);
        let session_id = format!("mergen-cron-{}", job.id);
        let max_turns = job.max_turns.clamp(1, MAX_TURNS_CAP);
        let timeout = Duration::from_secs(job.timeout_secs.clamp(1, MAX_TIMEOUT_SECS));
        let evidence = env.evidence_dir.as_ref().map(|dir| {
            crate::evidence::EvidenceLog::new(
                dir.clone(),
                crate::evidence::new_run_id(&format!("cron-{}", job.id)),
            )
        });

        let outcome = {
            let mut ctx = ToolContext {
                memory: &env.memory,
                skills_dir: &env.skills_dir,
                planning_dir: &env.planning_dir,
                cwd: &mut cwd,
                max_output_lines: env.max_output_lines,
                max_output_chars: env.max_output_chars,
                workspace_root: &self.root,
                home_dir: env.home_dir.as_deref(),
                full_tool_schema: Some(&env.tools_schema),
                delegate_backend: Some(&env.delegate),
                delegate_usage: Some(&mut delegate_usage),
                allowed_tools: None,
                depth: 0,
                file_tracker: Some(&file_tracker),
                mcp: None,
                cron: Some(self),
                cron_job: Some(&job.id),
                verify: env.verify.as_ref(),
                evidence: evidence.as_ref(),
            };
            let opts = TurnOptions {
                tools_schema: &env.tools_schema,
                user_input: &input,
                max_iterations: max_turns,
                session_id: Some(&session_id),
                gauge: None,
            };
            let mut observer = SilentObserver;
            tokio::time::timeout(
                timeout,
                crate::run_turn_core(
                    env.client.as_ref(),
                    &mut messages,
                    &mut ctx,
                    &opts,
                    &mut None,
                    &mut observer,
                ),
            )
            .await
        };

        let (status, summary, tokens) = match outcome {
            Ok(Ok(result)) => {
                let telemetry = result.telemetry;
                let tokens = Some((
                    telemetry.prompt_tokens + delegate_usage.prompt_tokens,
                    telemetry.completion_tokens + delegate_usage.completion_tokens,
                ));
                match result.outcome {
                    TurnOutcome::Completed => ("ok", result.final_text, tokens),
                    TurnOutcome::LoopBreakerAborted => (
                        "error",
                        "aborted: the same tool call kept failing".to_string(),
                        tokens,
                    ),
                    TurnOutcome::Cancelled => ("error", "cancelled".to_string(), tokens),
                    TurnOutcome::VerifyFailed => ("verify_failed", result.final_text, tokens),
                }
            }
            Ok(Err(err)) if err.starts_with("reached max tool iterations") => (
                "max_turns",
                format!("stopped after max_turns={max_turns} without a final answer"),
                None,
            ),
            Ok(Err(err)) => ("error", err, None),
            Err(_) => (
                "timeout",
                format!("stopped after timeout_secs={}", timeout.as_secs()),
                None,
            ),
        };
        let duration = started.elapsed();
        let summary = summarize(&summary);
        let transcript = render_log(
            job, status, &summary, started_at, duration, tokens, &messages,
        );
        let log = match tools::write_log_file(
            &self.root.join(tools::LOG_DIR),
            &format!("cron-{}", job.id),
            &transcript,
        ) {
            Ok(path) => Some(
                path.strip_prefix(&self.root)
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|_| path.display().to_string()),
            ),
            Err(err) => {
                eprintln!("[cron] failed to save the log of job {}: {err}", job.id);
                None
            }
        };
        if let Some(trail) = &evidence {
            let mut step = crate::evidence::Step::new(
                crate::evidence::EvidenceKind::CronRun,
                format!("cron {} ({})", job.id, job.name),
                &format!("{status}: {summary}"),
            );
            step.exit_code = Some(i32::from(status != "ok"));
            step.log_path = log.clone();
            step.tokens_used = tokens.map(|(input, output)| input + output).unwrap_or(0);
            trail.record(step);
        }
        RunReport {
            status,
            summary,
            log,
            duration,
        }
    }

    /// Best-effort POST of the run summary; a failure is only logged (and
    /// never with the URL, which usually carries a token).
    async fn notify(&self, event: &CronEvent) {
        let Some(url) = self.settings.notify_webhook.as_deref() else {
            return;
        };
        let client = match reqwest::Client::builder().timeout(WEBHOOK_TIMEOUT).build() {
            Ok(client) => client,
            Err(err) => {
                eprintln!("[cron] webhook client error: {}", err.without_url());
                return;
            }
        };
        match client.post(url).json(&event.webhook_payload()).send().await {
            Ok(response) if response.status().is_success() => {}
            Ok(response) => eprintln!(
                "[cron] webhook returned HTTP {}",
                response.status().as_u16()
            ),
            Err(err) => eprintln!("[cron] webhook failed: {}", err.without_url()),
        }
    }
}

struct SilentObserver;

impl TurnObserver for SilentObserver {
    fn on_tool_start(&mut self, _call_id: &str, _tool_name: &str, _arguments: &str) {}
    fn on_tool_finish(&mut self, _call_id: &str, _tool_name: &str, _output: &str, _is_error: bool) {
    }
    fn on_assistant_message(&mut self, _content: &str) {}
    fn on_loop_breaker(&mut self, _diagnostic: &str) {}
    fn on_telemetry(&mut self, _summary: &str) {}
}

fn job_input(job: &CronJob) -> String {
    format!(
        "Scheduled job `{}` (id {}, schedule {}). You run unattended with at most {} tool rounds: do the task below, then answer with a short summary of the result.\n\n{}",
        job.name, job.id, job.schedule, job.max_turns, job.prompt
    )
}

fn render_log(
    job: &CronJob,
    status: &str,
    summary: &str,
    started_at: u64,
    duration: Duration,
    tokens: Option<(u64, u64)>,
    messages: &[ChatMessage],
) -> String {
    let mut out = format!(
        "# cron job {} ({})\nschedule: {}\nstarted: {}\nstatus: {status}\nduration: {:.1}s\n",
        job.id,
        job.name,
        job.schedule,
        format_utc(started_at),
        duration.as_secs_f64()
    );
    if let Some((input, output)) = tokens {
        out.push_str(&format!("tokens: in={input} out={output}\n"));
    }
    out.push_str(&format!("summary: {summary}\n"));
    // The system prompt is the same for every run; it is left out.
    for message in messages.iter().filter(|m| m.role != "system") {
        out.push_str(&format!("\n## {}", message.role));
        if let Some(name) = &message.name {
            out.push_str(&format!(" ({name})"));
        }
        out.push('\n');
        if let Some(content) = message.content.as_deref().filter(|c| !c.is_empty()) {
            out.push_str(content.trim_end());
            out.push('\n');
        }
        for call in message.tool_calls.iter().flatten() {
            out.push_str(&format!(
                "-> {}({})\n",
                call.function.name, call.function.arguments
            ));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub(crate) struct CronAddArgs {
    name: String,
    schedule: String,
    prompt: String,
    #[serde(default)]
    max_turns: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct CronRemoveArgs {
    id: String,
}

/// Schemas of `cron_add`, `cron_list` and `cron_remove`.
pub(crate) fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "cron_add",
                "description": "Schedule a prompt to run later in its own isolated session: once (in=5m) or repeatedly (every=15m, minimum every=1m). Jobs persist in .mergen/cron.json and run while `mergen --web` or `mergen cron run` is up.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Short label." },
                        "schedule": { "type": "string", "description": "in=<n><s|m|h|d> or every=<n><s|m|h|d>." },
                        "prompt": { "type": "string", "description": "What the job should do; it starts with no conversation history." },
                        "max_turns": { "type": "integer", "description": "Tool rounds per run (1-20, default from [cron])." }
                    },
                    "required": ["name", "schedule", "prompt"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "cron_list",
                "description": "List scheduled jobs as a compact table.",
                "parameters": { "type": "object", "properties": {} }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "cron_remove",
                "description": "Delete a scheduled job by id.",
                "parameters": {
                    "type": "object",
                    "properties": { "id": { "type": "string" } },
                    "required": ["id"]
                }
            }
        }),
    ]
}

/// The schema a running job sees: the session schema without the tools it
/// may not call (`cron_add`, `cron_remove`) and without MCP.
pub(crate) fn job_tool_schema(session_schema: &Value) -> Value {
    let tools = session_schema
        .as_array()
        .map(|list| {
            list.iter()
                .filter(|tool| {
                    let name = tool
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    !MUTATING_TOOLS.contains(&name) && !tools::MCP_TOOL_NAMES.contains(&name)
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    Value::Array(tools)
}

fn service<'a>(ctx: &ToolContext<'a>) -> Result<&'a CronService, Envelope> {
    ctx.cron
        .ok_or_else(|| Envelope::from_error_message("cron tools are not permitted in this context"))
}

pub(crate) fn run_cron_add(args: CronAddArgs, ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let service = service(ctx)?;
    let job = service.add(
        &args.name,
        &args.schedule,
        &args.prompt,
        args.max_turns,
        now_secs(),
    )?;
    Ok(Envelope::ok(format!(
        "scheduled `{}` ({}, max_turns={}, timeout={}s); it runs while `mergen --web` or `mergen cron run` is up",
        job.name, job.schedule, job.max_turns, job.timeout_secs
    ))
    .field("id", &job.id)
    .field("next_run", format_utc(job.next_run_at))
    .field("one_shot", job.one_shot))
}

pub(crate) fn run_cron_list(ctx: &ToolContext<'_>) -> Result<Envelope, Envelope> {
    let service = service(ctx)?;
    let jobs = service
        .load_jobs()
        .map_err(|err| Envelope::error("cron_store", err))?;
    let rows: Vec<Vec<String>> = jobs
        .iter()
        .map(|job| {
            vec![
                job.id.clone(),
                job.name.clone(),
                job.schedule.clone(),
                format_utc(job.next_run_at),
                job_status(job),
            ]
        })
        .collect();
    Ok(Envelope::ok(axi::toon_table(
        "jobs",
        &["id", "name", "schedule", "next_run", "last_status"],
        &rows,
    ))
    .field(
        "count",
        format!("{}/{}", jobs.len(), service.settings.max_jobs),
    ))
}

pub(crate) fn run_cron_remove(
    args: CronRemoveArgs,
    ctx: &ToolContext<'_>,
) -> Result<Envelope, Envelope> {
    let service = service(ctx)?;
    let job = service.remove(&args.id)?;
    Ok(Envelope::ok(format!("removed `{}` ({})", job.name, job.schedule)).field("id", &job.id))
}

/// `running`, the last status, or `pending` for a job that never ran.
fn job_status(job: &CronJob) -> String {
    if job.running {
        "running".to_string()
    } else {
        job.last_status
            .clone()
            .unwrap_or_else(|| "pending".to_string())
    }
}

/// The JSON a web client sees for one job (times as UTC strings).
pub(crate) fn job_view(job: &CronJob) -> Value {
    json!({
        "id": job.id,
        "name": job.name,
        "schedule": job.schedule,
        "one_shot": job.one_shot,
        "next_run": format_utc(job.next_run_at),
        "last_run": job.last_run_at.map(format_utc),
        "status": job_status(job),
        "last_summary": job.last_summary,
        "last_log_path": job.last_log_path,
        "running": job.running,
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

pub(crate) fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// 8 hex characters, unique among `jobs`.
fn new_job_id(jobs: &[CronJob]) -> String {
    loop {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        );
        hasher.write_u32(std::process::id());
        hasher.write_u64(ID_COUNTER.fetch_add(1, Ordering::Relaxed));
        let id = format!("{:08x}", hasher.finish() as u32);
        if !jobs.iter().any(|job| job.id == id) {
            return id;
        }
    }
}

fn single_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// First lines of a result, collapsed to one line of at most
/// [`MAX_SUMMARY_CHARS`] characters.
fn summarize(text: &str) -> String {
    let line = single_line(text);
    if line.is_empty() {
        return "(no output)".to_string();
    }
    if line.chars().count() <= MAX_SUMMARY_CHARS {
        return line;
    }
    let mut short: String = line.chars().take(MAX_SUMMARY_CHARS - 3).collect();
    short.push_str("...");
    short
}

fn read_store(path: &Path) -> Result<StoreFile, String> {
    match std::fs::read_to_string(path) {
        Ok(text) if text.trim().is_empty() => Ok(StoreFile::default()),
        // A corrupt store is reported, never overwritten: it may hold jobs
        // the user wants back.
        Ok(text) => serde_json::from_str(&text).map_err(|e| {
            format!(
                "{} is not a valid job store ({e}); fix or delete it",
                path.display()
            )
        }),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(StoreFile::default()),
        Err(err) => Err(format!("failed to read {}: {err}", path.display())),
    }
}

fn write_store(path: &Path, store: &StoreFile) -> Result<(), String> {
    let text = serde_json::to_string_pretty(store)
        .map_err(|e| format!("failed to encode the job store: {e}"))?;
    let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
    std::fs::write(&tmp, format!("{text}\n"))
        .map_err(|e| format!("failed to write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("failed to replace {}: {e}", path.display())
    })
}

/// Keeps `.mergen/` out of `git status`, like the log directory does.
fn ensure_gitignore(mergen_dir: &Path) {
    let ignore = mergen_dir.join(".gitignore");
    if !ignore.exists() {
        let _ = std::fs::write(ignore, "*\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatFuture, FunctionCall, ToolCall, Usage};
    use std::sync::atomic::AtomicUsize;

    fn test_root(label: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "mergen-cron-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn settings() -> CronSettings {
        CronSettings {
            tick_secs: 15,
            max_jobs: 20,
            default_max_turns: 6,
            default_timeout_secs: 120,
            notify_webhook: None,
        }
    }

    /// Replies from a FIFO queue; an empty queue answers with plain text.
    struct QueueBackend {
        replies: Mutex<VecDeque<ChatMessage>>,
        seen_systems: Mutex<Vec<String>>,
        seen_tools: Mutex<Vec<String>>,
        delay: Duration,
    }

    impl QueueBackend {
        fn new(replies: Vec<ChatMessage>) -> Self {
            Self {
                replies: Mutex::new(replies.into()),
                seen_systems: Mutex::new(Vec::new()),
                seen_tools: Mutex::new(Vec::new()),
                delay: Duration::ZERO,
            }
        }
    }

    impl ChatBackend for QueueBackend {
        fn chat<'a>(
            &'a self,
            messages: &'a [ChatMessage],
            tools_schema: &'a Value,
            _session_id: Option<&'a str>,
        ) -> ChatFuture<'a> {
            Box::pin(async move {
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                if let Some(system) = messages.first().and_then(|m| m.content.clone()) {
                    self.seen_systems.lock().unwrap().push(system);
                }
                if let Some(last) = messages.last().filter(|m| m.role == "tool") {
                    self.seen_tools
                        .lock()
                        .unwrap()
                        .push(last.content.clone().unwrap_or_default());
                }
                let names: Vec<&str> = tools_schema
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
                    .collect();
                assert!(!names.contains(&"cron_add"), "a job must not see cron_add");
                let reply = self
                    .replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| text_reply("done: all checks green"));
                Ok((reply, Some(Usage::default())))
            })
        }
    }

    fn text_reply(text: &str) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_string(),
            content: Some(text.to_string()),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    fn tool_reply(name: &str, args: Value) -> ChatMessage {
        ChatMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(vec![ToolCall {
                id: format!("call-{name}"),
                call_type: "function".to_string(),
                function: FunctionCall {
                    name: name.to_string(),
                    arguments: args.to_string(),
                },
            }]),
            tool_call_id: None,
            name: None,
        }
    }

    fn test_env(root: &Path, backend: Arc<QueueBackend>) -> Arc<CronEnv> {
        let memory = Arc::new(MemoryStore::open_in_memory().unwrap());
        let client: Arc<dyn ChatBackend + Send + Sync> = backend;
        Arc::new(CronEnv {
            delegate: Arc::clone(&client),
            client,
            memory,
            system_prompt: "FIXED SYSTEM PROMPT".to_string(),
            tools_schema: job_tool_schema(&tools::session_tool_definitions(&[])),
            skills_dir: root.join("skills"),
            planning_dir: root.join(".planning"),
            home_dir: None,
            max_output_lines: 40,
            max_output_chars: 4_000,
            verify: None,
            evidence_dir: None,
        })
    }

    async fn join_all(handles: Vec<tokio::task::JoinHandle<()>>) {
        for handle in handles {
            handle.await.unwrap();
        }
    }

    #[test]
    fn schedules_parse_in_and_every_and_reject_the_rest() {
        assert_eq!(
            parse_schedule("in=5m").unwrap(),
            Schedule {
                one_shot: true,
                secs: 300
            }
        );
        assert_eq!(parse_schedule("in=30s").unwrap().secs, 30);
        assert_eq!(parse_schedule(" in=2h ").unwrap().secs, 7_200);
        assert_eq!(
            parse_schedule("every=15m").unwrap(),
            Schedule {
                one_shot: false,
                secs: 900
            }
        );
        assert_eq!(parse_schedule("every=1h").unwrap().secs, 3_600);
        assert_eq!(parse_schedule("every=1d").unwrap().secs, 86_400);
        assert_eq!(parse_schedule("every=60s").unwrap().secs, 60);

        for bad in [
            "every=30s",
            "every=59s",
            "in=5",
            "in=m",
            "in=0m",
            "in=-5m",
            "in=5w",
            "at=5m",
            "5m",
            "every=",
            "in=1.5h",
            "in=400d",
            "in=99999999999999999999s",
        ] {
            let err = parse_schedule(bad).expect_err(bad);
            let rendered = err.render();
            assert!(
                rendered.starts_with("ok=false err=invalid_schedule"),
                "{bad}: {rendered}"
            );
            assert!(
                rendered.contains("next: use schedule=in=5m"),
                "{bad}: {rendered}"
            );
        }
        assert!(parse_schedule("every=30s")
            .unwrap_err()
            .render()
            .contains("60s minimum"));
    }

    #[test]
    fn jobs_persist_and_a_restart_clears_stale_running_flags() {
        let root = test_root("persist");
        let service = CronService::new(&root, settings());
        let once = service.add("ping", "in=5m", "say hi", None, 1_000).unwrap();
        let every = service
            .add("tests", "every=15m", "run cargo test", Some(3), 1_000)
            .unwrap();
        assert_eq!(once.next_run_at, 1_300);
        assert_eq!(once.max_turns, 6);
        assert_eq!(once.timeout_secs, 120);
        assert_eq!(every.max_turns, 3);
        assert!(!every.one_shot);

        // The store is plain JSON with every documented field.
        let text = std::fs::read_to_string(root.join(CRON_FILE)).unwrap();
        let raw: Value = serde_json::from_str(&text).unwrap();
        let job = &raw["jobs"][0];
        for key in [
            "id",
            "name",
            "schedule",
            "one_shot",
            "prompt",
            "max_turns",
            "timeout_secs",
            "created_at",
            "next_run_at",
            "last_run_at",
            "last_status",
            "last_summary",
            "last_log_path",
            "running",
        ] {
            assert!(job.get(key).is_some(), "missing {key} in {text}");
        }
        assert!(!root.join(".mergen/cron.json.lock").exists());
        assert!(root.join(".mergen/.gitignore").exists());

        // A scheduler claims the repeating job, then dies mid-run.
        let claimed = service.claim_due(2_000).unwrap();
        assert_eq!(claimed.len(), 2);
        drop(service);

        // A fresh process loads the jobs and clears the stale flags.
        let restarted = CronService::new(&root, settings());
        let jobs = restarted.load_jobs().unwrap();
        assert_eq!(jobs.len(), 2);
        assert!(jobs.iter().all(|job| job.running));
        assert_eq!(restarted.recover(3_000).unwrap(), 2);
        let jobs = restarted.load_jobs().unwrap();
        assert!(jobs.iter().all(|job| !job.running));
        assert!(jobs
            .iter()
            .all(|job| job.last_status.as_deref() == Some("interrupted")));
        assert_eq!(restarted.recover(3_000).unwrap(), 0);
        // Both can run again.
        assert_eq!(restarted.claim_due(3_000).unwrap().len(), 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_corrupt_store_is_reported_and_never_overwritten() {
        let root = test_root("corrupt");
        std::fs::create_dir_all(root.join(".mergen")).unwrap();
        std::fs::write(root.join(CRON_FILE), "{ not json").unwrap();
        let service = CronService::new(&root, settings());
        let err = service.add("x", "in=5m", "p", None, 0).unwrap_err();
        assert!(
            err.render().contains("not a valid job store"),
            "{}",
            err.render()
        );
        assert_eq!(
            std::fs::read_to_string(root.join(CRON_FILE)).unwrap(),
            "{ not json"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_stale_lock_is_taken_over_and_a_live_one_waits() {
        let root = test_root("lock");
        let service = CronService::new(&root, settings());
        std::fs::create_dir_all(root.join(".mergen")).unwrap();
        let lock_path = root.join(".mergen/cron.json.lock");
        let held = acquire_lock(&lock_path).unwrap();
        let err = service.add("x", "in=5m", "p", None, 0).unwrap_err();
        assert!(
            err.render().contains("locked by another process"),
            "{}",
            err.render()
        );
        drop(held);
        assert!(service.add("x", "in=5m", "p", None, 0).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn max_jobs_is_enforced() {
        let root = test_root("max");
        let mut limits = settings();
        limits.max_jobs = 2;
        let service = CronService::new(&root, limits);
        service.add("a", "in=5m", "p", None, 0).unwrap();
        service.add("b", "every=1h", "p", None, 0).unwrap();
        let err = service
            .add("c", "in=5m", "p", None, 0)
            .unwrap_err()
            .render();
        assert!(err.starts_with("ok=false err=max_jobs"), "{err}");
        assert!(
            err.contains("next: call cron_list and cron_remove"),
            "{err}"
        );
        assert_eq!(service.load_jobs().unwrap().len(), 2);
        assert!(service
            .add("d", "in=5m", "p", Some(21), 0)
            .unwrap_err()
            .render()
            .contains("max_turns must be between 1 and 20"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn webhook_secrets_never_reach_the_event_payload() {
        let event = CronEvent {
            job_id: "abcd1234".into(),
            name: "nightly".into(),
            status: "ok".into(),
            summary: "green".into(),
            finished_at: format_utc(0),
            duration_secs: 1.5,
            log: Some(".mergen/logs/cron-abcd1234-1.log".into()),
            one_shot: false,
        };
        let payload = event.webhook_payload();
        assert_eq!(
            payload["text"],
            "[mergen cron] nightly (abcd1234) ok: green"
        );
        assert_eq!(payload["content"], payload["text"]);
        assert_eq!(payload["status"], "ok");
    }

    #[tokio::test]
    async fn a_one_shot_job_runs_logs_and_removes_itself() {
        let root = test_root("oneshot");
        let service = Arc::new(CronService::new(&root, settings()));
        let job = service
            .add("reminder", "in=30s", "remind me to stretch", None, 1_000)
            .unwrap();
        let backend = Arc::new(QueueBackend::new(vec![
            tool_reply("cron_list", json!({})),
            text_reply("Reminder: stretch.\nSecond line."),
        ]));
        let env = test_env(&root, Arc::clone(&backend));

        // Not due yet.
        assert!(service.tick(&env, 1_010).unwrap().is_empty());
        join_all(service.tick(&env, 1_030).unwrap()).await;

        assert!(
            service.load_jobs().unwrap().is_empty(),
            "one-shot job must be gone"
        );
        let events = service.recent_events();
        assert_eq!(events.len(), 1);
        let event = &events[0];
        assert_eq!(event.job_id, job.id);
        assert_eq!(event.status, "ok");
        assert_eq!(event.summary, "Reminder: stretch. Second line.");
        let log = event.log.clone().expect("log path");
        assert!(
            log.starts_with(&format!(".mergen/logs/cron-{}-", job.id)) && log.ends_with(".log"),
            "{log}"
        );
        let text = std::fs::read_to_string(root.join(&log)).unwrap();
        assert!(text.contains("status: ok"), "{text}");
        assert!(text.contains("remind me to stretch"), "{text}");
        assert!(text.contains("-> cron_list("), "{text}");
        assert!(text.contains("Reminder: stretch."), "{text}");
        // A job may list jobs: it saw itself as running.
        let tool_outputs = backend.seen_tools.lock().unwrap().clone();
        assert!(
            tool_outputs[0].starts_with("ok=true count=1/20"),
            "{tool_outputs:?}"
        );
        assert!(tool_outputs[0].contains("running"), "{tool_outputs:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_repeating_job_is_rescheduled_and_records_its_last_run() {
        let root = test_root("repeat");
        let service = Arc::new(CronService::new(&root, settings()));
        let job = service
            .add("tests", "every=15m", "run checks", None, 0)
            .unwrap();
        let env = test_env(&root, Arc::new(QueueBackend::new(Vec::new())));
        join_all(service.tick(&env, 900).unwrap()).await;

        let stored = service.load_jobs().unwrap();
        assert_eq!(stored.len(), 1);
        let stored = &stored[0];
        assert_eq!(stored.id, job.id);
        assert!(!stored.running);
        assert_eq!(stored.last_run_at, Some(900));
        assert_eq!(stored.next_run_at, 1_800);
        assert_eq!(stored.last_status.as_deref(), Some("ok"));
        assert_eq!(
            stored.last_summary.as_deref(),
            Some("done: all checks green")
        );
        let log = stored.last_log_path.clone().unwrap();
        assert!(root.join(log).exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_running_job_is_not_started_twice() {
        let root = test_root("overlap");
        let service = Arc::new(CronService::new(&root, settings()));
        service
            .add("slow", "every=1m", "slow work", None, 0)
            .unwrap();
        let mut backend = QueueBackend::new(Vec::new());
        backend.delay = Duration::from_millis(300);
        let env = test_env(&root, Arc::new(backend));

        let first = service.tick(&env, 60).unwrap();
        assert_eq!(first.len(), 1);
        // Due again while the first run is still in flight: skipped.
        assert!(service.tick(&env, 120).unwrap().is_empty());
        assert!(service.load_jobs().unwrap()[0].running);
        join_all(first).await;
        assert!(!service.load_jobs().unwrap()[0].running);
        assert_eq!(service.recent_events().len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_job_cannot_schedule_or_remove_jobs() {
        let root = test_root("nested");
        let service = Arc::new(CronService::new(&root, settings()));
        let job = service
            .add("chain", "in=1s", "schedule yourself again", None, 0)
            .unwrap();
        let backend = Arc::new(QueueBackend::new(vec![
            tool_reply(
                "cron_add",
                json!({"name": "again", "schedule": "in=1s", "prompt": "loop"}),
            ),
            tool_reply("cron_remove", json!({"id": job.id})),
            text_reply("could not reschedule"),
        ]));
        let env = test_env(&root, Arc::clone(&backend));
        join_all(service.tick(&env, 1).unwrap()).await;

        let outputs = backend.seen_tools.lock().unwrap().clone();
        assert_eq!(outputs.len(), 2, "{outputs:?}");
        for output in &outputs {
            assert!(
                output.starts_with("ok=false err=cron_nested_forbidden"),
                "{output}"
            );
        }
        // Nothing was scheduled; the one-shot job removed itself normally.
        assert!(service.load_jobs().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_job_stops_at_its_turn_and_time_budget() {
        let root = test_root("budget");
        let service = Arc::new(CronService::new(&root, settings()));
        service
            .add("loop", "every=1m", "keep listing", Some(2), 0)
            .unwrap();
        let backend = Arc::new(QueueBackend::new(
            (0..5).map(|_| tool_reply("cron_list", json!({}))).collect(),
        ));
        let env = test_env(&root, backend);
        join_all(service.tick(&env, 60).unwrap()).await;
        let job = service.load_jobs().unwrap().remove(0);
        assert_eq!(job.last_status.as_deref(), Some("max_turns"));

        // Timeout: a backend slower than the job's budget.
        let root2 = test_root("timeout");
        let mut limits = settings();
        limits.default_timeout_secs = 10;
        let service2 = Arc::new(CronService::new(&root2, limits));
        let job2 = service2.add("slow", "in=1s", "p", None, 0).unwrap();
        service2
            .update(|jobs| {
                jobs[0].timeout_secs = 1;
                ((), true)
            })
            .unwrap();
        let mut slow = QueueBackend::new(Vec::new());
        slow.delay = Duration::from_secs(3);
        let env2 = test_env(&root2, Arc::new(slow));
        join_all(service2.tick(&env2, 5).unwrap()).await;
        let event = &service2.recent_events()[0];
        assert_eq!(event.job_id, job2.id);
        assert_eq!(event.status, "timeout");
        assert!(event.log.is_some());
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&root2);
    }

    #[tokio::test]
    async fn the_job_prefix_is_identical_on_every_call_and_run() {
        let root = test_root("prefix");
        let service = Arc::new(CronService::new(&root, settings()));
        service.add("a", "every=1m", "p", None, 0).unwrap();
        let backend = Arc::new(QueueBackend::new(vec![
            tool_reply("cron_list", json!({})),
            text_reply("one"),
        ]));
        let env = test_env(&root, Arc::clone(&backend));
        join_all(service.tick(&env, 60).unwrap()).await;
        join_all(service.tick(&env, 120).unwrap()).await;
        let systems = backend.seen_systems.lock().unwrap().clone();
        assert_eq!(systems.len(), 3);
        assert!(systems.iter().all(|s| s == "FIXED SYSTEM PROMPT"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Accepts one HTTP request, answers `status`, returns the raw request.
    async fn one_shot_http_server(status: u16) -> (String, tokio::task::JoinHandle<String>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                let n = socket.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                let text = String::from_utf8_lossy(&buf).to_string();
                if let Some(split) = text.find("\r\n\r\n") {
                    let length = text[..split]
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if buf.len() >= split + 4 + length {
                        break;
                    }
                }
            }
            let reply =
                format!("HTTP/1.1 {status} X\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok");
            socket.write_all(reply.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&buf).to_string()
        });
        (addr, handle)
    }

    #[tokio::test]
    async fn the_webhook_gets_a_json_summary_and_its_failures_are_harmless() {
        let root = test_root("webhook");
        let (addr, server) = one_shot_http_server(200).await;
        let mut limits = settings();
        limits.notify_webhook = Some(format!(
            "http://{addr}/bot123:SECRET/sendMessage?chat_id=42"
        ));
        let service = Arc::new(CronService::new(&root, limits));
        let job = service.add("ping", "in=1s", "say pong", None, 0).unwrap();
        let env = test_env(&root, Arc::new(QueueBackend::new(vec![text_reply("pong")])));
        join_all(service.tick(&env, 1).unwrap()).await;

        let request = server.await.unwrap();
        assert!(
            request.starts_with("POST /bot123:SECRET/sendMessage?chat_id=42 HTTP/1.1"),
            "{request}"
        );
        assert!(request
            .to_ascii_lowercase()
            .contains("content-type: application/json"));
        let body: Value = serde_json::from_str(request.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        assert_eq!(body["job_id"], job.id.as_str());
        assert_eq!(body["status"], "ok");
        assert_eq!(body["summary"], "pong");
        assert_eq!(
            body["text"],
            format!("[mergen cron] ping ({}) ok: pong", job.id)
        );
        assert!(body["log"]
            .as_str()
            .unwrap()
            .starts_with(".mergen/logs/cron-"));

        // An endpoint that is down or answers 500 never breaks the run.
        for url in ["http://127.0.0.1:1/down".to_string(), {
            let (addr, _server) = one_shot_http_server(500).await;
            format!("http://{addr}/err")
        }] {
            let mut limits = settings();
            limits.notify_webhook = Some(url);
            let service = Arc::new(CronService::new(&root, limits));
            service.add("again", "every=1m", "p", None, 0).unwrap();
            join_all(service.tick(&env, 60).unwrap()).await;
            assert_eq!(service.recent_events()[0].status, "ok");
            let stored = service.load_jobs().unwrap();
            let stored = stored.iter().find(|j| j.name == "again").unwrap();
            assert!(!stored.running);
            service.remove(&stored.id).unwrap();
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_job_that_changes_files_is_verified_and_traced() {
        let root = test_root("verify");
        let service = Arc::new(CronService::new(&root, settings()));
        let job = service
            .add("edit", "in=1s", "write a file", None, 0)
            .unwrap();
        let backend = Arc::new(QueueBackend::new(vec![
            tool_reply("write_file", json!({"path": "out.txt", "content": "x\n"})),
            text_reply("wrote it"),
        ]));
        let mut env = Arc::try_unwrap(test_env(&root, backend)).ok().unwrap();
        env.verify = Some(crate::verify::VerifyGate {
            command: Some("echo 'error: lint failed' >&2; exit 1".to_string()),
            timeout_secs: 10,
            max_retries: 0,
            allowed_paths: Vec::new(),
            ignored_dir: None,
        });
        env.evidence_dir = Some(root.join(".mergen/traces"));
        let env = Arc::new(env);
        join_all(service.tick(&env, 1).unwrap()).await;

        let event = &service.recent_events()[0];
        assert_eq!(event.status, "verify_failed");
        assert!(
            event.summary.contains("[VERIFY_FAILED]"),
            "{}",
            event.summary
        );

        let traces: Vec<_> = std::fs::read_dir(root.join(".mergen/traces"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(traces.len(), 1);
        let name = traces[0].file_name().unwrap().to_str().unwrap().to_string();
        assert!(name.starts_with(&format!("cron-{}-", job.id)), "{name}");
        let text = std::fs::read_to_string(&traces[0]).unwrap();
        let kinds: Vec<String> = text
            .lines()
            .map(|l| {
                serde_json::from_str::<Value>(l).unwrap()["kind"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert_eq!(kinds, ["file_edit", "verify_hook", "cron_run"]);
        let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
        assert_eq!(last["exit_code"], 1);
        assert_eq!(last["log_path"].as_str(), event.log.as_deref());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_job_sees_neither_mutating_cron_tools_nor_mcp() {
        let schema = job_tool_schema(&tools::session_tool_definitions(&[]));
        let names: Vec<&str> = schema
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
            .collect();
        assert!(names.contains(&"cron_list"));
        assert!(names.contains(&"bash_exec"));
        assert!(!names.contains(&"cron_add"));
        assert!(!names.contains(&"cron_remove"));
        assert!(!names.iter().any(|n| n.starts_with("mcp_")));
    }
}
