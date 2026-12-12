use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const WORKTREE_BRANCH_PREFIX: &str = "mergen/";
const WORKTREES_TEMP_SUBDIR: &str = "mergen-worktrees";
const MAX_SLUG_LEN: usize = 36;
const MAX_SUMMARY_LINES: usize = 40;
const MAX_SUMMARY_CHARS: usize = 2000;

static WORKTREE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorktreeInfo {
    pub path: PathBuf,
    pub branch: String,
    pub head: String,
}

/// Returns true if `cwd` is inside a Git working tree.
/// Shells out to the system `git` binary directly (never via `sh -c`) and degrades cleanly to `false`.
pub fn is_git_repo(cwd: &Path) -> bool {
    if !cwd.is_dir() {
        return false;
    }
    let output = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .arg("rev-parse")
        .arg("--is-inside-work-tree")
        .output();
    match output {
        Ok(out) => out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "true",
        Err(_) => false,
    }
}

/// Resolves the primary Git repository root for `cwd`.
/// When `cwd` is already inside a linked worktree, resolves back to the primary working tree root.
pub fn repo_root(cwd: &Path) -> Result<PathBuf, String> {
    if !is_git_repo(cwd) {
        return Err(format!(
            "`{}` is not inside a Git repository",
            cwd.display()
        ));
    }

    // `git worktree list --porcelain` always lists the main worktree first.
    if let Ok(out) = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .arg("worktree")
        .arg("list")
        .arg("--porcelain")
        .output()
    {
        if out.status.success() {
            let stdout = String::from_utf8_lossy(&out.stdout);
            if let Some(first_path) = stdout
                .lines()
                .find_map(|line| line.strip_prefix("worktree "))
                .map(str::trim)
                .filter(|p| !p.is_empty())
            {
                let p = PathBuf::from(first_path);
                if p.is_dir() {
                    return Ok(std::fs::canonicalize(&p).unwrap_or(p));
                }
            }
        }
    }

    let out = run_git(cwd, &["rev-parse", "--show-toplevel"])?;
    let trimmed = out.trim();
    if trimmed.is_empty() {
        return Err(format!(
            "failed to resolve Git repository root for `{}`",
            cwd.display()
        ));
    }
    let p = PathBuf::from(trimmed);
    Ok(std::fs::canonicalize(&p).unwrap_or(p))
}

/// Strictly sanitizes a task slug or repository name to lowercase ASCII alphanumeric + single hyphens.
/// Guarantees zero path traversal characters, zero shell metacharacters, and valid Git ref components.
pub fn sanitize_slug(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_hyphen = false;

    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_hyphen = false;
        } else if !out.is_empty() && !prev_hyphen {
            out.push('-');
            prev_hyphen = true;
        }
        if out.len() >= MAX_SLUG_LEN {
            break;
        }
    }

    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "task".to_string()
    } else {
        trimmed
    }
}

/// Returns the isolated planning directory paired with a worktree path.
/// Placed as a sibling under `<temp_dir>/mergen-worktrees/` so neither the main working tree
/// nor the isolated worktree's `git status` is polluted by `.planning/` files.
pub fn planning_dir_for_worktree(worktree_path: &Path) -> PathBuf {
    let name = worktree_path
        .file_name()
        .and_then(|n| n.to_str())
        .map(sanitize_slug)
        .unwrap_or_else(|| "worktree".to_string());
    let parent = worktree_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| std::env::temp_dir().join(WORKTREES_TEMP_SUBDIR));
    parent.join(format!("{name}.planning"))
}

fn generate_short_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = WORKTREE_COUNTER.fetch_add(1, Ordering::Relaxed) as u128;
    let pid = std::process::id() as u128;
    let mixed = (nanos ^ (pid << 16) ^ (seq << 32)) & 0xffff_ffff;
    format!("{mixed:08x}")
}

fn is_primary_branch(branch: &str) -> bool {
    let normalized = branch
        .trim()
        .strip_prefix("refs/heads/")
        .unwrap_or(branch.trim());
    matches!(normalized, "main" | "master")
}

/// Creates an isolated Git worktree for a task:
/// - Branch: `mergen/<sanitized-slug>-<short-id>`
/// - Directory: `<temp_dir>/mergen-worktrees/<repo_name>-<short-id>`
///
/// Never mutates the user's primary branch or uncommitted files in `repo_root`.
pub fn create_worktree(repo_root_path: &Path, task_slug: &str) -> Result<WorktreeInfo, String> {
    let root = repo_root(repo_root_path)?;

    // Ensure repository has at least one commit (HEAD is resolvable).
    let head = run_git(&root, &["rev-parse", "--verify", "HEAD"]).map_err(|_| {
        "cannot create git worktree: repository has no commits yet (HEAD is unborn)".to_string()
    })?;
    let head = head.trim().to_string();

    let slug = sanitize_slug(task_slug);
    let repo_name = root
        .file_name()
        .and_then(|n| n.to_str())
        .map(sanitize_slug)
        .unwrap_or_else(|| "repo".to_string());

    let short_id = generate_short_id();
    let branch = format!("{WORKTREE_BRANCH_PREFIX}{slug}-{short_id}");
    if !branch.starts_with(WORKTREE_BRANCH_PREFIX) || is_primary_branch(&branch) {
        return Err("refusing to create worktree on a non-isolated branch".to_string());
    }

    let base_dir = std::env::temp_dir().join(WORKTREES_TEMP_SUBDIR);
    std::fs::create_dir_all(&base_dir).map_err(|e| {
        format!(
            "failed to create worktrees base directory `{}`: {e}",
            base_dir.display()
        )
    })?;

    let wt_dir_name = format!("{repo_name}-{short_id}");
    let worktree_path = base_dir.join(&wt_dir_name);

    let output = Command::new("git")
        .arg("-C")
        .arg(&root)
        .arg("worktree")
        .arg("add")
        .arg("-b")
        .arg(&branch)
        .arg("--")
        .arg(&worktree_path)
        .arg("HEAD")
        .output()
        .map_err(|e| format!("failed to spawn git for worktree add: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!("git worktree add failed: {stderr}"));
    }

    let resolved_path = std::fs::canonicalize(&worktree_path).unwrap_or(worktree_path);
    Ok(WorktreeInfo {
        path: resolved_path,
        branch,
        head,
    })
}

/// Returns a compact `git status --short` + `git diff --stat` summary for `worktree_path`,
/// clipped if large so tool output stays within token budget.
pub fn worktree_summary(worktree_path: &Path) -> Result<String, String> {
    if !worktree_path.is_dir() {
        return Err(format!(
            "worktree directory `{}` does not exist",
            worktree_path.display()
        ));
    }

    let status_out = run_git(worktree_path, &["status", "--short"])?;
    let diff_out = run_git(worktree_path, &["diff", "--stat"])?;
    let cached_diff_out =
        run_git(worktree_path, &["diff", "--cached", "--stat"]).unwrap_or_default();

    let status_trimmed = status_out.trim_end();
    let diff_trimmed = diff_out.trim_end();
    let cached_trimmed = cached_diff_out.trim_end();

    if status_trimmed.is_empty() && diff_trimmed.is_empty() && cached_trimmed.is_empty() {
        return Ok("(working tree clean — no uncommitted changes)".to_string());
    }

    let mut sections = Vec::new();
    if !status_trimmed.is_empty() {
        sections.push(format!("status:\n{status_trimmed}"));
    }
    if !diff_trimmed.is_empty() {
        sections.push(format!("diff --stat:\n{diff_trimmed}"));
    }
    if !cached_trimmed.is_empty() {
        sections.push(format!("diff --cached --stat:\n{cached_trimmed}"));
    }

    Ok(clip_summary(&sections.join("\n\n")))
}

fn clip_summary(raw: &str) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    if lines.len() <= MAX_SUMMARY_LINES && raw.chars().count() <= MAX_SUMMARY_CHARS {
        return raw.to_string();
    }

    let mut kept_lines = Vec::new();
    let mut char_count = 0usize;
    for line in &lines {
        if kept_lines.len() >= MAX_SUMMARY_LINES {
            break;
        }
        let line_chars = line.chars().count() + 1;
        if char_count + line_chars > MAX_SUMMARY_CHARS.saturating_sub(64) && !kept_lines.is_empty()
        {
            break;
        }
        kept_lines.push(*line);
        char_count += line_chars;
    }

    let omitted = lines.len().saturating_sub(kept_lines.len());
    format!(
        "{}\n...[summary clipped: {omitted} more line(s)]",
        kept_lines.join("\n")
    )
}

/// Lists active worktrees belonging to `repo_root`, strictly filtered to `mergen/` branches.
pub fn list_worktrees(repo_root_path: &Path) -> Result<Vec<WorktreeInfo>, String> {
    let root = repo_root(repo_root_path)?;
    let stdout = run_git(&root, &["worktree", "list", "--porcelain"])?;
    Ok(parse_porcelain_worktrees(&stdout))
}

fn parse_porcelain_worktrees(porcelain: &str) -> Vec<WorktreeInfo> {
    let mut result = Vec::new();
    let mut cur_path: Option<PathBuf> = None;
    let mut cur_head = String::new();
    let mut cur_branch: Option<String> = None;

    let flush = |result: &mut Vec<WorktreeInfo>,
                 cur_path: &mut Option<PathBuf>,
                 cur_head: &mut String,
                 cur_branch: &mut Option<String>| {
        if let (Some(path), Some(branch)) = (cur_path.take(), cur_branch.take()) {
            if branch.starts_with(WORKTREE_BRANCH_PREFIX) && !is_primary_branch(&branch) {
                let resolved = std::fs::canonicalize(&path).unwrap_or(path);
                result.push(WorktreeInfo {
                    path: resolved,
                    branch,
                    head: std::mem::take(cur_head),
                });
            }
        }
        cur_head.clear();
    };

    for line in porcelain.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush(&mut result, &mut cur_path, &mut cur_head, &mut cur_branch);
            continue;
        }
        if let Some(p) = trimmed.strip_prefix("worktree ") {
            cur_path = Some(PathBuf::from(p.trim()));
        } else if let Some(h) = trimmed.strip_prefix("HEAD ") {
            cur_head = h.trim().to_string();
        } else if let Some(b) = trimmed.strip_prefix("branch ") {
            let short = b
                .trim()
                .strip_prefix("refs/heads/")
                .unwrap_or(b.trim())
                .to_string();
            cur_branch = Some(short);
        }
    }
    flush(&mut result, &mut cur_path, &mut cur_head, &mut cur_branch);

    result
}

/// Checks whether a worktree has any modified, staged, or untracked files.
pub fn is_worktree_dirty(worktree_path: &Path) -> Result<bool, String> {
    if !worktree_path.is_dir() {
        return Ok(false);
    }
    let out = run_git(worktree_path, &["status", "--porcelain"])?;
    Ok(!out.trim().is_empty())
}

/// Finds a managed `mergen/` worktree by either branch name or directory path.
pub fn find_managed_worktree(
    repo_root_path: &Path,
    path_or_branch: &str,
) -> Result<Option<WorktreeInfo>, String> {
    let target = path_or_branch.trim();
    if target.is_empty() {
        return Ok(None);
    }
    let worktrees = list_worktrees(repo_root_path)?;
    let target_path = Path::new(target);
    let target_canon = std::fs::canonicalize(target_path).ok();

    for wt in worktrees {
        if wt.branch == target {
            return Ok(Some(wt));
        }
        if wt.path == target_path {
            return Ok(Some(wt));
        }
        if let Some(ref tc) = target_canon {
            let wt_canon = std::fs::canonicalize(&wt.path).unwrap_or_else(|_| wt.path.clone());
            if &wt_canon == tc {
                return Ok(Some(wt));
            }
        }
    }

    Ok(None)
}

/// Safely removes a managed `mergen/` worktree.
/// - Refuses to remove the primary repository or any non-`mergen/` branch/worktree.
/// - Refuses to remove a dirty worktree (modified/staged/untracked files) unless `force == true`.
pub fn remove_worktree(
    repo_root_path: &Path,
    worktree_path: &Path,
    force: bool,
) -> Result<(), String> {
    let root = repo_root(repo_root_path)?;
    let target_canon =
        std::fs::canonicalize(worktree_path).unwrap_or_else(|_| worktree_path.to_path_buf());

    if target_canon == root {
        return Err("refusing to remove the primary Git repository working tree".to_string());
    }

    let managed = list_worktrees(&root)?;
    let matched = managed.into_iter().find(|wt| {
        let wt_canon = std::fs::canonicalize(&wt.path).unwrap_or_else(|_| wt.path.clone());
        wt_canon == target_canon || wt.path == worktree_path
    });

    let Some(wt) = matched else {
        return Err(format!(
            "refusing to remove `{}`: not an active `mergen/` worktree for `{}`",
            worktree_path.display(),
            root.display()
        ));
    };

    if is_primary_branch(&wt.branch) || !wt.branch.starts_with(WORKTREE_BRANCH_PREFIX) {
        return Err(format!(
            "refusing to remove protected or non-mergen branch `{}`",
            wt.branch
        ));
    }

    if !force && is_worktree_dirty(&wt.path)? {
        return Err(format!(
            "worktree `{}` ({}) has uncommitted or untracked changes; commit/stash them or pass `--force` to discard",
            wt.branch,
            wt.path.display()
        ));
    }

    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(&root).arg("worktree").arg("remove");
    if force {
        cmd.arg("--force");
    }
    cmd.arg("--").arg(&wt.path);

    let output = cmd
        .output()
        .map_err(|e| format!("failed to spawn git for worktree remove: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(format!("git worktree remove failed: {stderr}"));
    }

    // Best-effort branch cleanup: safe `-d` when not forced (preserves unmerged commits),
    // `-D` only when forced, and strictly scoped to `mergen/` branches.
    if wt.branch.starts_with(WORKTREE_BRANCH_PREFIX) && !is_primary_branch(&wt.branch) {
        let flag = if force { "-D" } else { "-d" };
        let _ = Command::new("git")
            .arg("-C")
            .arg(&root)
            .arg("branch")
            .arg(flag)
            .arg("--")
            .arg(&wt.branch)
            .output();
    }

    // Clean up companion temp planning directory if present.
    let planning_dir = planning_dir_for_worktree(&wt.path);
    if planning_dir.is_dir() {
        let _ = std::fs::remove_dir_all(&planning_dir);
    }

    Ok(())
}

fn run_git(cwd: &Path, args: &[&str]) -> Result<String, String> {
    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(cwd);
    for arg in args {
        cmd.arg(arg);
    }
    let output = cmd
        .output()
        .map_err(|e| format!("failed to execute git: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            format!("git {:?} exited with {}", args, output.status)
        } else {
            stderr
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn init_temp_git_repo(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "mergen_wt_unit_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        run_git(&dir, &["init"]).expect("git init");
        run_git(&dir, &["config", "user.email", "test@mergen.local"]).expect("git email");
        run_git(&dir, &["config", "user.name", "Mergen Test"]).expect("git name");
        std::fs::write(dir.join("README.md"), "# Temp Repo\n").expect("write readme");
        run_git(&dir, &["add", "README.md"]).expect("git add");
        run_git(&dir, &["commit", "-m", "init"]).expect("git commit");
        std::fs::canonicalize(&dir).unwrap_or(dir)
    }

    #[test]
    fn sanitize_slug_strips_metacharacters_and_traversal() {
        assert_eq!(sanitize_slug("Add Auth / JWT!"), "add-auth-jwt");
        assert_eq!(
            sanitize_slug("../../etc/passwd; rm -rf /"),
            "etc-passwd-rm-rf"
        );
        assert_eq!(sanitize_slug("   ---   "), "task");
        assert_eq!(sanitize_slug("Fix_Bug#42"), "fix-bug-42");
        let long = "a".repeat(80);
        assert!(sanitize_slug(&long).len() <= MAX_SLUG_LEN);
    }

    #[test]
    fn non_git_directory_degrades_gracefully() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let non_git = std::env::temp_dir().join(format!("mergen_nongit_{nanos}"));
        std::fs::create_dir_all(&non_git).expect("mkdir");

        assert!(!is_git_repo(&non_git));
        let err = repo_root(&non_git).expect_err("expected graceful error");
        assert!(err.contains("not inside a Git repository"));

        let _ = std::fs::remove_dir_all(&non_git);
    }

    #[test]
    fn worktree_create_list_summary_and_safe_remove() {
        let repo = init_temp_git_repo("lifecycle");
        assert!(is_git_repo(&repo));
        assert_eq!(repo_root(&repo).expect("repo_root"), repo);

        let wt = create_worktree(&repo, "Refactor Parser!").expect("create_worktree");
        assert!(wt.branch.starts_with("mergen/refactor-parser-"));
        assert!(wt.path.is_dir());
        assert!(wt
            .path
            .starts_with(std::env::temp_dir().join(WORKTREES_TEMP_SUBDIR)));

        // List returns only mergen/ worktrees
        let listed = list_worktrees(&repo).expect("list_worktrees");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].branch, wt.branch);
        assert_eq!(listed[0].path, wt.path);

        // Clean summary initially
        let clean_sum = worktree_summary(&wt.path).expect("summary");
        assert!(clean_sum.contains("clean"));

        // Dirty worktree -> summary shows file, non-force removal MUST be refused
        std::fs::write(wt.path.join("isolated.txt"), "hello worktree\n").expect("write isolated");
        std::fs::write(wt.path.join("README.md"), "# Temp Repo\nUpdated\n").expect("edit readme");

        // Main working tree must be completely untouched
        assert!(!repo.join("isolated.txt").exists());
        assert_eq!(
            std::fs::read_to_string(repo.join("README.md")).unwrap(),
            "# Temp Repo\n"
        );
        assert!(run_git(&repo, &["status", "--porcelain"])
            .unwrap()
            .trim()
            .is_empty());

        let dirty_sum = worktree_summary(&wt.path).expect("dirty summary");
        assert!(dirty_sum.contains("isolated.txt"));
        assert!(dirty_sum.contains("README.md"));

        let err = remove_worktree(&repo, &wt.path, false)
            .expect_err("must refuse dirty worktree without force");
        assert!(err.contains("--force"));
        assert!(wt.path.is_dir());

        // Refuses removing primary repo even with force = true
        assert!(remove_worktree(&repo, &repo, true).is_err());

        // Force removal succeeds
        remove_worktree(&repo, &wt.path, true).expect("force remove");
        assert!(!wt.path.exists());
        assert!(list_worktrees(&repo).expect("list after remove").is_empty());

        let _ = std::fs::remove_dir_all(&repo);
    }
}
