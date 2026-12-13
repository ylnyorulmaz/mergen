use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub(crate) struct SkillSummary {
    pub(crate) name: String,
    file_name: String,
    pub(crate) description: String,
}

/// Sanitizes a skill name to prevent path traversal, hidden files, or shell flag injection.
pub fn sanitize_skill_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    let base = trimmed.strip_suffix(".sh").unwrap_or(trimmed);

    if base.is_empty() {
        return Err("skill name cannot be empty".to_string());
    }
    if base.len() > 64 {
        return Err("skill name must be at most 64 characters".to_string());
    }
    if base.contains("..") || base.contains('/') || base.contains('\\') {
        return Err(
            "skill name must not contain path separators or traversal sequences".to_string(),
        );
    }

    let mut chars = base.chars();
    let first = chars.next().unwrap();
    if !first.is_ascii_alphanumeric() {
        return Err("skill name must start with an ASCII letter or digit".to_string());
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return Err(
            "skill name may only contain ASCII letters, digits, underscores, and hyphens"
                .to_string(),
        );
    }

    Ok(base.to_string())
}

/// Extracts the first `#` comment (skipping `#!/...` shebang lines) as a 1-line skill summary.
pub fn extract_first_comment(content: &str) -> String {
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("#!") {
            continue;
        }
        if let Some(comment) = trimmed.strip_prefix('#') {
            let summary = comment.trim();
            if !summary.is_empty() {
                return summary.to_string();
            }
        }
    }
    "(no description)".to_string()
}

pub(crate) fn list_skills(skills_dir: &Path) -> Result<Vec<SkillSummary>, String> {
    if !skills_dir.exists() {
        return Ok(Vec::new());
    }

    let read_dir = fs::read_dir(skills_dir).map_err(|e| {
        format!(
            "failed to read skills directory {}: {e}",
            skills_dir.display()
        )
    })?;

    let mut files: Vec<(String, String, PathBuf)> = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|e| format!("failed to read skills entry: {e}"))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if file_name.starts_with('.') {
            continue;
        }
        let skill_name = file_name
            .strip_suffix(".sh")
            .unwrap_or(file_name)
            .to_string();
        files.push((skill_name, file_name.to_string(), path));
    }

    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut summaries = Vec::with_capacity(files.len());
    for (name, file_name, path) in files {
        let content = fs::read_to_string(&path).unwrap_or_default();
        let description = extract_first_comment(&content);
        summaries.push(SkillSummary {
            name,
            file_name,
            description,
        });
    }

    Ok(summaries)
}

/// Scans `skills/` in deterministic sorted order and returns a compact 1-line-per-skill index
/// with NO volatile counters so the fixed system prompt prefix stays cache-friendly.
pub fn build_skills_index(skills_dir: &Path) -> Result<String, String> {
    let summaries = list_skills(skills_dir)?;
    if summaries.is_empty() {
        return Ok("(no skills saved yet)".to_string());
    }

    let lines: Vec<String> = summaries
        .into_iter()
        .map(|s| format!("- {}: {}", s.name, s.description))
        .collect();
    Ok(lines.join("\n"))
}

/// Formats `skills/` for `/skills` CLI display with usage counts from `state.db`.
pub fn format_skills_with_usage(
    skills_dir: &Path,
    usage_counts: &HashMap<String, i64>,
) -> Result<String, String> {
    let summaries = list_skills(skills_dir)?;
    if summaries.is_empty() {
        return Ok("(no skills saved yet)".to_string());
    }

    let lines: Vec<String> = summaries
        .into_iter()
        .map(|s| {
            let uses = usage_counts.get(&s.name).copied().unwrap_or(0);
            format!("{} (uses: {}) — {}", s.file_name, uses, s.description)
        })
        .collect();
    Ok(lines.join("\n"))
}

/// Validates and saves an executable bash skill with a `# <1-line description>` header.
/// Runs `bash -n <file>` syntax validation before committing the skill into `skills/`.
pub fn save_skill(
    skills_dir: &Path,
    name: &str,
    description: &str,
    script: &str,
) -> Result<String, String> {
    let clean_name = sanitize_skill_name(name)?;
    let clean_desc = description
        .replace(['\r', '\n'], " ")
        .trim()
        .trim_start_matches('#')
        .trim()
        .to_string();
    if clean_desc.is_empty() {
        return Err("skill description must be a non-empty single line".to_string());
    }

    let trimmed_script = script.trim();
    if trimmed_script.is_empty() {
        return Err("skill script body cannot be empty".to_string());
    }

    fs::create_dir_all(skills_dir)
        .map_err(|e| format!("failed to create skills dir {}: {e}", skills_dir.display()))?;

    let body = normalize_skill_body(trimmed_script, &clean_desc);
    let final_script = format!("#!/usr/bin/env bash\n# {clean_desc}\n{body}\n");

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = skills_dir.join(format!(
        ".staging_{clean_name}_{}_{seq}.sh",
        std::process::id()
    ));
    let target_path = skills_dir.join(format!("{clean_name}.sh"));

    fs::write(&tmp_path, &final_script)
        .map_err(|e| format!("failed to stage skill file {}: {e}", tmp_path.display()))?;

    let syntax_check = Command::new("bash").arg("-n").arg(&tmp_path).output();
    match syntax_check {
        Ok(output) if output.status.success() => {}
        Ok(output) => {
            let _ = fs::remove_file(&tmp_path);
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(format!(
                "skill rejected by `bash -n` syntax check: {stderr}"
            ));
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("failed to invoke `bash -n` for validation: {e}"));
        }
    }

    set_executable(&tmp_path)?;

    fs::rename(&tmp_path, &target_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "failed to promote validated skill to {}: {e}",
            target_path.display()
        )
    })?;

    Ok(format!(
        "Saved executable skill `{clean_name}` at {} (passed `bash -n`).",
        target_path.display()
    ))
}

/// Reads the full content of a skill after sanitizing its name.
pub fn read_skill(skills_dir: &Path, name: &str) -> Result<String, String> {
    let clean_name = sanitize_skill_name(name)?;
    let path = skills_dir.join(format!("{clean_name}.sh"));
    if !path.is_file() {
        return Err(format!(
            "skill `{clean_name}` not found at {}",
            path.display()
        ));
    }
    fs::read_to_string(&path).map_err(|e| format!("failed to read skill {}: {e}", path.display()))
}

fn normalize_skill_body(script: &str, description: &str) -> String {
    let mut lines: Vec<&str> = script.lines().collect();
    if let Some(first) = lines.first() {
        if first.trim_start().starts_with("#!") {
            lines.remove(0);
        }
    }
    while let Some(first) = lines.first() {
        if first.trim().is_empty() {
            lines.remove(0);
        } else {
            break;
        }
    }
    if let Some(first) = lines.first() {
        if let Some(comment) = first.trim().strip_prefix('#') {
            if comment.trim().eq_ignore_ascii_case(description) {
                lines.remove(0);
            }
        }
    }
    lines.join("\n")
}

#[cfg(unix)]
fn set_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = fs::metadata(path)
        .map_err(|e| format!("failed to stat {}: {e}", path.display()))?
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms)
        .map_err(|e| format!("failed to mark {} executable: {e}", path.display()))
}

#[cfg(not(unix))]
fn set_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("mergen_skills_test_{tag}_{nanos}"))
    }

    #[test]
    fn sanitize_blocks_traversal_and_invalid_names() {
        assert!(sanitize_skill_name("../etc/passwd").is_err());
        assert!(sanitize_skill_name("a/b").is_err());
        assert!(sanitize_skill_name(".hidden").is_err());
        assert!(sanitize_skill_name("-flag").is_err());
        assert!(sanitize_skill_name("").is_err());
        assert_eq!(
            sanitize_skill_name("git_summary.sh").unwrap(),
            "git_summary"
        );
        assert_eq!(sanitize_skill_name("deploy-check").unwrap(), "deploy-check");
    }

    #[test]
    fn save_index_and_read_valid_skill() {
        let dir = unique_test_dir("valid");
        let res = save_skill(
            &dir,
            "git-brief",
            "Print branch, status, and last 5 commits",
            "set -euo pipefail\ngit status -sb\ngit log -n 5 --oneline",
        )
        .expect("valid skill saved");
        assert!(res.contains("passed `bash -n`"));

        let index = build_skills_index(&dir).expect("index");
        assert_eq!(
            index,
            "- git-brief: Print branch, status, and last 5 commits"
        );

        let body = read_skill(&dir, "git-brief").expect("read");
        assert!(
            body.starts_with("#!/usr/bin/env bash\n# Print branch, status, and last 5 commits\n")
        );

        let mut counts = HashMap::new();
        counts.insert("git-brief".to_string(), 3);
        let formatted = format_skills_with_usage(&dir, &counts).expect("format with usage");
        assert_eq!(
            formatted,
            "git-brief.sh (uses: 3) — Print branch, status, and last 5 commits"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_rejects_invalid_bash_syntax() {
        let dir = unique_test_dir("invalid");
        let err = save_skill(
            &dir,
            "broken-script",
            "Broken script should not be saved",
            "if true; then\n  echo missing fi",
        )
        .expect_err("must reject invalid syntax");
        assert!(err.contains("bash -n"));
        assert!(!dir.join("broken-script.sh").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
