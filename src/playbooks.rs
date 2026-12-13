//! `SKILL.md` playbook support with progressive disclosure.
//!
//! A playbook is a directory containing a `SKILL.md` file with a tiny YAML
//! frontmatter block (`name`, `description`) followed by a Markdown body.
//! Only the `name` + one-line `description` ever enter the system prompt, so
//! the cache-friendly fixed prefix stays stable regardless of body size.

use std::fs;
use std::path::{Path, PathBuf};

/// File name of the playbook definition inside a skill directory.
pub(crate) const PLAYBOOK_FILE_NAME: &str = "SKILL.md";

/// Project-local playbook root, relative to the active workspace.
pub(crate) const PROJECT_PLAYBOOK_DIR: &str = ".mergen/skills";

/// User-global playbook root, relative to `$HOME`.
pub(crate) const USER_PLAYBOOK_DIR: &str = ".config/mergen/skills";

/// A discovered playbook: where it lives plus its parsed frontmatter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Playbook {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) path: PathBuf,
    /// `project` or `user`, used to render the source in `/skills` output.
    pub(crate) scope: PlaybookScope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlaybookScope {
    Project,
    User,
}

impl PlaybookScope {
    pub(crate) fn label(self) -> &'static str {
        match self {
            PlaybookScope::Project => "project",
            PlaybookScope::User => "user",
        }
    }
}

/// Parsed YAML frontmatter plus the remaining Markdown body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedSkill {
    pub(crate) name: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) body: String,
}

/// Parses a minimal YAML frontmatter block.
///
/// Supports the subset that `SKILL.md` files actually need: a `---` fenced
/// block of `key: value` pairs, optionally quoted, with `#` comments and
/// blank lines ignored. Nested structures and lists are intentionally out of
/// scope; unknown keys are ignored rather than treated as errors.
pub(crate) fn parse_frontmatter(content: &str) -> ParsedSkill {
    let normalized = content.replace("\r\n", "\n");
    let mut lines = normalized.lines();

    let Some(first) = lines.next() else {
        return ParsedSkill {
            name: None,
            description: None,
            body: normalized,
        };
    };

    if first.trim() != "---" {
        return ParsedSkill {
            name: None,
            description: None,
            body: normalized,
        };
    }

    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    let mut body_lines: Vec<&str> = Vec::new();
    let mut in_frontmatter = true;

    for line in lines {
        if in_frontmatter {
            if line.trim() == "---" {
                in_frontmatter = false;
                continue;
            }
            if let Some((key, value)) = parse_frontmatter_line(line) {
                match key.as_str() {
                    "name" => name = Some(value),
                    "description" => description = Some(value),
                    _ => {}
                }
            }
            continue;
        }
        body_lines.push(line);
    }

    // An unterminated frontmatter block is treated as plain Markdown.
    if in_frontmatter {
        return ParsedSkill {
            name: None,
            description: None,
            body: normalized,
        };
    }

    ParsedSkill {
        name,
        description,
        body: body_lines.join("\n"),
    }
}

/// Parses a single `key: value` frontmatter line, stripping quotes and comments.
fn parse_frontmatter_line(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }

    let (key, raw_value) = trimmed.split_once(':')?;
    let key = key.trim();
    if key.is_empty()
        || !key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return None;
    }

    let mut value = raw_value.trim();

    // A quoted value may be followed by a trailing comment: `"text" # note`.
    if let Some(inner) = strip_leading_quoted(value) {
        return Some((key.to_string(), inner));
    }

    // Unquoted values end at an inline `#` comment.
    if let Some(idx) = value.find(" #") {
        value = value[..idx].trim();
    }

    let value = strip_matching_quotes(value);
    Some((key.to_string(), value))
}

/// Returns the content of a leading quoted scalar, ignoring anything after it.
fn strip_leading_quoted(value: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let mut chars = value.chars();
        if chars.next() != Some(quote) {
            continue;
        }
        let rest: String = chars.collect();
        let end = rest.find(quote)?;
        return Some(rest[..end].to_string());
    }
    None
}

fn strip_matching_quotes(value: &str) -> String {
    for quote in ['"', '\''] {
        if value.len() >= 2 && value.starts_with(quote) && value.ends_with(quote) {
            return value[1..value.len() - 1].to_string();
        }
    }
    value.to_string()
}

/// Collapses a multi-line description into a single cache-friendly line.
pub(crate) fn normalize_description(raw: &str) -> String {
    let joined = raw.replace('\n', " ");
    let mut out = String::with_capacity(joined.len());
    let mut last_was_space = false;
    for ch in joined.chars() {
        let is_space = ch.is_whitespace();
        if is_space {
            if !last_was_space {
                out.push(' ');
            }
        } else {
            out.push(ch);
        }
        last_was_space = is_space;
    }
    out.trim().to_string()
}

/// Reads and parses a single `SKILL.md` file.
pub(crate) fn read_playbook_file(path: &Path) -> Result<ParsedSkill, String> {
    let content = fs::read_to_string(path)
        .map_err(|e| format!("failed to read playbook `{}`: {e}", path.display()))?;
    Ok(parse_frontmatter(&content))
}

/// Directory holding one playbook: the parent of its `SKILL.md`.
fn playbook_dir(skill_md: &Path) -> PathBuf {
    skill_md
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Derives the playbook name from its directory name when frontmatter omits it.
fn fallback_name(dir: &Path) -> String {
    dir.file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.to_string())
        .unwrap_or_else(|| "unnamed".to_string())
}

/// Builds the ordered list of playbook roots: project-local first, then user-global.
pub(crate) fn playbook_roots(
    workspace: &Path,
    home_dir: Option<&Path>,
) -> Vec<(PathBuf, PlaybookScope)> {
    let mut roots = Vec::with_capacity(2);

    let project_root = workspace.join(PROJECT_PLAYBOOK_DIR);
    roots.push((project_root, PlaybookScope::Project));

    if let Some(home) = home_dir {
        let user_root = home.join(USER_PLAYBOOK_DIR);
        if !roots.iter().any(|(path, _)| path == &user_root) {
            roots.push((user_root, PlaybookScope::User));
        }
    }

    roots
}

/// Lists every playbook under `root`, sorted by name for deterministic output.
fn list_root(root: &Path, scope: PlaybookScope) -> Result<Vec<Playbook>, String> {
    if !root.is_dir() {
        return Ok(Vec::new());
    }

    let entries = fs::read_dir(root)
        .map_err(|e| format!("failed to read playbook dir {}: {e}", root.display()))?;

    let mut found: Vec<Playbook> = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("failed to read playbook entry: {e}"))?;
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let dir_name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        if dir_name.is_empty() || dir_name.starts_with('.') {
            continue;
        }

        let skill_md = dir.join(PLAYBOOK_FILE_NAME);
        if !skill_md.is_file() {
            continue;
        }

        let parsed = read_playbook_file(&skill_md)?;
        let name = parsed
            .name
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| fallback_name(&dir));
        let description = parsed
            .description
            .map(|d| normalize_description(&d))
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| "(no description)".to_string());

        found.push(Playbook {
            name,
            description,
            path: skill_md,
            scope,
        });
    }

    // `read_dir` order is filesystem-dependent; sorting by name (then path)
    // keeps both the prompt index and same-name precedence deterministic.
    found.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.path.cmp(&b.path)));
    Ok(found)
}

/// Discovers all playbooks. Project-local playbooks shadow user-global ones
/// with the same name.
pub(crate) fn discover_playbooks(
    workspace: &Path,
    home_dir: Option<&Path>,
) -> Result<Vec<Playbook>, String> {
    let mut merged: Vec<Playbook> = Vec::new();

    for (root, scope) in playbook_roots(workspace, home_dir) {
        for playbook in list_root(&root, scope)? {
            match merged.iter_mut().find(|p| p.name == playbook.name) {
                Some(existing) => {
                    // Earlier roots have higher priority; only fill in missing fields.
                    if existing.description == "(no description)"
                        && playbook.description != "(no description)"
                    {
                        existing.description = playbook.description;
                    }
                }
                None => merged.push(playbook),
            }
        }
    }

    merged.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(merged)
}

/// Rejects playbook names that could escape the playbook roots.
///
/// The name is joined onto a root directory, so `..`, path separators, an
/// absolute path or a hidden name would let a model read a `SKILL.md`
/// anywhere on disk.
pub(crate) fn validate_playbook_name(name: &str) -> Result<(), String> {
    let invalid = name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name.starts_with('.')
        || Path::new(name).is_absolute();
    if invalid {
        return Err(format!(
            "invalid playbook name `{name}`: names may not contain path separators, `..` or a leading `.`"
        ));
    }
    Ok(())
}

/// Resolves a single playbook by name, honouring project-over-user precedence.
pub(crate) fn find_playbook(
    workspace: &Path,
    home_dir: Option<&Path>,
    name: &str,
) -> Result<Option<Playbook>, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    validate_playbook_name(trimmed)?;

    for (root, scope) in playbook_roots(workspace, home_dir) {
        if !root.is_dir() {
            continue;
        }
        let candidate = root.join(trimmed).join(PLAYBOOK_FILE_NAME);
        if candidate.is_file() {
            let parsed = read_playbook_file(&candidate)?;
            let resolved_name = parsed
                .name
                .map(|n| n.trim().to_string())
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| fallback_name(&playbook_dir(&candidate)));
            let description = parsed
                .description
                .map(|d| normalize_description(&d))
                .filter(|d| !d.is_empty())
                .unwrap_or_else(|| "(no description)".to_string());
            return Ok(Some(Playbook {
                name: resolved_name,
                description,
                path: candidate,
                scope,
            }));
        }
    }

    // Fall back to a name-based scan: frontmatter `name` may differ from the directory name.
    for playbook in discover_playbooks(workspace, home_dir)? {
        if playbook.name == trimmed {
            return Ok(Some(playbook));
        }
    }

    Ok(None)
}

/// Reads the full body of a playbook (frontmatter stripped).
pub(crate) fn load_playbook_body(path: &Path) -> Result<String, String> {
    let parsed = read_playbook_file(path)?;
    let body = parsed.body.trim().to_string();
    if body.is_empty() {
        return Err(format!("playbook `{}` has an empty body", path.display()));
    }
    Ok(body)
}

/// Builds the deterministic, alphabetically sorted index embedded in the system
/// prompt. Only `name` and a single-line `description` are included — never the
/// playbook body — so the prompt prefix stays cache-friendly.
pub(crate) fn build_playbook_index(workspace: &Path, home_dir: Option<&Path>) -> String {
    match discover_playbooks(workspace, home_dir) {
        Ok(playbooks) if playbooks.is_empty() => "(no playbooks available)".to_string(),
        Ok(playbooks) => playbooks
            .into_iter()
            .map(|p| format!("- {}: {}", p.name, p.description))
            .collect::<Vec<_>>()
            .join("\n"),
        Err(e) => format!("(failed to index playbooks: {e})"),
    }
}

/// Renders the `/skills` listing: local playbooks with their source paths.
pub(crate) fn format_playbooks_list(workspace: &Path, home_dir: Option<&Path>) -> String {
    match discover_playbooks(workspace, home_dir) {
        Ok(playbooks) if playbooks.is_empty() => "(no SKILL.md playbooks found)".to_string(),
        Ok(playbooks) => playbooks
            .into_iter()
            .map(|p| {
                format!(
                    "{} ({}) — {} — {}",
                    p.name,
                    p.scope.label(),
                    p.description,
                    p.path.display()
                )
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Err(e) => format!("[playbooks error] {e}"),
    }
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
        std::env::temp_dir().join(format!("mergen_playbooks_{tag}_{nanos}"))
    }

    fn write_playbook(root: &Path, dir_name: &str, frontmatter: &str, body: &str) {
        let dir = root.join(dir_name);
        std::fs::create_dir_all(&dir).unwrap();
        let content = if frontmatter.is_empty() {
            body.to_string()
        } else {
            format!("---\n{frontmatter}\n---\n\n{body}\n")
        };
        std::fs::write(dir.join(PLAYBOOK_FILE_NAME), content).unwrap();
    }

    #[test]
    fn frontmatter_parses_name_and_description() {
        let parsed = parse_frontmatter(
            "---\nname: code-review\ndescription: Review Rust code for correctness\n---\n\nBody text here.\n",
        );
        assert_eq!(parsed.name.as_deref(), Some("code-review"));
        assert_eq!(
            parsed.description.as_deref(),
            Some("Review Rust code for correctness")
        );
        assert_eq!(parsed.body.trim(), "Body text here.");
    }

    #[test]
    fn frontmatter_handles_quotes_comments_and_missing_keys() {
        let parsed = parse_frontmatter(
            "---\nname: \"quoted-name\"  # trailing comment\ndescription: 'single quoted'\nunknown: ignored\n---\nbody\n",
        );
        assert_eq!(parsed.name.as_deref(), Some("quoted-name"));
        assert_eq!(parsed.description.as_deref(), Some("single quoted"));
        assert_eq!(parsed.body.trim(), "body");
    }

    #[test]
    fn frontmatter_absent_yields_plain_markdown_body() {
        let parsed = parse_frontmatter("# Heading\n\nSome content.\n");
        assert_eq!(parsed.name, None);
        assert_eq!(parsed.description, None);
        assert!(parsed.body.contains("# Heading"));
    }

    #[test]
    fn description_is_normalized_to_a_single_line() {
        assert_eq!(
            normalize_description("first line\n  second   line"),
            "first line second line"
        );
    }

    #[test]
    fn discovery_prefers_project_over_user_scope() {
        let root = unique_test_dir("precedence");
        let workspace = root.join("workspace");
        let home = root.join("home");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        write_playbook(
            &workspace.join(PROJECT_PLAYBOOK_DIR),
            "shared",
            "name: shared\ndescription: project version",
            "project body",
        );
        write_playbook(
            &home.join(USER_PLAYBOOK_DIR),
            "shared",
            "name: shared\ndescription: user version",
            "user body",
        );

        let playbooks = discover_playbooks(&workspace, Some(&home)).unwrap();
        assert_eq!(playbooks.len(), 1, "same name must not be listed twice");
        assert_eq!(playbooks[0].description, "project version");
        assert_eq!(playbooks[0].scope, PlaybookScope::Project);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn discovery_lists_project_and_user_playbooks_alphabetically() {
        let root = unique_test_dir("listing");
        let workspace = root.join("workspace");
        let home = root.join("home");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        write_playbook(
            &workspace.join(PROJECT_PLAYBOOK_DIR),
            "zebra",
            "name: zebra\ndescription: Zeta playbook",
            "z",
        );
        write_playbook(
            &workspace.join(PROJECT_PLAYBOOK_DIR),
            "alpha",
            "name: alpha\ndescription: Alpha playbook",
            "a",
        );
        write_playbook(
            &home.join(USER_PLAYBOOK_DIR),
            "user-only",
            "name: user-only\ndescription: User scoped playbook",
            "u",
        );

        let playbooks = discover_playbooks(&workspace, Some(&home)).unwrap();
        let names: Vec<&str> = playbooks.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["alpha", "user-only", "zebra"]);
        assert_eq!(playbooks[1].scope, PlaybookScope::User);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn find_playbook_resolves_project_first_then_user() {
        let root = unique_test_dir("find");
        let workspace = root.join("workspace");
        let home = root.join("home");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        write_playbook(
            &home.join(USER_PLAYBOOK_DIR),
            "only-user",
            "name: only-user\ndescription: user",
            "user body",
        );
        write_playbook(
            &workspace.join(PROJECT_PLAYBOOK_DIR),
            "only-project",
            "name: only-project\ndescription: project",
            "project body",
        );

        let found = find_playbook(&workspace, Some(&home), "only-project")
            .unwrap()
            .expect("project playbook found");
        assert_eq!(found.scope, PlaybookScope::Project);

        let found = find_playbook(&workspace, Some(&home), "only-user")
            .unwrap()
            .expect("user playbook found");
        assert_eq!(found.scope, PlaybookScope::User);

        assert!(find_playbook(&workspace, Some(&home), "nope")
            .unwrap()
            .is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn playbook_index_only_exposes_name_and_description() {
        let root = unique_test_dir("index");
        let workspace = root.join("workspace");
        let home = root.join("home");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        write_playbook(
            &workspace.join(PROJECT_PLAYBOOK_DIR),
            "review",
            "name: review\ndescription: Review code",
            "SECRET FULL BODY MARKER",
        );

        let index = build_playbook_index(&workspace, Some(&home));
        assert_eq!(index, "- review: Review code");
        assert!(
            !index.contains("SECRET FULL BODY MARKER"),
            "index must never embed the playbook body"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_playbook_body_returns_full_markdown() {
        let root = unique_test_dir("body");
        std::fs::create_dir_all(&root).unwrap();
        write_playbook(
            &root,
            "guide",
            "name: guide\ndescription: A guide",
            "# Guide\n\nStep 1\nStep 2",
        );

        let skill_md = root.join("guide").join(PLAYBOOK_FILE_NAME);
        let body = load_playbook_body(&skill_md).unwrap();
        assert!(body.contains("# Guide"));
        assert!(body.contains("Step 1"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn format_playbooks_list_includes_scope_and_source_path() {
        let root = unique_test_dir("format");
        let workspace = root.join("workspace");
        let home = root.join("home");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&home).unwrap();

        write_playbook(
            &workspace.join(PROJECT_PLAYBOOK_DIR),
            "alpha",
            "name: alpha\ndescription: Alpha playbook",
            "a",
        );

        let rendered = format_playbooks_list(&workspace, Some(&home));
        assert!(rendered.contains("alpha (project)"));
        assert!(rendered.contains("Alpha playbook"));
        assert!(rendered.contains("SKILL.md"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn playbook_names_that_could_escape_the_roots_are_rejected() {
        for bad in [
            "..",
            "../outside",
            "../../etc",
            "a/b",
            "a\\b",
            "/etc/passwd",
            ".hidden",
            "x\0y",
        ] {
            assert!(
                validate_playbook_name(bad).is_err(),
                "expected `{bad:?}` to be rejected"
            );
        }
        for good in ["deploy-app", "code_review", "çeviri", "v2.release"] {
            assert!(
                validate_playbook_name(good).is_ok(),
                "expected `{good}` to be accepted"
            );
        }
    }

    #[test]
    fn find_playbook_refuses_path_traversal_even_when_the_target_exists() {
        let root = unique_test_dir("traversal");
        let workspace = root.join("workspace");
        let (project_root, _) = playbook_roots(&workspace, None)
            .into_iter()
            .next()
            .expect("project root");
        std::fs::create_dir_all(&project_root).unwrap();
        // A real SKILL.md one level above the playbook root.
        let above = project_root.parent().expect("parent").to_path_buf();
        write_playbook(&above, "evil", "name: evil\ndescription: x", "SECRET BODY");
        // And one completely outside the workspace.
        write_playbook(&root, "outside", "name: outside\ndescription: x", "SECRET");

        for name in ["../evil", "../../outside", "../../../outside"] {
            let err = find_playbook(&workspace, None, name).expect_err("traversal must be refused");
            assert!(err.contains("invalid playbook name"), "{err}");
        }
        let absolute = root.join("outside").display().to_string();
        assert!(find_playbook(&workspace, None, &absolute).is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn list_root_is_sorted_by_name_regardless_of_directory_order() {
        let root = unique_test_dir("sorted");
        for (dir, name) in [
            ("d1", "zeta"),
            ("d2", "alpha"),
            ("d3", "mike"),
            ("d0", "bravo"),
        ] {
            write_playbook(&root, dir, &format!("name: {name}\ndescription: x"), "body");
        }
        let names: Vec<String> = list_root(&root, PlaybookScope::Project)
            .unwrap()
            .into_iter()
            .map(|p| p.name)
            .collect();
        assert_eq!(names, vec!["alpha", "bravo", "mike", "zeta"]);

        let _ = std::fs::remove_dir_all(&root);
    }
}
