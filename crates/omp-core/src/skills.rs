use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{OmpError, Result};

const MAX_PROJECT_DOC_BYTES: usize = 32 * 1024;
const MAX_SKILL_BODY_BYTES: usize = 48 * 1024;

pub const BUILTIN_CONFIGURE_SKILL_NAME: &str = "omp-configure";

const BUILTIN_CONFIGURE_SKILL_BODY: &str = "\
# omp-configure\n\
Use this skill when configuring `omp` for a repository:\n\
1. Inspect build manifests (`Cargo.toml`, `package.json`, `pyproject.toml`, `go.mod`) to identify test and lint commands.\n\
2. Configure `.ompignore` for generated assets or large fixtures that stay in Git but must stay out of agent search.\n\
3. Author concise `OMP.md` / `AGENTS.md` instructions and configure stdio MCP servers cleanly.\n";

/// Lightweight metadata index for Phase 1 Progressive Disclosure (kept tiny in `TailDelta`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillIndexEntry {
    pub name: String,
    pub description: String,
    pub source_path: Option<PathBuf>,
    pub builtin: bool,
}

/// Complete skill payload activated on demand in Phase 2 (`TailDelta::activated_skills`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillDocument {
    pub meta: SkillIndexEntry,
    pub body: String,
}

/// Discovered `OMP.md` / `AGENTS.md` slice ordered from repo root down to active subdirectory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectContextSlice {
    pub relative_path: String,
    pub content: String,
}

/// Registry implementing the open Agent Skills discovery hierarchy (`SKILL.md`).
#[derive(Debug, Clone, Default)]
pub struct SkillRegistry {
    skills: BTreeMap<String, SkillDocument>,
}

impl SkillRegistry {
    /// Discovers skills from built-ins, `$OMP_SKILLS_DIR`, `~/.omp/agent/skills`, `~/.agents/skills`,
    /// `<workspace>/.agents/skills`, and `<workspace>/.omp/skills` (highest precedence).
    pub fn discover(workspace_root: &Path) -> Self {
        let mut reg = Self::default();
        reg.insert_builtin_configure();

        let mut roots = Vec::new();
        if let Ok(env_dir) = std::env::var("OMP_SKILLS_DIR")
            && !env_dir.trim().is_empty()
        {
            for segment in std::env::split_paths(&env_dir) {
                if !segment.as_os_str().is_empty() {
                    roots.push(segment);
                }
            }
        }
        if let Some(home) = user_home_dir() {
            roots.push(home.join(".omp").join("agent").join("skills"));
            roots.push(home.join(".agents").join("skills"));
        }
        roots.push(workspace_root.join(".agents").join("skills"));
        roots.push(workspace_root.join(".omp").join("skills"));

        for root in roots {
            reg.scan_root(&root);
        }
        reg
    }

    fn insert_builtin_configure(&mut self) {
        self.skills.insert(
            BUILTIN_CONFIGURE_SKILL_NAME.to_string(),
            SkillDocument {
                meta: SkillIndexEntry {
                    name: BUILTIN_CONFIGURE_SKILL_NAME.to_string(),
                    description:
                        "Configure omp-rs project rules, .ompignore, LSP, and MCP integrations"
                            .to_string(),
                    source_path: None,
                    builtin: true,
                },
                body: BUILTIN_CONFIGURE_SKILL_BODY.to_string(),
            },
        );
    }

    fn scan_root(&mut self, dir: &Path) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for entry_path in paths {
            let skill_file = entry_path.join("SKILL.md");
            if skill_file.is_file()
                && let Ok(doc) = parse_skill_file(&skill_file)
            {
                self.skills.insert(doc.meta.name.clone(), doc);
            }
        }
    }

    pub fn index(&self) -> Vec<SkillIndexEntry> {
        self.skills.values().map(|d| d.meta.clone()).collect()
    }

    pub fn get(&self, name: &str) -> Option<&SkillDocument> {
        self.skills.get(name)
    }

    /// Selects up to `limit` relevant skills based on prompt keywords and touched paths.
    pub fn match_relevant(
        &self,
        prompt: &str,
        touched_paths: &[String],
        limit: usize,
    ) -> Vec<&SkillDocument> {
        if limit == 0 {
            return Vec::new();
        }
        let haystack = format!("{} {}", prompt, touched_paths.join(" ")).to_ascii_lowercase();
        let mut scored: Vec<(usize, &SkillDocument)> = self
            .skills
            .values()
            .filter_map(|doc| {
                let mut score = 0usize;
                let name_lower = doc.meta.name.to_ascii_lowercase();
                if haystack.contains(&name_lower) {
                    score += 10;
                }
                for token in doc.meta.description.split(|c: char| !c.is_alphanumeric()) {
                    if token.len() >= 4 && haystack.contains(&token.to_ascii_lowercase()) {
                        score += 1;
                    }
                }
                (score > 0).then_some((score, doc))
            })
            .collect();
        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.meta.name.cmp(&b.1.meta.name))
        });
        scored.into_iter().take(limit).map(|(_, d)| d).collect()
    }
}

/// Parses YAML frontmatter (`--- ... ---`) and markdown body from a `SKILL.md` file.
pub fn parse_skill_file(path: &Path) -> Result<SkillDocument> {
    let raw = fs::read_to_string(path)?;
    let (front, body) = split_frontmatter(&raw).ok_or_else(|| OmpError::InvalidArgs {
        tool: "skills".to_string(),
        message: format!("SKILL.md missing YAML frontmatter: {}", path.display()),
    })?;

    let mut name: Option<String> = None;
    let mut description: Option<String> = None;
    for line in front.lines() {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim().trim_matches('"').trim_matches('\'');
            match key {
                "name" if !val.is_empty() => name = Some(val.to_string()),
                "description" if !val.is_empty() => description = Some(val.to_string()),
                _ => {}
            }
        }
    }

    let fallback_name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("unnamed-skill")
        .to_string();

    Ok(SkillDocument {
        meta: SkillIndexEntry {
            name: name.unwrap_or(fallback_name),
            description: description.unwrap_or_else(|| "Custom agent skill".to_string()),
            source_path: Some(path.to_path_buf()),
            builtin: false,
        },
        body: truncate_utf8(body.trim(), MAX_SKILL_BODY_BYTES),
    })
}

/// Collects `AGENTS.md` and `OMP.md` hierarchically from `workspace_root` down to `target_dir`.
pub fn load_project_context_hierarchy(
    workspace_root: &Path,
    target_dir: &Path,
) -> Vec<ProjectContextSlice> {
    let mut dirs = Vec::new();
    for anc in target_dir.ancestors() {
        if anc.starts_with(workspace_root) {
            dirs.push(anc.to_path_buf());
        }
        if anc == workspace_root {
            break;
        }
    }
    dirs.reverse();

    let mut out = Vec::new();
    for dir in dirs {
        for filename in ["AGENTS.md", "OMP.md"] {
            let candidate = dir.join(filename);
            if candidate.is_file()
                && let Ok(text) = fs::read_to_string(&candidate)
                && !text.trim().is_empty()
            {
                let rel = candidate
                    .strip_prefix(workspace_root)
                    .unwrap_or(&candidate)
                    .to_string_lossy()
                    .replace('\\', "/");
                out.push(ProjectContextSlice {
                    relative_path: rel,
                    content: truncate_utf8(text.trim(), MAX_PROJECT_DOC_BYTES),
                });
            }
        }
    }
    out
}

fn split_frontmatter(raw: &str) -> Option<(&str, &str)> {
    let rest = raw
        .strip_prefix("---\n")
        .or_else(|| raw.strip_prefix("---\r\n"))?;
    let end_idx = rest.find("\n---").or_else(|| rest.find("\r\n---"))?;
    let front = &rest[..end_idx];
    let after = &rest[end_idx..];
    let body_start = after.find('\n').map_or(after.len(), |i| i + 1);
    Some((front, after.get(body_start..).unwrap_or("")))
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n...[truncated]", &s[..end])
}

fn user_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skill_discovery_prefers_workspace_omp_skills_and_matches_relevancy() {
        let temp = tempfile::tempdir().expect("tempdir");
        let agent_skill = temp.path().join(".agents/skills/rust-perf");
        let omp_skill = temp.path().join(".omp/skills/rust-perf");
        fs::create_dir_all(&agent_skill).expect("mkdir .agents");
        fs::create_dir_all(&omp_skill).expect("mkdir .omp");

        fs::write(
            agent_skill.join("SKILL.md"),
            "---\nname: rust-perf\ndescription: older shared version\n---\nOld body\n",
        )
        .expect("write agent skill");
        fs::write(
            omp_skill.join("SKILL.md"),
            "---\nname: rust-perf\ndescription: Profile Rust hot paths and allocations\n---\nUse cargo flamegraph and Criterion benchmarks.\n",
        )
        .expect("write omp skill");

        let reg = SkillRegistry::discover(temp.path());
        assert!(reg.get(BUILTIN_CONFIGURE_SKILL_NAME).is_some());
        let doc = reg.get("rust-perf").expect("rust-perf skill");
        assert!(doc.body.contains("Criterion"));

        let matched = reg.match_relevant("Optimize Rust allocations in search", &[], 2);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].meta.name, "rust-perf");
    }

    #[test]
    fn project_context_hierarchy_loads_from_root_to_subdir() {
        let temp = tempfile::tempdir().expect("tempdir");
        let sub = temp.path().join("crates/api");
        fs::create_dir_all(&sub).expect("mkdir");
        fs::write(temp.path().join("AGENTS.md"), "Root agent rule").expect("root agents");
        fs::write(sub.join("OMP.md"), "Subdir OMP rule").expect("sub omp");

        let slices = load_project_context_hierarchy(temp.path(), &sub);
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[0].relative_path, "AGENTS.md");
        assert_eq!(slices[1].relative_path, "crates/api/OMP.md");
    }
}
