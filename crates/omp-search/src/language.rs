use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ignore::WalkBuilder;
use ignore::overrides::OverrideBuilder;
use serde::{Deserialize, Serialize};
use tree_sitter::{Language, Parser, Tree};

/// Supported source languages for `tree-sitter` AST symbol extraction and folding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceLanguage {
    Rust,
    Python,
    TypeScript,
    Tsx,
}

impl SourceLanguage {
    /// Detect source language from a file extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "py" | "pyi" => Some(Self::Python),
            "ts" | "mts" | "cts" | "js" | "mjs" | "cjs" => Some(Self::TypeScript),
            "tsx" | "jsx" => Some(Self::Tsx),
            _ => None,
        }
    }

    /// Return the underlying `tree-sitter` grammar language.
    pub fn tree_sitter_language(self) -> Language {
        match self {
            Self::Rust => tree_sitter_rust::LANGUAGE.into(),
            Self::Python => tree_sitter_python::LANGUAGE.into(),
            Self::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Self::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
        }
    }

    /// Parse source text with the language's `tree-sitter` parser.
    pub fn parse(self, source: &str) -> Option<Tree> {
        let mut parser = Parser::new();
        parser.set_language(&self.tree_sitter_language()).ok()?;
        parser.parse(source, None)
    }

    /// Returns true if the path matches common test-file naming or directory conventions.
    pub fn is_test_path(path: &Path) -> bool {
        let norm = normalize_rel_path(path).to_ascii_lowercase();
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();

        norm.starts_with("tests/")
            || norm.contains("/tests/")
            || norm.contains("/__tests__/")
            || norm.starts_with("__tests__/")
            || file_name.ends_with("_test.rs")
            || file_name == "tests.rs"
            || file_name.starts_with("test_")
                && Path::new(&file_name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
            || file_name.ends_with("_test.py")
            || file_name.ends_with(".test.ts")
            || file_name.ends_with(".test.tsx")
            || file_name.ends_with(".spec.ts")
            || file_name.ends_with(".spec.tsx")
            || file_name.ends_with(".test.js")
            || file_name.ends_with(".spec.js")
    }
}

/// Normalize a relative path to forward-slash form without leading `./`.
pub(crate) fn normalize_rel_path(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    raw.strip_prefix("./").unwrap_or(&raw).to_string()
}

/// Compute a clean relative display path for `entry_path` against `root`.
pub(crate) fn display_path_for(root: &Path, entry_path: &Path) -> PathBuf {
    if root.is_file() {
        return root
            .file_name()
            .map_or_else(|| entry_path.to_path_buf(), PathBuf::from);
    }
    entry_path
        .strip_prefix(root)
        .unwrap_or(entry_path)
        .to_path_buf()
}

/// Walk `root` using `ignore::WalkBuilder`, returning sorted `(full_path, display_path)` pairs.
pub(crate) fn walk_workspace_files(
    root: &Path,
    globs: &[String],
    respect_gitignore: bool,
    include_hidden: bool,
    max_file_size: Option<u64>,
) -> Result<Vec<(PathBuf, PathBuf)>> {
    if !root.exists() {
        anyhow::bail!("search path does not exist: {}", root.display());
    }

    if root.is_file() {
        let disp = display_path_for(root, root);
        return Ok(vec![(root.to_path_buf(), disp)]);
    }

    let mut walk = WalkBuilder::new(root);
    let has_git_ancestor = root.ancestors().any(|a| a.join(".git").exists());

    walk.hidden(!include_hidden)
        .ignore(respect_gitignore)
        .git_ignore(respect_gitignore)
        .git_global(respect_gitignore && has_git_ancestor)
        .git_exclude(respect_gitignore)
        .require_git(has_git_ancestor)
        .parents(has_git_ancestor)
        .max_filesize(max_file_size);

    if respect_gitignore {
        walk.add_custom_ignore_filename(".ompignore");
    }

    let (glob_override, has_positive_globs) = if globs.is_empty() {
        (None, false)
    } else {
        let mut overrides = OverrideBuilder::new(root);
        let mut positive = false;
        for glob in globs {
            if !glob.trim_start().starts_with('!') {
                positive = true;
            }
            overrides
                .add(glob)
                .with_context(|| format!("invalid glob override '{glob}'"))?;
        }
        (Some(overrides.build()?), positive)
    };

    let mut files = Vec::new();
    for entry in walk.build() {
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                // Ignore transient permission/dangling-symlink walk errors while keeping valid entries.
                let _ = err;
                continue;
            }
        };
        let Some(ft) = entry.file_type() else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let full = entry.into_path();
        if let Some(matcher) = &glob_override {
            let matched = matcher.matched(&full, false);
            if has_positive_globs {
                if !matched.is_whitelist() {
                    continue;
                }
            } else if matched.is_ignore() {
                continue;
            }
        }
        let disp = display_path_for(root, &full);
        files.push((full, disp));
    }

    files.sort_by_key(|a| normalize_rel_path(&a.1));
    Ok(files)
}
