use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tree_sitter::Node;

use crate::language::{SourceLanguage, normalize_rel_path};
use crate::repo_map::{RepoMap, RepoMapConfig, build_repo_map};

/// Inclusive 1-based line range `[start_line, end_line]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineRange {
    pub start_line: usize,
    pub end_line: usize,
}

impl LineRange {
    /// Construct an inclusive 1-based line range, normalizing reversed bounds.
    pub fn new(start_line: usize, end_line: usize) -> Self {
        let s = start_line.max(1);
        let e = end_line.max(s);
        Self {
            start_line: s,
            end_line: e,
        }
    }

    /// True if two inclusive line ranges share at least one line.
    pub const fn overlaps(self, other: Self) -> bool {
        self.start_line <= other.end_line && other.start_line <= self.end_line
    }
}

/// Output of AST-aware context folding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldedFile {
    pub content: String,
    pub original_lines: usize,
    pub folded_lines: usize,
    pub elided_bodies: usize,
    pub preserved_bodies: usize,
}

impl FoldedFile {
    /// Ratio of folded lines to original lines (smaller = more compact).
    pub fn compression_ratio(&self) -> f64 {
        if self.original_lines == 0 {
            1.0
        } else {
            (self.folded_lines as f64) / (self.original_lines as f64)
        }
    }
}

impl std::fmt::Display for FoldedFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.content)
    }
}

#[derive(Debug, Clone, Copy)]
struct BodyReplacement {
    start_byte: usize,
    end_byte: usize,
    elided_lines: usize,
}

/// Fold untouched function/method bodies into compact elision markers while preserving
/// all type/function signatures and any body overlapping `edited_ranges`.
pub fn fold_file_to_signatures(
    source: &str,
    lang: SourceLanguage,
    edited_ranges: &[LineRange],
) -> FoldedFile {
    let original_lines = count_lines(source);
    let Some(tree) = lang.parse(source) else {
        return FoldedFile {
            content: source.to_string(),
            original_lines,
            folded_lines: original_lines,
            elided_bodies: 0,
            preserved_bodies: 0,
        };
    };

    let mut replacements = Vec::new();
    let mut preserved_bodies = 0usize;
    collect_foldable_bodies(
        tree.root_node(),
        lang,
        edited_ranges,
        &mut replacements,
        &mut preserved_bodies,
    );

    if replacements.is_empty() {
        return FoldedFile {
            content: source.to_string(),
            original_lines,
            folded_lines: original_lines,
            elided_bodies: 0,
            preserved_bodies,
        };
    }

    // Apply back-to-front so earlier byte offsets stay valid.
    replacements.sort_by_key(|b| std::cmp::Reverse(b.start_byte));
    let mut folded = source.to_string();
    for rep in &replacements {
        if rep.end_byte <= folded.len() && rep.start_byte <= rep.end_byte {
            let marker = match lang {
                SourceLanguage::Python => {
                    format!("...  # {} lines elided", rep.elided_lines)
                }
                SourceLanguage::Rust | SourceLanguage::TypeScript | SourceLanguage::Tsx => {
                    format!("{{ /* ... {} lines elided */ }}", rep.elided_lines)
                }
            };
            folded.replace_range(rep.start_byte..rep.end_byte, &marker);
        }
    }

    let folded_lines = count_lines(&folded);
    FoldedFile {
        content: folded,
        original_lines,
        folded_lines,
        elided_bodies: replacements.len(),
        preserved_bodies,
    }
}

/// Convenience wrapper reading a file from disk and folding untouched function bodies.
pub fn fold_path_to_signatures(path: &Path, edited_ranges: &[LineRange]) -> Result<FoldedFile> {
    let source =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    let Some(lang) = SourceLanguage::from_path(path) else {
        let lines = count_lines(&source);
        return Ok(FoldedFile {
            content: source,
            original_lines: lines,
            folded_lines: lines,
            elided_bodies: 0,
            preserved_bodies: 0,
        });
    };
    Ok(fold_file_to_signatures(&source, lang, edited_ranges))
}

fn collect_foldable_bodies(
    node: Node<'_>,
    lang: SourceLanguage,
    edited_ranges: &[LineRange],
    replacements: &mut Vec<BodyReplacement>,
    preserved_bodies: &mut usize,
) {
    if let Some(body) = foldable_body_node(node, lang) {
        let start_row = body.start_position().row;
        let end_row = body.end_position().row;
        let body_range = LineRange::new(start_row + 1, end_row + 1);
        let touches_edit = edited_ranges.iter().any(|r| body_range.overlaps(*r));

        let worth_eliding = match lang {
            SourceLanguage::Python => end_row > start_row,
            SourceLanguage::Rust | SourceLanguage::TypeScript | SourceLanguage::Tsx => {
                end_row > start_row + 1
            }
        };

        if !touches_edit && worth_eliding {
            let elided_lines = match lang {
                SourceLanguage::Python => (end_row - start_row) + 1,
                _ => (end_row - start_row).saturating_sub(1).max(1),
            };
            replacements.push(BodyReplacement {
                start_byte: body.start_byte(),
                end_byte: body.end_byte(),
                elided_lines,
            });
            return;
        }

        if touches_edit {
            *preserved_bodies += 1;
        }
    }

    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_foldable_bodies(child, lang, edited_ranges, replacements, preserved_bodies);
    }
}

fn foldable_body_node(node: Node<'_>, lang: SourceLanguage) -> Option<Node<'_>> {
    let is_fn = match lang {
        SourceLanguage::Rust => node.kind() == "function_item",
        SourceLanguage::Python => node.kind() == "function_definition",
        SourceLanguage::TypeScript | SourceLanguage::Tsx => matches!(
            node.kind(),
            "function_declaration"
                | "generator_function_declaration"
                | "method_definition"
                | "arrow_function"
        ),
    };
    if !is_fn {
        return None;
    }
    let body = node.child_by_field_name("body")?;
    if matches!(lang, SourceLanguage::TypeScript | SourceLanguage::Tsx)
        && body.kind() != "statement_block"
    {
        return None;
    }
    Some(body)
}

fn count_lines(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.lines().count()
    }
}

/// Dependency-impact lookup result for targeted test selection after file edits.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImpactAnalysis {
    pub seed_files: Vec<PathBuf>,
    pub direct_dependents: Vec<PathBuf>,
    pub transitive_dependents: Vec<PathBuf>,
    pub impacted_tests: Vec<PathBuf>,
    pub all_impacted: Vec<PathBuf>,
}

/// Traverse reverse dependency edges in `repo_map` from `changed_files` to find all
/// directly and transitively impacted files and targeted test files.
pub fn impacted_files(repo_map: &RepoMap, changed_files: &[PathBuf]) -> ImpactAnalysis {
    let mut path_to_idx = HashMap::new();
    for (idx, file) in repo_map.files.iter().enumerate() {
        path_to_idx.insert(normalize_rel_path(&file.path), idx);
    }

    let mut seeds = Vec::new();
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();

    for raw in changed_files {
        let norm = normalize_rel_path(raw);
        let matched = path_to_idx.get(&norm).copied().or_else(|| {
            path_to_idx
                .iter()
                .find(|(k, _)| norm.ends_with(k.as_str()))
                .map(|(_, &idx)| idx)
        });
        if let Some(idx) = matched
            && visited.insert(idx)
        {
            seeds.push(idx);
            queue.push_back((idx, 0usize));
        }
    }

    let mut direct = BTreeSet::new();
    let mut transitive = Vec::new();

    while let Some((curr_idx, depth)) = queue.pop_front() {
        for dep_path in &repo_map.files[curr_idx].dependents {
            let norm = normalize_rel_path(dep_path);
            let Some(&dep_idx) = path_to_idx.get(&norm) else {
                continue;
            };
            if depth == 0 && !seeds.contains(&dep_idx) {
                direct.insert(dep_idx);
            }
            if visited.insert(dep_idx) {
                transitive.push(dep_idx);
                queue.push_back((dep_idx, depth + 1));
            }
        }
    }

    let mut all_indices = seeds.clone();
    all_indices.extend(transitive.iter().copied());

    let mut impacted_tests = Vec::new();
    let mut seen_tests = HashSet::new();
    for &idx in &all_indices {
        let file = &repo_map.files[idx];
        if (file.has_tests || SourceLanguage::is_test_path(&file.path)) && seen_tests.insert(idx) {
            impacted_tests.push(file.path.clone());
        }
    }

    ImpactAnalysis {
        seed_files: seeds
            .iter()
            .map(|&i| repo_map.files[i].path.clone())
            .collect(),
        direct_dependents: direct
            .iter()
            .map(|&i| repo_map.files[i].path.clone())
            .collect(),
        transitive_dependents: transitive
            .iter()
            .map(|&i| repo_map.files[i].path.clone())
            .collect(),
        impacted_tests,
        all_impacted: all_indices
            .iter()
            .map(|&i| repo_map.files[i].path.clone())
            .collect(),
    }
}

/// Build a `RepoMap` for `root` and compute `impacted_files` for `changed_files`.
pub fn impacted_files_in_dir(root: &Path, changed_files: &[PathBuf]) -> Result<ImpactAnalysis> {
    let cfg = RepoMapConfig::new(root, 4096);
    let map = build_repo_map(&cfg)?;
    Ok(impacted_files(&map, changed_files))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repo_map::build_repo_map_from_sources;

    #[test]
    fn fold_preserves_edited_body_and_types_while_eliding_untouched_rust() {
        let src = "\
pub struct Config {
    pub timeout_ms: u64,
}

pub fn untouched_alpha(x: i32) -> i32 {
    let a = x + 1;
    let b = a * 2;
    b
}

pub fn edited_beta(cfg: &Config) -> u64 {
    let base = cfg.timeout_ms;
    let adjusted = base + 500;
    adjusted
}

pub fn untouched_gamma() -> &'static str {
    let s = \"ok\";
    s
}
";
        let folded = fold_file_to_signatures(src, SourceLanguage::Rust, &[LineRange::new(13, 13)]);

        assert_eq!(folded.elided_bodies, 2);
        assert_eq!(folded.preserved_bodies, 1);
        assert!(folded.folded_lines < folded.original_lines);
        assert!(folded.content.contains("pub struct Config"));
        assert!(
            folded
                .content
                .contains("pub fn untouched_alpha(x: i32) -> i32 { /* ... 3 lines elided */ }")
        );
        assert!(folded.content.contains("let adjusted = base + 500;"));
        assert!(
            folded
                .content
                .contains("pub fn untouched_gamma() -> &'static str { /* ... 2 lines elided */ }")
        );
    }

    #[test]
    fn fold_preserves_edited_python_and_ts_methods() {
        let py = "\
class Runner:
    def untouched(self, x: int) -> int:
        a = x + 1
        b = a * 2
        return b

    def edited(self, x: int) -> int:
        val = x * 10
        return val
";
        let folded_py =
            fold_file_to_signatures(py, SourceLanguage::Python, &[LineRange::new(8, 8)]);
        assert_eq!(folded_py.elided_bodies, 1);
        assert_eq!(folded_py.preserved_bodies, 1);
        assert!(
            folded_py
                .content
                .contains("def untouched(self, x: int) -> int:")
        );
        assert!(folded_py.content.contains("...  # 3 lines elided"));
        assert!(folded_py.content.contains("val = x * 10"));

        let ts = "\
export interface Opts { retries: number; }
export function keepMe(o: Opts): number {
  const r = o.retries + 1;
  return r;
}
export function foldMe(o: Opts): number {
  const a = o.retries;
  const b = a * 2;
  return b;
}
";
        let folded_ts =
            fold_file_to_signatures(ts, SourceLanguage::TypeScript, &[LineRange::new(3, 3)]);
        assert_eq!(folded_ts.elided_bodies, 1);
        assert!(folded_ts.content.contains("export interface Opts"));
        assert!(folded_ts.content.contains("const r = o.retries + 1;"));
        assert!(
            folded_ts
                .content
                .contains("export function foldMe(o: Opts): number { /* ... 3 lines elided */ }")
        );
    }

    #[test]
    fn impacted_files_traces_transitive_dependents_and_tests() {
        let sources = vec![
            (
                Path::new("src/db.rs"),
                "pub struct Db {}\npub fn connect() -> Db { Db {} }\n",
            ),
            (
                Path::new("src/auth.rs"),
                "use crate::db::Db;\npub fn verify(_d: &Db) -> bool { true }\n",
            ),
            (
                Path::new("src/unrelated.rs"),
                "pub fn ping() -> &'static str { \"pong\" }\n",
            ),
            (
                Path::new("tests/auth_test.rs"),
                "use crate::auth::verify;\n#[test]\nfn test_auth() {}\n",
            ),
            (
                Path::new("tests/ping_test.rs"),
                "use crate::unrelated::ping;\n#[test]\nfn test_ping() {}\n",
            ),
        ];
        let map = build_repo_map_from_sources(sources, &RepoMapConfig::new(".", 2000));
        let impact = impacted_files(&map, &[PathBuf::from("src/db.rs")]);

        let direct_strs: Vec<String> = impact
            .direct_dependents
            .iter()
            .map(|p| normalize_rel_path(p))
            .collect();
        let test_strs: Vec<String> = impact
            .impacted_tests
            .iter()
            .map(|p| normalize_rel_path(p))
            .collect();
        let all_strs: Vec<String> = impact
            .all_impacted
            .iter()
            .map(|p| normalize_rel_path(p))
            .collect();

        assert_eq!(direct_strs, vec!["src/auth.rs"]);
        assert_eq!(test_strs, vec!["tests/auth_test.rs"]);
        assert!(all_strs.contains(&"src/db.rs".to_string()));
        assert!(all_strs.contains(&"src/auth.rs".to_string()));
        assert!(all_strs.contains(&"tests/auth_test.rs".to_string()));
        assert!(!all_strs.contains(&"src/unrelated.rs".to_string()));
        assert!(!test_strs.contains(&"tests/ping_test.rs".to_string()));
    }
}
