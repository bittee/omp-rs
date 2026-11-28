use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use grep_matcher::LineTerminator;
use grep_regex::{RegexMatcher, RegexMatcherBuilder};
use grep_searcher::{BinaryDetection, Searcher, SearcherBuilder, Sink, SinkMatch};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::language::{normalize_rel_path, walk_workspace_files};

const DEFAULT_MAX_FILE_SIZE: u64 = 16 * 1024 * 1024;
const RAYON_BATCH_SIZE: usize = 64;

/// Case-matching behavior for regex and literal grep searches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaseSensitivity {
    Sensitive,
    Insensitive,
    #[default]
    Smart,
}

/// Pattern interpretation mode for `grep_search`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatternKind {
    #[default]
    Regex,
    FixedStrings,
}

/// Configuration for parallel, ignore-aware, memory-mapped grep search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchOptions {
    pub root: PathBuf,
    pub pattern: String,
    pub globs: Vec<String>,
    pub max_results: Option<usize>,
    pub case_sensitivity: CaseSensitivity,
    pub pattern_kind: PatternKind,
    pub respect_gitignore: bool,
    pub include_hidden: bool,
    pub max_file_size: Option<u64>,
    pub use_mmap: bool,
}

impl SearchOptions {
    /// Construct default search options for a root path and regex pattern.
    pub fn new(root: impl Into<PathBuf>, pattern: impl Into<String>) -> Self {
        Self {
            root: root.into(),
            pattern: pattern.into(),
            globs: Vec::new(),
            max_results: Some(200),
            case_sensitivity: CaseSensitivity::Smart,
            pattern_kind: PatternKind::Regex,
            respect_gitignore: true,
            include_hidden: false,
            max_file_size: Some(DEFAULT_MAX_FILE_SIZE),
            use_mmap: true,
        }
    }
}

/// Single grep hit formatted with canonical 3-char Blake3 line hash (`omp_core::tool::line_hash3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrepHit {
    pub path: PathBuf,
    pub line_number: usize,
    pub hash3: String,
    pub text: String,
    pub used_mmap: bool,
}

impl GrepHit {
    /// Format as compact `path:line:hash3|text` anchor output.
    pub fn format_compact(&self) -> String {
        format!(
            "{}:{}:{}|{}",
            normalize_rel_path(&self.path),
            self.line_number,
            self.hash3,
            self.text
        )
    }
}

/// Aggregated search report with hits and scan telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GrepReport {
    pub hits: Vec<GrepHit>,
    pub files_scanned: usize,
    pub mmap_files: usize,
    pub truncated: bool,
}

impl GrepReport {
    /// Render all hits as newline-delimited `path:line:hash3|text` lines.
    pub fn format_compact(&self) -> String {
        self.hits
            .iter()
            .map(GrepHit::format_compact)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

struct CompactSink<'a> {
    display_path: &'a Path,
    hits: Vec<GrepHit>,
    max_matches: Option<usize>,
    used_mmap: bool,
}

impl Sink for CompactSink<'_> {
    type Error = io::Error;

    fn matched(&mut self, _searcher: &Searcher, mat: &SinkMatch<'_>) -> Result<bool, Self::Error> {
        let line_number = usize::try_from(mat.line_number().unwrap_or(1)).unwrap_or(usize::MAX);
        let raw = String::from_utf8_lossy(mat.bytes());
        let text = raw.trim_end_matches(['\r', '\n']).to_string();
        let hash3 = omp_core::tool::line_hash3(&text);

        self.hits.push(GrepHit {
            path: self.display_path.to_path_buf(),
            line_number,
            hash3,
            text,
            used_mmap: self.used_mmap,
        });

        if let Some(limit) = self.max_matches
            && self.hits.len() >= limit
        {
            return Ok(false);
        }
        Ok(true)
    }
}

#[allow(unsafe_code)]
fn try_mmap_readonly(file: &File) -> io::Result<memmap2::Mmap> {
    // SAFETY: The file is opened read-only and searched synchronously within this scope.
    // Callers fall back to `Searcher::search_file` if mapping fails or cannot be used.
    unsafe { memmap2::Mmap::map(file) }
}

fn build_matcher(opts: &SearchOptions) -> Result<RegexMatcher> {
    let mut builder = RegexMatcherBuilder::new();
    match opts.case_sensitivity {
        CaseSensitivity::Sensitive => {
            builder.case_insensitive(false).case_smart(false);
        }
        CaseSensitivity::Insensitive => {
            builder.case_insensitive(true).case_smart(false);
        }
        CaseSensitivity::Smart => {
            builder.case_insensitive(false).case_smart(true);
        }
    }
    builder
        .fixed_strings(opts.pattern_kind == PatternKind::FixedStrings)
        .crlf(true);

    builder
        .build(&opts.pattern)
        .with_context(|| format!("invalid search regex/pattern '{}'", opts.pattern))
}

fn build_searcher() -> Searcher {
    SearcherBuilder::new()
        .line_number(true)
        .line_terminator(LineTerminator::crlf())
        .binary_detection(BinaryDetection::quit(b'\x00'))
        .build()
}

/// Search a single file using `memmap2` + `grep_searcher::Searcher::search_slice`,
/// falling back to `Searcher::search_file` when mmap is disabled or unavailable.
pub fn search_file_mmap(
    full_path: &Path,
    display_path: &Path,
    matcher: &RegexMatcher,
    max_matches: Option<usize>,
    use_mmap: bool,
) -> Result<(Vec<GrepHit>, bool)> {
    let file =
        File::open(full_path).with_context(|| format!("failed to open {}", full_path.display()))?;
    let len = file.metadata().map_or(0, |m| m.len());
    if len == 0 {
        return Ok((Vec::new(), false));
    }

    let mut searcher = build_searcher();

    if use_mmap && let Ok(mmap) = try_mmap_readonly(&file) {
        let mut sink = CompactSink {
            display_path,
            hits: Vec::new(),
            max_matches,
            used_mmap: true,
        };
        searcher
            .search_slice(matcher, &mmap[..], &mut sink)
            .with_context(|| format!("mmap search failed on {}", full_path.display()))?;
        return Ok((sink.hits, true));
    }

    let mut sink = CompactSink {
        display_path,
        hits: Vec::new(),
        max_matches,
        used_mmap: false,
    };
    searcher
        .search_file(matcher, &file, &mut sink)
        .with_context(|| format!("stream search failed on {}", full_path.display()))?;
    Ok((sink.hits, false))
}

/// Run an ignore-aware, parallel, memory-mapped regex/literal search under `opts.root`.
pub fn grep_search(opts: &SearchOptions) -> Result<GrepReport> {
    if opts.max_results == Some(0) {
        return Ok(GrepReport::default());
    }

    let matcher = build_matcher(opts)?;
    let files = walk_workspace_files(
        &opts.root,
        &opts.globs,
        opts.respect_gitignore,
        opts.include_hidden,
        opts.max_file_size,
    )?;

    let per_file_cap = opts.max_results.map(|limit| limit.saturating_add(1));
    let mut report = GrepReport::default();

    for chunk in files.chunks(RAYON_BATCH_SIZE) {
        let batch_results: Vec<Result<(Vec<GrepHit>, bool)>> = chunk
            .par_iter()
            .map(|(full_path, display_path)| {
                search_file_mmap(
                    full_path,
                    display_path,
                    &matcher,
                    per_file_cap,
                    opts.use_mmap,
                )
            })
            .collect();

        for item in batch_results {
            let (file_hits, used_mmap) = item?;
            report.files_scanned += 1;
            if used_mmap {
                report.mmap_files += 1;
            }
            report.hits.extend(file_hits);
        }

        if let Some(limit) = opts.max_results
            && report.hits.len() > limit
        {
            report.hits.truncate(limit);
            report.truncated = true;
            break;
        }
    }

    if let Some(limit) = opts.max_results
        && report.hits.len() > limit
    {
        report.hits.truncate(limit);
        report.truncated = true;
    }

    Ok(report)
}

/// Convenience helper returning compact `path:line:hash3|text` hit strings.
pub fn grep_compact(
    root: impl AsRef<Path>,
    pattern: &str,
    max_results: Option<usize>,
) -> Result<Vec<String>> {
    let mut opts = SearchOptions::new(root.as_ref(), pattern);
    opts.max_results = max_results;
    let report = grep_search(&opts)?;
    Ok(report.hits.iter().map(GrepHit::format_compact).collect())
}

/// Find files matching ignore-aware glob patterns (supporting positive and `!exclude` globs).
pub fn glob_files(
    root: impl AsRef<Path>,
    globs: &[String],
    respect_gitignore: bool,
    max_results: Option<usize>,
) -> Result<Vec<PathBuf>> {
    let files = walk_workspace_files(root.as_ref(), globs, respect_gitignore, false, None)?;
    let iter = files.into_iter().map(|(_, disp)| disp);
    Ok(match max_results {
        Some(limit) => iter.take(limit).collect(),
        None => iter.collect(),
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn mmap_grep_formats_hashline_and_respects_gitignore() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("ignored_dir")).unwrap();
        fs::write(root.join(".gitignore"), "ignored_dir/\n*.log\n").unwrap();
        fs::write(
            root.join("src/auth.rs"),
            "pub fn verify_token(tok: &str) -> bool {\n    tok.starts_with(\"omp_\")\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("ignored_dir/secret.rs"),
            "pub fn verify_token() {}\n",
        )
        .unwrap();
        fs::write(root.join("debug.log"), "verify_token\n").unwrap();

        let opts = SearchOptions::new(root, "verify_token");
        let report = grep_search(&opts).unwrap();

        assert_eq!(report.hits.len(), 1);
        assert!(report.mmap_files >= 1);
        let hit = &report.hits[0];
        assert_eq!(normalize_rel_path(&hit.path), "src/auth.rs");
        assert_eq!(hit.line_number, 1);
        assert!(hit.used_mmap);
        assert_eq!(
            hit.hash3,
            omp_core::tool::line_hash3("pub fn verify_token(tok: &str) -> bool {")
        );
        assert_eq!(
            hit.format_compact(),
            format!(
                "src/auth.rs:1:{}|pub fn verify_token(tok: &str) -> bool {{",
                hit.hash3
            )
        );
    }

    #[test]
    fn grep_supports_glob_filtering_crlf_and_max_results_truncation() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("crates/a")).unwrap();
        fs::create_dir_all(root.join("crates/b")).unwrap();
        fs::write(
            root.join("crates/a/one.rs"),
            "fn needle_one() {}\r\nfn needle_two() {}\r\n",
        )
        .unwrap();
        fs::write(root.join("crates/b/two.py"), "def needle_py():\n    pass\n").unwrap();

        let mut opts = SearchOptions::new(root, r"needle_one\(\) \{\}$");
        opts.globs = vec!["*.rs".to_string()];
        opts.max_results = Some(1);

        let report = grep_search(&opts).unwrap();
        assert_eq!(report.hits.len(), 1);
        assert!(!report.truncated);
        assert_eq!(normalize_rel_path(&report.hits[0].path), "crates/a/one.rs");
        assert_eq!(
            report.hits[0].hash3,
            omp_core::tool::line_hash3("fn needle_one() {}")
        );

        let mut opts_trunc = SearchOptions::new(root, "needle_");
        opts_trunc.globs = vec!["*.rs".to_string()];
        opts_trunc.max_results = Some(1);
        let trunc_report = grep_search(&opts_trunc).unwrap();
        assert_eq!(trunc_report.hits.len(), 1);
        assert!(trunc_report.truncated);

        opts_trunc.use_mmap = false;
        let non_mmap = grep_search(&opts_trunc).unwrap();
        assert_eq!(non_mmap.hits.len(), 1);
        assert_eq!(non_mmap.mmap_files, 0);
        assert!(!non_mmap.hits[0].used_mmap);

        let py_files = glob_files(root, &["*.py".to_string()], true, None).unwrap();
        assert_eq!(py_files.len(), 1);
        assert_eq!(normalize_rel_path(&py_files[0]), "crates/b/two.py");
    }

    #[test]
    fn grep_skips_binary_files_and_supports_single_file_root() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(root.join("bin.dat"), b"\x00\x01needle_bytes\x00").unwrap();
        let single = root.join("hello.rs");
        fs::write(&single, "fn needle_here() {}\n").unwrap();

        let compact = grep_compact(root, "needle_", Some(10)).unwrap();
        assert_eq!(compact.len(), 1);
        assert!(compact[0].starts_with("hello.rs:1:"));

        let single_hits = grep_compact(&single, "needle_here", None).unwrap();
        assert_eq!(single_hits.len(), 1);
        assert!(single_hits[0].starts_with("hello.rs:1:"));
    }

    #[test]
    fn ompignore_excludes_tracked_files_from_grep_and_glob() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::write(root.join(".ompignore"), "ignored_fixture.rs\ngenerated/\n").unwrap();
        fs::create_dir_all(root.join("generated")).unwrap();
        fs::write(root.join("kept.rs"), "fn needle_ompignore() {}\n").unwrap();
        fs::write(
            root.join("ignored_fixture.rs"),
            "fn needle_ompignore() {}\n",
        )
        .unwrap();
        fs::write(root.join("generated/gen.rs"), "fn needle_ompignore() {}\n").unwrap();

        let hits = grep_compact(root, "needle_ompignore", Some(10)).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].starts_with("kept.rs:1:"));

        let files = glob_files(root, &["*.rs".to_string()], true, None).unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(normalize_rel_path(&files[0]), "kept.rs");
    }
}
