use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;
use thiserror::Error;

use crate::ast_edit::{
    AstEditError, AstLanguage, AstRewrite, rewrite_ast_str, validate_no_new_syntax_errors,
};
use crate::hashline::{
    DelimiterMode, HashEditError, HashEditOp, HashEditOptions, RelocatedAnchor,
    apply_hash_edits_3way, apply_hash_edits_with_options, line_hash3, parse_compact_patch,
    validate_delimiter_delta,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FileEditOp {
    Hashline { ops: Vec<HashEditOp> },
    CompactPatch { patch: String },
    AstRewrite(AstRewrite),
    ReplaceContent { content: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEditRequest {
    pub path: PathBuf,
    pub base_content: Option<String>,
    pub operations: Vec<FileEditOp>,
}

impl FileEditRequest {
    pub fn new(path: impl Into<PathBuf>, operations: Vec<FileEditOp>) -> Self {
        Self {
            path: path.into(),
            base_content: None,
            operations,
        }
    }

    #[must_use]
    pub fn with_base(mut self, base: impl Into<String>) -> Self {
        self.base_content = Some(base.into());
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CommitMode {
    #[default]
    Commit,
    DryRun,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BatchEditOptions {
    pub allow_shift_recovery: bool,
    pub validate_delimiters: bool,
    pub validate_ast: bool,
    pub mode: CommitMode,
    pub diff_context_lines: usize,
}

impl Default for BatchEditOptions {
    fn default() -> Self {
        Self {
            allow_shift_recovery: true,
            validate_delimiters: true,
            validate_ast: true,
            mode: CommitMode::Commit,
            diff_context_lines: 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffLineKind {
    Context,
    Removed,
    Added,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub old_line: Option<usize>,
    pub new_line: Option<usize>,
    pub hash3: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub lines: Vec<DiffLine>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDelta {
    pub path: PathBuf,
    pub existed: bool,
    pub changed: bool,
    pub before: String,
    pub after: String,
    pub lines_added: usize,
    pub lines_removed: usize,
    pub hunks: Vec<DiffHunk>,
    pub unified_diff: String,
    pub relocated_anchors: Vec<RelocatedAnchor>,
    pub ast_rewrites: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchEditReport {
    pub committed: bool,
    pub files: Vec<FileDelta>,
    pub total_files_changed: usize,
    pub total_lines_added: usize,
    pub total_lines_removed: usize,
    pub summary: String,
}

#[derive(Debug, Error)]
pub enum BatchEditError {
    #[error("hashline edit failed for {path}: {source}")]
    Hashline {
        path: PathBuf,
        #[source]
        source: HashEditError,
    },

    #[error("AST validation or rewrite failed for {path}: {source}")]
    Ast {
        path: PathBuf,
        #[source]
        source: AstEditError,
    },

    #[error("I/O error for {path}: {message}")]
    Io { path: PathBuf, message: String },
}

struct StagedFile {
    path: PathBuf,
    existed: bool,
    before: String,
    after: String,
    base: Option<String>,
    relocated_anchors: Vec<RelocatedAnchor>,
    ast_rewrites: usize,
}

/// Atomic multi-file editor combining Hashline v4, balanced delimiter checks,
/// `tree-sitter` syntax gating, `ast-grep-core` rewrites, and write-ready unified diffs.
pub struct EditEngine;

impl EditEngine {
    /// Validate and stage a batch of multi-file edits in memory; commits atomically if `mode` is `Commit`.
    pub fn apply_batch(
        requests: &[FileEditRequest],
        options: &BatchEditOptions,
    ) -> Result<BatchEditReport, BatchEditError> {
        let staged_map = stage_requests(requests, options)?;
        validate_staged_files(&staged_map, options)?;

        let mut files = Vec::with_capacity(staged_map.len());
        let mut total_files_changed = 0usize;
        let mut total_lines_added = 0usize;
        let mut total_lines_removed = 0usize;

        for staged in staged_map.values() {
            let delta = compute_line_delta(
                &staged.path,
                staged.existed,
                &staged.before,
                &staged.after,
                options.diff_context_lines,
                staged.relocated_anchors.clone(),
                staged.ast_rewrites,
            );
            if delta.changed {
                total_files_changed += 1;
                total_lines_added += delta.lines_added;
                total_lines_removed += delta.lines_removed;
            }
            files.push(delta);
        }

        let committed = if options.mode == CommitMode::Commit && total_files_changed > 0 {
            commit_deltas_atomically(&files)?;
            true
        } else {
            false
        };

        let summary = format!(
            "{} {total_files_changed} file(s) (+{total_lines_added} -{total_lines_removed})",
            if committed { "committed" } else { "validated" }
        );

        Ok(BatchEditReport {
            committed,
            files,
            total_files_changed,
            total_lines_added,
            total_lines_removed,
            summary,
        })
    }

    /// Preview and validate a batch of edits without writing anything to disk.
    pub fn preview_batch(requests: &[FileEditRequest]) -> Result<BatchEditReport, BatchEditError> {
        let opts = BatchEditOptions {
            mode: CommitMode::DryRun,
            ..BatchEditOptions::default()
        };
        Self::apply_batch(requests, &opts)
    }
}

fn stage_requests(
    requests: &[FileEditRequest],
    options: &BatchEditOptions,
) -> Result<BTreeMap<PathBuf, StagedFile>, BatchEditError> {
    let mut staged_map: BTreeMap<PathBuf, StagedFile> = BTreeMap::new();
    for req in requests {
        let entry = if let Some(existing) = staged_map.get_mut(&req.path) {
            if existing.base.is_none() {
                existing.base.clone_from(&req.base_content);
            }
            existing
        } else {
            let (existed, before) = match fs::read_to_string(&req.path) {
                Ok(content) => (true, content),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (false, String::new()),
                Err(e) => {
                    return Err(BatchEditError::Io {
                        path: req.path.clone(),
                        message: e.to_string(),
                    });
                }
            };
            staged_map.insert(
                req.path.clone(),
                StagedFile {
                    path: req.path.clone(),
                    existed,
                    before: before.clone(),
                    after: before,
                    base: req.base_content.clone(),
                    relocated_anchors: Vec::new(),
                    ast_rewrites: 0,
                },
            );
            staged_map
                .get_mut(&req.path)
                .expect("inserted staged entry must exist")
        };

        apply_ops_to_staged(entry, &req.operations, options)?;
    }
    Ok(staged_map)
}

fn validate_staged_files(
    staged_map: &BTreeMap<PathBuf, StagedFile>,
    options: &BatchEditOptions,
) -> Result<(), BatchEditError> {
    for staged in staged_map.values() {
        if staged.after == staged.before && staged.existed {
            continue;
        }
        if options.validate_delimiters
            && let Some(mode) = DelimiterMode::from_path(&staged.path)
        {
            let before_ref = if staged.existed {
                staged.before.as_str()
            } else {
                ""
            };
            validate_delimiter_delta(before_ref, &staged.after, mode).map_err(|e| {
                BatchEditError::Hashline {
                    path: staged.path.clone(),
                    source: e.into(),
                }
            })?;
        }
        if options.validate_ast
            && let Some(lang) = AstLanguage::from_path(&staged.path)
        {
            let before_opt = staged.existed.then_some(staged.before.as_str());
            validate_no_new_syntax_errors(lang, before_opt, &staged.after).map_err(|e| {
                BatchEditError::Ast {
                    path: staged.path.clone(),
                    source: e,
                }
            })?;
        }
    }
    Ok(())
}

fn apply_ops_to_staged(
    staged: &mut StagedFile,
    operations: &[FileEditOp],
    options: &BatchEditOptions,
) -> Result<(), BatchEditError> {
    let mut hash_opts = HashEditOptions::for_path(&staged.path);
    hash_opts.allow_shift_recovery = options.allow_shift_recovery;
    // Defer final delimiter gate until all ops for the file finish composing.
    hash_opts.validate_delimiters = false;

    for (idx, op) in operations.iter().enumerate() {
        match op {
            FileEditOp::Hashline { ops } => {
                let res = if idx == 0
                    && let Some(base) = staged.base.as_deref()
                {
                    apply_hash_edits_3way(base, &staged.after, ops, &hash_opts)
                } else {
                    apply_hash_edits_with_options(&staged.after, ops, &hash_opts)
                }
                .map_err(|source| BatchEditError::Hashline {
                    path: staged.path.clone(),
                    source,
                })?;
                staged.after = res.updated_content;
                staged.relocated_anchors.extend(res.relocated_anchors);
            }
            FileEditOp::CompactPatch { patch } => {
                let parsed =
                    parse_compact_patch(patch).map_err(|source| BatchEditError::Hashline {
                        path: staged.path.clone(),
                        source,
                    })?;
                let res = if idx == 0
                    && let Some(base) = staged.base.as_deref()
                {
                    apply_hash_edits_3way(base, &staged.after, &parsed, &hash_opts)
                } else {
                    apply_hash_edits_with_options(&staged.after, &parsed, &hash_opts)
                }
                .map_err(|source| BatchEditError::Hashline {
                    path: staged.path.clone(),
                    source,
                })?;
                staged.after = res.updated_content;
                staged.relocated_anchors.extend(res.relocated_anchors);
            }
            FileEditOp::AstRewrite(spec) => {
                let lang =
                    AstLanguage::from_path(&staged.path).ok_or_else(|| BatchEditError::Ast {
                        path: staged.path.clone(),
                        source: AstEditError::UnsupportedLanguage(
                            staged.path.display().to_string(),
                        ),
                    })?;
                let res = rewrite_ast_str(lang, &staged.after, spec).map_err(|source| {
                    BatchEditError::Ast {
                        path: staged.path.clone(),
                        source,
                    }
                })?;
                staged.after = res.updated_content;
                staged.ast_rewrites += res.rewrites_applied;
            }
            FileEditOp::ReplaceContent { content } => {
                staged.after.clone_from(content);
            }
        }
    }
    Ok(())
}

fn commit_deltas_atomically(files: &[FileDelta]) -> Result<(), BatchEditError> {
    use std::io::Write;

    let mut prepared: Vec<(&FileDelta, NamedTempFile)> = Vec::new();
    for delta in files.iter().filter(|d| d.changed) {
        let parent = delta
            .path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if !parent.exists() {
            fs::create_dir_all(parent).map_err(|e| BatchEditError::Io {
                path: delta.path.clone(),
                message: e.to_string(),
            })?;
        }
        let mut tmp = NamedTempFile::new_in(parent).map_err(|e| BatchEditError::Io {
            path: delta.path.clone(),
            message: e.to_string(),
        })?;
        tmp.write_all(delta.after.as_bytes())
            .map_err(|e| BatchEditError::Io {
                path: delta.path.clone(),
                message: e.to_string(),
            })?;
        tmp.flush().map_err(|e| BatchEditError::Io {
            path: delta.path.clone(),
            message: e.to_string(),
        })?;
        prepared.push((delta, tmp));
    }

    let mut committed_backups: Vec<&FileDelta> = Vec::new();
    for (delta, tmp) in prepared {
        if let Err(err) = tmp.persist(&delta.path) {
            // Best-effort rollback of previously persisted files in this batch.
            for prev in committed_backups.iter().rev() {
                if prev.existed {
                    let _ = fs::write(&prev.path, prev.before.as_bytes());
                } else {
                    let _ = fs::remove_file(&prev.path);
                }
            }
            return Err(BatchEditError::Io {
                path: delta.path.clone(),
                message: err.error.to_string(),
            });
        }
        committed_backups.push(delta);
    }

    Ok(())
}

/// Compute structured hunks and unified diff output between `before` and `after`.
pub fn compute_line_delta(
    path: &Path,
    existed: bool,
    before: &str,
    after: &str,
    context_lines: usize,
    relocated_anchors: Vec<RelocatedAnchor>,
    ast_rewrites: usize,
) -> FileDelta {
    let changed = !existed || before != after;
    let old_lines = split_diff_lines(before);
    let new_lines = split_diff_lines(after);
    let ops = myers_or_lcs_ops(&old_lines, &new_lines);

    let mut lines_added = 0usize;
    let mut lines_removed = 0usize;
    for (op, _, _) in &ops {
        match op {
            DiffLineKind::Context => {}
            DiffLineKind::Removed => lines_removed += 1,
            DiffLineKind::Added => lines_added += 1,
        }
    }

    let hunks = build_hunks(&old_lines, &new_lines, &ops, context_lines);
    let unified_diff = format_unified_diff(path, existed, &hunks);

    FileDelta {
        path: path.to_path_buf(),
        existed,
        changed,
        before: before.to_string(),
        after: after.to_string(),
        lines_added,
        lines_removed,
        hunks,
        unified_diff,
        relocated_anchors,
        ast_rewrites,
    }
}

fn split_diff_lines(s: &str) -> Vec<String> {
    if s.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<String> = s
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect();
    if s.ends_with('\n') {
        lines.pop();
    }
    lines
}

fn myers_or_lcs_ops(
    old: &[String],
    new: &[String],
) -> Vec<(DiffLineKind, Option<usize>, Option<usize>)> {
    // Trim common prefix and suffix to keep DP matrix tiny on large files.
    let mut prefix = 0usize;
    while prefix < old.len() && prefix < new.len() && old[prefix] == new[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix + prefix < old.len()
        && suffix + prefix < new.len()
        && old[old.len() - 1 - suffix] == new[new.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mut ops = Vec::with_capacity(old.len() + new.len());
    for i in 0..prefix {
        ops.push((DiffLineKind::Context, Some(i + 1), Some(i + 1)));
    }

    let old_mid = &old[prefix..old.len() - suffix];
    let new_mid = &new[prefix..new.len() - suffix];
    let n = old_mid.len();
    let m = new_mid.len();

    if n * m <= 250_000 {
        let mut dp = vec![vec![0usize; m + 1]; n + 1];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                dp[i][j] = if old_mid[i] == new_mid[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let (mut i, mut j) = (0usize, 0usize);
        while i < n && j < m {
            if old_mid[i] == new_mid[j] {
                ops.push((
                    DiffLineKind::Context,
                    Some(prefix + i + 1),
                    Some(prefix + j + 1),
                ));
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                ops.push((DiffLineKind::Removed, Some(prefix + i + 1), None));
                i += 1;
            } else {
                ops.push((DiffLineKind::Added, None, Some(prefix + j + 1)));
                j += 1;
            }
        }
        while i < n {
            ops.push((DiffLineKind::Removed, Some(prefix + i + 1), None));
            i += 1;
        }
        while j < m {
            ops.push((DiffLineKind::Added, None, Some(prefix + j + 1)));
            j += 1;
        }
    } else {
        for i in 0..n {
            ops.push((DiffLineKind::Removed, Some(prefix + i + 1), None));
        }
        for j in 0..m {
            ops.push((DiffLineKind::Added, None, Some(prefix + j + 1)));
        }
    }

    for k in 0..suffix {
        let old_line = old.len() - suffix + k + 1;
        let new_line = new.len() - suffix + k + 1;
        ops.push((DiffLineKind::Context, Some(old_line), Some(new_line)));
    }

    ops
}

fn build_hunks(
    old_lines: &[String],
    new_lines: &[String],
    ops: &[(DiffLineKind, Option<usize>, Option<usize>)],
    context: usize,
) -> Vec<DiffHunk> {
    let change_indices: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter_map(|(idx, (kind, _, _))| (*kind != DiffLineKind::Context).then_some(idx))
        .collect();
    if change_indices.is_empty() {
        return Vec::new();
    }

    let mut windows: Vec<(usize, usize)> = Vec::new();
    for idx in change_indices {
        let start = idx.saturating_sub(context);
        let end = (idx + context).min(ops.len().saturating_sub(1));
        if let Some(last) = windows.last_mut()
            && start <= last.1 + 1
        {
            last.1 = last.1.max(end);
        } else {
            windows.push((start, end));
        }
    }

    let mut hunks = Vec::with_capacity(windows.len());
    for (w_start, w_end) in windows {
        let mut lines = Vec::with_capacity(w_end - w_start + 1);
        let mut old_start = None;
        let mut new_start = None;
        let mut old_count = 0usize;
        let mut new_count = 0usize;

        for &(kind, old_ln, new_ln) in &ops[w_start..=w_end] {
            if old_start.is_none() {
                old_start = old_ln;
            }
            if new_start.is_none() {
                new_start = new_ln;
            }
            let text = match kind {
                DiffLineKind::Context | DiffLineKind::Removed => {
                    old_count += 1;
                    if kind == DiffLineKind::Context {
                        new_count += 1;
                    }
                    old_lines[old_ln.expect("old line exists") - 1].clone()
                }
                DiffLineKind::Added => {
                    new_count += 1;
                    new_lines[new_ln.expect("new line exists") - 1].clone()
                }
            };
            lines.push(DiffLine {
                kind,
                old_line: old_ln,
                new_line: new_ln,
                hash3: line_hash3(&text),
                text,
            });
        }

        hunks.push(DiffHunk {
            old_start: old_start.unwrap_or(0),
            old_count,
            new_start: new_start.unwrap_or(0),
            new_count,
            lines,
        });
    }

    hunks
}

fn format_unified_diff(path: &Path, existed: bool, hunks: &[DiffHunk]) -> String {
    if hunks.is_empty() {
        return String::new();
    }
    let display = path.display();
    let mut out = Vec::new();
    if existed {
        out.push(format!("--- a/{display}"));
    } else {
        out.push("--- /dev/null".to_string());
    }
    out.push(format!("+++ b/{display}"));

    for hunk in hunks {
        out.push(format!(
            "@@ -{},{} +{},{} @@",
            hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count
        ));
        for line in &hunk.lines {
            let prefix = match line.kind {
                DiffLineKind::Context => ' ',
                DiffLineKind::Removed => '-',
                DiffLineKind::Added => '+',
            };
            out.push(format!("{prefix}{}", line.text));
        }
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_atomic_batch_rolls_back_all_on_ast_error() {
        let dir = tempfile::tempdir().unwrap();
        let file_a = dir.path().join("a.rs");
        let file_b = dir.path().join("b.rs");

        let orig_a = "pub fn a() -> i32 {\n    1\n}\n";
        let orig_b = "pub fn b() -> i32 {\n    2\n}\n";
        fs::write(&file_a, orig_a).unwrap();
        fs::write(&file_b, orig_b).unwrap();

        let requests = vec![
            FileEditRequest::new(
                &file_a,
                vec![FileEditOp::Hashline {
                    ops: vec![HashEditOp::replace_line(2, line_hash3("    1"), "    10")],
                }],
            ),
            FileEditRequest::new(
                &file_b,
                vec![FileEditOp::Hashline {
                    ops: vec![HashEditOp::replace_line(
                        2,
                        line_hash3("    2"),
                        "    2 + ", // syntax error in Rust!
                    )],
                }],
            ),
        ];

        let err = EditEngine::apply_batch(&requests, &BatchEditOptions::default())
            .expect_err("batch must fail on b.rs AST error");
        assert!(matches!(err, BatchEditError::Ast { .. }));
        // File A MUST remain untouched on disk because batch validation happens pre-disk!
        assert_eq!(fs::read_to_string(&file_a).unwrap(), orig_a);
        assert_eq!(fs::read_to_string(&file_b).unwrap(), orig_b);
    }

    #[test]
    fn engine_commits_multi_file_hashline_and_ast_rewrite_with_deltas() {
        let dir = tempfile::tempdir().unwrap();
        let rust_path = dir.path().join("lib.rs");
        let ts_path = dir.path().join("index.ts");

        fs::write(&rust_path, "pub fn answer() -> i32 {\n    1\n}\n").unwrap();
        fs::write(&ts_path, "const a = legacy(1);\nconst b = legacy(2);\n").unwrap();

        let requests = vec![
            FileEditRequest::new(
                &rust_path,
                vec![FileEditOp::CompactPatch {
                    patch: format!("=2:{}|    42", line_hash3("    1")),
                }],
            ),
            FileEditRequest::new(
                &ts_path,
                vec![FileEditOp::AstRewrite(AstRewrite::new(
                    "legacy($X)",
                    "modern($X)",
                ))],
            ),
        ];

        let preview = EditEngine::preview_batch(&requests).expect("preview succeeds");
        assert!(!preview.committed);
        assert_eq!(preview.total_files_changed, 2);
        // Disk still untouched after preview
        assert!(fs::read_to_string(&rust_path).unwrap().contains("    1\n"));

        let report = EditEngine::apply_batch(&requests, &BatchEditOptions::default())
            .expect("commit succeeds");
        assert!(report.committed);
        assert_eq!(report.total_files_changed, 2);
        assert_eq!(report.total_lines_added, 3);
        assert_eq!(report.total_lines_removed, 3);
        assert_eq!(
            fs::read_to_string(&rust_path).unwrap(),
            "pub fn answer() -> i32 {\n    42\n}\n"
        );
        assert_eq!(
            fs::read_to_string(&ts_path).unwrap(),
            "const a = modern(1);\nconst b = modern(2);\n"
        );
        let ts_delta = report
            .files
            .iter()
            .find(|f| f.path == ts_path)
            .expect("index.ts delta present");
        assert!(ts_delta.unified_diff.contains("@@ -1,2 +1,2 @@"));
        assert_eq!(ts_delta.ast_rewrites, 2);
    }

    #[test]
    fn engine_rejects_unbalanced_delimiter_even_in_json() {
        let dir = tempfile::tempdir().unwrap();
        let file_json = dir.path().join("cfg.json");
        let orig = "{\n  \"ok\": true\n}\n";
        fs::write(&file_json, orig).unwrap();

        let requests = vec![FileEditRequest::new(
            &file_json,
            vec![FileEditOp::Hashline {
                ops: vec![HashEditOp::delete_line(3, line_hash3("}"))],
            }],
        )];

        let err = EditEngine::apply_batch(&requests, &BatchEditOptions::default())
            .expect_err("deleting closing brace must fail delimiter validation");
        assert!(matches!(
            err,
            BatchEditError::Hashline {
                source: HashEditError::UnbalancedDelimiter { .. },
                ..
            }
        ));
        assert_eq!(fs::read_to_string(&file_json).unwrap(), orig);
    }
}
