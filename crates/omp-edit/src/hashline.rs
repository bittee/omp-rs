use std::fs;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;
use thiserror::Error;

/// Compute a 3-character lowercase Blake3 content hash for a single line.
/// Trailing `\r` is normalized away so CRLF/LF differences never break anchor hashes.
pub fn line_hash3(line: &str) -> String {
    let normalized = line.strip_suffix('\r').unwrap_or(line);
    let digest = blake3::hash(normalized.as_bytes());
    let hex = digest.to_hex();
    hex.as_str()[..3].to_string()
}

/// Format an entire file with `<line>:<hash3>|<text>` Hashline v4 anchors.
pub fn format_hashlines(content: &str) -> String {
    let lines = split_lines_preserve(content);
    if lines.is_empty() {
        return String::new();
    }
    format_lines_slice(&lines, 1, lines.len())
}

/// Format lines (1-based `start_line..=end_line`) using compact `<line>:<hash3>|<text>` anchors.
pub fn format_hashline_range(content: &str, start_line: usize, end_line: usize) -> String {
    let lines = split_lines_preserve(content);
    if lines.is_empty() {
        return String::new();
    }
    let start = start_line.max(1).min(lines.len());
    let end = end_line.max(start).min(lines.len());
    format_lines_slice(&lines, start, end)
}

fn format_lines_slice(lines: &[String], start_1: usize, end_1: usize) -> String {
    let mut out = Vec::with_capacity(end_1.saturating_sub(start_1) + 1);
    for (idx, line) in lines[start_1 - 1..end_1].iter().enumerate() {
        let line_no = start_1 + idx;
        out.push(format!("{line_no}:{}|{line}", line_hash3(line)));
    }
    out.join("\n")
}

/// Parsed `<line>:<hash3>` Hashline anchor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LineAnchor {
    pub line: usize,
    pub hash: String,
}

impl LineAnchor {
    pub fn new(line: usize, hash: impl Into<String>) -> Self {
        Self {
            line,
            hash: hash.into().trim().to_ascii_lowercase(),
        }
    }

    /// Parse `"12:a1b"` or `"12:a1b|optional line text"`.
    pub fn parse(raw: &str) -> Result<Self, HashEditError> {
        let head = raw.trim().split('|').next().unwrap_or("").trim();
        let (line_raw, hash_raw) = head
            .split_once(':')
            .ok_or_else(|| HashEditError::InvalidAnchor(raw.to_string()))?;
        let line = line_raw
            .trim()
            .parse::<usize>()
            .map_err(|_| HashEditError::InvalidAnchor(raw.to_string()))?;
        let hash = hash_raw.trim().to_ascii_lowercase();
        if hash.len() != 3 || !hash.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(HashEditError::InvalidAnchor(raw.to_string()));
        }
        Ok(Self { line, hash })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum HashEditOp {
    ReplaceLines {
        start_line: usize,
        start_hash: String,
        end_line: usize,
        end_hash: String,
        replacement: String,
    },
    InsertAfter {
        anchor_line: usize,
        anchor_hash: String,
        content: String,
    },
    InsertBefore {
        anchor_line: usize,
        anchor_hash: String,
        content: String,
    },
    DeleteLines {
        start_line: usize,
        start_hash: String,
        end_line: usize,
        end_hash: String,
    },
}

impl HashEditOp {
    pub fn replace_line(
        line: usize,
        hash: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Self {
        let hash = hash.into();
        Self::ReplaceLines {
            start_line: line,
            start_hash: hash.clone(),
            end_line: line,
            end_hash: hash,
            replacement: replacement.into(),
        }
    }

    pub fn replace_lines(
        start_line: usize,
        start_hash: impl Into<String>,
        end_line: usize,
        end_hash: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Self {
        Self::ReplaceLines {
            start_line,
            start_hash: start_hash.into(),
            end_line,
            end_hash: end_hash.into(),
            replacement: replacement.into(),
        }
    }

    pub fn insert_after(
        anchor_line: usize,
        anchor_hash: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self::InsertAfter {
            anchor_line,
            anchor_hash: anchor_hash.into(),
            content: content.into(),
        }
    }

    pub fn insert_before(
        anchor_line: usize,
        anchor_hash: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self::InsertBefore {
            anchor_line,
            anchor_hash: anchor_hash.into(),
            content: content.into(),
        }
    }

    pub fn delete_line(line: usize, hash: impl Into<String>) -> Self {
        let hash = hash.into();
        Self::DeleteLines {
            start_line: line,
            start_hash: hash.clone(),
            end_line: line,
            end_hash: hash,
        }
    }

    pub fn delete_lines(
        start_line: usize,
        start_hash: impl Into<String>,
        end_line: usize,
        end_hash: impl Into<String>,
    ) -> Self {
        Self::DeleteLines {
            start_line,
            start_hash: start_hash.into(),
            end_line,
            end_hash: end_hash.into(),
        }
    }

    /// Construct a `HashEditOp` from `omp-core` `hash_edit` tool parameters:
    /// `start_anchor` may carry an optional prefix (`=`, `+`, `^`, `-`), or plain `line:hash`.
    pub fn from_tool_edit(
        start_anchor: &str,
        end_anchor: Option<&str>,
        replacement: &str,
    ) -> Result<Self, HashEditError> {
        let trimmed = start_anchor.trim();
        if let Some(end_raw) = end_anchor {
            let start = LineAnchor::parse(trimmed.trim_start_matches(['=', '~', '-']))?;
            let end = LineAnchor::parse(end_raw)?;
            if trimmed.starts_with('-') {
                return Ok(Self::DeleteLines {
                    start_line: start.line,
                    start_hash: start.hash,
                    end_line: end.line,
                    end_hash: end.hash,
                });
            }
            return Ok(Self::ReplaceLines {
                start_line: start.line,
                start_hash: start.hash,
                end_line: end.line,
                end_hash: end.hash,
                replacement: replacement.to_string(),
            });
        }

        if let Some(rest) = trimmed.strip_prefix('+') {
            let anchor = LineAnchor::parse(rest)?;
            return Ok(Self::InsertAfter {
                anchor_line: anchor.line,
                anchor_hash: anchor.hash,
                content: replacement.to_string(),
            });
        }
        if let Some(rest) = trimmed.strip_prefix('^') {
            let anchor = LineAnchor::parse(rest)?;
            return Ok(Self::InsertBefore {
                anchor_line: anchor.line,
                anchor_hash: anchor.hash,
                content: replacement.to_string(),
            });
        }
        if let Some(rest) = trimmed.strip_prefix('-') {
            let anchor = LineAnchor::parse(rest)?;
            return Ok(Self::DeleteLines {
                start_line: anchor.line,
                start_hash: anchor.hash.clone(),
                end_line: anchor.line,
                end_hash: anchor.hash,
            });
        }
        let anchor = LineAnchor::parse(trimmed.trim_start_matches(['=', '~']))?;
        Ok(Self::ReplaceLines {
            start_line: anchor.line,
            start_hash: anchor.hash.clone(),
            end_line: anchor.line,
            end_hash: anchor.hash,
            replacement: replacement.to_string(),
        })
    }
}

/// Line with its 1-based line number and 3-char Blake3 hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchoredLine {
    pub line: usize,
    pub hash: String,
    pub text: String,
}

/// Structured mismatch diff returned when a Hashline anchor is stale or ambiguous.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MismatchDiff {
    pub requested_line: usize,
    pub expected_hash: String,
    pub actual_hash: Option<String>,
    pub context_lines: Vec<AnchoredLine>,
    pub candidate_lines: Vec<AnchoredLine>,
    pub formatted: String,
}

/// Record of an anchor automatically relocated by 3-way or unique-shift recovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelocatedAnchor {
    pub original_start_line: usize,
    pub original_end_line: usize,
    pub resolved_start_line: usize,
    pub resolved_end_line: usize,
    pub line_delta: isize,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum HashEditError {
    #[error("line {line} is out of range (file has {total_lines} lines)")]
    LineOutOfRange {
        line: usize,
        total_lines: usize,
        diff: Box<MismatchDiff>,
    },

    #[error("invalid line range {start_line}..={end_line}")]
    InvalidRange { start_line: usize, end_line: usize },

    #[error("invalid hashline anchor '{0}' (expected '<line>:<hash3>')")]
    InvalidAnchor(String),

    #[error("invalid compact hashline patch at line {line}: {reason}")]
    InvalidPatch { line: usize, reason: String },

    #[error(
        "stale hashline at line {line}: expected '{expected}', got '{actual}' (current: `{preview}`)\n{}",
        diff.formatted
    )]
    StaleHash {
        line: usize,
        expected: String,
        actual: String,
        preview: String,
        diff: Box<MismatchDiff>,
    },

    #[error("overlapping edits in batch around line {line}")]
    OverlappingEdits { line: usize },

    #[error("unbalanced delimiter '{delimiter}' at line {line}:{column}: {message}")]
    UnbalancedDelimiter {
        delimiter: char,
        expected: Option<char>,
        line: usize,
        column: usize,
        message: String,
    },

    #[error("I/O error: {0}")]
    Io(String),
}

impl HashEditError {
    /// Extract the structured mismatch diff if this error was caused by a stale or out-of-range anchor.
    pub fn mismatch_diff(&self) -> Option<&MismatchDiff> {
        match self {
            Self::StaleHash { diff, .. } | Self::LineOutOfRange { diff, .. } => Some(diff.as_ref()),
            _ => None,
        }
    }
}

/// Language-aware lexing mode for balanced delimiter validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DelimiterMode {
    Rust,
    Python,
    TypeScript,
    Generic,
}

impl DelimiterMode {
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "py" | "pyi" => Some(Self::Python),
            "ts" | "mts" | "cts" | "tsx" | "js" | "mjs" | "cjs" | "jsx" => Some(Self::TypeScript),
            "json" | "toml" | "go" | "java" | "c" | "cc" | "cpp" | "h" | "hpp" | "css" | "scss" => {
                Some(Self::Generic)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[error("unbalanced delimiter '{delimiter}' at line {line}:{column}: {message}")]
pub struct DelimiterError {
    pub delimiter: char,
    pub expected: Option<char>,
    pub line: usize,
    pub column: usize,
    pub message: String,
}

impl From<DelimiterError> for HashEditError {
    fn from(e: DelimiterError) -> Self {
        Self::UnbalancedDelimiter {
            delimiter: e.delimiter,
            expected: e.expected,
            line: e.line,
            column: e.column,
            message: e.message,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HashEditOptions {
    pub allow_shift_recovery: bool,
    pub validate_delimiters: bool,
    pub delimiter_mode: DelimiterMode,
    pub context_radius: usize,
}

impl Default for HashEditOptions {
    fn default() -> Self {
        Self {
            allow_shift_recovery: true,
            validate_delimiters: false,
            delimiter_mode: DelimiterMode::Generic,
            context_radius: 2,
        }
    }
}

impl HashEditOptions {
    pub fn for_path(path: &Path) -> Self {
        match DelimiterMode::from_path(path) {
            Some(mode) => Self {
                allow_shift_recovery: true,
                validate_delimiters: true,
                delimiter_mode: mode,
                context_radius: 2,
            },
            None => Self::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashEditResult {
    pub ops_applied: usize,
    pub lines_before: usize,
    pub lines_after: usize,
    pub updated_content: String,
    pub relocated_anchors: Vec<RelocatedAnchor>,
}

/// Parse a compact Hashline v4 patch script into typed `HashEditOp`s.
///
/// Supported directives:
/// - `=<line>:<hash>|<replacement>` (single-line replace)
/// - `~<start>:<h1..end:h2>|<replacement>` or `<start>:<h1..end:h2>|<replacement>` (range splice)
/// - `+<line>:<hash>|<content>` (insert after)
/// - `^<line>:<hash>|<content>` (insert before)
/// - `-<line>:<hash>` or `-<start>:<h1>..<end>:<h2>` (delete lines)
///
#[derive(Clone, Copy)]
enum PendingDirectiveKind {
    Replace,
    InsertAfter,
    InsertBefore,
}

struct PendingDirective {
    kind: PendingDirectiveKind,
    start: LineAnchor,
    end: LineAnchor,
    lines: Vec<String>,
    had_empty_inline: bool,
}

impl PendingDirective {
    fn into_op(mut self) -> HashEditOp {
        if self.lines.is_empty() && self.had_empty_inline {
            self.lines.push(String::new());
        }
        let payload = self.lines.join("\n");
        match self.kind {
            PendingDirectiveKind::Replace => HashEditOp::ReplaceLines {
                start_line: self.start.line,
                start_hash: self.start.hash,
                end_line: self.end.line,
                end_hash: self.end.hash,
                replacement: payload,
            },
            PendingDirectiveKind::InsertAfter => HashEditOp::InsertAfter {
                anchor_line: self.start.line,
                anchor_hash: self.start.hash,
                content: payload,
            },
            PendingDirectiveKind::InsertBefore => HashEditOp::InsertBefore {
                anchor_line: self.start.line,
                anchor_hash: self.start.hash,
                content: payload,
            },
        }
    }
}

fn parse_directive_header(line: &str, line_no: usize) -> Result<PendingDirective, HashEditError> {
    let (kind, body) = if let Some(rest) = line.strip_prefix('=') {
        (PendingDirectiveKind::Replace, rest)
    } else if let Some(rest) = line.strip_prefix('~') {
        (PendingDirectiveKind::Replace, rest)
    } else if let Some(rest) = line.strip_prefix('+') {
        (PendingDirectiveKind::InsertAfter, rest)
    } else if let Some(rest) = line.strip_prefix('^') {
        (PendingDirectiveKind::InsertBefore, rest)
    } else if line.contains("..") && line.contains('|') {
        (PendingDirectiveKind::Replace, line)
    } else {
        return Err(HashEditError::InvalidPatch {
            line: line_no,
            reason: format!("unrecognized patch directive: '{line}'"),
        });
    };

    let (spec, first_text) = body
        .split_once('|')
        .ok_or_else(|| HashEditError::InvalidPatch {
            line: line_no,
            reason: "expected '|'<text> payload".to_string(),
        })?;
    let (start, end) = parse_anchor_or_range(spec, line_no)?;
    if matches!(
        kind,
        PendingDirectiveKind::InsertAfter | PendingDirectiveKind::InsertBefore
    ) && (start.line != end.line || start.hash != end.hash)
    {
        return Err(HashEditError::InvalidPatch {
            line: line_no,
            reason: "insert directives take a single anchor, not a range".to_string(),
        });
    }
    let mut lines = Vec::new();
    let had_empty_inline = if first_text.is_empty() {
        matches!(kind, PendingDirectiveKind::Replace)
    } else {
        lines.push(first_text.to_string());
        false
    };
    Ok(PendingDirective {
        kind,
        start,
        end,
        lines,
        had_empty_inline,
    })
}

/// Multi-line payloads may append continuation lines prefixed with `|` immediately after
/// an `=`, `~`, `+`, or `^` directive.
pub fn parse_compact_patch(patch: &str) -> Result<Vec<HashEditOp>, HashEditError> {
    let mut ops = Vec::new();
    let mut pending: Option<PendingDirective> = None;

    for (idx, raw_line) in patch.split('\n').enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);

        if let Some(cont) = line.strip_prefix('|') {
            let Some(p) = pending.as_mut() else {
                return Err(HashEditError::InvalidPatch {
                    line: line_no,
                    reason: "continuation '|' line has no preceding directive".to_string(),
                });
            };
            p.had_empty_inline = false;
            p.lines.push(cont.to_string());
            continue;
        }

        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            if let Some(p) = pending.take() {
                ops.push(p.into_op());
            }
            continue;
        }

        if let Some(p) = pending.take() {
            ops.push(p.into_op());
        }

        if let Some(rest) = line.strip_prefix('-') {
            let (start, end) = parse_anchor_or_range(rest, line_no)?;
            ops.push(HashEditOp::DeleteLines {
                start_line: start.line,
                start_hash: start.hash,
                end_line: end.line,
                end_hash: end.hash,
            });
            continue;
        }

        pending = Some(parse_directive_header(line, line_no)?);
    }

    if let Some(p) = pending.take() {
        ops.push(p.into_op());
    }
    Ok(ops)
}

fn parse_anchor_or_range(
    raw: &str,
    patch_line: usize,
) -> Result<(LineAnchor, LineAnchor), HashEditError> {
    let trimmed = raw.trim();
    if let Some((left, right)) = trimmed.split_once("..") {
        let start = LineAnchor::parse(left).map_err(|_| HashEditError::InvalidPatch {
            line: patch_line,
            reason: format!("invalid start anchor '{left}'"),
        })?;
        let end = LineAnchor::parse(right).map_err(|_| HashEditError::InvalidPatch {
            line: patch_line,
            reason: format!("invalid end anchor '{right}'"),
        })?;
        return Ok((start, end));
    }
    let anchor = LineAnchor::parse(trimmed).map_err(|_| HashEditError::InvalidPatch {
        line: patch_line,
        reason: format!("invalid anchor '{trimmed}'"),
    })?;
    Ok((anchor.clone(), anchor))
}

/// Apply a compact Hashline v4 patch script to `content` in memory.
pub fn apply_compact_patch_str(
    content: &str,
    patch: &str,
) -> Result<HashEditResult, HashEditError> {
    let ops = parse_compact_patch(patch)?;
    apply_hash_edits_str(content, &ops)
}

/// Apply a compact Hashline v4 patch script with 3-way stale-anchor recovery against `base`.
pub fn apply_compact_patch_3way(
    base: &str,
    current: &str,
    patch: &str,
    options: &HashEditOptions,
) -> Result<HashEditResult, HashEditError> {
    let ops = parse_compact_patch(patch)?;
    apply_hash_edits_3way(base, current, &ops, options)
}

fn split_lines_preserve(content: &str) -> Vec<String> {
    if content.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<String> = content
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect();
    if content.ends_with('\n') {
        lines.pop();
    }
    lines
}

fn detect_line_ending(content: &str) -> &'static str {
    let crlf = content.matches("\r\n").count();
    let total_lf = content.matches('\n').count();
    if crlf > 0 && crlf * 2 >= total_lf {
        "\r\n"
    } else {
        "\n"
    }
}

fn build_mismatch_diff(
    lines: &[String],
    requested_line: usize,
    expected_hash: &str,
    radius: usize,
) -> MismatchDiff {
    let actual_hash = if requested_line >= 1 && requested_line <= lines.len() {
        Some(line_hash3(&lines[requested_line - 1]))
    } else {
        None
    };

    let mut context_lines = Vec::new();
    if !lines.is_empty() {
        let center = requested_line.max(1).min(lines.len());
        let start = center.saturating_sub(radius).max(1);
        let end = (center + radius).min(lines.len());
        for line_no in start..=end {
            let text = &lines[line_no - 1];
            context_lines.push(AnchoredLine {
                line: line_no,
                hash: line_hash3(text),
                text: text.clone(),
            });
        }
    }

    let expected_norm = expected_hash.trim().to_ascii_lowercase();
    let candidate_lines: Vec<AnchoredLine> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, text)| {
            let h = line_hash3(text);
            if h == expected_norm {
                Some(AnchoredLine {
                    line: idx + 1,
                    hash: h,
                    text: text.clone(),
                })
            } else {
                None
            }
        })
        .take(8)
        .collect();

    let mut formatted_lines = Vec::with_capacity(context_lines.len() + 2);
    for entry in &context_lines {
        let marker = if entry.line == requested_line {
            ">>>"
        } else {
            "   "
        };
        formatted_lines.push(format!(
            "{marker} {}:{}|{}",
            entry.line, entry.hash, entry.text
        ));
    }
    if !candidate_lines.is_empty() {
        let locs: Vec<String> = candidate_lines
            .iter()
            .map(|c| format!("{}:{}", c.line, c.hash))
            .collect();
        formatted_lines.push(format!("candidate shifted anchors: {}", locs.join(", ")));
    }

    MismatchDiff {
        requested_line,
        expected_hash: expected_hash.to_string(),
        actual_hash,
        context_lines,
        candidate_lines,
        formatted: formatted_lines.join("\n"),
    }
}

fn stale_error_at(
    lines: &[String],
    line_no: usize,
    expected_hash: &str,
    radius: usize,
) -> HashEditError {
    let diff = Box::new(build_mismatch_diff(lines, line_no, expected_hash, radius));
    if line_no == 0 || line_no > lines.len() {
        return HashEditError::LineOutOfRange {
            line: line_no,
            total_lines: lines.len(),
            diff,
        };
    }
    let current = &lines[line_no - 1];
    let actual = line_hash3(current);
    HashEditError::StaleHash {
        line: line_no,
        expected: expected_hash.to_string(),
        actual: actual.clone(),
        preview: format!("{line_no}:{actual}|{current}"),
        diff,
    }
}

fn verify_exact_anchor(
    lines: &[String],
    line_no: usize,
    expected_hash: &str,
    radius: usize,
) -> Result<(), HashEditError> {
    if line_no == 0 || line_no > lines.len() {
        return Err(stale_error_at(lines, line_no, expected_hash, radius));
    }
    let actual = line_hash3(&lines[line_no - 1]);
    if !actual.eq_ignore_ascii_case(expected_hash.trim()) {
        return Err(stale_error_at(lines, line_no, expected_hash, radius));
    }
    Ok(())
}

/// Resolve an operation against `current` (optionally using `base` for 3-way shift recovery).
/// Returns `(resolved_start_1, resolved_end_1, op_kind, relocated)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum OpPlacement {
    InsertBefore = 0,
    Span = 1,
    InsertAfter = 2,
}

struct ResolvedOp<'a> {
    start_line: usize,
    end_line: usize,
    placement: OpPlacement,
    orig_idx: usize,
    op: &'a HashEditOp,
    relocated: Option<RelocatedAnchor>,
}

fn resolve_single_anchor(
    base_lines: Option<&[String]>,
    current_lines: &[String],
    line_hashes: &[String],
    line_no: usize,
    expected_hash: &str,
    options: &HashEditOptions,
) -> Result<usize, HashEditError> {
    if let Some(base) = base_lines {
        verify_exact_anchor(base, line_no, expected_hash, options.context_radius)?;
    }

    if line_no >= 1
        && line_no <= current_lines.len()
        && line_hashes[line_no - 1].eq_ignore_ascii_case(expected_hash.trim())
    {
        if let Some(base) = base_lines
            && current_lines[line_no - 1] != base[line_no - 1]
        {
            // Hash collision after target text actually mutated -> reject.
            return Err(stale_error_at(
                current_lines,
                line_no,
                expected_hash,
                options.context_radius,
            ));
        }
        return Ok(line_no);
    }

    if !options.allow_shift_recovery {
        return Err(stale_error_at(
            current_lines,
            line_no,
            expected_hash,
            options.context_radius,
        ));
    }

    let expected_norm = expected_hash.trim().to_ascii_lowercase();
    let candidates: Vec<usize> = line_hashes
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            if *h == expected_norm {
                if let Some(base) = base_lines
                    && current_lines[i] != base[line_no - 1]
                {
                    return None;
                }
                Some(i + 1)
            } else {
                None
            }
        })
        .collect();

    if candidates.len() == 1 {
        return Ok(candidates[0]);
    }

    if let Some(base) = base_lines
        && candidates.len() > 1
        && let Some(best) =
            disambiguate_with_base_context(base, current_lines, line_no, &candidates)
    {
        return Ok(best);
    }

    Err(stale_error_at(
        current_lines,
        line_no,
        expected_hash,
        options.context_radius,
    ))
}

fn disambiguate_with_base_context(
    base: &[String],
    current: &[String],
    base_line: usize,
    candidates: &[usize],
) -> Option<usize> {
    let mut scored: Vec<(usize, usize, usize)> = candidates
        .iter()
        .map(|&cand| {
            let mut score = 0usize;
            for offset in [-2isize, -1, 1, 2] {
                let b_idx = base_line.checked_add_signed(offset);
                let c_idx = cand.checked_add_signed(offset);
                if let (Some(bi), Some(ci)) = (b_idx, c_idx)
                    && bi >= 1
                    && bi <= base.len()
                    && ci >= 1
                    && ci <= current.len()
                    && base[bi - 1] == current[ci - 1]
                {
                    score += if offset.abs() == 1 { 2 } else { 1 };
                }
            }
            let distance = cand.abs_diff(base_line);
            (score, distance, cand)
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let best = scored.first()?;
    if best.0 == 0 {
        return None;
    }
    if let Some(second) = scored.get(1)
        && second.0 == best.0
    {
        return None;
    }
    Some(best.2)
}

#[allow(clippy::too_many_arguments)]
fn resolve_range_anchors(
    base_lines: Option<&[String]>,
    current_lines: &[String],
    line_hashes: &[String],
    start_line: usize,
    start_hash: &str,
    end_line: usize,
    end_hash: &str,
    options: &HashEditOptions,
) -> Result<(usize, usize), HashEditError> {
    if start_line == 0 || end_line < start_line {
        return Err(HashEditError::InvalidRange {
            start_line,
            end_line,
        });
    }
    if start_line == end_line && start_hash.eq_ignore_ascii_case(end_hash.trim()) {
        let resolved = resolve_single_anchor(
            base_lines,
            current_lines,
            line_hashes,
            start_line,
            start_hash,
            options,
        )?;
        return Ok((resolved, resolved));
    }

    if let Some(base) = base_lines {
        verify_exact_anchor(base, start_line, start_hash, options.context_radius)?;
        verify_exact_anchor(base, end_line, end_hash, options.context_radius)?;
    }

    let span = end_line - start_line;
    if end_line <= current_lines.len()
        && line_hashes[start_line - 1].eq_ignore_ascii_case(start_hash.trim())
        && line_hashes[end_line - 1].eq_ignore_ascii_case(end_hash.trim())
    {
        if let Some(base) = base_lines {
            if current_lines[start_line - 1..end_line] == base[start_line - 1..end_line] {
                return Ok((start_line, end_line));
            }
            // Internal line in the span mutated -> check if the untouched span shifted elsewhere, else reject.
        } else {
            return Ok((start_line, end_line));
        }
    }

    if !options.allow_shift_recovery {
        verify_exact_anchor(
            current_lines,
            start_line,
            start_hash,
            options.context_radius,
        )?;
        verify_exact_anchor(current_lines, end_line, end_hash, options.context_radius)?;
    }

    let s_norm = start_hash.trim().to_ascii_lowercase();
    let e_norm = end_hash.trim().to_ascii_lowercase();
    let mut matches = Vec::new();
    if current_lines.len() > span {
        for start_idx in 0..(current_lines.len() - span) {
            let end_idx = start_idx + span;
            if line_hashes[start_idx] == s_norm && line_hashes[end_idx] == e_norm {
                if let Some(base) = base_lines
                    && current_lines[start_idx..=end_idx] != base[start_line - 1..end_line]
                {
                    continue;
                }
                matches.push((start_idx + 1, end_idx + 1));
            }
        }
    }

    if matches.len() == 1 {
        return Ok(matches[0]);
    }

    if let Some(base) = base_lines
        && matches.len() > 1
    {
        let start_cands: Vec<usize> = matches.iter().map(|m| m.0).collect();
        if let Some(best_start) =
            disambiguate_with_base_context(base, current_lines, start_line, &start_cands)
        {
            return Ok((best_start, best_start + span));
        }
    }

    // Return deterministic error pointing to whichever bound failed first.
    verify_exact_anchor(
        current_lines,
        start_line,
        start_hash,
        options.context_radius,
    )?;
    verify_exact_anchor(current_lines, end_line, end_hash, options.context_radius)?;
    // Reached only when hashes collided in current vs base but content differed.
    Err(stale_error_at(
        current_lines,
        start_line,
        start_hash,
        options.context_radius,
    ))
}

#[allow(clippy::too_many_arguments)]
fn resolve_insert_op<'a>(
    base_lines: Option<&[String]>,
    current_lines: &[String],
    line_hashes: &[String],
    anchor_line: usize,
    anchor_hash: &str,
    placement: OpPlacement,
    orig_idx: usize,
    op: &'a HashEditOp,
    options: &HashEditOptions,
) -> Result<ResolvedOp<'a>, HashEditError> {
    if current_lines.is_empty() && anchor_line == 0 && anchor_hash == "000" {
        return Ok(ResolvedOp {
            start_line: 0,
            end_line: 0,
            placement,
            orig_idx,
            op,
            relocated: None,
        });
    }
    let r = resolve_single_anchor(
        base_lines,
        current_lines,
        line_hashes,
        anchor_line,
        anchor_hash,
        options,
    )?;
    let relocated = (r != anchor_line).then(|| RelocatedAnchor {
        original_start_line: anchor_line,
        original_end_line: anchor_line,
        resolved_start_line: r,
        resolved_end_line: r,
        line_delta: r.cast_signed() - anchor_line.cast_signed(),
    });
    Ok(ResolvedOp {
        start_line: r,
        end_line: r,
        placement,
        orig_idx,
        op,
        relocated,
    })
}

fn resolve_op<'a>(
    base_lines: Option<&[String]>,
    current_lines: &[String],
    line_hashes: &[String],
    orig_idx: usize,
    op: &'a HashEditOp,
    options: &HashEditOptions,
) -> Result<ResolvedOp<'a>, HashEditError> {
    match op {
        HashEditOp::ReplaceLines {
            start_line,
            start_hash,
            end_line,
            end_hash,
            ..
        }
        | HashEditOp::DeleteLines {
            start_line,
            start_hash,
            end_line,
            end_hash,
        } => {
            let (rs, re) = resolve_range_anchors(
                base_lines,
                current_lines,
                line_hashes,
                *start_line,
                start_hash,
                *end_line,
                end_hash,
                options,
            )?;
            let relocated = if rs != *start_line || re != *end_line {
                Some(RelocatedAnchor {
                    original_start_line: *start_line,
                    original_end_line: *end_line,
                    resolved_start_line: rs,
                    resolved_end_line: re,
                    line_delta: rs.cast_signed() - (*start_line).cast_signed(),
                })
            } else {
                None
            };
            Ok(ResolvedOp {
                start_line: rs,
                end_line: re,
                placement: OpPlacement::Span,
                orig_idx,
                op,
                relocated,
            })
        }
        HashEditOp::InsertAfter {
            anchor_line,
            anchor_hash,
            ..
        } => resolve_insert_op(
            base_lines,
            current_lines,
            line_hashes,
            *anchor_line,
            anchor_hash,
            OpPlacement::InsertAfter,
            orig_idx,
            op,
            options,
        ),
        HashEditOp::InsertBefore {
            anchor_line,
            anchor_hash,
            ..
        } => resolve_insert_op(
            base_lines,
            current_lines,
            line_hashes,
            *anchor_line,
            anchor_hash,
            OpPlacement::InsertBefore,
            orig_idx,
            op,
            options,
        ),
    }
}

/// Verify and apply a batch of `HashEditOp`s in memory without touching disk.
pub fn apply_hash_edits_str(
    content: &str,
    ops: &[HashEditOp],
) -> Result<HashEditResult, HashEditError> {
    apply_hash_edits_with_options(content, ops, &HashEditOptions::default())
}

/// Verify and apply a batch of `HashEditOp`s in memory with explicit `HashEditOptions`.
pub fn apply_hash_edits_with_options(
    content: &str,
    ops: &[HashEditOp],
    options: &HashEditOptions,
) -> Result<HashEditResult, HashEditError> {
    apply_hash_edits_internal(None, content, ops, options)
}

/// Apply `ops` (anchored against `base`) onto `current`, recovering shifted line numbers via 3-way
/// context matching when the target lines themselves were not mutated.
pub fn apply_hash_edits_3way(
    base: &str,
    current: &str,
    ops: &[HashEditOp],
    options: &HashEditOptions,
) -> Result<HashEditResult, HashEditError> {
    apply_hash_edits_internal(Some(base), current, ops, options)
}

fn apply_hash_edits_internal(
    base: Option<&str>,
    content: &str,
    ops: &[HashEditOp],
    options: &HashEditOptions,
) -> Result<HashEditResult, HashEditError> {
    let mut lines = split_lines_preserve(content);
    let lines_before = lines.len();
    let eol = detect_line_ending(content);
    let had_trailing_newline = content.ends_with('\n') || content.is_empty();

    if ops.is_empty() {
        return Ok(HashEditResult {
            ops_applied: 0,
            lines_before,
            lines_after: lines_before,
            updated_content: content.to_string(),
            relocated_anchors: Vec::new(),
        });
    }

    let base_lines = base.map(split_lines_preserve);
    let line_hashes: Vec<String> = lines.iter().map(|l| line_hash3(l)).collect();

    let mut resolved = Vec::with_capacity(ops.len());
    for (orig_idx, op) in ops.iter().enumerate() {
        resolved.push(resolve_op(
            base_lines.as_deref(),
            &lines,
            &line_hashes,
            orig_idx,
            op,
            options,
        )?);
    }

    check_overlapping_ops(&resolved)?;

    let relocated_anchors: Vec<RelocatedAnchor> = resolved
        .iter()
        .filter_map(|r| r.relocated.clone())
        .collect();

    // Apply strictly bottom-to-top. At equal anchor lines:
    // InsertAfter -> Span (Replace/Delete) -> InsertBefore, breaking ties by reverse orig_idx.
    resolved.sort_by(|a, b| {
        b.start_line
            .cmp(&a.start_line)
            .then_with(|| b.placement.cmp(&a.placement))
            .then_with(|| b.end_line.cmp(&a.end_line))
            .then_with(|| b.orig_idx.cmp(&a.orig_idx))
    });

    for item in resolved {
        match item.op {
            HashEditOp::ReplaceLines { replacement, .. } => {
                let new_lines = split_lines_preserve(replacement);
                lines.splice((item.start_line - 1)..item.end_line, new_lines);
            }
            HashEditOp::DeleteLines { .. } => {
                lines.drain((item.start_line - 1)..item.end_line);
            }
            HashEditOp::InsertAfter { content: added, .. } => {
                let new_lines = split_lines_preserve(added);
                let insert_at = item.start_line.min(lines.len());
                lines.splice(insert_at..insert_at, new_lines);
            }
            HashEditOp::InsertBefore { content: added, .. } => {
                let new_lines = split_lines_preserve(added);
                let insert_at = item.start_line.saturating_sub(1).min(lines.len());
                lines.splice(insert_at..insert_at, new_lines);
            }
        }
    }

    let lines_after = lines.len();
    let mut updated_content = lines.join(eol);
    if !lines.is_empty() && had_trailing_newline {
        updated_content.push_str(eol);
    }

    if options.validate_delimiters {
        validate_delimiter_delta(content, &updated_content, options.delimiter_mode)?;
    }

    Ok(HashEditResult {
        ops_applied: ops.len(),
        lines_before,
        lines_after,
        updated_content,
        relocated_anchors,
    })
}

fn check_overlapping_ops(resolved: &[ResolvedOp<'_>]) -> Result<(), HashEditError> {
    let mut spans: Vec<&ResolvedOp<'_>> = resolved
        .iter()
        .filter(|r| r.placement == OpPlacement::Span)
        .collect();
    spans.sort_by(|a, b| {
        a.start_line
            .cmp(&b.start_line)
            .then_with(|| a.end_line.cmp(&b.end_line))
            .then_with(|| a.orig_idx.cmp(&b.orig_idx))
    });
    for pair in spans.windows(2) {
        if pair[1].start_line <= pair[0].end_line {
            return Err(HashEditError::OverlappingEdits {
                line: pair[1].start_line,
            });
        }
    }

    for ins in resolved.iter().filter(|r| r.placement != OpPlacement::Span) {
        for span in &spans {
            if matches!(span.op, HashEditOp::DeleteLines { .. })
                && ins.start_line >= span.start_line
                && ins.start_line <= span.end_line
            {
                return Err(HashEditError::OverlappingEdits {
                    line: ins.start_line,
                });
            }
            if ins.start_line > span.start_line && ins.start_line < span.end_line {
                return Err(HashEditError::OverlappingEdits {
                    line: ins.start_line,
                });
            }
            if ins.placement == OpPlacement::InsertAfter
                && ins.start_line == span.start_line
                && span.end_line > span.start_line
            {
                return Err(HashEditError::OverlappingEdits {
                    line: ins.start_line,
                });
            }
            if ins.placement == OpPlacement::InsertBefore
                && ins.start_line == span.end_line
                && span.end_line > span.start_line
            {
                return Err(HashEditError::OverlappingEdits {
                    line: ins.start_line,
                });
            }
        }
    }

    // Reject exact duplicate insert ops at the same line.
    let mut inserts: Vec<&ResolvedOp<'_>> = resolved
        .iter()
        .filter(|r| r.placement != OpPlacement::Span)
        .collect();
    inserts.sort_by(|a, b| {
        a.start_line
            .cmp(&b.start_line)
            .then_with(|| a.placement.cmp(&b.placement))
            .then_with(|| a.orig_idx.cmp(&b.orig_idx))
    });
    for pair in inserts.windows(2) {
        if pair[0].start_line == pair[1].start_line && pair[0].op == pair[1].op {
            return Err(HashEditError::OverlappingEdits {
                line: pair[1].start_line,
            });
        }
    }

    Ok(())
}

/// Verify and apply a batch of `HashEditOp`s atomically to a file on disk.
pub fn apply_hash_edits_file(
    path: &Path,
    ops: &[HashEditOp],
) -> Result<HashEditResult, HashEditError> {
    let original = fs::read_to_string(path).map_err(|e| HashEditError::Io(e.to_string()))?;
    let options = HashEditOptions::for_path(path);
    let result = apply_hash_edits_with_options(&original, ops, &options)?;
    if result.ops_applied == 0 || result.updated_content == original {
        return Ok(result);
    }
    atomic_write_file(path, &result.updated_content)?;
    Ok(result)
}

pub(crate) fn atomic_write_file(path: &Path, content: &str) -> Result<(), HashEditError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.exists() {
        fs::create_dir_all(parent).map_err(|e| HashEditError::Io(e.to_string()))?;
    }
    let mut tmp = NamedTempFile::new_in(parent).map_err(|e| HashEditError::Io(e.to_string()))?;
    tmp.write_all(content.as_bytes())
        .map_err(|e| HashEditError::Io(e.to_string()))?;
    tmp.flush().map_err(|e| HashEditError::Io(e.to_string()))?;
    tmp.persist(path)
        .map_err(|e| HashEditError::Io(e.error.to_string()))?;
    Ok(())
}

/// Validate that `()`, `[]`, and `{}` are balanced outside strings, chars, and comments.
pub fn validate_balanced_delimiters(
    content: &str,
    mode: DelimiterMode,
) -> Result<(), DelimiterError> {
    let mut scanner = DelimiterScanner::new(content, mode);
    scanner.scan()
}

/// Validate delimiters in `after`, allowing edits that preserve or fix an already-broken file while
/// rejecting any newly introduced delimiter imbalance.
pub fn validate_delimiter_delta(
    before: &str,
    after: &str,
    mode: DelimiterMode,
) -> Result<(), DelimiterError> {
    match validate_balanced_delimiters(after, mode) {
        Ok(()) => Ok(()),
        Err(after_err) => {
            if validate_balanced_delimiters(before, mode).is_ok() {
                Err(after_err)
            } else {
                // Before was already unbalanced; fail if `after` still fails at a new discrepancy.
                let before_err = validate_balanced_delimiters(before, mode).err();
                if before_err.as_ref().map(|e| (&e.delimiter, &e.expected))
                    == Some((&after_err.delimiter, &after_err.expected))
                {
                    Ok(())
                } else {
                    Err(after_err)
                }
            }
        }
    }
}

struct DelimiterScanner<'a> {
    bytes: &'a [u8],
    src: &'a str,
    mode: DelimiterMode,
    pos: usize,
    line: usize,
    col: usize,
    stack: Vec<(char, usize, usize)>,
    template_depths: Vec<usize>,
}

impl<'a> DelimiterScanner<'a> {
    fn new(src: &'a str, mode: DelimiterMode) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            mode,
            pos: 0,
            line: 1,
            col: 1,
            stack: Vec::new(),
            template_depths: Vec::new(),
        }
    }

    fn peek_byte(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn prev_byte(&self) -> Option<u8> {
        self.pos
            .checked_sub(1)
            .and_then(|i| self.bytes.get(i).copied())
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_line_comment(&mut self) {
        while let Some(b) = self.peek_byte(0) {
            if b == b'\n' {
                break;
            }
            self.advance_char();
        }
    }

    fn skip_block_comment(&mut self, nested: bool) {
        // Consumes opening `/*`
        self.advance_char();
        self.advance_char();
        let mut depth = 1usize;
        while self.pos < self.bytes.len() && depth > 0 {
            if nested && self.peek_byte(0) == Some(b'/') && self.peek_byte(1) == Some(b'*') {
                self.advance_char();
                self.advance_char();
                depth += 1;
            } else if self.peek_byte(0) == Some(b'*') && self.peek_byte(1) == Some(b'/') {
                self.advance_char();
                self.advance_char();
                depth -= 1;
            } else {
                self.advance_char();
            }
        }
    }

    fn skip_quoted(&mut self, quote: u8, multiline: bool) {
        self.advance_char(); // opening quote
        while let Some(b) = self.peek_byte(0) {
            if b == b'\\' {
                self.advance_char();
                let _ = self.advance_char();
                continue;
            }
            if !multiline && b == b'\n' {
                break;
            }
            if b == quote {
                self.advance_char();
                break;
            }
            self.advance_char();
        }
    }

    fn skip_triple_quoted(&mut self, quote: u8) {
        self.advance_char();
        self.advance_char();
        self.advance_char();
        while self.pos < self.bytes.len() {
            if self.peek_byte(0) == Some(b'\\') {
                self.advance_char();
                let _ = self.advance_char();
                continue;
            }
            if self.peek_byte(0) == Some(quote)
                && self.peek_byte(1) == Some(quote)
                && self.peek_byte(2) == Some(quote)
            {
                self.advance_char();
                self.advance_char();
                self.advance_char();
                break;
            }
            self.advance_char();
        }
    }

    fn try_skip_rust_raw_string(&mut self) -> bool {
        if self.peek_byte(0) != Some(b'r') {
            return false;
        }
        if let Some(prev) = self.prev_byte()
            && (prev.is_ascii_alphanumeric() || prev == b'_')
            && prev != b'b'
            && prev != b'c'
        {
            return false;
        }
        let mut hashes = 0usize;
        while self.peek_byte(1 + hashes) == Some(b'#') {
            hashes += 1;
        }
        if self.peek_byte(1 + hashes) != Some(b'"') {
            return false;
        }
        // Consume `r`, `#*`, `"`
        for _ in 0..(2 + hashes) {
            self.advance_char();
        }
        while self.pos < self.bytes.len() {
            if self.peek_byte(0) == Some(b'"') {
                let mut matched = true;
                for h in 1..=hashes {
                    if self.peek_byte(h) != Some(b'#') {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    for _ in 0..=hashes {
                        self.advance_char();
                    }
                    return true;
                }
            }
            self.advance_char();
        }
        true
    }

    fn skip_rust_single_quote(&mut self) {
        // Check if this is a char literal vs a lifetime `'a` / `'static`.
        let rest = &self.src[self.pos + 1..];
        if let Some(first) = rest.chars().next() {
            if first == '\\' {
                // Escaped char literal such as `'\''`, `'\\'`, `'\n'`, `'\u{1234}'`
                let after_slash = &rest[1..];
                if let Some(ch) = after_slash.chars().next() {
                    let close_offset = after_slash[ch.len_utf8()..].find('\'');
                    let nl_offset = after_slash.find('\n');
                    if let Some(co) = close_offset
                        && co <= 12
                        && nl_offset.is_none_or(|nl| co < nl)
                    {
                        self.advance_char(); // '
                        self.advance_char(); // \
                        self.advance_char(); // escaped start
                        while self.pos < self.bytes.len() && self.peek_byte(0) != Some(b'\'') {
                            self.advance_char();
                        }
                        let _ = self.advance_char(); // closing '
                        return;
                    }
                }
            } else if first != '\'' && first != '\n' {
                let after_first = &rest[first.len_utf8()..];
                if after_first.starts_with('\'') {
                    // Single char literal `'x'`
                    self.advance_char();
                    self.advance_char();
                    self.advance_char();
                    return;
                }
            }
        }
        // Lifetime token: consume only `'`
        self.advance_char();
    }

    fn scan_ts_template_literal(&mut self, consume_backtick: bool) {
        if consume_backtick {
            self.advance_char();
        }
        while let Some(b) = self.peek_byte(0) {
            if b == b'\\' {
                self.advance_char();
                let _ = self.advance_char();
                continue;
            }
            if b == b'`' {
                self.advance_char();
                break;
            }
            if b == b'$' && self.peek_byte(1) == Some(b'{') {
                let brace_line = self.line;
                let brace_col = self.col + 1;
                self.advance_char(); // $
                self.advance_char(); // {
                self.template_depths.push(self.stack.len());
                self.stack.push(('{', brace_line, brace_col));
                break;
            }
            self.advance_char();
        }
    }

    fn handle_closing_delimiter(&mut self, close: char) -> Result<(), DelimiterError> {
        let line = self.line;
        let col = self.col;
        self.advance_char();
        let Some((open, open_line, open_col)) = self.stack.pop() else {
            return Err(DelimiterError {
                delimiter: close,
                expected: None,
                line,
                column: col,
                message: format!("unexpected closing '{close}' with no matching opener"),
            });
        };
        let expected = matching_close(open);
        if close != expected {
            return Err(DelimiterError {
                delimiter: close,
                expected: Some(expected),
                line,
                column: col,
                message: format!(
                    "expected '{expected}' to close '{open}' from line {open_line}:{open_col}, found '{close}'"
                ),
            });
        }
        if close == '}' && self.template_depths.last().copied() == Some(self.stack.len()) {
            self.template_depths.pop();
            self.scan_ts_template_literal(false);
        }
        Ok(())
    }

    fn scan(&mut self) -> Result<(), DelimiterError> {
        while let Some(b) = self.peek_byte(0) {
            match b {
                b'/' if self.mode != DelimiterMode::Python && self.peek_byte(1) == Some(b'/') => {
                    self.skip_line_comment();
                }
                b'/' if self.mode != DelimiterMode::Python && self.peek_byte(1) == Some(b'*') => {
                    self.skip_block_comment(self.mode == DelimiterMode::Rust);
                }
                b'#' if matches!(self.mode, DelimiterMode::Python | DelimiterMode::Generic)
                    && self.peek_byte(1) != Some(b'[')
                    && self.peek_byte(1) != Some(b'!') =>
                {
                    self.skip_line_comment();
                }
                b'"' => {
                    if self.mode == DelimiterMode::Python
                        && self.peek_byte(1) == Some(b'"')
                        && self.peek_byte(2) == Some(b'"')
                    {
                        self.skip_triple_quoted(b'"');
                    } else {
                        self.skip_quoted(b'"', self.mode == DelimiterMode::Rust);
                    }
                }
                b'\'' => match self.mode {
                    DelimiterMode::Rust => self.skip_rust_single_quote(),
                    DelimiterMode::Python => {
                        if self.peek_byte(1) == Some(b'\'') && self.peek_byte(2) == Some(b'\'') {
                            self.skip_triple_quoted(b'\'');
                        } else {
                            self.skip_quoted(b'\'', false);
                        }
                    }
                    DelimiterMode::TypeScript | DelimiterMode::Generic => {
                        self.skip_quoted(b'\'', false);
                    }
                },
                b'`' if self.mode == DelimiterMode::TypeScript => {
                    self.scan_ts_template_literal(true);
                }
                b'r' if self.mode == DelimiterMode::Rust => {
                    if !self.try_skip_rust_raw_string() {
                        self.advance_char();
                    }
                }
                b'(' | b'[' | b'{' => {
                    let line = self.line;
                    let col = self.col;
                    self.advance_char();
                    self.stack.push((b as char, line, col));
                }
                b')' | b']' | b'}' => {
                    self.handle_closing_delimiter(b as char)?;
                }
                _ => {
                    self.advance_char();
                }
            }
        }

        if let Some((open, line, col)) = self.stack.pop() {
            return Err(DelimiterError {
                delimiter: open,
                expected: Some(matching_close(open)),
                line,
                column: col,
                message: format!(
                    "unclosed '{open}' opened at line {line}:{col} (expected '{}')",
                    matching_close(open)
                ),
            });
        }
        Ok(())
    }
}

const fn matching_close(open: char) -> char {
    match open {
        '(' => ')',
        '[' => ']',
        '{' => '}',
        _ => open,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashline_format_and_parse_anchor() {
        let src = "fn a() {}\nlet x = 1;\n";
        let formatted = format_hashlines(src);
        let h1 = line_hash3("fn a() {}");
        let h2 = line_hash3("let x = 1;");
        assert_eq!(formatted, format!("1:{h1}|fn a() {{}}\n2:{h2}|let x = 1;"));
        let parsed = LineAnchor::parse(&format!("2:{h2}|let x = 1;")).unwrap();
        assert_eq!(parsed.line, 2);
        assert_eq!(parsed.hash, h2);
    }

    #[test]
    fn hashline_rejects_stale_edit_with_structured_mismatch_diff() {
        let src = "fn alpha() -> i32 {\n    1\n}\n";
        let res = apply_hash_edits_str(
            src,
            &[HashEditOp::ReplaceLines {
                start_line: 2,
                start_hash: "000".to_string(),
                end_line: 2,
                end_hash: "000".to_string(),
                replacement: "    2\n".to_string(),
            }],
        );
        let err = res.expect_err("must fail on stale hash");
        match &err {
            HashEditError::StaleHash {
                line,
                expected,
                actual,
                diff,
                ..
            } => {
                assert_eq!(*line, 2);
                assert_eq!(expected, "000");
                assert_eq!(actual, &line_hash3("    1"));
                assert_eq!(diff.requested_line, 2);
                assert_eq!(diff.context_lines.len(), 3);
                assert_eq!(diff.context_lines[0].line, 1);
                assert_eq!(diff.context_lines[1].line, 2);
                assert_eq!(diff.context_lines[2].line, 3);
                assert!(diff.formatted.contains(&format!(">>> 2:{actual}|    1")));
            }
            other => panic!("unexpected error variant: {other:?}"),
        }
    }

    #[test]
    fn hashline_three_way_recovers_shifted_anchors_without_target_mutation() {
        let base = "fn alpha() -> i32 {\n    let v = 1;\n    v\n}\nfn beta() -> i32 {\n    2\n}\n";
        // Two comment lines inserted at top -> lines 1..=7 shifted to 3..=9, and duplicate `}` exists.
        let current = "// header 1\n// header 2\nfn alpha() -> i32 {\n    let v = 1;\n    v\n}\nfn beta() -> i32 {\n    2\n}\n";
        let h_close = line_hash3("}");
        let h_ret = line_hash3("    let v = 1;");

        let ops = vec![
            HashEditOp::ReplaceLines {
                start_line: 2,
                start_hash: h_ret,
                end_line: 2,
                end_hash: line_hash3("    let v = 1;"),
                replacement: "    let v = 42;".to_string(),
            },
            HashEditOp::InsertBefore {
                anchor_line: 4,
                anchor_hash: h_close,
                content: "    // closing alpha".to_string(),
            },
        ];

        let res = apply_hash_edits_3way(base, current, &ops, &HashEditOptions::default())
            .expect("3-way shift recovery succeeds");
        assert_eq!(res.relocated_anchors.len(), 2);
        assert_eq!(res.relocated_anchors[0].line_delta, 2);
        assert!(
            res.updated_content
                .contains("    let v = 42;\n    v\n    // closing alpha\n}")
        );
        assert!(
            res.updated_content
                .contains("fn beta() -> i32 {\n    2\n}\n")
        );
    }

    #[test]
    fn hashline_three_way_rejects_when_target_line_mutated() {
        let base = "fn alpha() -> i32 {\n    let v = 1;\n    v\n}\n";
        let current = "// header\nfn alpha() -> i32 {\n    let v = 99;\n    v\n}\n";
        let ops = vec![HashEditOp::replace_line(
            2,
            line_hash3("    let v = 1;"),
            "    let v = 42;",
        )];
        let err = apply_hash_edits_3way(base, current, &ops, &HashEditOptions::default())
            .expect_err("mutated target must not recover");
        assert!(matches!(err, HashEditError::StaleHash { .. }));
    }

    #[test]
    fn hashline_compact_patch_supports_all_ops_and_multiline() {
        let src = "line 1\nline 2\nline 3\nline 4\n";
        let patch = format!(
            "=1:{}|LINE 1\n^2:{}|// before 2\n+2:{}|// after 2\n-4:{}\n~3:{}..3:{}|line 3a\n|line 3b\n",
            line_hash3("line 1"),
            line_hash3("line 2"),
            line_hash3("line 2"),
            line_hash3("line 4"),
            line_hash3("line 3"),
            line_hash3("line 3"),
        );
        let res = apply_compact_patch_str(src, &patch).expect("compact patch applies");
        assert_eq!(
            res.updated_content,
            "LINE 1\n// before 2\nline 2\n// after 2\nline 3a\nline 3b\n"
        );
    }

    #[test]
    fn hashline_delimiter_validator_handles_rust_python_ts_and_rejects_imbalance() {
        let valid_rust = r##"
fn demo<'a>(c: char) -> &'a str {
    let s = r#"unbalanced ("#;
    if c == '(' || c == '\'' { return s; }
    // comment )
    "ok"
}
"##;
        validate_balanced_delimiters(valid_rust, DelimiterMode::Rust).unwrap();

        let invalid_rust = "fn broken() {\n    let x = vec![1, 2;\n}\n";
        let err = validate_balanced_delimiters(invalid_rust, DelimiterMode::Rust)
            .expect_err("mismatched ] / }");
        assert_eq!(err.delimiter, '}');
        assert_eq!(err.expected, Some(']'));

        let valid_ts = "const msg = `sum(${fn(a, ')')}) }`;";
        validate_balanced_delimiters(valid_ts, DelimiterMode::TypeScript).unwrap();

        let valid_py = "def f(x):\n    s = '''((( '''\n    # )\n    return (x + 1)\n";
        validate_balanced_delimiters(valid_py, DelimiterMode::Python).unwrap();
    }

    #[test]
    fn hashline_preserves_crlf_and_applies_multi_op_batch() {
        let src = "line one\r\nline two\r\nline three\r\n";
        let h1 = line_hash3("line one");
        let h3 = line_hash3("line three");
        let res = apply_hash_edits_str(
            src,
            &[
                HashEditOp::ReplaceLines {
                    start_line: 1,
                    start_hash: h1.clone(),
                    end_line: 1,
                    end_hash: h1,
                    replacement: "LINE ONE".to_string(),
                },
                HashEditOp::InsertAfter {
                    anchor_line: 3,
                    anchor_hash: h3,
                    content: "line four".to_string(),
                },
            ],
        )
        .expect("batch succeeds");
        assert_eq!(
            res.updated_content,
            "LINE ONE\r\nline two\r\nline three\r\nline four\r\n"
        );
    }

    #[test]
    fn hashline_rejects_overlapping_ranges() {
        let src = "a\nb\nc\n";
        let ha = line_hash3("a");
        let hb = line_hash3("b");
        let hc = line_hash3("c");
        let res = apply_hash_edits_str(
            src,
            &[
                HashEditOp::ReplaceLines {
                    start_line: 1,
                    start_hash: ha,
                    end_line: 2,
                    end_hash: hb.clone(),
                    replacement: "x".to_string(),
                },
                HashEditOp::ReplaceLines {
                    start_line: 2,
                    start_hash: hb,
                    end_line: 3,
                    end_hash: hc,
                    replacement: "y".to_string(),
                },
            ],
        );
        assert!(matches!(
            res,
            Err(HashEditError::OverlappingEdits { line: 2 })
        ));
    }

    #[test]
    fn hashline_handles_empty_file_insert_and_atomic_disk_write() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.txt");
        fs::write(&path, "").unwrap();
        let res = apply_hash_edits_file(
            &path,
            &[HashEditOp::InsertBefore {
                anchor_line: 0,
                anchor_hash: "000".to_string(),
                content: "hello\nworld".to_string(),
            }],
        )
        .unwrap();
        assert_eq!(res.lines_after, 2);
        assert_eq!(fs::read_to_string(&path).unwrap(), "hello\nworld\n");
    }
}
