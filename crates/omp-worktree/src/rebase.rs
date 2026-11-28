//! Conflict-aware 3-way document rebase powered by `similar` Myers diff with a bounded deadline.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use similar::{Algorithm, DiffOp, TextDiff};
use thiserror::Error;

/// Default Myers diff time budget (50ms) to bound worst-case edit graph searches.
pub const DEFAULT_DIFF_DEADLINE: Duration = Duration::from_millis(50);

/// Errors returned by [`DocumentRebaser`] and [`ByteRange`] / [`TextEdit`] validation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum RebaseError {
    #[error("invalid byte range {start}..{end} (start must be <= end)")]
    InvalidRange { start: usize, end: usize },

    #[error("byte range {start}..{end} out of bounds for document of length {len}")]
    OutOfBounds {
        start: usize,
        end: usize,
        len: usize,
    },

    #[error("byte offset {offset} is not a valid UTF-8 character boundary")]
    InvalidCharBoundary { offset: usize },

    #[error("edit set contains overlapping edits at {first:?} and {second:?}")]
    OverlappingEditSet { first: ByteRange, second: ByteRange },

    #[error("revision mismatch: expected base revision {expected}, got {actual}")]
    RevisionMismatch { expected: u64, actual: u64 },

    #[error("invalid revision order: base revision {base} exceeds current revision {current}")]
    InvalidRevisionOrder { base: u64, current: u64 },

    #[error("document content hash mismatch at revision {revision}")]
    ContentHashMismatch { revision: u64 },
}

pub type RebaseResult<T> = std::result::Result<T, RebaseError>;

/// Half-open UTF-8 byte range `[start, end)` within a document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ByteRange {
    pub start: usize,
    pub end: usize,
}

impl ByteRange {
    /// Creates a validated byte range with `start <= end`.
    pub fn new(start: usize, end: usize) -> RebaseResult<Self> {
        if start > end {
            return Err(RebaseError::InvalidRange { start, end });
        }
        Ok(Self { start, end })
    }

    /// Creates a zero-width insertion range at `offset`.
    pub const fn point(offset: usize) -> Self {
        Self {
            start: offset,
            end: offset,
        }
    }

    pub const fn len(self) -> usize {
        self.end - self.start
    }

    pub const fn is_empty(self) -> bool {
        self.start == self.end
    }

    /// Returns `true` when two ranges conflict:
    /// - Two non-empty ranges overlap iff `self.start < other.end && other.start < self.end`.
    /// - An insertion point `[p, p)` conflicts with a non-empty `[s, e)` iff `s < p && p < e`.
    /// - Two insertion points conflict iff they target the exact same byte offset.
    pub const fn overlaps(self, other: Self) -> bool {
        match (self.is_empty(), other.is_empty()) {
            (true, true) => self.start == other.start,
            (true, false) => other.start < self.start && self.start < other.end,
            (false, true) => self.start < other.start && other.start < self.end,
            (false, false) => self.start < other.end && other.start < self.end,
        }
    }

    /// Validates that `self` lies within `text` on UTF-8 character boundaries.
    pub fn validate_against(self, text: &str) -> RebaseResult<()> {
        if self.start > self.end {
            return Err(RebaseError::InvalidRange {
                start: self.start,
                end: self.end,
            });
        }
        if self.end > text.len() {
            return Err(RebaseError::OutOfBounds {
                start: self.start,
                end: self.end,
                len: text.len(),
            });
        }
        if !text.is_char_boundary(self.start) {
            return Err(RebaseError::InvalidCharBoundary { offset: self.start });
        }
        if !text.is_char_boundary(self.end) {
            return Err(RebaseError::InvalidCharBoundary { offset: self.end });
        }
        Ok(())
    }

    /// Returns the union span covering both `self` and `other`.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        let start = if self.start < other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end > other.end {
            self.end
        } else {
            other.end
        };
        Self { start, end }
    }
}

/// A deterministic UTF-8 byte-range replacement against a base document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextEdit {
    pub range: ByteRange,
    pub replacement: String,
}

impl TextEdit {
    pub fn new(range: ByteRange, replacement: impl Into<String>) -> Self {
        Self {
            range,
            replacement: replacement.into(),
        }
    }

    pub fn replace(start: usize, end: usize, replacement: impl Into<String>) -> RebaseResult<Self> {
        Ok(Self::new(ByteRange::new(start, end)?, replacement))
    }

    pub fn insert(offset: usize, text: impl Into<String>) -> Self {
        Self::new(ByteRange::point(offset), text)
    }

    pub fn delete(start: usize, end: usize) -> RebaseResult<Self> {
        Self::replace(start, end, String::new())
    }
}

/// Snapshot of a document at a monotonic revision with Blake3 integrity hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RevisionedDocument {
    pub revision: u64,
    pub content: String,
    pub blake3_hash: String,
}

impl RevisionedDocument {
    pub fn new(revision: u64, content: impl Into<String>) -> Self {
        let content = content.into();
        let blake3_hash = blake3::hash(content.as_bytes()).to_hex().to_string();
        Self {
            revision,
            content,
            blake3_hash,
        }
    }

    pub fn verify_hash(&self) -> RebaseResult<()> {
        let actual = blake3::hash(self.content.as_bytes()).to_hex().to_string();
        if actual == self.blake3_hash {
            Ok(())
        } else {
            Err(RebaseError::ContentHashMismatch {
                revision: self.revision,
            })
        }
    }
}

/// Detailed overlap report when two subagents modify overlapping base ranges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RebaseConflict {
    pub base_range: ByteRange,
    pub current_range: ByteRange,
    pub incoming_range: ByteRange,
    pub base_text: String,
    pub current_text: String,
    pub incoming_text: String,
}

/// Outcome of a 3-way document rebase attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum RebaseOutcome {
    Merged {
        content: String,
        revision: u64,
        rebased_edits: Vec<TextEdit>,
        applied_incoming: usize,
    },
    Conflict {
        conflicts: Vec<RebaseConflict>,
    },
}

/// 3-way document rebaser using `similar` Myers diff with a configurable deadline.
#[derive(Debug, Clone, Copy)]
pub struct DocumentRebaser {
    diff_deadline: Duration,
}

impl Default for DocumentRebaser {
    fn default() -> Self {
        Self::new()
    }
}

impl DocumentRebaser {
    pub const fn new() -> Self {
        Self {
            diff_deadline: DEFAULT_DIFF_DEADLINE,
        }
    }

    pub const fn with_deadline(diff_deadline: Duration) -> Self {
        Self { diff_deadline }
    }

    pub const fn diff_deadline(&self) -> Duration {
        self.diff_deadline
    }

    /// Computes minimal line-aligned `TextEdit` operations transforming `base` into `modified`.
    pub fn diff_edits(&self, base: &str, modified: &str) -> Vec<TextEdit> {
        if base == modified {
            return Vec::new();
        }

        let mut cfg = TextDiff::configure();
        cfg.algorithm(Algorithm::Myers);
        if let Some(deadline) = Instant::now().checked_add(self.diff_deadline) {
            cfg.deadline(deadline);
        }

        let diff = cfg.diff_lines(base, modified);
        let old_slices = diff.old_slices();
        let new_slices = diff.new_slices();

        // Precompute exact UTF-8 byte offsets for every line in `base`.
        let mut old_offsets = Vec::with_capacity(old_slices.len() + 1);
        let mut acc = 0usize;
        old_offsets.push(0);
        for slice in old_slices {
            acc += slice.len();
            old_offsets.push(acc);
        }

        let mut edits = Vec::new();
        for op in diff.ops() {
            match *op {
                DiffOp::Equal { .. } => {}
                DiffOp::Delete {
                    old_index, old_len, ..
                } => {
                    let start = old_offsets[old_index];
                    let end = old_offsets[old_index + old_len];
                    edits.push(TextEdit::new(ByteRange { start, end }, String::new()));
                }
                DiffOp::Insert {
                    old_index,
                    new_index,
                    new_len,
                } => {
                    let offset = old_offsets[old_index];
                    let replacement = new_slices[new_index..new_index + new_len].concat();
                    edits.push(TextEdit::new(ByteRange::point(offset), replacement));
                }
                DiffOp::Replace {
                    old_index,
                    old_len,
                    new_index,
                    new_len,
                } => {
                    let start = old_offsets[old_index];
                    let end = old_offsets[old_index + old_len];
                    let replacement = new_slices[new_index..new_index + new_len].concat();
                    edits.push(TextEdit::new(ByteRange { start, end }, replacement));
                }
            }
        }
        edits
    }

    /// Performs a revision-checked 3-way rebase of `incoming_content` (authored against
    /// `incoming_base_rev`) onto `current` using `base` as the common ancestor.
    pub fn rebase_three_way(
        &self,
        base: &RevisionedDocument,
        current: &RevisionedDocument,
        incoming_base_rev: u64,
        incoming_content: &str,
    ) -> RebaseResult<RebaseOutcome> {
        validate_revisions(base, current, incoming_base_rev)?;
        let incoming_edits = self.diff_edits(&base.content, incoming_content);
        self.rebase_edits_inner(base, current, &incoming_edits)
    }

    /// Performs a revision-checked 3-way rebase of explicit [`TextEdit`]s authored against
    /// `incoming_base_rev` onto `current` using `base` as the common ancestor.
    pub fn rebase_edits(
        &self,
        base: &RevisionedDocument,
        current: &RevisionedDocument,
        incoming_base_rev: u64,
        incoming_edits: &[TextEdit],
    ) -> RebaseResult<RebaseOutcome> {
        validate_revisions(base, current, incoming_base_rev)?;
        self.rebase_edits_inner(base, current, incoming_edits)
    }

    /// Performs a 3-way rebase directly between two validated edit sets relative to `base`.
    pub fn rebase_edit_sets(
        &self,
        base: &str,
        base_revision: u64,
        current_edits: &[TextEdit],
        incoming_edits: &[TextEdit],
    ) -> RebaseResult<RebaseOutcome> {
        let sorted_current = validate_and_sort_edits(base, current_edits)?;
        let sorted_incoming = validate_and_sort_edits(base, incoming_edits)?;
        Ok(merge_disjoint_edit_sets(
            base,
            base_revision,
            &sorted_current,
            &sorted_incoming,
        ))
    }

    fn rebase_edits_inner(
        &self,
        base: &RevisionedDocument,
        current: &RevisionedDocument,
        incoming_edits: &[TextEdit],
    ) -> RebaseResult<RebaseOutcome> {
        let sorted_incoming = validate_and_sort_edits(&base.content, incoming_edits)?;

        // Fast-forward: current matches base at the exact revision.
        if base.revision == current.revision && base.content == current.content {
            let content = apply_sorted_edits(&base.content, &sorted_incoming);
            return Ok(RebaseOutcome::Merged {
                content,
                revision: current.revision + 1,
                applied_incoming: sorted_incoming.len(),
                rebased_edits: sorted_incoming,
            });
        }

        let sorted_current = self.diff_edits(&base.content, &current.content);
        let sorted_current = validate_and_sort_edits(&base.content, &sorted_current)?;
        Ok(merge_disjoint_edit_sets(
            &base.content,
            current.revision,
            &sorted_current,
            &sorted_incoming,
        ))
    }
}

/// Applies a set of non-overlapping [`TextEdit`]s to `base`.
pub fn apply_text_edits(base: &str, edits: &[TextEdit]) -> RebaseResult<String> {
    let sorted = validate_and_sort_edits(base, edits)?;
    Ok(apply_sorted_edits(base, &sorted))
}

fn validate_revisions(
    base: &RevisionedDocument,
    current: &RevisionedDocument,
    incoming_base_rev: u64,
) -> RebaseResult<()> {
    base.verify_hash()?;
    current.verify_hash()?;
    if incoming_base_rev != base.revision {
        return Err(RebaseError::RevisionMismatch {
            expected: base.revision,
            actual: incoming_base_rev,
        });
    }
    if base.revision > current.revision {
        return Err(RebaseError::InvalidRevisionOrder {
            base: base.revision,
            current: current.revision,
        });
    }
    Ok(())
}

fn validate_and_sort_edits(base: &str, edits: &[TextEdit]) -> RebaseResult<Vec<TextEdit>> {
    let mut sorted = edits.to_vec();
    for edit in &sorted {
        edit.range.validate_against(base)?;
    }
    sorted.sort_by_key(|e| (e.range.start, e.range.end));
    for pair in sorted.windows(2) {
        if pair[0].range.overlaps(pair[1].range) {
            return Err(RebaseError::OverlappingEditSet {
                first: pair[0].range,
                second: pair[1].range,
            });
        }
    }
    Ok(sorted)
}

fn merge_disjoint_edit_sets(
    base: &str,
    current_revision: u64,
    sorted_current: &[TextEdit],
    sorted_incoming: &[TextEdit],
) -> RebaseOutcome {
    let mut conflicts = Vec::new();
    for cur in sorted_current {
        for inc in sorted_incoming {
            if cur.range.overlaps(inc.range) {
                let base_range = cur.range.union(inc.range);
                conflicts.push(RebaseConflict {
                    base_range,
                    current_range: cur.range,
                    incoming_range: inc.range,
                    base_text: base[base_range.start..base_range.end].to_string(),
                    current_text: cur.replacement.clone(),
                    incoming_text: inc.replacement.clone(),
                });
            }
        }
    }

    if !conflicts.is_empty() {
        conflicts.sort_by_key(|c| (c.base_range.start, c.base_range.end));
        return RebaseOutcome::Conflict { conflicts };
    }

    let rebased_edits = shift_incoming_edits(sorted_current, sorted_incoming);
    let mut combined = Vec::with_capacity(sorted_current.len() + sorted_incoming.len());
    combined.extend_from_slice(sorted_current);
    combined.extend_from_slice(sorted_incoming);
    combined.sort_by_key(|e| (e.range.start, e.range.end));

    let content = apply_sorted_edits(base, &combined);
    RebaseOutcome::Merged {
        content,
        revision: current_revision + 1,
        rebased_edits,
        applied_incoming: sorted_incoming.len(),
    }
}

fn shift_incoming_edits(
    sorted_current: &[TextEdit],
    sorted_incoming: &[TextEdit],
) -> Vec<TextEdit> {
    let mut rebased = Vec::with_capacity(sorted_incoming.len());
    for inc in sorted_incoming {
        let mut shift: isize = 0;
        for cur in sorted_current {
            if precedes_in_base(cur.range, inc.range) {
                let old_len = cur.range.len().cast_signed();
                let new_len = cur.replacement.len().cast_signed();
                shift += new_len - old_len;
            }
        }
        let start = apply_offset_shift(inc.range.start, shift);
        let end = apply_offset_shift(inc.range.end, shift);
        rebased.push(TextEdit::new(
            ByteRange { start, end },
            inc.replacement.clone(),
        ));
    }
    rebased
}

const fn precedes_in_base(cur: ByteRange, inc: ByteRange) -> bool {
    cur.end <= inc.start
}

const fn apply_offset_shift(offset: usize, shift: isize) -> usize {
    if shift >= 0 {
        offset.saturating_add(shift as usize)
    } else {
        offset.saturating_sub((-shift) as usize)
    }
}

fn apply_sorted_edits(base: &str, sorted_edits: &[TextEdit]) -> String {
    let mut out = String::with_capacity(base.len());
    let mut cursor = 0usize;
    for edit in sorted_edits {
        out.push_str(&base[cursor..edit.range.start]);
        out.push_str(&edit.replacement);
        cursor = edit.range.end;
    }
    out.push_str(&base[cursor..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_overlapping_three_way_merge_succeeds_and_shifts_rebased_edits() {
        let rebaser = DocumentRebaser::new();
        let base_text = "fn alpha() {}\nfn beta() {}\nfn gamma() {}\n";
        let current_text = "fn alpha() { 1 }\nfn beta() {}\nfn gamma() {}\n";
        let incoming_text = "fn alpha() {}\nfn beta() {}\nfn gamma() { 3 }\n";

        let base = RevisionedDocument::new(1, base_text);
        let current = RevisionedDocument::new(2, current_text);

        let outcome = rebaser
            .rebase_three_way(&base, &current, 1, incoming_text)
            .expect("rebase should succeed");

        match outcome {
            RebaseOutcome::Merged {
                content,
                revision,
                rebased_edits,
                applied_incoming,
            } => {
                assert_eq!(revision, 3);
                assert_eq!(applied_incoming, 1);
                assert_eq!(
                    content,
                    "fn alpha() { 1 }\nfn beta() {}\nfn gamma() { 3 }\n"
                );
                let reapplied = apply_text_edits(current_text, &rebased_edits)
                    .expect("rebased edits should apply cleanly to current");
                assert_eq!(reapplied, content);
            }
            RebaseOutcome::Conflict { conflicts } => {
                panic!("expected clean merge, got conflicts: {conflicts:?}");
            }
        }
    }

    #[test]
    fn overlapping_edits_report_exact_conflict_ranges() {
        let rebaser = DocumentRebaser::new();
        let base_text = "line one\nline two\nline three\n";
        let current_text = "line one\nline TWO_A\nline three\n";
        let incoming_text = "line one\nline TWO_B\nline three\n";

        let base = RevisionedDocument::new(10, base_text);
        let current = RevisionedDocument::new(11, current_text);

        let outcome = rebaser
            .rebase_three_way(&base, &current, 10, incoming_text)
            .expect("conflict should be reported as RebaseOutcome::Conflict");

        match outcome {
            RebaseOutcome::Conflict { conflicts } => {
                assert_eq!(conflicts.len(), 1);
                let c = &conflicts[0];
                assert_eq!(c.base_range, ByteRange { start: 9, end: 18 });
                assert_eq!(c.base_text, "line two\n");
                assert_eq!(c.current_text, "line TWO_A\n");
                assert_eq!(c.incoming_text, "line TWO_B\n");
            }
            RebaseOutcome::Merged { .. } => panic!("expected conflict, got Merged"),
        }
    }

    #[test]
    fn sub_line_byte_range_edits_merge_deterministically() {
        let rebaser = DocumentRebaser::new();
        let base = "let a = 1; let b = 2;";
        let current_edits = vec![TextEdit::replace(8, 9, "100").expect("valid range")];
        let incoming_edits = vec![TextEdit::replace(19, 20, "200").expect("valid range")];

        let outcome = rebaser
            .rebase_edit_sets(base, 5, &current_edits, &incoming_edits)
            .expect("disjoint sub-line byte ranges should merge");

        match outcome {
            RebaseOutcome::Merged {
                content,
                revision,
                rebased_edits,
                applied_incoming,
            } => {
                assert_eq!(revision, 6);
                assert_eq!(applied_incoming, 1);
                assert_eq!(content, "let a = 100; let b = 200;");
                assert_eq!(rebased_edits[0].range, ByteRange { start: 21, end: 22 });
                let current_doc = apply_text_edits(base, &current_edits).expect("valid");
                assert_eq!(
                    apply_text_edits(&current_doc, &rebased_edits).expect("valid"),
                    content
                );
            }
            RebaseOutcome::Conflict { .. } => panic!("unexpected conflict"),
        }
    }

    #[test]
    fn insertion_inside_replaced_range_conflicts_while_adjacent_insertion_merges() {
        let rebaser = DocumentRebaser::new();
        let base = "0123456789";

        // Insertion strictly inside replaced span -> conflict.
        let current = vec![TextEdit::replace(2, 8, "XX").expect("valid")];
        let inside_insert = vec![TextEdit::insert(5, "Y")];
        let conflict = rebaser
            .rebase_edit_sets(base, 1, &current, &inside_insert)
            .expect("conflict outcome");
        assert!(matches!(conflict, RebaseOutcome::Conflict { .. }));

        // Insertion at boundary -> non-overlapping merge.
        let boundary_insert = vec![TextEdit::insert(8, "Y")];
        let merged = rebaser
            .rebase_edit_sets(base, 1, &current, &boundary_insert)
            .expect("merged outcome");
        match merged {
            RebaseOutcome::Merged { content, .. } => assert_eq!(content, "01XXY89"),
            RebaseOutcome::Conflict { .. } => panic!("boundary insert should not conflict"),
        }
    }

    #[test]
    fn revision_mismatch_and_invalid_utf8_boundaries_are_rejected() {
        let rebaser = DocumentRebaser::new();
        let base = RevisionedDocument::new(2, "héllo\nworld\n");
        let current = RevisionedDocument::new(3, "héllo\nrust\n");

        let err = rebaser
            .rebase_three_way(&base, &current, 1, "héllo\nworld\n")
            .expect_err("stale revision must error");
        assert_eq!(
            err,
            RebaseError::RevisionMismatch {
                expected: 2,
                actual: 1
            }
        );

        let bad_edit = vec![TextEdit::replace(1, 2, "x").expect("valid range")];
        let boundary_err = rebaser
            .rebase_edits(&base, &current, 2, &bad_edit)
            .expect_err("mid-codepoint offset must error");
        assert!(matches!(
            boundary_err,
            RebaseError::InvalidCharBoundary { .. }
        ));
    }
}
