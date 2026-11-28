//! Stage 3 git worktree isolation, 3-way conflict-aware document rebase, and command sandboxing.

pub mod rebase;
pub mod sandbox;
pub mod worktree;

pub use rebase::{
    ByteRange, DEFAULT_DIFF_DEADLINE, DocumentRebaser, RebaseConflict, RebaseError, RebaseOutcome,
    RebaseResult, RevisionedDocument, TextEdit, apply_text_edits,
};
pub use sandbox::{
    CommandSandboxPolicy, DEFAULT_COMMAND_TIMEOUT, DEFAULT_MAX_OUTPUT_BYTES, ResourceLimits,
    SandboxError, SandboxOutput, SandboxResult,
};
pub use worktree::{
    IsolatedWorktree, MergeBackReport, MergeConflict, WorktreeChangeKind, WorktreeChangedFile,
    WorktreeDiffStat, WorktreeError, WorktreeFileStat, WorktreeManager, WorktreeResult,
};
