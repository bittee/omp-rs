pub mod ast_edit;
pub mod engine;
pub mod hashline;

pub use ast_edit::{
    AstEditError, AstLanguage, AstMatch, AstRewrite, AstRewriteResult, SyntaxErrorNode, parse_tree,
    rewrite_ast_file, rewrite_ast_str, search_ast_pattern, validate_no_new_syntax_errors,
    validate_syntax,
};
pub use engine::{
    BatchEditError, BatchEditOptions, BatchEditReport, CommitMode, DiffHunk, DiffLine,
    DiffLineKind, EditEngine, FileDelta, FileEditOp, FileEditRequest, compute_line_delta,
};
pub use hashline::{
    AnchoredLine, DelimiterError, DelimiterMode, HashEditError, HashEditOp, HashEditOptions,
    HashEditResult, LineAnchor, MismatchDiff, RelocatedAnchor, apply_compact_patch_3way,
    apply_compact_patch_str, apply_hash_edits_3way, apply_hash_edits_file, apply_hash_edits_str,
    apply_hash_edits_with_options, format_hashline_range, format_hashlines, line_hash3,
    parse_compact_patch, validate_balanced_delimiters, validate_delimiter_delta,
};
