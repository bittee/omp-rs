//! Stage 3 LSP, write-gated diagnostics ledger, and DAP client.

pub mod client;
pub mod dap;
pub mod error;
pub mod framing;
pub mod ledger;
pub mod pool;

pub use client::{
    BatchDiagnosticsReport, DegradedServer, LspClient, PublishDiagnosticsParams, TextDocumentEdit,
    TextEdit, VersionedUri, WorkspaceEdit, WriteGatedLsp, WrittenFile,
};
pub use dap::{
    Breakpoint, ContinueResult, DapClient, DapEvent, DapLaunchConfig, DapSessionManager, DapSource,
    EvaluateResult, SourceBreakpoint, StackFrame,
};
pub use error::{LspError, LspResult};
pub use framing::{
    MAX_HEADER_BYTES, MAX_MESSAGE_BYTES, read_frame, read_raw_frame, write_frame, write_raw_frame,
};
pub use ledger::{
    ClearedDiagnostic, Diagnostic, DiagnosticCode, DiagnosticDelta, DiagnosticKey,
    DiagnosticRecord, DiagnosticSeverity, DiagnosticsLedger, Position, Range,
    diagnostic_fingerprint, normalize_uri, path_to_uri,
};
pub use pool::{BackoffStatus, CRASH_BACKOFF, LspPool, LspPoolKey, LspServerSpec, PoolStatus};
