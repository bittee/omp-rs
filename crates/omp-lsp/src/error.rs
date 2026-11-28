use thiserror::Error;

/// Errors returned by `omp-lsp` framing, LSP pool/client, and DAP operations.
#[derive(Debug, Error)]
pub enum LspError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("framing error: {0}")]
    Framing(String),

    #[error("protocol error: {0}")]
    Protocol(String),

    #[error("timeout: {0}")]
    Timeout(String),

    #[error("language server '{server}' unavailable: {reason}")]
    ServerUnavailable { server: String, reason: String },

    #[error("language server '{server}' in crash backoff for {retry_after_secs}s")]
    CrashBackoff {
        server: String,
        retry_after_secs: u64,
    },

    #[error("DAP session '{0}' not found")]
    SessionNotFound(String),

    #[error("transport closed")]
    Closed,
}

/// Result alias for `omp-lsp`.
pub type LspResult<T> = std::result::Result<T, LspError>;
