use omp_core::error::OmpError;
use thiserror::Error;

/// Errors returned by Stage 4 lazy power toolsets (`browser`, `ssh`, `docs`).
#[derive(Debug, Error)]
pub enum ToolsetError {
    #[error("invalid argument: {0}")]
    InvalidArg(String),

    #[error("path escapes workspace boundary: {0}")]
    UnsafePath(String),

    #[error("SSRF protection blocked URL '{0}'")]
    SsrfBlocked(String),

    #[error("read-only SQLite policy violation: {0}")]
    ReadOnlyViolation(String),

    #[error("command '{command}' failed (exit={code:?}): {stderr}")]
    CommandFailed {
        command: String,
        code: Option<i32>,
        stderr: String,
    },

    #[error("CDP protocol error: {0}")]
    CdpProtocol(String),

    #[error("session '{0}' not found")]
    SessionNotFound(String),

    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("{0}")]
    Other(String),
}

pub type ToolsetResult<T> = std::result::Result<T, ToolsetError>;

impl From<ToolsetError> for OmpError {
    fn from(err: ToolsetError) -> Self {
        match err {
            ToolsetError::UnsafePath(path) => Self::UnsafePath(path),
            ToolsetError::InvalidArg(msg)
            | ToolsetError::SsrfBlocked(msg)
            | ToolsetError::ReadOnlyViolation(msg) => Self::InvalidArgs {
                tool: "load_toolset".to_string(),
                message: msg,
            },
            ToolsetError::Sqlite(e) => Self::Sqlite(e),
            ToolsetError::Json(e) => Self::Json(e),
            ToolsetError::Io(e) => Self::Io(e),
            other => Self::Provider {
                provider: "omp-toolsets".to_string(),
                message: other.to_string(),
            },
        }
    }
}
