use thiserror::Error;

#[derive(Debug, Error)]
pub enum OmpError {
    #[error("stale hash anchor at {path}:{line} (expected {expected}, actual {actual})")]
    StaleHashAnchor {
        path: String,
        line: usize,
        expected: String,
        actual: String,
    },

    #[error("path escapes workspace boundary: {0}")]
    UnsafePath(String),

    #[error("unknown tool '{0}'")]
    UnknownTool(String),

    #[error("toolset '{0}' is not mounted; call load_toolset first")]
    ToolsetNotMounted(String),

    #[error("invalid tool arguments for '{tool}': {message}")]
    InvalidArgs { tool: String, message: String },

    #[error("provider error ({provider}): {message}")]
    Provider { provider: String, message: String },

    #[error("session error: {0}")]
    Session(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, OmpError>;
