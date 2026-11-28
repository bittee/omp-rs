//! Stage 4 lazy power toolsets: CDP browser, multiplexed SSH `ControlMaster`, and PDF/SQLite/Web docs.

pub mod browser;
pub mod docs;
pub mod error;
pub mod github;
pub mod path_util;
pub mod ssh;
pub mod web_search;

pub use browser::{
    BrowserSessionInfo, BrowserSessionManager, CdpClient, CdpTargetInfo, CdpVersionInfo,
    ClickResult, DomSnapshotResult, NavigateResult, ScreenshotResult, discover_targets,
    discover_version, discover_ws_url, find_chromium_binary,
};
pub use docs::{
    DocsToolset, FetchMarkdownResult, PdfReadResult, SqliteQueryResult, extract_pdf_text_literals,
    html_to_markdown, is_blocked_ip,
};
pub use error::{ToolsetError, ToolsetResult};
pub use github::{GitHubResponse, GitHubToolset};
pub use ssh::{
    SshControlPool, SshExecOutput, SshPoolConfig, SshReadOutput, SshSyncDirection, SshSyncOutput,
    SshTarget, validate_remote_path, validate_ssh_host, validate_ssh_user,
};
pub use web_search::{WebFetchResponse, WebSearchResponse, WebSearchToolset};
