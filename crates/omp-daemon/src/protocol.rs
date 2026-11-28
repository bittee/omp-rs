//! Typed JSON-line IPC protocol between `ompd` (`OmpDaemon`) and `OmpdClient`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum serialized byte size of a single JSON-line IPC frame (16 MiB).
pub const MAX_IPC_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Typed request sent over the `ompd` JSON-line IPC transport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonRequest {
    /// Authenticate an IPC client session with the daemon's per-instance random session token.
    Authenticate { token: String },
    /// Health check returning uptime and daemon PID.
    Ping,
    /// Query live daemon runtime, watcher, document, memory, LSP, and MCP status.
    Status,
    /// Request graceful daemon shutdown.
    Shutdown,
    /// Check out a workspace document with its current monotonic revision and Blake3 digest.
    DocCheckout {
        path: PathBuf,
        #[serde(default)]
        session_id: String,
    },
    /// Commit new document content using Compare-and-Swap against `base_revision`,
    /// optionally attempting a deterministic 3-way rebase when another writer advanced it.
    DocCommit {
        path: PathBuf,
        #[serde(default)]
        session_id: String,
        base_revision: u64,
        content: String,
        #[serde(default = "default_true")]
        auto_rebase: bool,
    },
    /// Query a token-budgeted `repo_map` skeleton, rebuilding if FS watcher marked it stale.
    RepoMapQuery {
        #[serde(default = "default_repo_map_budget")]
        token_budget: usize,
        #[serde(default)]
        focus_files: Vec<PathBuf>,
    },
    /// Run write-gated batch LSP diagnostics over the given workspace paths.
    BatchDiagnostics { paths: Vec<PathBuf> },
    /// Retain a memory entry in the daemon's hybrid `SQLite` FTS5 + vector store.
    MemoryRetain {
        #[serde(default = "default_memory_tier")]
        tier: String,
        title: String,
        content: String,
        #[serde(default)]
        tags: Vec<String>,
        #[serde(default = "default_importance")]
        importance: f32,
        #[serde(default)]
        session_id: Option<String>,
    },
    /// Recall memories matching a query via hybrid BM25 + vector cosine ranking.
    MemoryRecall {
        query: String,
        #[serde(default = "default_recall_limit")]
        limit: usize,
        #[serde(default)]
        min_tier: Option<String>,
        #[serde(default)]
        include_superseded: bool,
    },
    /// Connect and initialize a stdio MCP server under `name`.
    McpConnect {
        name: String,
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
        #[serde(default)]
        cwd: Option<PathBuf>,
    },
    /// Disconnect a registered MCP server.
    McpDisconnect { name: String },
    /// List tools from one MCP server or all connected MCP servers.
    McpListTools {
        #[serde(default)]
        server: Option<String>,
    },
    /// Invoke a tool on a connected MCP server.
    McpCall {
        server: String,
        tool: String,
        #[serde(default = "default_empty_object")]
        arguments: Value,
    },
}

/// Optional correlation envelope for multiplexed JSON-line IPC streams.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestEnvelope {
    pub id: u64,
    pub request: DaemonRequest,
}

/// Optional correlated response envelope for multiplexed JSON-line IPC streams.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseEnvelope {
    pub id: u64,
    pub response: DaemonResponse,
}

/// Snapshot of daemon health, FS watcher state, and subsystem counts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonStatus {
    pub workspace_root: PathBuf,
    pub pid: u32,
    pub uptime_ms: u64,
    pub dirty_paths: Vec<PathBuf>,
    pub repo_map_dirty: bool,
    pub repo_map_generation: u64,
    pub tracked_docs: usize,
    pub mcp_servers: Vec<String>,
    pub watcher_active: bool,
    pub memory_entries: usize,
    pub lsp_servers: usize,
}

/// Revisioned document checkout lease returned by `DocCheckout`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentCheckout {
    pub path: PathBuf,
    pub revision: u64,
    pub blake3: String,
    pub content: String,
}

/// Outcome kind of a `DocCommit` request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommitStatus {
    /// Clean Compare-and-Swap commit at the expected revision.
    Applied,
    /// Concurrent edit was cleanly rebased via 3-way `DocumentRebaser`.
    Rebased,
    /// Overlapping concurrent edit could not be auto-rebased.
    Conflict,
}

/// Line-range conflict span reported when a concurrent `DocCommit` overlaps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictSpanInfo {
    pub base_start_line: usize,
    pub base_end_line: usize,
    pub ours: String,
    pub theirs: String,
}

/// Result of a revisioned `DocCommit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentCommitOutcome {
    pub status: CommitStatus,
    pub path: PathBuf,
    pub revision: u64,
    pub blake3: String,
    pub content: String,
    #[serde(default)]
    pub conflicts: Vec<ConflictSpanInfo>,
}

/// Diagnostic entry returned by `BatchDiagnostics`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticItem {
    pub path: PathBuf,
    pub line: u32,
    pub column: u32,
    pub severity: String,
    pub code: Option<String>,
    pub source: Option<String>,
    pub message: String,
    #[serde(default)]
    pub cleared: bool,
}

/// Memory recall hit returned by `MemoryRecall`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryHitDto {
    pub id: String,
    pub tier: String,
    pub title: String,
    pub content: String,
    pub tags: Vec<String>,
    pub score: f64,
    pub importance: f32,
}

/// Tool metadata returned by `McpListTools`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolEntry {
    pub server: String,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "default_empty_object")]
    pub input_schema: Value,
}

/// Structured error code for `DaemonResponse::Error`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DaemonErrorCode {
    InvalidRequest,
    Unauthorized,
    UnsafePath,
    NotFound,
    Conflict,
    McpError,
    MemoryError,
    LspError,
    Internal,
}

/// Typed response emitted by `ompd` over the JSON-line IPC transport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DaemonResponse {
    Authenticated,
    Pong {
        uptime_ms: u64,
        pid: u32,
    },
    Status(DaemonStatus),
    ShuttingDown,
    DocCheckedOut(DocumentCheckout),
    DocCommitted(DocumentCommitOutcome),
    RepoMap {
        rendered: String,
        generation: u64,
        stale_before_build: bool,
        files_included: usize,
        total_tokens: usize,
    },
    Diagnostics {
        items: Vec<DiagnosticItem>,
        summary: String,
    },
    MemoryRetained {
        id: String,
        deduplicated: bool,
    },
    MemoryRecalled {
        hits: Vec<MemoryHitDto>,
    },
    McpConnected {
        name: String,
        server_info: Option<String>,
        tool_count: usize,
    },
    McpDisconnected {
        name: String,
        removed: bool,
    },
    McpTools {
        tools: Vec<McpToolEntry>,
    },
    McpCalled {
        server: String,
        tool: String,
        content: Vec<Value>,
        structured_content: Option<Value>,
        is_error: bool,
        text: String,
    },
    Error {
        code: DaemonErrorCode,
        message: String,
    },
}

/// Serialize a message to a single NDJSON line terminated by `\n`.
pub fn encode_json_line<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    let mut line = serde_json::to_string(value)?;
    line.push('\n');
    Ok(line)
}

/// Deserialize a single JSON line (trailing `\r\n` tolerated).
pub fn decode_json_line<'a, T: Deserialize<'a>>(line: &'a str) -> Result<T, serde_json::Error> {
    serde_json::from_str(line.trim_end_matches(['\r', '\n']))
}

const fn default_true() -> bool {
    true
}

const fn default_repo_map_budget() -> usize {
    2000
}

fn default_memory_tier() -> String {
    "episodic".to_string()
}

const fn default_importance() -> f32 {
    0.5
}

const fn default_recall_limit() -> usize {
    8
}

fn default_empty_object() -> Value {
    Value::Object(serde_json::Map::new())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn roundtrips_all_daemon_request_variants() {
        let requests = vec![
            DaemonRequest::Authenticate {
                token: "tok-secret".to_string(),
            },
            DaemonRequest::Ping,
            DaemonRequest::Status,
            DaemonRequest::Shutdown,
            DaemonRequest::DocCheckout {
                path: PathBuf::from("src/lib.rs"),
                session_id: "sess-1".to_string(),
            },
            DaemonRequest::DocCommit {
                path: PathBuf::from("src/lib.rs"),
                session_id: "sess-1".to_string(),
                base_revision: 3,
                content: "pub fn ok() {}\n".to_string(),
                auto_rebase: true,
            },
            DaemonRequest::RepoMapQuery {
                token_budget: 1200,
                focus_files: vec![PathBuf::from("src/main.rs")],
            },
            DaemonRequest::BatchDiagnostics {
                paths: vec![PathBuf::from("src/lib.rs")],
            },
            DaemonRequest::MemoryRetain {
                tier: "fact".to_string(),
                title: "Build command".to_string(),
                content: "Always use boat_verify.ps1".to_string(),
                tags: vec!["build".to_string()],
                importance: 0.9,
                session_id: Some("sess-1".to_string()),
            },
            DaemonRequest::MemoryRecall {
                query: "boat_verify".to_string(),
                limit: 5,
                min_tier: Some("episodic".to_string()),
                include_superseded: false,
            },
            DaemonRequest::McpConnect {
                name: "fs".to_string(),
                command: "npx".to_string(),
                args: vec![
                    "-y".to_string(),
                    "@modelcontextprotocol/server-fs".to_string(),
                ],
                env: BTreeMap::from([("NODE_ENV".to_string(), "production".to_string())]),
                cwd: Some(PathBuf::from(".")),
            },
            DaemonRequest::McpDisconnect {
                name: "fs".to_string(),
            },
            DaemonRequest::McpListTools {
                server: Some("fs".to_string()),
            },
            DaemonRequest::McpCall {
                server: "fs".to_string(),
                tool: "read_file".to_string(),
                arguments: json!({ "path": "Cargo.toml" }),
            },
        ];

        for req in requests {
            let line = encode_json_line(&req).unwrap();
            assert!(line.ends_with('\n'));
            assert!(!line[..line.len() - 1].contains('\n'));
            let decoded: DaemonRequest = decode_json_line(&line).unwrap();
            assert_eq!(decoded, req);
        }
    }

    #[test]
    fn roundtrips_daemon_responses_and_defaults() {
        let resp = DaemonResponse::DocCommitted(DocumentCommitOutcome {
            status: CommitStatus::Rebased,
            path: PathBuf::from("src/lib.rs"),
            revision: 4,
            blake3: "abc123".to_string(),
            content: "fn x() {}".to_string(),
            conflicts: vec![],
        });
        let line = encode_json_line(&resp).unwrap();
        let decoded: DaemonResponse = decode_json_line(&line).unwrap();
        assert_eq!(decoded, resp);

        let minimal_repo_map: DaemonRequest =
            decode_json_line(r#"{"type":"repo_map_query"}"#).unwrap();
        assert_eq!(
            minimal_repo_map,
            DaemonRequest::RepoMapQuery {
                token_budget: 2000,
                focus_files: vec![],
            }
        );
    }
}
