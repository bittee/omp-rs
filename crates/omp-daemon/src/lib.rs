//! Stage 3 persistent `ompd` daemon, IPC client, live FS watcher, and MCP stdio bus.

pub mod daemon;
pub mod mcp;
pub mod protocol;

pub use daemon::{
    DaemonConfig, DaemonDiscoveryInfo, DaemonEndpoint, DaemonError, DaemonState, DocumentLedger,
    OmpDaemon, OmpdClient, RunningDaemon,
};
pub use mcp::{
    DEFAULT_MCP_TIMEOUT, MAX_MCP_LINE_BYTES, MCP_PROTOCOL_VERSION, McpCallResult, McpError,
    McpImplementationInfo, McpInitializeResult, McpRegistry, McpServerConfig, McpServerSummary,
    McpStdioClient, McpToolInfo,
};
pub use protocol::{
    CommitStatus, ConflictSpanInfo, DaemonErrorCode, DaemonRequest, DaemonResponse, DaemonStatus,
    DiagnosticItem, DocumentCheckout, DocumentCommitOutcome, MAX_IPC_LINE_BYTES, McpToolEntry,
    MemoryHitDto, RequestEnvelope, ResponseEnvelope, decode_json_line, encode_json_line,
};
