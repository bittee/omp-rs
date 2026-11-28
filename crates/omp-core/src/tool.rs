use std::collections::BTreeMap;
use std::path::PathBuf;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::Result;

/// Exactly 6 core tools exposed upfront to keep base context tiny and KV-cache prefix stable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoreToolId {
    Read,
    HashEdit,
    Search,
    Exec,
    LoadToolset,
    Subagent,
}

impl CoreToolId {
    pub const ALL: [Self; 6] = [
        Self::Read,
        Self::HashEdit,
        Self::Search,
        Self::Exec,
        Self::LoadToolset,
        Self::Subagent,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::HashEdit => "hash_edit",
            Self::Search => "search",
            Self::Exec => "exec",
            Self::LoadToolset => "load_toolset",
            Self::Subagent => "subagent",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "read" => Some(Self::Read),
            "hash_edit" => Some(Self::HashEdit),
            "search" => Some(Self::Search),
            "exec" => Some(Self::Exec),
            "load_toolset" => Some(Self::LoadToolset),
            "subagent" => Some(Self::Subagent),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalClass {
    ReadOnly,
    Mutating,
    Exec,
    Mixed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    pub approval: ApprovalClass,
}

/// Canonical frozen 6-tool base schema set. Byte-identical across sessions.
#[allow(clippy::too_many_lines)]
pub fn frozen_core_tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "read".to_string(),
            description: "Read a file or line range with 3-char Blake3 hashline anchors."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "start_line": { "type": "integer", "minimum": 1 },
                    "end_line": { "type": "integer", "minimum": 1 }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
            approval: ApprovalClass::ReadOnly,
        },
        ToolDefinition {
            name: "hash_edit".to_string(),
            description: "Apply hash-anchored line edits or structural AST pattern rewrites."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "start_anchor": { "type": "string" },
                                "end_anchor": { "type": "string" },
                                "replacement": { "type": "string" }
                            },
                            "required": ["start_anchor", "replacement"]
                        }
                    },
                    "ast_pattern": { "type": "string" },
                    "ast_rewrite": { "type": "string" }
                },
                "required": ["path"]
            }),
            approval: ApprovalClass::Mutating,
        },
        ToolDefinition {
            name: "search".to_string(),
            description: "Search files via mmap regex or tree-sitter AST patterns.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string" },
                    "path": { "type": "string" },
                    "mode": { "type": "string", "enum": ["regex", "ast", "glob"] },
                    "max_results": { "type": "integer", "minimum": 1 }
                },
                "required": ["pattern"]
            }),
            approval: ApprovalClass::ReadOnly,
        },
        ToolDefinition {
            name: "exec".to_string(),
            description: "Execute a workspace command with bounded output and timeout.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "cwd": { "type": "string" },
                    "timeout_ms": { "type": "integer", "minimum": 100 }
                },
                "required": ["command"]
            }),
            approval: ApprovalClass::Exec,
        },
        ToolDefinition {
            name: "load_toolset".to_string(),
            description: "Mount or invoke lazy power toolsets (dap, kernel, browser, ssh, boat, memory, docs) without bloating base prompt."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "toolset": { "type": "string" },
                    "op": { "type": "string" },
                    "args": { "type": "object" }
                },
                "required": ["toolset"]
            }),
            approval: ApprovalClass::Mixed,
        },
        ToolDefinition {
            name: "subagent".to_string(),
            description: "Delegate isolated worktree tasks to parallel worker subagents."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "task": { "type": "string" },
                    "role": { "type": "string", "enum": ["explorer", "coder", "advisor"] },
                    "paths": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["task"]
            }),
            approval: ApprovalClass::Mixed,
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolsetSpec {
    pub name: String,
    pub summary: String,
    pub operations: Vec<String>,
}

/// Catalog of lazy power toolsets deferred behind `load_toolset`.
pub fn lazy_toolset_catalog() -> BTreeMap<String, ToolsetSpec> {
    let entries = [
        (
            "dap",
            "Debug Adapter Protocol (LLDB, Delve, debugpy) breakpoints and stack inspection",
            vec![
                "launch",
                "set_breakpoint",
                "continue",
                "stack_trace",
                "eval",
            ],
        ),
        (
            "kernel",
            "Persistent Python/JS execution sandbox with loopback read/search bridge",
            vec!["eval", "reset", "inspect_vars"],
        ),
        (
            "boat",
            "Cloud Ubuntu sandbox execution via boat.dev API (BOAT_API_KEY)",
            vec!["create", "exec", "fork", "stop", "scp"],
        ),
        (
            "browser",
            "Chromium CDP headless browser control and DOM/console capture",
            vec!["navigate", "click", "eval_js", "screenshot"],
        ),
        (
            "ssh",
            "Multiplexed SSH ControlMaster remote execution and file inspection",
            vec!["exec", "read", "sync"],
        ),
        (
            "memory",
            "Explicit cross-session hybrid vector + BM25 memory",
            vec!["retain", "learn", "recall", "supersede"],
        ),
        (
            "lsp",
            "Warm LSP pool with write-gated DiagnosticsLedger delta reporting and workspace rename",
            vec!["diagnostics", "batch_check", "rename", "status"],
        ),
        (
            "mcp",
            "Lazy stdio/JSON-RPC MCP server registry and tool invocation bus",
            vec!["connect", "list_tools", "call", "disconnect"],
        ),
        (
            "docs",
            "PDF, SQLite, and structured web documentation extraction",
            vec!["read_pdf", "query_sqlite", "fetch_markdown"],
        ),
        (
            "plugin",
            "Sandboxed WASM (wasmtime) plugin loader, fuel-bounded execution, and capability audit",
            vec!["load", "invoke", "list", "unload"],
        ),
        (
            "skills",
            "Open Agent Skills (SKILL.md) progressive discovery, activation, and project OMP.md/AGENTS.md context",
            vec!["list", "activate", "context"],
        ),
        (
            "web_search",
            "SSRF-guarded web search and markdown extraction via reqwest + SecretMasker",
            vec!["search", "fetch"],
        ),
        (
            "github",
            "GitHub REST API issues/PR/diff reader & writer with SecretMasker and untrusted-data framing",
            vec![
                "get_issue",
                "list_issues",
                "get_pr",
                "get_pr_diff",
                "comment",
            ],
        ),
    ];

    entries
        .into_iter()
        .map(|(name, summary, ops)| {
            (
                name.to_string(),
                ToolsetSpec {
                    name: name.to_string(),
                    summary: summary.to_string(),
                    operations: ops.into_iter().map(str::to_string).collect(),
                },
            )
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct ToolContext {
    pub workspace_root: PathBuf,
    pub session_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolOutput {
    pub call_id: String,
    pub tool_name: String,
    pub content: String,
    pub is_error: bool,
    pub mutated_files: Vec<PathBuf>,
}

#[async_trait]
pub trait CoreTool: Send + Sync + 'static {
    fn id(&self) -> CoreToolId;
    fn approval(&self) -> ApprovalClass;

    /// Side-effect-free preflight invoked mid-SSE-stream as soon as partial JSON reveals a target.
    async fn preflight(&self, _ctx: &ToolContext, _partial_json: &str) {}

    async fn execute(&self, ctx: &ToolContext, call_id: String, args: Value) -> Result<ToolOutput>;
}

/// Computes canonical 3-char Blake3 content anchor for Hashline addressing.
pub fn line_hash3(line: &str) -> String {
    let digest = blake3::hash(line.as_bytes());
    digest.to_hex().as_str()[..3].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn core_tools_count_stays_at_six() {
        let defs = frozen_core_tool_definitions();
        assert_eq!(defs.len(), 6);
        assert_eq!(CoreToolId::ALL.len(), 6);
    }

    #[test]
    fn hashline_is_deterministic_three_hex_chars() {
        let a = line_hash3("fn main() {}");
        let b = line_hash3("fn main() {}");
        assert_eq!(a, b);
        assert_eq!(a.len(), 3);
    }
}
