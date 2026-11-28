use std::collections::BTreeMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use crossbeam_channel::unbounded;
use omp_core::config::{BoatConfig, CommitAttribution, TieredModelConfig};
use omp_core::error::{OmpError, Result};
use omp_core::permissions::PermissionsPolicy;
use omp_core::protocol::{AgentEvent, UiCommand};
use omp_core::tool::{CoreToolId, lazy_toolset_catalog};
use omp_daemon::{
    DaemonConfig, DaemonDiscoveryInfo, DaemonEndpoint, DaemonResponse, OmpDaemon, OmpdClient,
};
use omp_search::{RepoMapConfig, build_repo_map};
use omp_tui::{RuntimeConfig as TuiRuntimeConfig, run_terminal_tui};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent_loop::{AgentConfig, AgentRuntime, CrossbeamEventSink, EventSink};
use crate::tools_impl::{CoreToolRegistry, ToolRuntimeState};

/// Execution mode for the `omp` CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CliMode {
    Tui,
    Text,
    Json,
    Rpc,
    Acp,
}

/// Top-level `omp` CLI arguments parsed synchronously before initializing any async runtime.
#[derive(Debug, Parser)]
#[command(
    name = "omp",
    version,
    about = "Oh My Pi (omp-rs) — ultra-low-latency Rust coding agent"
)]
pub struct Cli {
    /// Execution mode (defaults to `tui` interactively or `text` with `--prompt`).
    #[arg(long, value_enum)]
    pub mode: Option<CliMode>,

    /// Run a single non-interactive prompt and exit.
    #[arg(short = 'p', long = "prompt")]
    pub prompt: Option<String>,

    /// Workspace root directory (defaults to current working directory).
    #[arg(short = 'w', long = "workspace")]
    pub workspace: Option<PathBuf>,

    /// Override active model name (e.g., gpt-5.2-codex, claude-opus-4-6, deepseek-chat).
    #[arg(long)]
    pub model: Option<String>,

    /// Existing session ID to resume.
    #[arg(long)]
    pub session: Option<String>,

    /// `SQLite` session database path (defaults to `<workspace>/.omp/session.db`).
    #[arg(long)]
    pub session_db: Option<PathBuf>,

    /// Use an in-memory `SQLite` session instead of writing `.omp/session.db`.
    #[arg(long)]
    pub ephemeral: bool,

    /// Stage mutations inside the copy-on-write speculative VFS without flushing to disk.
    #[arg(long)]
    pub speculative: bool,

    /// Fail closed on interactive approvals and destructive shell operations (headless/CI mode).
    #[arg(long = "non-interactive", alias = "yes")]
    pub non_interactive: bool,

    /// Git commit attribution trailer style (`assisted-by`, `co-authored-by`, `none`).
    #[arg(long = "commit-attribution")]
    pub commit_attribution: Option<String>,

    /// Attach to a running `ompd` daemon (`--daemon` auto-discovers `.omp/ompd.json` or pass an endpoint).
    #[arg(long, value_name = "ENDPOINT", num_args = 0..=1, default_missing_value = "auto")]
    pub daemon: Option<String>,

    #[command(subcommand)]
    pub command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
pub enum DaemonCommand {
    /// Start the persistent `ompd` daemon for this workspace.
    Start {
        /// Preferred Unix domain socket path (defaults to `<workspace>/.omp/ompd.sock`).
        #[arg(long)]
        socket: Option<PathBuf>,

        /// Bind explicitly to a loopback TCP port instead of auto UDS/TCP.
        #[arg(long)]
        port: Option<u16>,

        /// Disable live `notify` filesystem watcher.
        #[arg(long)]
        no_watcher: bool,

        /// Emit JSON startup summary.
        #[arg(long)]
        json: bool,
    },
    /// Query status from the running `ompd` daemon.
    Status {
        /// Explicit daemon socket path or `host:port` TCP address.
        #[arg(long)]
        endpoint: Option<String>,

        /// Emit JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Ping the running `ompd` daemon.
    Ping {
        /// Explicit daemon socket path or `host:port` TCP address.
        #[arg(long)]
        endpoint: Option<String>,

        /// Emit JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Request graceful shutdown of the running `ompd` daemon.
    Stop {
        /// Explicit daemon socket path or `host:port` TCP address.
        #[arg(long)]
        endpoint: Option<String>,

        /// Emit JSON output.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Inspect runtime, core tools, lazy toolsets, and configured provider availability.
    Status {
        /// Emit machine-readable JSON status output.
        #[arg(long)]
        json: bool,
    },
    /// Generate a PageRank-scored AST repository map fitting a token budget.
    RepoMap {
        /// Maximum output token budget.
        #[arg(long, default_value_t = 2000)]
        budget: usize,

        /// Target directory (defaults to workspace root).
        #[arg(long)]
        path: Option<PathBuf>,

        /// Emit JSON output instead of compact text skeleton.
        #[arg(long)]
        json: bool,
    },
    /// Manage and attach to the persistent `ompd` background daemon.
    Daemon {
        #[command(subcommand)]
        action: DaemonCommand,
    },
    /// Analyze the repository and generate a starter `AGENTS.md` / `OMP.md` project guide.
    Init {
        /// Overwrite an existing `AGENTS.md` / `OMP.md` if present.
        #[arg(long)]
        force: bool,

        /// Target filename (`AGENTS.md` or `OMP.md`).
        #[arg(long, default_value = "AGENTS.md")]
        file: String,
    },
}

/// Resolved startup execution target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedAction {
    Status {
        json: bool,
    },
    RepoMap {
        budget: usize,
        path: Option<PathBuf>,
        json: bool,
    },
    Init {
        force: bool,
        file: String,
    },
    Daemon(DaemonActionKind),
    Run {
        mode: CliMode,
        prompt: Option<String>,
    },
}

/// Normalized daemon subcommand action returned by [`Cli::resolve_action`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DaemonActionKind {
    Start {
        socket: Option<PathBuf>,
        port: Option<u16>,
        no_watcher: bool,
        json: bool,
    },
    Status {
        endpoint: Option<String>,
        json: bool,
    },
    Ping {
        endpoint: Option<String>,
        json: bool,
    },
    Stop {
        endpoint: Option<String>,
        json: bool,
    },
}

impl Cli {
    /// Determine the effective execution mode without doing I/O or allocating a runtime.
    pub fn resolve_action(&self, stdout_is_tty: bool) -> ResolvedAction {
        match &self.command {
            Some(Commands::Status { json }) => ResolvedAction::Status { json: *json },
            Some(Commands::RepoMap { budget, path, json }) => ResolvedAction::RepoMap {
                budget: *budget,
                path: path.clone(),
                json: *json,
            },
            Some(Commands::Init { force, file }) => ResolvedAction::Init {
                force: *force,
                file: file.clone(),
            },
            Some(Commands::Daemon { action }) => ResolvedAction::Daemon(match action {
                DaemonCommand::Start {
                    socket,
                    port,
                    no_watcher,
                    json,
                } => DaemonActionKind::Start {
                    socket: socket.clone(),
                    port: *port,
                    no_watcher: *no_watcher,
                    json: *json,
                },
                DaemonCommand::Status { endpoint, json } => DaemonActionKind::Status {
                    endpoint: endpoint.clone(),
                    json: *json,
                },
                DaemonCommand::Ping { endpoint, json } => DaemonActionKind::Ping {
                    endpoint: endpoint.clone(),
                    json: *json,
                },
                DaemonCommand::Stop { endpoint, json } => DaemonActionKind::Stop {
                    endpoint: endpoint.clone(),
                    json: *json,
                },
            }),
            None => {
                let mode = self.mode.unwrap_or_else(|| {
                    if self.prompt.is_some() || !stdout_is_tty {
                        CliMode::Text
                    } else {
                        CliMode::Tui
                    }
                });
                ResolvedAction::Run {
                    mode,
                    prompt: self.prompt.clone(),
                }
            }
        }
    }
}

/// Machine-readable status snapshot for `omp status --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatusReport {
    pub version: String,
    pub workspace_root: PathBuf,
    pub core_tools: Vec<String>,
    pub lazy_toolsets: Vec<String>,
    pub boat_api_url: String,
    pub boat_api_key_configured: bool,
    pub provider_keys_configured: BTreeMap<String, bool>,
    pub models: ModelRolesSummary,
    pub session_db_path: PathBuf,
    pub session_db_exists: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRolesSummary {
    pub explorer: String,
    pub coder: String,
    pub advisor: String,
}

/// Build a zero-network, zero-secret `StatusReport` synchronously in `< 1ms`.
pub fn build_status_report(
    workspace_root: &Path,
    session_db_override: Option<&Path>,
) -> StatusReport {
    let boat_cfg = BoatConfig::default();
    let boat_api_url = std::env::var("BOAT_API_URL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or(boat_cfg.api_url);
    let boat_api_key_configured = env_is_nonempty(&boat_cfg.api_key_env);

    let tiered = TieredModelConfig::default();
    let mut provider_keys_configured = BTreeMap::new();
    for env_name in [
        &tiered.explorer.api_key_env,
        &tiered.coder.api_key_env,
        &tiered.advisor.api_key_env,
        &boat_cfg.api_key_env,
    ] {
        provider_keys_configured.insert(env_name.clone(), env_is_nonempty(env_name));
    }

    let session_db_path = session_db_override.map_or_else(
        || workspace_root.join(".omp").join("session.db"),
        Path::to_path_buf,
    );
    let session_db_exists = session_db_path.exists();

    StatusReport {
        version: env!("CARGO_PKG_VERSION").to_string(),
        workspace_root: workspace_root.to_path_buf(),
        core_tools: CoreToolId::ALL
            .iter()
            .map(|id| id.as_str().to_string())
            .collect(),
        lazy_toolsets: lazy_toolset_catalog().into_keys().collect(),
        boat_api_url,
        boat_api_key_configured,
        provider_keys_configured,
        models: ModelRolesSummary {
            explorer: tiered.explorer.model,
            coder: tiered.coder.model,
            advisor: tiered.advisor.model,
        },
        session_db_path,
        session_db_exists,
    }
}

fn env_is_nonempty(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.trim().is_empty())
}

/// Format `StatusReport` for human or `--json` output.
pub fn format_status(report: &StatusReport, json_output: bool) -> serde_json::Result<String> {
    if json_output {
        serde_json::to_string_pretty(report)
    } else {
        Ok(format!(
            "omp v{}\nworkspace: {}\ncore_tools: {}\nlazy_toolsets: {}\nmodels: explorer={}, coder={}, advisor={}\nboat_configured: {} ({})\nsession_db: {} (exists={})",
            report.version,
            report.workspace_root.display(),
            report.core_tools.join(", "),
            report.lazy_toolsets.join(", "),
            report.models.explorer,
            report.models.coder,
            report.models.advisor,
            report.boat_api_key_configured,
            report.boat_api_url,
            report.session_db_path.display(),
            report.session_db_exists,
        ))
    }
}

/// Synchronously builds and renders the PageRank-scored repository map (`omp repo-map`).
pub fn render_repo_map(
    workspace_root: &Path,
    target_path: Option<&Path>,
    budget: usize,
    json_output: bool,
) -> Result<String> {
    let root = target_path.map_or_else(|| workspace_root.to_path_buf(), Path::to_path_buf);
    let cfg = RepoMapConfig::new(root, budget);
    let map = build_repo_map(&cfg).map_err(|e| OmpError::Session(e.to_string()))?;
    if json_output {
        Ok(serde_json::to_string_pretty(&map)?)
    } else if map.rendered.is_empty() {
        Ok("(no supported Rust/Python/TypeScript symbols found)".to_string())
    } else {
        Ok(map.rendered)
    }
}

/// Write a single `AgentEvent` as NDJSON (`--mode json`).
pub fn write_ndjson_event<W: Write>(writer: &mut W, event: &AgentEvent) -> io::Result<()> {
    serde_json::to_writer(&mut *writer, event).map_err(io::Error::other)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

/// Parsed request accepted by `--mode rpc` or `--mode acp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtocolRequest {
    Initialize {
        id: Option<Value>,
        client_info: Option<Value>,
    },
    SessionNew {
        id: Option<Value>,
    },
    Fork {
        id: Option<Value>,
        label: Option<String>,
    },
    Prompt {
        id: Option<Value>,
        text: String,
    },
    Rewind {
        id: Option<Value>,
    },
    CommitVfs {
        id: Option<Value>,
    },
    DiscardVfs {
        id: Option<Value>,
    },
    RecallMemory {
        id: Option<Value>,
        query: String,
    },
    Abort {
        id: Option<Value>,
    },
    Status {
        id: Option<Value>,
    },
    Command {
        id: Option<Value>,
        cmd: UiCommand,
    },
    Shutdown {
        id: Option<Value>,
    },
}

/// JSON-RPC 2.0 wire envelope for `--mode rpc` and `--mode acp`.
#[derive(Debug, Clone, Deserialize)]
struct JsonRpcIncoming {
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

/// Parse an incoming JSON line in `--mode rpc` (accepts both JSON-RPC 2.0 and raw `UiCommand`).
pub fn parse_rpc_line(line: &str) -> std::result::Result<ProtocolRequest, String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err("empty input line".to_string());
    }
    if let Ok(cmd) = serde_json::from_str::<UiCommand>(trimmed) {
        return Ok(match cmd {
            UiCommand::SubmitPrompt { text } => ProtocolRequest::Prompt { id: None, text },
            UiCommand::RewindLastTurn => ProtocolRequest::Rewind { id: None },
            UiCommand::ForkSession { label } => ProtocolRequest::Fork { id: None, label },
            UiCommand::NewSession => ProtocolRequest::SessionNew { id: None },
            UiCommand::CommitVfs => ProtocolRequest::CommitVfs { id: None },
            UiCommand::DiscardVfs => ProtocolRequest::DiscardVfs { id: None },
            UiCommand::ShowStatus => ProtocolRequest::Status { id: None },
            UiCommand::RecallMemory { query } => ProtocolRequest::RecallMemory { id: None, query },
            UiCommand::AbortStream => ProtocolRequest::Abort { id: None },
            UiCommand::Quit => ProtocolRequest::Shutdown { id: None },
            other => ProtocolRequest::Command {
                id: None,
                cmd: other,
            },
        });
    }
    parse_jsonrpc_request(trimmed)
}

/// Parse an incoming JSON-RPC 2.0 line in `--mode acp` (Agent Client Protocol) or `--mode rpc`.
pub fn parse_jsonrpc_request(line: &str) -> std::result::Result<ProtocolRequest, String> {
    let rpc: JsonRpcIncoming =
        serde_json::from_str(line.trim()).map_err(|e| format!("invalid JSON-RPC frame: {e}"))?;
    match rpc.method.as_str() {
        "initialize" => Ok(ProtocolRequest::Initialize {
            id: rpc.id,
            client_info: rpc.params.get("clientInfo").cloned(),
        }),
        "session/new" => Ok(ProtocolRequest::SessionNew { id: rpc.id }),
        "session/fork" | "fork" => {
            let label = rpc
                .params
                .get("label")
                .and_then(Value::as_str)
                .map(str::to_string);
            Ok(ProtocolRequest::Fork { id: rpc.id, label })
        }
        "session/prompt" | "prompt" | "submit_prompt" => {
            let text = extract_prompt_text(&rpc.params)
                .ok_or_else(|| "missing prompt text in params".to_string())?;
            Ok(ProtocolRequest::Prompt { id: rpc.id, text })
        }
        "rewind" | "rewind_last_turn" => Ok(ProtocolRequest::Rewind { id: rpc.id }),
        "vfs/commit" | "commit" => Ok(ProtocolRequest::CommitVfs { id: rpc.id }),
        "vfs/discard" | "discard" => Ok(ProtocolRequest::DiscardVfs { id: rpc.id }),
        "memory/recall" | "recall" => {
            let query = rpc
                .params
                .get("query")
                .and_then(Value::as_str)
                .ok_or_else(|| "missing query string in params".to_string())?
                .to_string();
            Ok(ProtocolRequest::RecallMemory { id: rpc.id, query })
        }
        "session/cancel" | "abort" | "abort_stream" => Ok(ProtocolRequest::Abort { id: rpc.id }),
        "status" => Ok(ProtocolRequest::Status { id: rpc.id }),
        "shutdown" | "quit" => Ok(ProtocolRequest::Shutdown { id: rpc.id }),
        other => Err(format!("unsupported RPC/ACP method '{other}'")),
    }
}

fn extract_prompt_text(params: &Value) -> Option<String> {
    if let Some(text) = params.get("text").and_then(Value::as_str) {
        return Some(text.to_string());
    }
    if let Some(prompt_val) = params.get("prompt") {
        if let Some(s) = prompt_val.as_str() {
            return Some(s.to_string());
        }
        if let Some(arr) = prompt_val.as_array() {
            let mut joined = String::new();
            for block in arr {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    if !joined.is_empty() {
                        joined.push('\n');
                    }
                    joined.push_str(t);
                }
            }
            if !joined.is_empty() {
                return Some(joined);
            }
        }
    }
    None
}

/// Convert an `AgentEvent` into an ACP `session/update` JSON-RPC 2.0 notification.
pub fn agent_event_to_acp_notification(session_id: &str, event: &AgentEvent) -> Value {
    let update = match event {
        AgentEvent::TextDelta { text } => json!({
            "sessionUpdate": "agent_message_chunk",
            "content": { "type": "text", "text": text }
        }),
        AgentEvent::ToolPreflightStarted { call_id, tool_name } => json!({
            "sessionUpdate": "tool_call",
            "toolCallId": call_id,
            "title": tool_name,
            "status": "in_progress"
        }),
        AgentEvent::ToolCompleted {
            call_id,
            tool_name,
            elapsed_ms,
            is_error,
        } => json!({
            "sessionUpdate": "tool_call_update",
            "toolCallId": call_id,
            "title": tool_name,
            "status": if *is_error { "failed" } else { "completed" },
            "elapsedMs": elapsed_ms
        }),
        AgentEvent::TurnStarted { turn_index, model } => json!({
            "sessionUpdate": "turn_started",
            "turnIndex": turn_index,
            "model": model
        }),
        AgentEvent::RoleChanged { role } => json!({
            "sessionUpdate": "role_changed",
            "role": role
        }),
        AgentEvent::TurnMetrics {
            input_tokens,
            cached_tokens,
            output_tokens,
            kv_cache_hit_pct,
        } => json!({
            "sessionUpdate": "usage_update",
            "inputTokens": input_tokens,
            "cachedTokens": cached_tokens,
            "outputTokens": output_tokens,
            "kvCacheHitPct": kv_cache_hit_pct
        }),
        AgentEvent::TurnFinished { stop_reason } => json!({
            "sessionUpdate": "turn_finished",
            "stopReason": stop_reason
        }),
        AgentEvent::SkillActivated { name } => json!({
            "sessionUpdate": "skill_activated",
            "name": name
        }),
        AgentEvent::AdvisorVerdict { passed, summary } => json!({
            "sessionUpdate": "advisor_verdict",
            "passed": passed,
            "summary": summary
        }),
        AgentEvent::LoopStallDetected {
            signature,
            repeat_count,
        } => json!({
            "sessionUpdate": "loop_stall_detected",
            "signature": signature,
            "repeatCount": repeat_count
        }),
        AgentEvent::ContextCompacted {
            removed_turns,
            summary_bytes,
        } => json!({
            "sessionUpdate": "context_compacted",
            "removedTurns": removed_turns,
            "summaryBytes": summary_bytes
        }),
        AgentEvent::SystemNotice { message } => json!({
            "sessionUpdate": "system_notice",
            "message": message
        }),
        AgentEvent::Error { message } => json!({
            "sessionUpdate": "error",
            "message": message
        }),
    };

    json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": session_id,
            "update": update
        }
    })
}

/// Format a JSON-RPC 2.0 success response.
pub fn jsonrpc_ok(id: Option<Value>, result: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id.unwrap_or(Value::Null),
        "result": result
    })
}

/// Format a JSON-RPC 2.0 error response.
pub fn jsonrpc_err(id: Option<Value>, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id.unwrap_or(Value::Null),
        "error": {
            "code": code,
            "message": message
        }
    })
}

/// Build the ACP `initialize` result payload.
pub fn acp_initialize_result() -> Value {
    json!({
        "protocolVersion": 1,
        "agentInfo": {
            "name": "omp",
            "version": env!("CARGO_PKG_VERSION")
        },
        "agentCapabilities": {
            "loadSession": true,
            "promptCapabilities": {
                "embeddedContext": true
            }
        }
    })
}

struct StdoutTextSink;

impl EventSink for StdoutTextSink {
    fn emit(&self, event: AgentEvent) {
        let mut out = io::stdout().lock();
        match event {
            AgentEvent::TextDelta { text } => {
                let _ = out.write_all(text.as_bytes());
                let _ = out.flush();
            }
            AgentEvent::TurnFinished { .. } => {
                let _ = out.write_all(b"\n");
                let _ = out.flush();
            }
            AgentEvent::Error { message } => {
                let _ = writeln!(io::stderr(), "error: {message}");
            }
            AgentEvent::SystemNotice { message } => {
                let _ = writeln!(io::stderr(), "[omp] {message}");
            }
            AgentEvent::TurnStarted { .. }
            | AgentEvent::RoleChanged { .. }
            | AgentEvent::ToolPreflightStarted { .. }
            | AgentEvent::ToolCompleted { .. }
            | AgentEvent::TurnMetrics { .. }
            | AgentEvent::SkillActivated { .. }
            | AgentEvent::AdvisorVerdict { .. }
            | AgentEvent::LoopStallDetected { .. }
            | AgentEvent::ContextCompacted { .. } => {}
        }
    }
}

struct StdoutNdjsonSink;

impl EventSink for StdoutNdjsonSink {
    fn emit(&self, event: AgentEvent) {
        let mut out = io::stdout().lock();
        let _ = write_ndjson_event(&mut out, &event);
    }
}

struct StdoutAcpSink {
    session_id: String,
}

impl EventSink for StdoutAcpSink {
    fn emit(&self, event: AgentEvent) {
        let notif = agent_event_to_acp_notification(&self.session_id, &event);
        let mut out = io::stdout().lock();
        let _ = write_json_line(&mut out, &notif);
    }
}

fn write_json_line<W: Write>(writer: &mut W, value: &Value) -> io::Result<()> {
    serde_json::to_writer(&mut *writer, value).map_err(io::Error::other)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

/// Resolves the `ompd` IPC endpoint and optional session token from `.omp/ompd.json` or an explicit string.
pub fn resolve_daemon_discovery(
    workspace_root: &Path,
    explicit: Option<&str>,
) -> Result<DaemonDiscoveryInfo> {
    if let Some(raw) = explicit.filter(|s| *s != "auto" && !s.trim().is_empty()) {
        let endpoint = if let Ok(addr) = raw.parse::<SocketAddr>() {
            DaemonEndpoint::Tcp(addr)
        } else {
            DaemonEndpoint::Unix(PathBuf::from(raw))
        };
        let env_token = std::env::var("OMP_DAEMON_TOKEN")
            .ok()
            .filter(|t| !t.trim().is_empty());
        return Ok(DaemonDiscoveryInfo {
            endpoint,
            session_token: env_token,
        });
    }
    let discovery = daemon_discovery_path(workspace_root);
    if discovery.is_file() {
        let raw = fs::read_to_string(&discovery)?;
        if let Ok(info) = serde_json::from_str::<DaemonDiscoveryInfo>(&raw) {
            return Ok(info);
        }
        let endpoint: DaemonEndpoint = serde_json::from_str(&raw)?;
        return Ok(DaemonDiscoveryInfo {
            endpoint,
            session_token: None,
        });
    }
    if cfg!(unix) {
        Ok(DaemonDiscoveryInfo {
            endpoint: DaemonEndpoint::Unix(workspace_root.join(".omp").join("ompd.sock")),
            session_token: None,
        })
    } else {
        Err(OmpError::Session(format!(
            "no active daemon endpoint found at {}; run `omp daemon start` or pass --daemon <host:port>",
            discovery.display()
        )))
    }
}

/// Resolves the `ompd` IPC endpoint from an explicit string, `.omp/ompd.json`, or default socket.
pub fn resolve_daemon_endpoint(
    workspace_root: &Path,
    explicit: Option<&str>,
) -> Result<DaemonEndpoint> {
    resolve_daemon_discovery(workspace_root, explicit).map(|d| d.endpoint)
}

async fn connect_daemon_discovery(discovery: &DaemonDiscoveryInfo) -> Result<OmpdClient> {
    match discovery.session_token.as_deref() {
        Some(token) => OmpdClient::connect_with_token(&discovery.endpoint, token)
            .await
            .map_err(|e| OmpError::Session(e.to_string())),
        None => OmpdClient::connect(&discovery.endpoint)
            .await
            .map_err(|e| OmpError::Session(e.to_string())),
    }
}

fn daemon_discovery_path(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".omp").join("ompd.json")
}

/// Executes `omp daemon start|status|ping|stop`.
pub fn execute_daemon_command(workspace_root: &Path, action: &DaemonActionKind) -> Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(execute_daemon_command_async(workspace_root, action))
}

async fn execute_daemon_command_async(
    workspace_root: &Path,
    action: &DaemonActionKind,
) -> Result<()> {
    match action {
        DaemonActionKind::Start {
            socket,
            port,
            no_watcher,
            json,
        } => run_daemon_start(workspace_root, socket.as_deref(), *port, *no_watcher, *json).await,
        DaemonActionKind::Status { endpoint, json } => {
            let disc = resolve_daemon_discovery(workspace_root, endpoint.as_deref())?;
            let client = connect_daemon_discovery(&disc).await?;
            let status = client
                .status()
                .await
                .map_err(|e| OmpError::Session(e.to_string()))?;
            if *json {
                println!("{}", serde_json::to_string_pretty(&status)?);
            } else {
                println!(
                    "ompd pid={} uptime={}ms tracked_docs={} watcher={} lsp_servers={} mcp_servers={:?}",
                    status.pid,
                    status.uptime_ms,
                    status.tracked_docs,
                    status.watcher_active,
                    status.lsp_servers,
                    status.mcp_servers
                );
            }
            Ok(())
        }
        DaemonActionKind::Ping { endpoint, json } => {
            let disc = resolve_daemon_discovery(workspace_root, endpoint.as_deref())?;
            let client = connect_daemon_discovery(&disc).await?;
            let (uptime_ms, pid) = client
                .ping()
                .await
                .map_err(|e| OmpError::Session(e.to_string()))?;
            if *json {
                println!(
                    "{}",
                    serde_json::to_string(
                        &json!({ "pong": true, "pid": pid, "uptime_ms": uptime_ms })
                    )?
                );
            } else {
                println!("pong pid={pid} uptime_ms={uptime_ms}");
            }
            Ok(())
        }
        DaemonActionKind::Stop { endpoint, json } => {
            let disc = resolve_daemon_discovery(workspace_root, endpoint.as_deref())?;
            let client = connect_daemon_discovery(&disc).await?;
            client
                .shutdown()
                .await
                .map_err(|e| OmpError::Session(e.to_string()))?;
            let _ = fs::remove_file(daemon_discovery_path(workspace_root));
            if *json {
                println!("{}", serde_json::to_string(&json!({ "stopped": true }))?);
            } else {
                println!("ompd stopped");
            }
            Ok(())
        }
    }
}

async fn run_daemon_start(
    workspace_root: &Path,
    socket: Option<&Path>,
    port: Option<u16>,
    no_watcher: bool,
    json: bool,
) -> Result<()> {
    let cfg = DaemonConfig::new(workspace_root).with_watcher(!no_watcher);
    let daemon = OmpDaemon::new(cfg).map_err(|e| OmpError::Session(e.to_string()))?;
    let running = if let Some(p) = port {
        let addr: SocketAddr = ([127, 0, 0, 1], p).into();
        daemon
            .start_tcp(addr)
            .await
            .map_err(|e| OmpError::Session(e.to_string()))?
    } else {
        let sock = socket.map_or_else(
            || workspace_root.join(".omp").join("ompd.sock"),
            Path::to_path_buf,
        );
        daemon
            .start_auto(Some(&sock))
            .await
            .map_err(|e| OmpError::Session(e.to_string()))?
    };

    let discovery = daemon_discovery_path(workspace_root);
    if let Some(parent) = discovery.parent() {
        fs::create_dir_all(parent)?;
    }
    let disc_info = DaemonDiscoveryInfo {
        endpoint: running.endpoint().clone(),
        session_token: Some(running.session_token().to_string()),
    };
    fs::write(&discovery, serde_json::to_string_pretty(&disc_info)?)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&discovery, fs::Permissions::from_mode(0o600))?;
    }

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "status": "running",
                "endpoint": running.endpoint(),
                "discovery_file": discovery
            }))?
        );
    } else {
        println!("ompd listening on {:?}", running.endpoint());
    }
    let _ = io::stdout().flush();

    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        () = async {
            loop {
                tokio::time::sleep(Duration::from_millis(250)).await;
                if running.connect_client().await.is_err() {
                    break;
                }
            }
        } => {}
    }

    running.shutdown().await;
    let _ = fs::remove_file(&discovery);
    Ok(())
}

/// Inspects workspace build manifests and repo map to generate `AGENTS.md` or `OMP.md`.
pub fn execute_init_command(workspace_root: &Path, file: &str, force: bool) -> Result<PathBuf> {
    let filename = match file {
        "AGENTS.md" | "OMP.md" => file,
        other => {
            return Err(OmpError::InvalidArgs {
                tool: "init".to_string(),
                message: format!("unsupported init target '{other}'; expected AGENTS.md or OMP.md"),
            });
        }
    };
    let target = workspace_root.join(filename);
    if target.exists() && !force {
        return Err(OmpError::InvalidArgs {
            tool: "init".to_string(),
            message: format!(
                "{} already exists; re-run with --force to overwrite",
                target.display()
            ),
        });
    }

    let mut stacks = Vec::new();
    let mut commands = Vec::new();
    if workspace_root.join("Cargo.toml").is_file() {
        stacks.push("Rust (`Cargo.toml`)");
        commands.push("- Format & lint: `cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings`");
        commands.push("- Test suite: `cargo test --workspace`");
    }
    if workspace_root.join("package.json").is_file() {
        stacks.push("Node / TypeScript (`package.json`)");
        commands.push(
            "- Check/Test: inspect scripts in `package.json` (`npm test`, `pnpm test`, `bun test`)",
        );
    }
    if workspace_root.join("pyproject.toml").is_file() {
        stacks.push("Python (`pyproject.toml`)");
        commands.push("- Test & lint: `pytest` / `ruff check`");
    }
    if workspace_root.join("go.mod").is_file() {
        stacks.push("Go (`go.mod`)");
        commands.push("- Test & vet: `go test ./... && go vet ./...`");
    }
    if stacks.is_empty() {
        stacks.push("Generic repository");
    }

    let map_rendered =
        build_repo_map(&RepoMapConfig::new(workspace_root, 1200)).map_or_default(|m| m.rendered);

    let mut content = format!(
        "# Repository Guide (`{filename}`)\n\n\
         ## Detected Stack\n{}\n\n\
         ## Verification Commands\n{}\n\n\
         ## Agent Workflow\n\
         - Read files with Hashline anchors before editing via `hash_edit`.\n\
         - Exclude generated fixtures/vendor artifacts from agent search via `.ompignore`.\n",
        stacks
            .iter()
            .map(|s| format!("- {s}"))
            .collect::<Vec<_>>()
            .join("\n"),
        if commands.is_empty() {
            "- Inspect repository scripts before running build commands.".to_string()
        } else {
            commands.join("\n")
        }
    );
    if !map_rendered.trim().is_empty() {
        content.push_str("\n## Key Modules & Symbols\n```text\n");
        content.push_str(map_rendered.trim());
        content.push_str("\n```\n");
    }

    fs::write(&target, content)?;
    Ok(target)
}

async fn attach_daemon_if_requested(
    workspace_root: &Path,
    daemon_arg: Option<&str>,
) -> Result<(Option<Arc<OmpdClient>>, Option<String>)> {
    let Some(arg) = daemon_arg else {
        return Ok((None, None));
    };
    let disc = resolve_daemon_discovery(workspace_root, Some(arg))?;
    let client = connect_daemon_discovery(&disc)
        .await
        .map_err(|e| OmpError::Session(format!("failed attaching to ompd daemon: {e}")))?;
    let initial_map = match client.repo_map_query(1500, Vec::new()).await {
        Ok(DaemonResponse::RepoMap { rendered, .. }) if !rendered.trim().is_empty() => {
            Some(rendered)
        }
        _ => None,
    };
    Ok((Some(Arc::new(client)), initial_map))
}

/// Runs the selected interactive or headless agent execution mode (`tui`, `text`, `json`, `rpc`, `acp`).
pub fn execute_run_mode(
    cli: &Cli,
    workspace_root: &Path,
    mode: CliMode,
    prompt: Option<String>,
) -> Result<()> {
    let session_db = if cli.ephemeral {
        None
    } else {
        Some(
            cli.session_db
                .clone()
                .unwrap_or_else(|| workspace_root.join(".omp").join("session.db")),
        )
    };

    let mut agent_cfg = AgentConfig::from_env(workspace_root)
        .with_model_override(cli.model.clone())
        .with_session_db(session_db.clone())
        .with_speculative(cli.speculative);
    if let Some(attr) = cli.commit_attribution.as_deref() {
        let parsed = match attr.trim().to_ascii_lowercase().as_str() {
            "co-authored-by" | "co_authored_by" | "coauthored" => CommitAttribution::CoAuthoredBy,
            "none" | "off" => CommitAttribution::None,
            _ => CommitAttribution::AssistedBy,
        };
        agent_cfg = agent_cfg.with_commit_attribution(parsed);
    }
    agent_cfg.resume_session_id.clone_from(&cli.session);

    let mut state_builder =
        ToolRuntimeState::new(workspace_root, cli.speculative)?.with_ephemeral(cli.ephemeral);
    if cli.non_interactive {
        state_builder = state_builder.with_permissions_policy(PermissionsPolicy::non_interactive());
    }

    match mode {
        CliMode::Tui => {
            if let Some(daemon_arg) = cli.daemon.as_deref() {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                let (client_opt, map_opt) =
                    rt.block_on(attach_daemon_if_requested(workspace_root, Some(daemon_arg)))?;
                if let Some(client) = client_opt {
                    state_builder = state_builder.with_daemon_client(client);
                }
                agent_cfg = agent_cfg.with_initial_repo_map(map_opt);
            }
            let registry = Arc::new(CoreToolRegistry::new(Arc::new(state_builder)));
            run_tui_session(agent_cfg, registry, prompt)
        }
        CliMode::Text | CliMode::Json => {
            let text = resolve_prompt_input(prompt)?;
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(async move {
                let (client_opt, map_opt) =
                    attach_daemon_if_requested(workspace_root, cli.daemon.as_deref()).await?;
                if let Some(client) = client_opt {
                    state_builder = state_builder.with_daemon_client(client);
                }
                agent_cfg = agent_cfg.with_initial_repo_map(map_opt);
                let registry = Arc::new(CoreToolRegistry::new(Arc::new(state_builder)));
                let mut runtime = AgentRuntime::with_default_router(agent_cfg, registry)?;
                if mode == CliMode::Json {
                    let sink = StdoutNdjsonSink;
                    runtime.run_prompt(&text, &sink).await?;
                } else {
                    let sink = StdoutTextSink;
                    runtime.run_prompt(&text, &sink).await?;
                }
                Ok(())
            })
        }
        CliMode::Rpc => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(async move {
                let (client_opt, map_opt) =
                    attach_daemon_if_requested(workspace_root, cli.daemon.as_deref()).await?;
                if let Some(client) = client_opt {
                    state_builder = state_builder.with_daemon_client(client);
                }
                agent_cfg = agent_cfg.with_initial_repo_map(map_opt);
                let registry = Arc::new(CoreToolRegistry::new(Arc::new(state_builder)));
                run_rpc_stdio(agent_cfg, registry, session_db).await
            })
        }
        CliMode::Acp => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(async move {
                let (client_opt, map_opt) =
                    attach_daemon_if_requested(workspace_root, cli.daemon.as_deref()).await?;
                if let Some(client) = client_opt {
                    state_builder = state_builder.with_daemon_client(client);
                }
                agent_cfg = agent_cfg.with_initial_repo_map(map_opt);
                let registry = Arc::new(CoreToolRegistry::new(Arc::new(state_builder)));
                run_acp_stdio(agent_cfg, registry).await
            })
        }
    }
}

fn resolve_prompt_input(prompt: Option<String>) -> Result<String> {
    if let Some(p) = prompt {
        return Ok(p);
    }
    let mut buf = String::new();
    io::stdin().read_line(&mut buf)?;
    let trimmed = buf.trim().to_string();
    if trimmed.is_empty() {
        return Err(OmpError::InvalidArgs {
            tool: "cli".to_string(),
            message: "expected prompt via `-p \"...\"` or stdin".to_string(),
        });
    }
    Ok(trimmed)
}

fn run_tui_session(
    agent_cfg: AgentConfig,
    registry: Arc<CoreToolRegistry>,
    initial_prompt: Option<String>,
) -> Result<()> {
    let (event_tx, event_rx) = unbounded::<AgentEvent>();
    let (cmd_tx, cmd_rx) = unbounded::<UiCommand>();

    if let Some(prompt) = initial_prompt {
        let _ = cmd_tx.send(UiCommand::SubmitPrompt { text: prompt });
    }

    let worker = thread::Builder::new()
        .name("omp-agent-loop".to_string())
        .spawn(move || -> Result<()> {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(async move {
                let mut runtime = AgentRuntime::with_default_router(agent_cfg, registry)?;
                let sink = CrossbeamEventSink { tx: event_tx };
                runtime.run_command_loop(cmd_rx, &sink).await
            })
        })?;

    let tui_res = run_terminal_tui(&event_rx, &cmd_tx, TuiRuntimeConfig::default());
    let _ = cmd_tx.send(UiCommand::Quit);
    let _ = worker.join();
    tui_res.map_err(|e| OmpError::Session(e.to_string()))?;
    Ok(())
}

async fn run_rpc_stdio(
    agent_cfg: AgentConfig,
    registry: Arc<CoreToolRegistry>,
    session_db: Option<PathBuf>,
) -> Result<()> {
    let workspace_root = agent_cfg.workspace_root.clone();
    let mut runtime = AgentRuntime::with_default_router(agent_cfg, registry)?;
    let sink = StdoutNdjsonSink;
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        match parse_rpc_line(&line) {
            Ok(ProtocolRequest::Initialize { id, .. }) => {
                write_json_line(&mut stdout, &jsonrpc_ok(id, &acp_initialize_result()))?;
            }
            Ok(ProtocolRequest::SessionNew { id }) => {
                write_json_line(
                    &mut stdout,
                    &jsonrpc_ok(id, &json!({ "sessionId": runtime.session_id() })),
                )?;
            }
            Ok(ProtocolRequest::Status { id }) => {
                let report = build_status_report(&workspace_root, session_db.as_deref());
                write_json_line(&mut stdout, &jsonrpc_ok(id, &serde_json::to_value(report)?))?;
            }
            Ok(ProtocolRequest::Prompt { id, text }) => {
                match runtime.run_prompt(&text, &sink).await {
                    Ok(report) => {
                        write_json_line(
                            &mut stdout,
                            &jsonrpc_ok(id, &serde_json::to_value(report)?),
                        )?;
                    }
                    Err(err) => {
                        write_json_line(&mut stdout, &jsonrpc_err(id, -32000, &err.to_string()))?;
                    }
                }
            }
            Ok(ProtocolRequest::Rewind { id }) => {
                let rewound = runtime.rewind_last_turn()?;
                write_json_line(&mut stdout, &jsonrpc_ok(id, &json!({ "rewound": rewound })))?;
            }
            Ok(ProtocolRequest::Fork { id, label }) => {
                let new_sid = runtime.fork_current_session(label.as_deref())?;
                write_json_line(
                    &mut stdout,
                    &jsonrpc_ok(id, &json!({ "sessionId": new_sid })),
                )?;
            }
            Ok(ProtocolRequest::CommitVfs { id }) => {
                let rep = runtime.commit_speculative_vfs().await?;
                write_json_line(&mut stdout, &jsonrpc_ok(id, &rep))?;
            }
            Ok(ProtocolRequest::DiscardVfs { id }) => {
                let discarded = runtime.discard_speculative_vfs();
                write_json_line(
                    &mut stdout,
                    &jsonrpc_ok(id, &json!({ "discarded": discarded })),
                )?;
            }
            Ok(ProtocolRequest::RecallMemory { id, query }) => {
                let hits = runtime.recall_memory_text(&query)?;
                write_json_line(&mut stdout, &jsonrpc_ok(id, &json!({ "hits": hits })))?;
            }
            Ok(ProtocolRequest::Abort { id }) => {
                runtime.request_abort();
                write_json_line(&mut stdout, &jsonrpc_ok(id, &json!({ "aborted": true })))?;
            }
            Ok(ProtocolRequest::Command { id, cmd }) => {
                let keep_going = runtime.execute_ui_command(cmd, &sink).await?;
                write_json_line(
                    &mut stdout,
                    &jsonrpc_ok(id, &json!({ "ok": true, "continue": keep_going })),
                )?;
                if !keep_going {
                    break;
                }
            }
            Ok(ProtocolRequest::Shutdown { id }) => {
                write_json_line(&mut stdout, &jsonrpc_ok(id, &json!({ "shutdown": true })))?;
                break;
            }
            Err(err) => {
                write_json_line(&mut stdout, &jsonrpc_err(None, -32600, &err))?;
            }
        }
    }
    Ok(())
}

async fn run_acp_stdio(agent_cfg: AgentConfig, registry: Arc<CoreToolRegistry>) -> Result<()> {
    let mut runtime = AgentRuntime::with_default_router(agent_cfg, registry)?;
    let sink = StdoutAcpSink {
        session_id: runtime.session_id().to_string(),
    };
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        match parse_jsonrpc_request(&line) {
            Ok(ProtocolRequest::Initialize { id, .. }) => {
                write_json_line(&mut stdout, &jsonrpc_ok(id, &acp_initialize_result()))?;
            }
            Ok(ProtocolRequest::SessionNew { id } | ProtocolRequest::Status { id }) => {
                write_json_line(
                    &mut stdout,
                    &jsonrpc_ok(id, &json!({ "sessionId": runtime.session_id() })),
                )?;
            }
            Ok(ProtocolRequest::Prompt { id, text }) => {
                match runtime.run_prompt(&text, &sink).await {
                    Ok(report) => {
                        write_json_line(
                            &mut stdout,
                            &jsonrpc_ok(id, &json!({ "stopReason": report.stop_reason })),
                        )?;
                    }
                    Err(err) => {
                        write_json_line(&mut stdout, &jsonrpc_err(id, -32000, &err.to_string()))?;
                    }
                }
            }
            Ok(ProtocolRequest::Abort { id }) => {
                runtime.request_abort();
                write_json_line(&mut stdout, &jsonrpc_ok(id, &json!({ "cancelled": true })))?;
            }
            Ok(ProtocolRequest::Rewind { id }) => {
                let rewound = runtime.rewind_last_turn()?;
                write_json_line(&mut stdout, &jsonrpc_ok(id, &json!({ "rewound": rewound })))?;
            }
            Ok(ProtocolRequest::Fork { id, label }) => {
                let new_sid = runtime.fork_current_session(label.as_deref())?;
                write_json_line(
                    &mut stdout,
                    &jsonrpc_ok(id, &json!({ "sessionId": new_sid })),
                )?;
            }
            Ok(ProtocolRequest::CommitVfs { id }) => {
                let rep = runtime.commit_speculative_vfs().await?;
                write_json_line(&mut stdout, &jsonrpc_ok(id, &rep))?;
            }
            Ok(ProtocolRequest::DiscardVfs { id }) => {
                let discarded = runtime.discard_speculative_vfs();
                write_json_line(
                    &mut stdout,
                    &jsonrpc_ok(id, &json!({ "discarded": discarded })),
                )?;
            }
            Ok(ProtocolRequest::RecallMemory { id, query }) => {
                let hits = runtime.recall_memory_text(&query)?;
                write_json_line(&mut stdout, &jsonrpc_ok(id, &json!({ "hits": hits })))?;
            }
            Ok(ProtocolRequest::Command { id, cmd }) => {
                let keep_going = runtime.execute_ui_command(cmd, &sink).await?;
                write_json_line(
                    &mut stdout,
                    &jsonrpc_ok(id, &json!({ "ok": true, "continue": keep_going })),
                )?;
                if !keep_going {
                    break;
                }
            }
            Ok(ProtocolRequest::Shutdown { id }) => {
                write_json_line(&mut stdout, &jsonrpc_ok(id, &Value::Null))?;
                break;
            }
            Err(err) => {
                write_json_line(&mut stdout, &jsonrpc_err(None, -32601, &err))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_resolves_all_expected_modes_and_subcommands() {
        let cli_tui = Cli::try_parse_from(["omp"]).expect("parse");
        assert_eq!(
            cli_tui.resolve_action(true),
            ResolvedAction::Run {
                mode: CliMode::Tui,
                prompt: None
            }
        );

        let cli_prompt = Cli::try_parse_from(["omp", "-p", "fix bug"]).expect("parse");
        assert_eq!(
            cli_prompt.resolve_action(true),
            ResolvedAction::Run {
                mode: CliMode::Text,
                prompt: Some("fix bug".to_string())
            }
        );

        let cli_json = Cli::try_parse_from(["omp", "--mode", "json", "-p", "hi"]).expect("parse");
        assert_eq!(
            cli_json.resolve_action(true),
            ResolvedAction::Run {
                mode: CliMode::Json,
                prompt: Some("hi".to_string())
            }
        );

        let cli_rpc = Cli::try_parse_from(["omp", "--mode", "rpc"]).expect("parse");
        assert_eq!(
            cli_rpc.resolve_action(false),
            ResolvedAction::Run {
                mode: CliMode::Rpc,
                prompt: None
            }
        );

        let cli_acp = Cli::try_parse_from(["omp", "--mode", "acp"]).expect("parse");
        assert_eq!(
            cli_acp.resolve_action(false),
            ResolvedAction::Run {
                mode: CliMode::Acp,
                prompt: None
            }
        );

        let cli_status = Cli::try_parse_from(["omp", "status", "--json"]).expect("parse");
        assert_eq!(
            cli_status.resolve_action(true),
            ResolvedAction::Status { json: true }
        );

        let cli_map = Cli::try_parse_from(["omp", "repo-map", "--budget", "1200"]).expect("parse");
        assert_eq!(
            cli_map.resolve_action(true),
            ResolvedAction::RepoMap {
                budget: 1200,
                path: None,
                json: false
            }
        );

        let cli_daemon_attach =
            Cli::try_parse_from(["omp", "--daemon", "-p", "hi"]).expect("parse");
        assert_eq!(cli_daemon_attach.daemon.as_deref(), Some("auto"));

        let cli_daemon_status =
            Cli::try_parse_from(["omp", "daemon", "status", "--json"]).expect("parse");
        assert_eq!(
            cli_daemon_status.resolve_action(true),
            ResolvedAction::Daemon(DaemonActionKind::Status {
                endpoint: None,
                json: true
            })
        );
    }

    #[tokio::test]
    async fn daemon_attach_discovers_endpoint_and_fetches_warm_repo_map() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(
            temp.path().join("lib.rs"),
            "pub fn daemon_warm_fn() -> u32 { 7 }\n",
        )
        .expect("write");

        let cfg = DaemonConfig::new(temp.path()).with_watcher(false);
        let daemon = OmpDaemon::new(cfg).expect("daemon");
        let running = daemon.start_auto(None).await.expect("start");

        let discovery = daemon_discovery_path(temp.path());
        fs::create_dir_all(discovery.parent().expect("parent")).expect("mkdir");
        let disc_info = DaemonDiscoveryInfo {
            endpoint: running.endpoint().clone(),
            session_token: Some(running.session_token().to_string()),
        };
        fs::write(
            &discovery,
            serde_json::to_string_pretty(&disc_info).expect("json"),
        )
        .expect("write discovery");

        let (client_opt, map_opt) = attach_daemon_if_requested(temp.path(), Some("auto"))
            .await
            .expect("attach");
        let client = client_opt.expect("attached client");
        let status = client.status().await.expect("status");
        assert_eq!(status.workspace_root, temp.path());
        assert!(map_opt.as_deref().unwrap_or("").contains("daemon_warm_fn"));

        running.shutdown().await;
    }

    #[test]
    fn status_and_repo_map_execute_synchronously_without_runtime() {
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            temp.path().join("app.rs"),
            "pub fn compute_answer() -> i32 { 42 }\n",
        )
        .expect("write");

        let report = build_status_report(temp.path(), None);
        assert_eq!(report.core_tools.len(), 6);
        assert!(report.lazy_toolsets.contains(&"boat".to_string()));
        let rendered = format_status(&report, true).expect("json");
        assert!(rendered.contains("hash_edit"));
        assert!(rendered.contains("boat_api_key_configured"));

        let map_text = render_repo_map(temp.path(), None, 500, false).expect("repo map");
        assert!(map_text.contains("compute_answer"));
    }

    #[test]
    fn rpc_and_acp_framing_parse_and_serialize_cleanly() {
        let cmd = parse_rpc_line(r#"{"cmd":"submit_prompt","text":"hello"}"#).expect("uicommand");
        assert_eq!(
            cmd,
            ProtocolRequest::Prompt {
                id: None,
                text: "hello".to_string()
            }
        );

        let acp_init =
            parse_jsonrpc_request(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
                .expect("acp init");
        assert!(matches!(acp_init, ProtocolRequest::Initialize { .. }));

        let acp_prompt = parse_jsonrpc_request(
            r#"{"jsonrpc":"2.0","id":2,"method":"session/prompt","params":{"sessionId":"s1","prompt":[{"type":"text","text":"line 1"},{"type":"text","text":"line 2"}]}}"#,
        )
        .expect("acp prompt");
        assert_eq!(
            acp_prompt,
            ProtocolRequest::Prompt {
                id: Some(json!(2)),
                text: "line 1\nline 2".to_string()
            }
        );

        let notif = agent_event_to_acp_notification(
            "s1",
            &AgentEvent::TextDelta {
                text: "hi".to_string(),
            },
        );
        assert_eq!(notif["method"], "session/update");
        assert_eq!(notif["params"]["sessionId"], "s1");
        assert_eq!(
            notif["params"]["update"]["sessionUpdate"],
            "agent_message_chunk"
        );

        let mut buf = Vec::new();
        write_ndjson_event(
            &mut buf,
            &AgentEvent::TurnFinished {
                stop_reason: "end_turn".to_string(),
            },
        )
        .expect("ndjson");
        let line = String::from_utf8(buf).expect("utf8");
        assert!(line.ends_with('\n'));
        assert!(line.contains("turn_finished"));
    }

    #[test]
    fn omp_init_generates_agents_md_and_respects_force() {
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::write(temp.path().join("Cargo.toml"), "[package]\nname=\"demo\"\n").expect("toml");
        std::fs::write(
            temp.path().join("lib.rs"),
            "pub fn sample_helper() -> i32 { 7 }\n",
        )
        .expect("rs");

        let created = execute_init_command(temp.path(), "AGENTS.md", false).expect("init");
        let content = std::fs::read_to_string(&created).expect("read");
        assert!(content.contains("Cargo.toml"));
        assert!(content.contains("sample_helper"));

        let err = execute_init_command(temp.path(), "AGENTS.md", false).expect_err("exists");
        assert!(err.to_string().contains("--force"));

        let forced = execute_init_command(temp.path(), "AGENTS.md", true).expect("force");
        assert_eq!(forced, created);
    }
}
