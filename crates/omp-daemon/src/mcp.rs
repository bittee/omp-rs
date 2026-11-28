//! Async NDJSON `JSON-RPC 2.0` stdio MCP client (`McpStdioClient`) and server registry (`McpRegistry`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex as AsyncMutex, oneshot};
use tokio::task::JoinHandle;
use tracing::{debug, warn};

/// Default MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Maximum single NDJSON frame size accepted from an MCP server (16 MiB).
pub const MAX_MCP_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum pagination hops when exhausting `tools/list` cursors.
const MAX_TOOL_LIST_PAGES: usize = 64;

/// Maximum stderr lines retained for diagnostic error reporting.
const MAX_STDERR_LINES: usize = 32;

/// Default request timeout for MCP stdio RPC calls.
pub const DEFAULT_MCP_TIMEOUT: Duration = Duration::from_secs(30);

/// Errors returned by `McpStdioClient` and `McpRegistry`.
#[derive(Debug, Error)]
pub enum McpError {
    #[error("failed to spawn MCP server '{name}': {source}")]
    Spawn {
        name: String,
        #[source]
        source: std::io::Error,
    },

    #[error("MCP server '{0}' is not registered")]
    UnknownServer(String),

    #[error("MCP transport closed for '{server}'{stderr_context}")]
    TransportClosed {
        server: String,
        stderr_context: String,
    },

    #[error("MCP request '{method}' to '{server}' timed out after {timeout:?}")]
    Timeout {
        server: String,
        method: String,
        timeout: Duration,
    },

    #[error("MCP JSON-RPC error ({code}) from '{server}': {message}")]
    JsonRpc {
        server: String,
        code: i64,
        message: String,
        data: Option<Value>,
    },

    #[error("MCP frame exceeded maximum size ({MAX_MCP_LINE_BYTES} bytes)")]
    FrameTooLarge,

    #[error("MCP protocol error for '{server}': {message}")]
    Protocol { server: String, message: String },

    #[error("I/O error on MCP transport: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Configuration required to spawn and initialize a stdio MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub cwd: Option<PathBuf>,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
}

impl McpServerConfig {
    /// Construct a server configuration with default timeout and empty env/cwd.
    pub fn new(name: impl Into<String>, command: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            name: name.into(),
            command: command.into(),
            args,
            env: BTreeMap::new(),
            cwd: None,
            timeout_ms: default_timeout_ms(),
        }
    }

    pub fn timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms.max(100))
    }
}

const fn default_timeout_ms() -> u64 {
    30_000
}

/// Server identity metadata returned by the MCP `initialize` handshake.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpImplementationInfo {
    pub name: String,
    #[serde(default)]
    pub version: Option<String>,
}

/// Parsed `initialize` result payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpInitializeResult {
    #[serde(default)]
    pub protocol_version: String,
    #[serde(default)]
    pub capabilities: Value,
    #[serde(default)]
    pub server_info: Option<McpImplementationInfo>,
    #[serde(default)]
    pub instructions: Option<String>,
}

/// Single tool definition exposed by an MCP server via `tools/list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpToolInfo {
    pub server: String,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default = "default_empty_schema")]
    pub input_schema: Value,
}

/// Result returned by `tools/call`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct McpCallResult {
    pub server: String,
    pub tool: String,
    #[serde(default)]
    pub content: Vec<Value>,
    #[serde(default)]
    pub structured_content: Option<Value>,
    #[serde(default)]
    pub is_error: bool,
    #[serde(default)]
    pub text: String,
}

/// Summary of a connected MCP server inside `McpRegistry`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerSummary {
    pub name: String,
    pub protocol_version: String,
    pub server_info: Option<String>,
    pub tool_count: usize,
    pub connected: bool,
}

#[derive(Debug, Deserialize)]
struct WireToolsListResult {
    #[serde(default)]
    tools: Vec<WireToolDefinition>,
    #[serde(default, rename = "nextCursor")]
    next_cursor: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireToolDefinition {
    name: String,
    #[serde(default)]
    description: Option<String>,
    #[serde(default = "default_empty_schema")]
    input_schema: Value,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct WireToolCallResult {
    #[serde(default)]
    content: Vec<Value>,
    #[serde(default)]
    structured_content: Option<Value>,
    #[serde(default)]
    is_error: bool,
}

type PendingMap = HashMap<u64, oneshot::Sender<Result<Value, McpError>>>;
type BoxedWriter = Box<dyn AsyncWrite + Unpin + Send>;

/// Async NDJSON `JSON-RPC 2.0` client for a single stdio MCP server.
pub struct McpStdioClient {
    name: String,
    timeout: Duration,
    next_id: AtomicU64,
    closed: Arc<AtomicBool>,
    writer: Arc<AsyncMutex<BoxedWriter>>,
    pending: Arc<Mutex<PendingMap>>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    initialize_result: McpInitializeResult,
    cached_tools: RwLock<Vec<McpToolInfo>>,
    child: Mutex<Option<Child>>,
    reader_task: Mutex<Option<JoinHandle<()>>>,
    stderr_task: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for McpStdioClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpStdioClient")
            .field("name", &self.name)
            .field("connected", &!self.closed.load(Ordering::Acquire))
            .field("protocol_version", &self.initialize_result.protocol_version)
            .finish_non_exhaustive()
    }
}

impl McpStdioClient {
    /// Spawn a stdio MCP child process and complete the `initialize` +
    /// `notifications/initialized` handshake.
    pub async fn connect(config: McpServerConfig) -> Result<Self, McpError> {
        let mut cmd = Command::new(&config.command);
        cmd.args(&config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        if let Some(cwd) = &config.cwd {
            cmd.current_dir(cwd);
        }
        if !config.env.is_empty() {
            cmd.envs(&config.env);
        }

        let mut child = cmd.spawn().map_err(|source| McpError::Spawn {
            name: config.name.clone(),
            source,
        })?;

        let stdin = child.stdin.take().ok_or_else(|| McpError::Protocol {
            server: config.name.clone(),
            message: "child stdin pipe unavailable".to_string(),
        })?;
        let stdout = child.stdout.take().ok_or_else(|| McpError::Protocol {
            server: config.name.clone(),
            message: "child stdout pipe unavailable".to_string(),
        })?;
        let stderr = child.stderr.take();

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STDERR_LINES)));
        let stderr_task = stderr.map(|err| spawn_stderr_drain(err, Arc::clone(&stderr_tail)));

        Self::connect_with_parts(
            config.name.clone(),
            config.timeout(),
            stdout,
            stdin,
            Some(child),
            stderr_tail,
            stderr_task,
        )
        .await
    }

    /// Connect over arbitrary async byte streams (ideal for `tokio::io::duplex` tests)
    /// and execute the MCP `initialize` + `notifications/initialized` handshake.
    pub async fn from_streams<R, W>(
        name: impl Into<String>,
        reader: R,
        writer: W,
        timeout: Duration,
    ) -> Result<Self, McpError>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        Self::connect_with_parts(
            name.into(),
            timeout,
            reader,
            writer,
            None,
            Arc::new(Mutex::new(VecDeque::new())),
            None,
        )
        .await
    }

    async fn connect_with_parts<R, W>(
        name: String,
        timeout: Duration,
        reader: R,
        writer: W,
        child: Option<Child>,
        stderr_tail: Arc<Mutex<VecDeque<String>>>,
        stderr_task: Option<JoinHandle<()>>,
    ) -> Result<Self, McpError>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let pending: Arc<Mutex<PendingMap>> = Arc::new(Mutex::new(HashMap::new()));
        let closed = Arc::new(AtomicBool::new(false));
        let reader_handle = spawn_stdout_reader(
            name.clone(),
            reader,
            Arc::clone(&pending),
            Arc::clone(&closed),
            Arc::clone(&stderr_tail),
        );

        let mut client = Self {
            name,
            timeout: timeout.max(Duration::from_millis(100)),
            next_id: AtomicU64::new(1),
            closed,
            writer: Arc::new(AsyncMutex::new(Box::new(writer))),
            pending,
            stderr_tail,
            initialize_result: McpInitializeResult {
                protocol_version: String::new(),
                capabilities: Value::Null,
                server_info: None,
                instructions: None,
            },
            cached_tools: RwLock::new(Vec::new()),
            child: Mutex::new(child),
            reader_task: Mutex::new(Some(reader_handle)),
            stderr_task: Mutex::new(stderr_task),
        };

        let init_params = json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {
                "name": "omp-daemon",
                "version": env!("CARGO_PKG_VERSION"),
            }
        });
        let raw_init = client.request("initialize", Some(init_params)).await?;
        let init_result: McpInitializeResult = serde_json::from_value(raw_init)?;
        client.initialize_result = init_result;

        client
            .notify("notifications/initialized", Some(json!({})))
            .await?;
        Ok(client)
    }

    /// Logical server name in the registry.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the underlying stdio transport is still open.
    pub fn is_connected(&self) -> bool {
        !self.closed.load(Ordering::Acquire)
    }

    /// Metadata returned by the MCP `initialize` handshake.
    pub fn initialize_result(&self) -> &McpInitializeResult {
        &self.initialize_result
    }

    /// Most recently fetched tools without issuing a network/stdio call.
    pub fn cached_tools(&self) -> Vec<McpToolInfo> {
        self.cached_tools.read().clone()
    }

    /// List all tools exposed by this server (following `nextCursor` pagination).
    pub async fn list_tools(&self) -> Result<Vec<McpToolInfo>, McpError> {
        let mut cursor: Option<String> = None;
        let mut collected = Vec::new();

        for _ in 0..MAX_TOOL_LIST_PAGES {
            let params = match &cursor {
                Some(cur) => json!({ "cursor": cur }),
                None => json!({}),
            };
            let raw = self.request("tools/list", Some(params)).await?;
            let page: WireToolsListResult = serde_json::from_value(raw)?;
            for tool in page.tools {
                collected.push(McpToolInfo {
                    server: self.name.clone(),
                    name: tool.name,
                    description: tool.description,
                    input_schema: tool.input_schema,
                });
            }
            if page.next_cursor.as_deref().is_some_and(|c| !c.is_empty()) {
                cursor = page.next_cursor;
            } else {
                break;
            }
        }

        self.cached_tools.write().clone_from(&collected);
        Ok(collected)
    }

    /// Invoke a tool via MCP `tools/call`.
    pub async fn call_tool(&self, tool: &str, arguments: Value) -> Result<McpCallResult, McpError> {
        let args = if arguments.is_null() {
            json!({})
        } else {
            arguments
        };
        let params = json!({
            "name": tool,
            "arguments": args,
        });
        let raw = self.request("tools/call", Some(params)).await?;
        let parsed: WireToolCallResult = serde_json::from_value(raw)?;
        let text = extract_content_text(&parsed.content, parsed.structured_content.as_ref());
        Ok(McpCallResult {
            server: self.name.clone(),
            tool: tool.to_string(),
            content: parsed.content,
            structured_content: parsed.structured_content,
            is_error: parsed.is_error,
            text,
        })
    }

    /// Issue a raw `JSON-RPC 2.0` request and await its matching response.
    pub async fn request(&self, method: &str, params: Option<Value>) -> Result<Value, McpError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(McpError::TransportClosed {
                server: self.name.clone(),
                stderr_context: self.format_stderr_context(),
            });
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().insert(id, tx);

        let payload = match params {
            Some(p) => json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": p,
            }),
            None => json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
            }),
        };

        if let Err(err) = self.write_ndjson(&payload).await {
            self.pending.lock().remove(&id);
            return Err(err);
        }

        if let Ok(result) = tokio::time::timeout(self.timeout, rx).await {
            result.unwrap_or_else(|_| {
                Err(McpError::TransportClosed {
                    server: self.name.clone(),
                    stderr_context: self.format_stderr_context(),
                })
            })
        } else {
            self.pending.lock().remove(&id);
            Err(McpError::Timeout {
                server: self.name.clone(),
                method: method.to_string(),
                timeout: self.timeout,
            })
        }
    }

    /// Send a `JSON-RPC 2.0` notification (no `id`, no response expected).
    pub async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(McpError::TransportClosed {
                server: self.name.clone(),
                stderr_context: self.format_stderr_context(),
            });
        }

        let payload = match params {
            Some(p) => json!({
                "jsonrpc": "2.0",
                "method": method,
                "params": p,
            }),
            None => json!({
                "jsonrpc": "2.0",
                "method": method,
            }),
        };
        self.write_ndjson(&payload).await
    }

    /// Gracefully shut down the client, closing pending waiters and terminating the child process.
    pub async fn shutdown(&self) {
        self.closed.store(true, Ordering::Release);
        fail_all_pending(&self.pending, &self.name, &self.stderr_tail);

        if let Some(handle) = self.reader_task.lock().take() {
            handle.abort();
        }
        if let Some(handle) = self.stderr_task.lock().take() {
            handle.abort();
        }

        let child = self.child.lock().take();
        if let Some(mut child) = child {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }

    async fn write_ndjson(&self, value: &Value) -> Result<(), McpError> {
        let mut line = serde_json::to_string(value)?;
        line.push('\n');
        let mut writer = self.writer.lock().await;
        writer.write_all(line.as_bytes()).await?;
        writer.flush().await?;
        Ok(())
    }

    fn format_stderr_context(&self) -> String {
        format_stderr_tail(&self.stderr_tail)
    }
}

impl Drop for McpStdioClient {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        if let Some(handle) = self.reader_task.lock().take() {
            handle.abort();
        }
        if let Some(handle) = self.stderr_task.lock().take() {
            handle.abort();
        }
        if let Some(mut child) = self.child.lock().take() {
            let _ = child.start_kill();
        }
    }
}

/// Thread-safe registry managing connected stdio MCP servers and tool routing.
#[derive(Debug, Default)]
pub struct McpRegistry {
    servers: RwLock<HashMap<String, Arc<McpStdioClient>>>,
}

impl McpRegistry {
    /// Create an empty `McpRegistry`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Connect to an MCP server, initialize it, fetch its tool list, and register it.
    ///
    /// If a server with the same `config.name` is already registered, the previous
    /// connection is shut down and replaced.
    pub async fn connect(&self, config: McpServerConfig) -> Result<McpServerSummary, McpError> {
        let name = config.name.clone();
        let client = Arc::new(McpStdioClient::connect(config).await?);
        self.register_and_inspect(name, client).await
    }

    /// Register an already-connected `McpStdioClient` (useful with `from_streams` in tests).
    pub async fn register_client(
        &self,
        name: impl Into<String>,
        client: Arc<McpStdioClient>,
    ) -> Result<McpServerSummary, McpError> {
        self.register_and_inspect(name.into(), client).await
    }

    async fn register_and_inspect(
        &self,
        name: String,
        client: Arc<McpStdioClient>,
    ) -> Result<McpServerSummary, McpError> {
        let tools = client.list_tools().await?;
        let summary = build_summary(&name, &client, tools.len());
        let previous = self.servers.write().insert(name, client);
        if let Some(old) = previous {
            old.shutdown().await;
        }
        Ok(summary)
    }

    /// Disconnect and shut down a registered MCP server. Returns `true` if it existed.
    pub async fn disconnect(&self, name: &str) -> bool {
        let removed = self.servers.write().remove(name);
        if let Some(client) = removed {
            client.shutdown().await;
            true
        } else {
            false
        }
    }

    /// Disconnect and shut down all registered MCP servers.
    pub async fn disconnect_all(&self) {
        let clients: Vec<Arc<McpStdioClient>> = {
            let mut guard = self.servers.write();
            guard.drain().map(|(_, client)| client).collect()
        };
        for client in clients {
            client.shutdown().await;
        }
    }

    /// Return summaries of all currently registered servers.
    pub fn list_servers(&self) -> Vec<McpServerSummary> {
        let mut out: Vec<McpServerSummary> = self
            .servers
            .read()
            .iter()
            .map(|(name, client)| build_summary(name, client, client.cached_tools().len()))
            .collect();
        out.sort_by_key(|s| s.name.clone());
        out
    }

    /// Return the connected client handle for `name`, if registered.
    pub fn get(&self, name: &str) -> Option<Arc<McpStdioClient>> {
        self.servers.read().get(name).cloned()
    }

    /// List tools for one specific server or across all registered servers.
    pub async fn list_tools(&self, server: Option<&str>) -> Result<Vec<McpToolInfo>, McpError> {
        if let Some(name) = server {
            let client = self
                .get(name)
                .ok_or_else(|| McpError::UnknownServer(name.to_string()))?;
            return client.list_tools().await;
        }

        let mut clients: Vec<(String, Arc<McpStdioClient>)> = self
            .servers
            .read()
            .iter()
            .map(|(k, v)| (k.clone(), Arc::clone(v)))
            .collect();
        clients.sort_by_key(|(name, _)| name.clone());

        let mut all_tools = Vec::new();
        for (_name, client) in clients {
            let mut tools = client.list_tools().await?;
            all_tools.append(&mut tools);
        }
        Ok(all_tools)
    }

    /// Invoke `tool` on `server` with JSON `arguments`.
    pub async fn call_tool(
        &self,
        server: &str,
        tool: &str,
        arguments: Value,
    ) -> Result<McpCallResult, McpError> {
        let client = self
            .get(server)
            .ok_or_else(|| McpError::UnknownServer(server.to_string()))?;
        client.call_tool(tool, arguments).await
    }
}

fn build_summary(name: &str, client: &McpStdioClient, tool_count: usize) -> McpServerSummary {
    let init = client.initialize_result();
    let server_info = init.server_info.as_ref().map(|info| match &info.version {
        Some(ver) => format!("{} {ver}", info.name),
        None => info.name.clone(),
    });
    McpServerSummary {
        name: name.to_string(),
        protocol_version: init.protocol_version.clone(),
        server_info,
        tool_count,
        connected: client.is_connected(),
    }
}

fn spawn_stdout_reader<R>(
    server: String,
    reader: R,
    pending: Arc<Mutex<PendingMap>>,
    closed: Arc<AtomicBool>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
) -> JoinHandle<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut buf_reader = BufReader::new(reader);
        let mut buf = Vec::with_capacity(1024);

        loop {
            buf.clear();
            match read_bounded_line(&mut buf_reader, &mut buf, MAX_MCP_LINE_BYTES).await {
                Ok(0) => {
                    debug!(server = %server, "MCP stdout EOF");
                    break;
                }
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buf);
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    handle_incoming_line(&server, trimmed, &pending);
                }
                Err(err) => {
                    warn!(server = %server, error = %err, "MCP stdout read error");
                    break;
                }
            }
        }

        closed.store(true, Ordering::Release);
        fail_all_pending(&pending, &server, &stderr_tail);
    })
}

async fn read_bounded_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<usize, McpError> {
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total);
        }
        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take = newline_pos.map_or(available.len(), |idx| idx + 1);
        if total + take > max_bytes {
            return Err(McpError::FrameTooLarge);
        }
        out.extend_from_slice(&available[..take]);
        reader.consume(take);
        total += take;
        if newline_pos.is_some() {
            return Ok(total);
        }
    }
}

fn handle_incoming_line(server: &str, line: &str, pending: &Arc<Mutex<PendingMap>>) {
    let parsed: Value = match serde_json::from_str(line) {
        Ok(val) => val,
        Err(err) => {
            warn!(server = %server, error = %err, "ignoring malformed MCP NDJSON line");
            return;
        }
    };

    let Some(id) = extract_numeric_id(parsed.get("id")) else {
        if let Some(method) = parsed.get("method").and_then(Value::as_str) {
            debug!(server = %server, method = %method, "received MCP notification");
        }
        return;
    };

    let Some(waiter) = pending.lock().remove(&id) else {
        debug!(server = %server, id = id, "received MCP response for unknown/expired id");
        return;
    };

    if let Some(err_obj) = parsed.get("error").filter(|v| !v.is_null()) {
        let code = err_obj
            .get("code")
            .and_then(Value::as_i64)
            .unwrap_or(-32603);
        let message = err_obj
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown JSON-RPC error")
            .to_string();
        let data = err_obj.get("data").cloned();
        let _ = waiter.send(Err(McpError::JsonRpc {
            server: server.to_string(),
            code,
            message,
            data,
        }));
    } else {
        let result = parsed.get("result").cloned().unwrap_or(Value::Null);
        let _ = waiter.send(Ok(result));
    }
}

fn extract_numeric_id(val: Option<&Value>) -> Option<u64> {
    match val? {
        Value::Number(num) => num.as_u64(),
        Value::String(s) => s.parse::<u64>().ok(),
        _ => None,
    }
}

fn spawn_stderr_drain<R>(stderr: R, stderr_tail: Arc<Mutex<VecDeque<String>>>) -> JoinHandle<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut lines = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let mut tail = stderr_tail.lock();
            if tail.len() >= MAX_STDERR_LINES {
                tail.pop_front();
            }
            tail.push_back(line);
        }
    })
}

fn fail_all_pending(
    pending: &Arc<Mutex<PendingMap>>,
    server: &str,
    stderr_tail: &Arc<Mutex<VecDeque<String>>>,
) {
    let drained: Vec<oneshot::Sender<Result<Value, McpError>>> =
        pending.lock().drain().map(|(_, tx)| tx).collect();
    if drained.is_empty() {
        return;
    }
    let ctx = format_stderr_tail(stderr_tail);
    for tx in drained {
        let _ = tx.send(Err(McpError::TransportClosed {
            server: server.to_string(),
            stderr_context: ctx.clone(),
        }));
    }
}

fn format_stderr_tail(stderr_tail: &Arc<Mutex<VecDeque<String>>>) -> String {
    let guard = stderr_tail.lock();
    if guard.is_empty() {
        String::new()
    } else {
        let joined: Vec<&str> = guard.iter().map(String::as_str).collect();
        format!(" (stderr: {})", joined.join(" | "))
    }
}

fn extract_content_text(content: &[Value], structured: Option<&Value>) -> String {
    let mut parts = Vec::new();
    for item in content {
        if let Some(text) = item.get("text").and_then(Value::as_str) {
            parts.push(text.to_string());
        } else if let Some(data) = item.get("data").and_then(Value::as_str) {
            parts.push(data.to_string());
        } else {
            parts.push(item.to_string());
        }
    }
    if parts.is_empty()
        && let Some(structured_val) = structured
        && !structured_val.is_null()
    {
        return structured_val.to_string();
    }
    parts.join("\n")
}

const fn default_empty_schema() -> Value {
    Value::Null
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn send_mock_json<W: AsyncWrite + Unpin>(write_half: &mut W, value: &Value) {
        let mut out = serde_json::to_string(value).unwrap();
        out.push('\n');
        write_half.write_all(out.as_bytes()).await.unwrap();
        write_half.flush().await.unwrap();
    }

    async fn spawn_mock_duplex_server(mut server_stream: tokio::io::DuplexStream) {
        let (read_half, mut write_half) = tokio::io::split(&mut server_stream);
        let mut lines = BufReader::new(read_half).lines();
        let mut saw_initialized = false;

        while let Ok(Some(line)) = lines.next_line().await {
            let req: Value = serde_json::from_str(&line).unwrap();
            let method = req.get("method").and_then(Value::as_str).unwrap_or("");
            let id = req.get("id").cloned();

            match method {
                "initialize" => {
                    send_mock_json(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": MCP_PROTOCOL_VERSION,
                                "capabilities": { "tools": { "listChanged": false } },
                                "serverInfo": { "name": "mock-mcp", "version": "1.2.3" }
                            }
                        }),
                    )
                    .await;
                }
                "notifications/initialized" => {
                    saw_initialized = true;
                    // Also emit an unsolicited notification to prove the client skips it safely.
                    send_mock_json(
                        &mut write_half,
                        &json!({
                            "jsonrpc": "2.0",
                            "method": "notifications/message",
                            "params": { "level": "info", "data": "ready" }
                        }),
                    )
                    .await;
                }
                "tools/list" => {
                    assert!(saw_initialized, "tools/list arrived before initialized");
                    let cursor = req
                        .get("params")
                        .and_then(|p| p.get("cursor"))
                        .and_then(Value::as_str);
                    let resp = if cursor.is_none() {
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{
                                    "name": "echo",
                                    "description": "Echo text back",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": { "text": { "type": "string" } },
                                        "required": ["text"]
                                    }
                                }],
                                "nextCursor": "page-2"
                            }
                        })
                    } else {
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "tools": [{
                                    "name": "fail_demo",
                                    "description": "Returns JSON-RPC error on error=true",
                                    "inputSchema": { "type": "object" }
                                }]
                            }
                        })
                    };
                    send_mock_json(&mut write_half, &resp).await;
                }
                "tools/call" => {
                    let tool = req["params"]["name"].as_str().unwrap_or("");
                    let args = &req["params"]["arguments"];
                    let resp = if tool == "echo" {
                        let text = args["text"].as_str().unwrap_or("");
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "content": [{ "type": "text", "text": format!("echo:{text}") }],
                                "isError": false
                            }
                        })
                    } else {
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32602, "message": "unknown tool" }
                        })
                    };
                    send_mock_json(&mut write_half, &resp).await;
                }
                _ => {}
            }
        }
    }

    #[tokio::test]
    async fn duplex_mcp_handshake_pagination_and_call() {
        let (client_stream, server_stream) = tokio::io::duplex(64 * 1024);
        let server_task = tokio::spawn(spawn_mock_duplex_server(server_stream));
        let (client_read, client_write) = tokio::io::split(client_stream);

        let client = Arc::new(
            McpStdioClient::from_streams("mock", client_read, client_write, Duration::from_secs(5))
                .await
                .unwrap(),
        );
        assert_eq!(
            client
                .initialize_result()
                .server_info
                .as_ref()
                .map(|s| s.name.as_str()),
            Some("mock-mcp")
        );

        let registry = McpRegistry::new();
        let summary = registry
            .register_client("mock", Arc::clone(&client))
            .await
            .unwrap();
        assert_eq!(summary.tool_count, 2);
        assert_eq!(summary.server_info.as_deref(), Some("mock-mcp 1.2.3"));

        let tools = registry.list_tools(None).await.unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "echo");
        assert_eq!(tools[1].name, "fail_demo");

        let call = registry
            .call_tool("mock", "echo", json!({ "text": "hello" }))
            .await
            .unwrap();
        assert!(!call.is_error);
        assert_eq!(call.text, "echo:hello");

        let rpc_err = registry
            .call_tool("mock", "fail_demo", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(rpc_err, McpError::JsonRpc { code: -32602, .. }));

        assert!(registry.disconnect("mock").await);
        assert!(registry.list_servers().is_empty());
        drop(client);
        let _ = server_task.await;
    }

    #[tokio::test]
    async fn real_subprocess_python_mock_mcp_server() {
        let python = if Command::new("python3")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .is_ok_and(|s| s.success())
        {
            "python3"
        } else {
            return;
        };

        let script = r#"
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "py-mock", "version": "0.1.0"}
        }}
        print(json.dumps(resp), flush=True)
    elif method == "notifications/initialized":
        continue
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "tools": [{"name": "add", "description": "Add two ints", "inputSchema": {"type": "object"}}]
        }}
        print(json.dumps(resp), flush=True)
    elif method == "tools/call":
        args = msg["params"]["arguments"]
        total = int(args["a"]) + int(args["b"])
        resp = {"jsonrpc": "2.0", "id": mid, "result": {
            "content": [{"type": "text", "text": str(total)}],
            "isError": False
        }}
        print(json.dumps(resp), flush=True)
"#;

        let mut cfg = McpServerConfig::new(
            "py-calc",
            python,
            vec!["-u".to_string(), "-c".to_string(), script.to_string()],
        );
        cfg.timeout_ms = 5_000;

        let registry = McpRegistry::new();
        let summary = registry.connect(cfg).await.unwrap();
        assert_eq!(summary.name, "py-calc");
        assert_eq!(summary.tool_count, 1);

        let result = registry
            .call_tool("py-calc", "add", json!({ "a": 19, "b": 23 }))
            .await
            .unwrap();
        assert_eq!(result.text, "42");
        assert!(!result.is_error);

        registry.disconnect_all().await;
    }
}
