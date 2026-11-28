use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::process::{Child, Command};
use tokio::sync::{Notify, oneshot};

use crate::error::{LspError, LspResult};
use crate::framing::{read_frame, write_frame};

const DEFAULT_DAP_TIMEOUT: Duration = Duration::from_secs(15);

fn default_adapter_id() -> String {
    "omp-dap".to_string()
}

/// Configuration for launching a debuggee through a DAP adapter subprocess.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DapLaunchConfig {
    pub adapter_command: String,
    #[serde(default)]
    pub adapter_args: Vec<String>,
    #[serde(default = "default_adapter_id")]
    pub adapter_id: String,
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub stop_on_entry: bool,
    #[serde(default)]
    pub extra_launch_args: Option<Value>,
}

/// Breakpoint specification sent to DAP `setBreakpoints`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceBreakpoint {
    pub line: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit_condition: Option<String>,
}

impl SourceBreakpoint {
    pub const fn line(line: u32) -> Self {
        Self {
            line,
            column: None,
            condition: None,
            hit_condition: None,
        }
    }
}

/// Verified breakpoint returned by DAP `setBreakpoints`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Breakpoint {
    #[serde(default)]
    pub id: Option<i64>,
    pub verified: bool,
    #[serde(default)]
    pub line: Option<u32>,
    #[serde(default)]
    pub message: Option<String>,
}

/// DAP `Source` metadata attached to a stack frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DapSource {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub path: Option<String>,
}

/// DAP `StackFrame` returned by `stackTrace`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackFrame {
    pub id: i64,
    pub name: String,
    #[serde(default)]
    pub source: Option<DapSource>,
    pub line: u32,
    #[serde(default)]
    pub column: u32,
}

/// DAP `continue` response body.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContinueResult {
    #[serde(default, rename = "allThreadsContinued")]
    pub all_threads_continued: Option<bool>,
}

/// DAP `evaluate` response body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvaluateResult {
    pub result: String,
    #[serde(default, rename = "type")]
    pub value_type: Option<String>,
    #[serde(default, rename = "variablesReference")]
    pub variables_reference: i64,
}

/// Asynchronous DAP event emitted by the adapter (e.g., `stopped`, `output`, `terminated`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DapEvent {
    pub event: String,
    #[serde(default)]
    pub body: Option<Value>,
}

/// Async Debug Adapter Protocol (DAP) client over bounded `Content-Length` framing.
pub struct DapClient {
    next_seq: AtomicI64,
    alive: AtomicBool,
    writer: Arc<tokio::sync::Mutex<Box<dyn AsyncWrite + Unpin + Send>>>,
    pending: Arc<Mutex<HashMap<i64, oneshot::Sender<LspResult<Value>>>>>,
    events: Arc<Mutex<VecDeque<DapEvent>>>,
    events_notify: Arc<Notify>,
    reader_task: tokio::task::JoinHandle<()>,
    child: Mutex<Option<Child>>,
    request_timeout: Duration,
}

impl Drop for DapClient {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::SeqCst);
        self.reader_task.abort();
    }
}

impl DapClient {
    /// Attaches a [`DapClient`] to `AsyncRead` / `AsyncWrite` streams and runs DAP `initialize`.
    pub async fn from_streams<R, W>(
        reader: R,
        writer: W,
        adapter_id: impl Into<String>,
    ) -> LspResult<Self>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let writer_box: Box<dyn AsyncWrite + Unpin + Send> = Box::new(writer);
        let writer_arc = Arc::new(tokio::sync::Mutex::new(writer_box));
        let pending: Arc<Mutex<HashMap<i64, oneshot::Sender<LspResult<Value>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let events = Arc::new(Mutex::new(VecDeque::new()));
        let events_notify = Arc::new(Notify::new());
        let alive = Arc::new(AtomicBool::new(true));

        let reader_task = spawn_dap_reader(
            reader,
            Arc::clone(&pending),
            Arc::clone(&events),
            Arc::clone(&events_notify),
            Arc::clone(&alive),
        );

        let client = Self {
            next_seq: AtomicI64::new(1),
            alive: AtomicBool::new(true),
            writer: writer_arc,
            pending,
            events,
            events_notify,
            reader_task,
            child: Mutex::new(None),
            request_timeout: DEFAULT_DAP_TIMEOUT,
        };

        client.initialize(&adapter_id.into()).await?;
        Ok(client)
    }

    /// Spawns a DAP adapter subprocess and runs the `initialize` handshake.
    pub async fn spawn(
        command: &str,
        args: &[String],
        cwd: Option<&Path>,
        adapter_id: &str,
    ) -> LspResult<Self> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }

        let mut child = cmd.spawn().map_err(|err| LspError::ServerUnavailable {
            server: command.to_string(),
            reason: err.to_string(),
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| LspError::ServerUnavailable {
                server: command.to_string(),
                reason: "failed to capture DAP stdin pipe".to_string(),
            })?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| LspError::ServerUnavailable {
                server: command.to_string(),
                reason: "failed to capture DAP stdout pipe".to_string(),
            })?;

        let client = Self::from_streams(stdout, stdin, adapter_id).await?;
        *client.child.lock() = Some(child);
        Ok(client)
    }

    /// Returns `true` if the DAP transport is still open.
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst) && !self.reader_task.is_finished()
    }

    async fn initialize(&self, adapter_id: &str) -> LspResult<Value> {
        self.request(
            "initialize",
            Some(json!({
                "clientID": "omp-rs",
                "clientName": "omp-lsp",
                "adapterID": adapter_id,
                "linesStartAt1": true,
                "columnsStartAt1": true,
                "pathFormat": "path",
                "supportsVariableType": true,
            })),
        )
        .await
    }

    /// Sends a DAP request and returns the response `body` on `success == true`.
    pub async fn request(&self, command: &str, arguments: Option<Value>) -> LspResult<Value> {
        if !self.is_alive() {
            return Err(LspError::Closed);
        }
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().insert(seq, tx);

        let mut payload = json!({
            "seq": seq,
            "type": "request",
            "command": command,
        });
        if let Some(args) = arguments {
            payload["arguments"] = args;
        }

        {
            let mut guard = self.writer.lock().await;
            if let Err(err) = write_frame(&mut *guard, &payload).await {
                self.pending.lock().remove(&seq);
                self.alive.store(false, Ordering::SeqCst);
                return Err(err);
            }
        }

        match tokio::time::timeout(self.request_timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(LspError::Closed),
            Err(_) => {
                self.pending.lock().remove(&seq);
                Err(LspError::Timeout(format!(
                    "DAP request '{command}' timed out"
                )))
            }
        }
    }

    /// Sends a DAP `launch` request with the supplied [`DapLaunchConfig`].
    pub async fn launch(&self, config: &DapLaunchConfig) -> LspResult<Value> {
        let mut args = json!({
            "program": config.program,
            "args": config.args,
            "stopOnEntry": config.stop_on_entry,
        });
        if let Some(cwd) = &config.cwd {
            args["cwd"] = json!(cwd.to_string_lossy());
        }
        if !config.env.is_empty() {
            args["env"] = json!(config.env);
        }
        if let Some(Value::Object(extra)) = &config.extra_launch_args
            && let Some(obj) = args.as_object_mut()
        {
            for (k, v) in extra {
                obj.insert(k.clone(), v.clone());
            }
        }
        self.request("launch", Some(args)).await
    }

    /// Sends `configurationDone` to signal initial breakpoint configuration is complete.
    pub async fn configuration_done(&self) -> LspResult<Value> {
        self.request("configurationDone", Some(json!({}))).await
    }

    /// Sends DAP `setBreakpoints` for `source_path` and returns verified breakpoints.
    pub async fn set_breakpoints(
        &self,
        source_path: &Path,
        breakpoints: &[SourceBreakpoint],
    ) -> LspResult<Vec<Breakpoint>> {
        let bp_values: Vec<Value> = breakpoints
            .iter()
            .map(|bp| {
                let mut obj = json!({ "line": bp.line });
                if let Some(col) = bp.column {
                    obj["column"] = json!(col);
                }
                if let Some(cond) = &bp.condition {
                    obj["condition"] = json!(cond);
                }
                if let Some(hit) = &bp.hit_condition {
                    obj["hitCondition"] = json!(hit);
                }
                obj
            })
            .collect();

        let body = self
            .request(
                "setBreakpoints",
                Some(json!({
                    "source": {
                        "name": source_path.file_name().and_then(|n| n.to_str()),
                        "path": source_path.to_string_lossy(),
                    },
                    "breakpoints": bp_values,
                })),
            )
            .await?;

        let raw_bps = body
            .get("breakpoints")
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));
        let parsed: Vec<Breakpoint> = serde_json::from_value(raw_bps)?;
        Ok(parsed)
    }

    /// Sends DAP `continue` for `thread_id`.
    pub async fn continue_exec(&self, thread_id: i64) -> LspResult<ContinueResult> {
        let body = self
            .request("continue", Some(json!({ "threadId": thread_id })))
            .await?;
        if body.is_null() {
            return Ok(ContinueResult::default());
        }
        Ok(serde_json::from_value(body)?)
    }

    /// Sends DAP `stackTrace` for `thread_id` and returns parsed stack frames.
    pub async fn stack_trace(
        &self,
        thread_id: i64,
        start_frame: Option<u32>,
        levels: Option<u32>,
    ) -> LspResult<Vec<StackFrame>> {
        let mut args = json!({ "threadId": thread_id });
        if let Some(start) = start_frame {
            args["startFrame"] = json!(start);
        }
        if let Some(lvls) = levels {
            args["levels"] = json!(lvls);
        }

        let body = self.request("stackTrace", Some(args)).await?;
        let raw_frames = body
            .get("stackFrames")
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));
        let frames: Vec<StackFrame> = serde_json::from_value(raw_frames)?;
        Ok(frames)
    }

    /// Sends DAP `evaluate` for `expression` in optional `frame_id` and `context`.
    pub async fn evaluate(
        &self,
        expression: &str,
        frame_id: Option<i64>,
        context: Option<&str>,
    ) -> LspResult<EvaluateResult> {
        let mut args = json!({ "expression": expression });
        if let Some(fid) = frame_id {
            args["frameId"] = json!(fid);
        }
        if let Some(ctx) = context {
            args["context"] = json!(ctx);
        }
        let body = self.request("evaluate", Some(args)).await?;
        Ok(serde_json::from_value(body)?)
    }

    /// Sends DAP `disconnect` and marks the client closed.
    pub async fn disconnect(&self, terminate_debuggee: bool) -> LspResult<()> {
        if self.is_alive() {
            let _ = self
                .request(
                    "disconnect",
                    Some(json!({ "terminateDebuggee": terminate_debuggee })),
                )
                .await?;
        }
        self.alive.store(false, Ordering::SeqCst);
        if let Some(mut child) = self.child.lock().take() {
            let _ = child.start_kill();
        }
        Ok(())
    }

    /// Drains all buffered DAP events emitted by the adapter.
    pub fn drain_events(&self) -> Vec<DapEvent> {
        self.events.lock().drain(..).collect()
    }

    /// Waits up to `timeout` for a DAP event with name `event_name`.
    pub async fn wait_for_event(&self, event_name: &str, timeout: Duration) -> Option<DapEvent> {
        let deadline = Instant::now() + timeout;
        loop {
            {
                let mut guard = self.events.lock();
                if let Some(pos) = guard.iter().position(|e| e.event == event_name) {
                    return guard.remove(pos);
                }
            }
            let now = Instant::now();
            if now >= deadline || !self.is_alive() {
                return None;
            }
            let remaining = deadline.saturating_duration_since(now);
            let _ = tokio::time::timeout(remaining, self.events_notify.notified()).await;
        }
    }
}

fn spawn_dap_reader<R>(
    mut reader: R,
    pending: Arc<Mutex<HashMap<i64, oneshot::Sender<LspResult<Value>>>>>,
    events: Arc<Mutex<VecDeque<DapEvent>>>,
    events_notify: Arc<Notify>,
    alive: Arc<AtomicBool>,
) -> tokio::task::JoinHandle<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        while let Ok(Some(msg)) = read_frame(&mut reader).await {
            let msg_type = msg.get("type").and_then(Value::as_str).unwrap_or("");
            match msg_type {
                "response" => {
                    if let Some(req_seq) = msg.get("request_seq").and_then(Value::as_i64)
                        && let Some(tx) = pending.lock().remove(&req_seq)
                    {
                        let success = msg.get("success").and_then(Value::as_bool).unwrap_or(false);
                        if success {
                            let body = msg.get("body").cloned().unwrap_or(Value::Null);
                            let _ = tx.send(Ok(body));
                        } else {
                            let err_msg = msg
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("DAP request failed");
                            let _ = tx.send(Err(LspError::Protocol(err_msg.to_string())));
                        }
                    }
                }
                "event" => {
                    if let Some(event_name) = msg.get("event").and_then(Value::as_str) {
                        events.lock().push_back(DapEvent {
                            event: event_name.to_string(),
                            body: msg.get("body").cloned(),
                        });
                        events_notify.notify_waiters();
                    }
                }
                _ => {}
            }
        }

        alive.store(false, Ordering::SeqCst);
        let waiters: Vec<_> = pending.lock().drain().map(|(_, tx)| tx).collect();
        for tx in waiters {
            let _ = tx.send(Err(LspError::Closed));
        }
        events_notify.notify_waiters();
    })
}

/// Registry managing active [`DapClient`] debug sessions by `session_id`.
#[derive(Default)]
pub struct DapSessionManager {
    sessions: RwLock<HashMap<String, Arc<DapClient>>>,
}

impl DapSessionManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawns and initializes a DAP adapter, launches the debuggee, and stores it under `session_id`.
    pub async fn launch(
        &self,
        session_id: impl Into<String>,
        config: &DapLaunchConfig,
    ) -> LspResult<String> {
        let sid = session_id.into();
        let client = DapClient::spawn(
            &config.adapter_command,
            &config.adapter_args,
            config.cwd.as_deref(),
            &config.adapter_id,
        )
        .await?;
        client.launch(config).await?;
        self.sessions.write().insert(sid.clone(), Arc::new(client));
        Ok(sid)
    }

    /// Registers an already-connected [`DapClient`] under `session_id`.
    pub fn register_client(&self, session_id: impl Into<String>, client: Arc<DapClient>) {
        self.sessions.write().insert(session_id.into(), client);
    }

    /// Returns a clone of the [`DapClient`] for `session_id`, if present.
    pub fn get(&self, session_id: &str) -> Option<Arc<DapClient>> {
        self.sessions.read().get(session_id).cloned()
    }

    /// Lists active DAP session IDs in sorted order.
    pub fn list_sessions(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.sessions.read().keys().cloned().collect();
        ids.sort();
        ids
    }

    fn require(&self, session_id: &str) -> LspResult<Arc<DapClient>> {
        self.get(session_id)
            .ok_or_else(|| LspError::SessionNotFound(session_id.to_string()))
    }

    /// Sets breakpoints on `session_id`.
    pub async fn set_breakpoints(
        &self,
        session_id: &str,
        source_path: &Path,
        breakpoints: &[SourceBreakpoint],
    ) -> LspResult<Vec<Breakpoint>> {
        self.require(session_id)?
            .set_breakpoints(source_path, breakpoints)
            .await
    }

    /// Resumes execution of `thread_id` on `session_id`.
    pub async fn continue_exec(
        &self,
        session_id: &str,
        thread_id: i64,
    ) -> LspResult<ContinueResult> {
        self.require(session_id)?.continue_exec(thread_id).await
    }

    /// Fetches stack frames for `thread_id` on `session_id`.
    pub async fn stack_trace(
        &self,
        session_id: &str,
        thread_id: i64,
        start_frame: Option<u32>,
        levels: Option<u32>,
    ) -> LspResult<Vec<StackFrame>> {
        self.require(session_id)?
            .stack_trace(thread_id, start_frame, levels)
            .await
    }

    /// Evaluates an expression on `session_id`.
    pub async fn evaluate(
        &self,
        session_id: &str,
        expression: &str,
        frame_id: Option<i64>,
        context: Option<&str>,
    ) -> LspResult<EvaluateResult> {
        self.require(session_id)?
            .evaluate(expression, frame_id, context)
            .await
    }

    /// Disconnects and removes `session_id` from the manager.
    pub async fn disconnect(&self, session_id: &str, terminate_debuggee: bool) -> LspResult<()> {
        let client = self
            .sessions
            .write()
            .remove(session_id)
            .ok_or_else(|| LspError::SessionNotFound(session_id.to_string()))?;
        client.disconnect(terminate_debuggee).await
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::duplex;

    use super::*;

    async fn spawn_mock_dap_server(mut stream: tokio::io::DuplexStream) {
        let mut seq = 1i64;
        while let Ok(Some(msg)) = read_frame(&mut stream).await {
            let req_seq = msg.get("seq").and_then(Value::as_i64).unwrap_or(0);
            let cmd = msg.get("command").and_then(Value::as_str).unwrap_or("");
            let args = msg.get("arguments").cloned().unwrap_or(Value::Null);

            let (success, body, extra_event) = match cmd {
                "initialize" => (
                    true,
                    json!({ "supportsConfigurationDoneRequest": true }),
                    Some(json!({
                        "seq": 999,
                        "type": "event",
                        "event": "initialized"
                    })),
                ),
                "launch" => (true, Value::Null, None),
                "setBreakpoints" => {
                    let req_bps = args["breakpoints"].as_array().cloned().unwrap_or_default();
                    let bps: Vec<Value> = req_bps
                        .into_iter()
                        .enumerate()
                        .map(|(idx, bp)| {
                            json!({
                                "id": idx + 1,
                                "verified": true,
                                "line": bp["line"],
                            })
                        })
                        .collect();
                    (true, json!({ "breakpoints": bps }), None)
                }
                "continue" => (
                    true,
                    json!({ "allThreadsContinued": true }),
                    Some(json!({
                        "seq": 1000,
                        "type": "event",
                        "event": "stopped",
                        "body": { "reason": "breakpoint", "threadId": 1 }
                    })),
                ),
                "stackTrace" => (
                    true,
                    json!({
                        "stackFrames": [{
                            "id": 101,
                            "name": "compute_variance",
                            "source": { "name": "stats.py", "path": "/repo/stats.py" },
                            "line": 42,
                            "column": 5
                        }],
                        "totalFrames": 1
                    }),
                    None,
                ),
                "evaluate" => {
                    let expr = args["expression"].as_str().unwrap_or("");
                    (
                        true,
                        json!({
                            "result": format!("eval({expr}) = 42"),
                            "type": "int",
                            "variablesReference": 0
                        }),
                        None,
                    )
                }
                "disconnect" => {
                    let resp = json!({
                        "seq": seq,
                        "type": "response",
                        "request_seq": req_seq,
                        "success": true,
                        "command": cmd,
                    });
                    let _ = write_frame(&mut stream, &resp).await;
                    break;
                }
                _ => (false, Value::Null, None),
            };

            let resp = json!({
                "seq": seq,
                "type": "response",
                "request_seq": req_seq,
                "success": success,
                "command": cmd,
                "body": body,
            });
            seq += 1;
            write_frame(&mut stream, &resp).await.unwrap();
            if let Some(ev) = extra_event {
                write_frame(&mut stream, &ev).await.unwrap();
            }
        }
    }

    #[tokio::test]
    async fn dap_client_and_session_manager_full_lifecycle() {
        let (client_stream, server_stream) = duplex(64 * 1024);
        let server_task = tokio::spawn(spawn_mock_dap_server(server_stream));

        let (reader, writer) = tokio::io::split(client_stream);
        let client = DapClient::from_streams(reader, writer, "debugpy")
            .await
            .expect("DAP initialize");

        let init_ev = client
            .wait_for_event("initialized", Duration::from_millis(500))
            .await;
        assert!(init_ev.is_some());

        let launch_cfg = DapLaunchConfig {
            adapter_command: "python3".to_string(),
            adapter_args: vec!["-m".to_string(), "debugpy.adapter".to_string()],
            adapter_id: "debugpy".to_string(),
            program: "/repo/stats.py".to_string(),
            args: Vec::new(),
            cwd: None,
            env: BTreeMap::new(),
            stop_on_entry: false,
            extra_launch_args: None,
        };
        client.launch(&launch_cfg).await.expect("launch");

        let mgr = DapSessionManager::new();
        mgr.register_client("dbg-1", Arc::new(client));
        assert_eq!(mgr.list_sessions(), vec!["dbg-1".to_string()]);

        let bps = mgr
            .set_breakpoints(
                "dbg-1",
                Path::new("/repo/stats.py"),
                &[SourceBreakpoint::line(42)],
            )
            .await
            .expect("set_breakpoints");
        assert_eq!(bps.len(), 1);
        assert!(bps[0].verified);
        assert_eq!(bps[0].line, Some(42));

        let cont = mgr.continue_exec("dbg-1", 1).await.expect("continue");
        assert_eq!(cont.all_threads_continued, Some(true));

        let stopped = mgr
            .get("dbg-1")
            .unwrap()
            .wait_for_event("stopped", Duration::from_millis(500))
            .await;
        assert!(stopped.is_some());

        let frames = mgr
            .stack_trace("dbg-1", 1, Some(0), Some(10))
            .await
            .expect("stack_trace");
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].name, "compute_variance");
        assert_eq!(frames[0].line, 42);

        let eval = mgr
            .evaluate("dbg-1", "len(xs)", Some(frames[0].id), Some("watch"))
            .await
            .expect("evaluate");
        assert_eq!(eval.result, "eval(len(xs)) = 42");

        mgr.disconnect("dbg-1", true).await.expect("disconnect");
        assert!(mgr.list_sessions().is_empty());

        server_task.await.unwrap();
    }
}
