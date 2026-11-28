use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::process::Child;
use tokio::sync::{RwLock, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_tungstenite::{connect_async, tungstenite::Message};

use crate::error::{ToolsetError, ToolsetResult};

const DEFAULT_CDP_TIMEOUT_SECS: u64 = 20;
const MAX_CONSOLE_BUFFER: usize = 256;

/// Metadata from Chromium `/json/version`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CdpVersionInfo {
    #[serde(rename = "Browser", default)]
    pub browser: String,
    #[serde(rename = "Protocol-Version", default)]
    pub protocol_version: String,
    #[serde(rename = "User-Agent", default)]
    pub user_agent: String,
    #[serde(rename = "webSocketDebuggerUrl", default)]
    pub web_socket_debugger_url: Option<String>,
}

/// Target entry from Chromium `/json/list`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CdpTargetInfo {
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(rename = "type", default)]
    pub target_type: String,
    #[serde(default)]
    pub url: String,
    #[serde(rename = "webSocketDebuggerUrl", default)]
    pub web_socket_debugger_url: Option<String>,
}

/// Result of `Page.navigate`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NavigateResult {
    pub url: String,
    pub frame_id: Option<String>,
    pub loader_id: Option<String>,
    pub error_text: Option<String>,
}

/// Result of clicking a DOM element via CDP `Input.dispatchMouseEvent`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClickResult {
    pub selector: String,
    pub x: f64,
    pub y: f64,
    pub clicked: bool,
}

/// Result of `Page.captureScreenshot` (PNG encoded as base64).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScreenshotResult {
    pub format: String,
    pub base64_data: String,
    pub byte_len: usize,
}

/// Result of `DOM.getDocument` snapshot.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DomSnapshotResult {
    pub root: Value,
    pub outline: String,
    pub truncated: bool,
}

/// Summary of an active session tracked by [`BrowserSessionManager`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BrowserSessionInfo {
    pub session_id: String,
    pub ws_url: String,
    pub current_url: Option<String>,
    pub managed_process: bool,
}

/// Locates a Chromium / Chrome / Edge binary on the local system.
pub fn find_chromium_binary() -> Option<PathBuf> {
    for env_key in ["OMP_CHROMIUM_BIN", "CHROME_BIN", "CHROMIUM_PATH"] {
        if let Ok(val) = std::env::var(env_key) {
            let p = PathBuf::from(val.trim());
            if p.is_file() {
                return Some(p);
            }
        }
    }

    let path_names = [
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "msedge",
    ];
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in path_names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
                #[cfg(windows)]
                {
                    let exe = dir.join(format!("{name}.exe"));
                    if exe.is_file() {
                        return Some(exe);
                    }
                }
            }
        }
    }

    let static_candidates: &[&str] = &[
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/google-chrome",
        "/usr/bin/google-chrome-stable",
        "/snap/bin/chromium",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    ];

    static_candidates
        .iter()
        .map(Path::new)
        .find(|p| p.is_file())
        .map(Path::to_path_buf)
}

/// Queries `{http_endpoint}/json/version` via `reqwest`.
pub async fn discover_version(http_endpoint: &str) -> ToolsetResult<CdpVersionInfo> {
    let base = normalize_http_endpoint(http_endpoint)?;
    let url = base
        .join("json/version")
        .map_err(|e| ToolsetError::InvalidArg(format!("invalid CDP endpoint: {e}")))?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()?;
    let resp = client.get(url).send().await?.error_for_status()?;
    Ok(resp.json::<CdpVersionInfo>().await?)
}

/// Queries `{http_endpoint}/json/list` via `reqwest`.
pub async fn discover_targets(http_endpoint: &str) -> ToolsetResult<Vec<CdpTargetInfo>> {
    let base = normalize_http_endpoint(http_endpoint)?;
    let url = base
        .join("json/list")
        .map_err(|e| ToolsetError::InvalidArg(format!("invalid CDP endpoint: {e}")))?;
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()?;
    let resp = client.get(url).send().await?.error_for_status()?;
    Ok(resp.json::<Vec<CdpTargetInfo>>().await?)
}

/// Discovers the best WebSocket debugger URL from an HTTP `DevTools` endpoint.
pub async fn discover_ws_url(http_endpoint: &str) -> ToolsetResult<String> {
    if let Ok(targets) = discover_targets(http_endpoint).await {
        if let Some(ws) = targets
            .iter()
            .find(|t| t.target_type == "page" && t.web_socket_debugger_url.is_some())
            .and_then(|t| t.web_socket_debugger_url.clone())
        {
            return Ok(ws);
        }
        if let Some(ws) = targets.into_iter().find_map(|t| t.web_socket_debugger_url) {
            return Ok(ws);
        }
    }
    let version = discover_version(http_endpoint).await?;
    version.web_socket_debugger_url.ok_or_else(|| {
        ToolsetError::CdpProtocol(format!(
            "no webSocketDebuggerUrl advertised by '{http_endpoint}'"
        ))
    })
}

fn normalize_http_endpoint(raw: &str) -> ToolsetResult<Url> {
    let mut trimmed = raw.trim().to_string();
    if !trimmed.ends_with('/') {
        trimmed.push('/');
    }
    let parsed = Url::parse(&trimmed)
        .map_err(|e| ToolsetError::InvalidArg(format!("invalid CDP HTTP endpoint '{raw}': {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(ToolsetError::InvalidArg(format!(
            "CDP discovery endpoint must be http/https, got '{}'",
            parsed.scheme()
        )));
    }
    Ok(parsed)
}

type PendingMap = HashMap<u64, oneshot::Sender<ToolsetResult<Value>>>;

/// Real asynchronous Chrome `DevTools` Protocol client over `tokio-tungstenite`.
#[derive(Debug)]
pub struct CdpClient {
    ws_url: String,
    next_id: AtomicU64,
    pending: Arc<Mutex<PendingMap>>,
    console_events: Arc<Mutex<VecDeque<Value>>>,
    cmd_tx: mpsc::Sender<String>,
    writer_task: JoinHandle<()>,
    reader_task: JoinHandle<()>,
}

impl Drop for CdpClient {
    fn drop(&mut self) {
        self.writer_task.abort();
        self.reader_task.abort();
    }
}

impl CdpClient {
    /// Connects directly to a `ws://` or `wss://` `DevTools` WebSocket URL.
    pub async fn connect(ws_url: &str) -> ToolsetResult<Self> {
        let parsed = Url::parse(ws_url.trim()).map_err(|e| {
            ToolsetError::InvalidArg(format!("invalid CDP WebSocket URL '{ws_url}': {e}"))
        })?;
        if !matches!(parsed.scheme(), "ws" | "wss") {
            return Err(ToolsetError::InvalidArg(format!(
                "CDP WebSocket URL must use ws:// or wss://, got '{}'",
                parsed.scheme()
            )));
        }

        let (ws_stream, _) = connect_async(parsed.as_str())
            .await
            .map_err(|e| ToolsetError::CdpProtocol(format!("WebSocket connect failed: {e}")))?;
        let (mut ws_sink, mut ws_source) = ws_stream.split();

        let (cmd_tx, mut cmd_rx) = mpsc::channel::<String>(64);
        let pending: Arc<Mutex<PendingMap>> = Arc::new(Mutex::new(HashMap::new()));
        let console_events = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_CONSOLE_BUFFER)));

        let pending_reader = Arc::clone(&pending);
        let console_reader = Arc::clone(&console_events);

        let writer_task = tokio::spawn(async move {
            while let Some(payload) = cmd_rx.recv().await {
                if ws_sink.send(Message::Text(payload.into())).await.is_err() {
                    break;
                }
            }
            let _ = ws_sink.close().await;
        });

        let reader_task = tokio::spawn(async move {
            while let Some(msg_res) = ws_source.next().await {
                match msg_res {
                    Ok(Message::Text(txt)) => {
                        if let Ok(val) = serde_json::from_str::<Value>(txt.as_str()) {
                            Self::handle_incoming_json(&pending_reader, &console_reader, &val);
                        }
                    }
                    Ok(Message::Binary(bin)) => {
                        if let Ok(val) = serde_json::from_slice::<Value>(&bin) {
                            Self::handle_incoming_json(&pending_reader, &console_reader, &val);
                        }
                    }
                    Ok(Message::Close(_)) | Err(_) => break,
                    Ok(_) => {}
                }
            }

            let mut map = pending_reader.lock();
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(ToolsetError::CdpProtocol(
                    "CDP WebSocket connection closed".to_string(),
                )));
            }
        });

        Ok(Self {
            ws_url: parsed.to_string(),
            next_id: AtomicU64::new(1),
            pending,
            console_events,
            cmd_tx,
            writer_task,
            reader_task,
        })
    }

    /// Discovers a page target via `reqwest` `/json/list` or `/json/version` and connects.
    pub async fn connect_http_endpoint(http_endpoint: &str) -> ToolsetResult<Self> {
        let ws_url = discover_ws_url(http_endpoint).await?;
        Self::connect(&ws_url).await
    }

    pub fn ws_url(&self) -> &str {
        &self.ws_url
    }

    /// Sends a raw CDP JSON-RPC command and awaits its matching response.
    pub async fn call(&self, method: &str, params: Value) -> ToolsetResult<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = json!({
            "id": id,
            "method": method,
            "params": params,
        });
        let serialized = serde_json::to_string(&req)?;
        let (tx, rx) = oneshot::channel();
        self.pending.lock().insert(id, tx);

        if self.cmd_tx.send(serialized).await.is_err() {
            self.pending.lock().remove(&id);
            return Err(ToolsetError::CdpProtocol(
                "CDP WebSocket writer closed".to_string(),
            ));
        }

        match tokio::time::timeout(Duration::from_secs(DEFAULT_CDP_TIMEOUT_SECS), rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(ToolsetError::CdpProtocol(
                "CDP response channel dropped".to_string(),
            )),
            Err(_) => {
                self.pending.lock().remove(&id);
                Err(ToolsetError::CdpProtocol(format!(
                    "CDP command '{method}' timed out after {DEFAULT_CDP_TIMEOUT_SECS}s"
                )))
            }
        }
    }

    /// Navigates the target page to `url` via `Page.navigate`.
    pub async fn navigate(&self, url: &str) -> ToolsetResult<NavigateResult> {
        validate_browser_url(url)?;
        let _ = self.call("Page.enable", json!({})).await;
        let res = self.call("Page.navigate", json!({ "url": url })).await?;
        let error_text = res
            .get("errorText")
            .and_then(Value::as_str)
            .map(str::to_string);
        if let Some(err) = &error_text {
            return Err(ToolsetError::CdpProtocol(format!(
                "navigation to '{url}' failed: {err}"
            )));
        }
        Ok(NavigateResult {
            url: url.to_string(),
            frame_id: res
                .get("frameId")
                .and_then(Value::as_str)
                .map(str::to_string),
            loader_id: res
                .get("loaderId")
                .and_then(Value::as_str)
                .map(str::to_string),
            error_text,
        })
    }

    /// Evaluates JavaScript in the page context via `Runtime.evaluate`.
    pub async fn eval_js(&self, expression: &str, await_promise: bool) -> ToolsetResult<Value> {
        if expression.trim().is_empty() {
            return Err(ToolsetError::InvalidArg(
                "JavaScript expression must not be empty".to_string(),
            ));
        }
        let res = self
            .call(
                "Runtime.evaluate",
                json!({
                    "expression": expression,
                    "returnByValue": true,
                    "awaitPromise": await_promise,
                }),
            )
            .await?;

        if let Some(exc) = res.get("exceptionDetails") {
            let desc = exc
                .get("exception")
                .and_then(|e| e.get("description"))
                .and_then(Value::as_str)
                .or_else(|| exc.get("text").and_then(Value::as_str))
                .unwrap_or("JavaScript evaluation threw an exception");
            return Err(ToolsetError::CdpProtocol(desc.to_string()));
        }

        if let Some(val) = res.get("result").and_then(|r| r.get("value")) {
            return Ok(val.clone());
        }
        Ok(res.get("result").cloned().unwrap_or(Value::Null))
    }

    /// Resolves `selector`'s center coordinates via `Runtime.evaluate` and dispatches real
    /// CDP mouse events (`mouseMoved`, `mousePressed`, `mouseReleased`).
    pub async fn click(&self, selector: &str) -> ToolsetResult<ClickResult> {
        if selector.trim().is_empty() {
            return Err(ToolsetError::InvalidArg(
                "CSS selector must not be empty".to_string(),
            ));
        }
        let selector_json = serde_json::to_string(selector)?;
        let locate_expr = format!(
            r"(() => {{
                const el = document.querySelector({selector_json});
                if (!el) return {{ found: false }};
                el.scrollIntoView({{ block: 'center', inline: 'center' }});
                const r = el.getBoundingClientRect();
                return {{ found: true, x: r.left + r.width / 2, y: r.top + r.height / 2 }};
            }})()"
        );
        let coords = self.eval_js(&locate_expr, false).await?;
        let found = coords
            .get("found")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if !found {
            return Err(ToolsetError::CdpProtocol(format!(
                "element matching selector '{selector}' was not found"
            )));
        }

        let x = coords.get("x").and_then(Value::as_f64).unwrap_or(0.0);
        let y = coords.get("y").and_then(Value::as_f64).unwrap_or(0.0);

        for (event_type, click_count) in [
            ("mouseMoved", 0_u64),
            ("mousePressed", 1_u64),
            ("mouseReleased", 1_u64),
        ] {
            let button = if event_type == "mouseMoved" {
                "none"
            } else {
                "left"
            };
            self.call(
                "Input.dispatchMouseEvent",
                json!({
                    "type": event_type,
                    "x": x,
                    "y": y,
                    "button": button,
                    "clickCount": click_count,
                }),
            )
            .await?;
        }

        Ok(ClickResult {
            selector: selector.to_string(),
            x,
            y,
            clicked: true,
        })
    }

    /// Captures a PNG screenshot via `Page.captureScreenshot` (returns base64 PNG data).
    pub async fn screenshot(&self, full_page: bool) -> ToolsetResult<ScreenshotResult> {
        let mut params = json!({
            "format": "png",
            "fromSurface": true,
        });
        if full_page && let Some(obj) = params.as_object_mut() {
            obj.insert("captureBeyondViewport".to_string(), Value::Bool(true));
        }

        let res = self.call("Page.captureScreenshot", params).await?;
        let base64_data = res
            .get("data")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ToolsetError::CdpProtocol(
                    "Page.captureScreenshot response missing 'data' field".to_string(),
                )
            })?
            .to_string();

        let byte_len = estimate_base64_decoded_len(&base64_data);
        Ok(ScreenshotResult {
            format: "png".to_string(),
            base64_data,
            byte_len,
        })
    }

    /// Captures a bounded DOM tree snapshot via `DOM.getDocument`.
    pub async fn dom_snapshot(&self, max_chars: usize) -> ToolsetResult<DomSnapshotResult> {
        let char_budget = max_chars.clamp(64, 512 * 1024);
        let _ = self.call("DOM.enable", json!({})).await;
        let res = self
            .call(
                "DOM.getDocument",
                json!({
                    "depth": -1,
                    "pierce": true,
                }),
            )
            .await?;

        let root = res.get("root").cloned().unwrap_or(res);
        let mut outline = String::new();
        render_dom_outline(&root, 0, &mut outline);

        let truncated = outline.chars().count() > char_budget;
        let outline = if truncated {
            outline.chars().take(char_budget).collect()
        } else {
            outline
        };

        Ok(DomSnapshotResult {
            root,
            outline,
            truncated,
        })
    }

    /// Returns buffered `Runtime.consoleAPICalled` events observed on this connection.
    pub fn console_messages(&self) -> Vec<Value> {
        self.console_events.lock().iter().cloned().collect()
    }

    /// Aborts background WebSocket reader/writer tasks cleanly.
    pub fn close(self) {
        self.writer_task.abort();
        self.reader_task.abort();
    }

    fn handle_incoming_json(
        pending: &Arc<Mutex<PendingMap>>,
        console_events: &Arc<Mutex<VecDeque<Value>>>,
        val: &Value,
    ) {
        if let Some(id) = val.get("id").and_then(Value::as_u64) {
            if let Some(tx) = pending.lock().remove(&id) {
                if let Some(err) = val.get("error") {
                    let msg = err
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown CDP error");
                    let _ = tx.send(Err(ToolsetError::CdpProtocol(msg.to_string())));
                } else {
                    let result = val.get("result").cloned().unwrap_or(Value::Null);
                    let _ = tx.send(Ok(result));
                }
            }
            return;
        }

        if val.get("method").and_then(Value::as_str) == Some("Runtime.consoleAPICalled") {
            let mut buf = console_events.lock();
            if buf.len() >= MAX_CONSOLE_BUFFER {
                buf.pop_front();
            }
            buf.push_back(val.get("params").cloned().unwrap_or(Value::Null));
        }
    }
}

struct ManagedBrowserSession {
    client: Arc<CdpClient>,
    current_url: Option<String>,
    child: Option<Child>,
    user_data_dir: Option<PathBuf>,
}

/// Thread-safe session registry managing one or more CDP browser connections and optional
/// headless Chromium subprocesses.
pub struct BrowserSessionManager {
    sessions: RwLock<HashMap<String, ManagedBrowserSession>>,
    next_seq: AtomicU64,
}

impl Default for BrowserSessionManager {
    fn default() -> Self {
        Self::new()
    }
}

impl BrowserSessionManager {
    pub fn new() -> Self {
        Self {
            sessions: RwLock::new(HashMap::new()),
            next_seq: AtomicU64::new(1),
        }
    }

    /// Connects to an existing Chromium `DevTools` endpoint (`ws://...` or `http://...`).
    pub async fn connect(&self, session_id: Option<&str>, endpoint: &str) -> ToolsetResult<String> {
        let trimmed = endpoint.trim();
        let client = if trimmed.starts_with("ws://") || trimmed.starts_with("wss://") {
            CdpClient::connect(trimmed).await?
        } else {
            CdpClient::connect_http_endpoint(trimmed).await?
        };
        let sid = self.allocate_session_id(session_id);
        self.sessions.write().await.insert(
            sid.clone(),
            ManagedBrowserSession {
                client: Arc::new(client),
                current_url: None,
                child: None,
                user_data_dir: None,
            },
        );
        Ok(sid)
    }

    /// Launches a local headless Chromium process via [`find_chromium_binary`] and connects over CDP.
    pub async fn launch_and_connect(
        &self,
        session_id: Option<&str>,
        headless: bool,
        port: Option<u16>,
    ) -> ToolsetResult<String> {
        let bin = find_chromium_binary().ok_or_else(|| {
            ToolsetError::Other(
                "no Chromium/Chrome binary found on PATH or standard install locations".to_string(),
            )
        })?;
        let debug_port = port.unwrap_or(9222);
        let sid = self.allocate_session_id(session_id);
        let profile_dir = std::env::temp_dir().join(format!("omp-cdp-{sid}"));
        std::fs::create_dir_all(&profile_dir)?;

        let mut cmd = tokio::process::Command::new(&bin);
        if headless {
            cmd.arg("--headless=new");
        }
        cmd.arg(format!("--remote-debugging-port={debug_port}"))
            .arg(format!("--user-data-dir={}", profile_dir.display()))
            .arg("--no-first-run")
            .arg("--no-default-browser-check")
            .arg("about:blank")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|e| {
            ToolsetError::Other(format!("failed to launch '{}': {e}", bin.display()))
        })?;

        let http_endpoint = format!("http://127.0.0.1:{debug_port}");
        let mut last_err = None;
        for _ in 0..30 {
            if let Some(status) = child.try_wait()? {
                let _ = std::fs::remove_dir_all(&profile_dir);
                return Err(ToolsetError::Other(format!(
                    "Chromium exited early with status {status}"
                )));
            }
            match CdpClient::connect_http_endpoint(&http_endpoint).await {
                Ok(client) => {
                    self.sessions.write().await.insert(
                        sid.clone(),
                        ManagedBrowserSession {
                            client: Arc::new(client),
                            current_url: Some("about:blank".to_string()),
                            child: Some(child),
                            user_data_dir: Some(profile_dir),
                        },
                    );
                    return Ok(sid);
                }
                Err(e) => {
                    last_err = Some(e);
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
            }
        }

        let _ = child.kill().await;
        let _ = std::fs::remove_dir_all(&profile_dir);
        Err(last_err.unwrap_or_else(|| {
            ToolsetError::CdpProtocol("timed out waiting for Chromium CDP endpoint".to_string())
        }))
    }

    pub async fn navigate(&self, session_id: &str, url: &str) -> ToolsetResult<NavigateResult> {
        let client = self.get_client(session_id).await?;
        let res = client.navigate(url).await?;
        if let Some(sess) = self.sessions.write().await.get_mut(session_id) {
            sess.current_url = Some(url.to_string());
        }
        Ok(res)
    }

    pub async fn click(&self, session_id: &str, selector: &str) -> ToolsetResult<ClickResult> {
        let client = self.get_client(session_id).await?;
        client.click(selector).await
    }

    pub async fn eval_js(
        &self,
        session_id: &str,
        expression: &str,
        await_promise: bool,
    ) -> ToolsetResult<Value> {
        let client = self.get_client(session_id).await?;
        client.eval_js(expression, await_promise).await
    }

    pub async fn screenshot(
        &self,
        session_id: &str,
        full_page: bool,
    ) -> ToolsetResult<ScreenshotResult> {
        let client = self.get_client(session_id).await?;
        client.screenshot(full_page).await
    }

    pub async fn dom_snapshot(
        &self,
        session_id: &str,
        max_chars: usize,
    ) -> ToolsetResult<DomSnapshotResult> {
        let client = self.get_client(session_id).await?;
        client.dom_snapshot(max_chars).await
    }

    pub async fn console_messages(&self, session_id: &str) -> ToolsetResult<Vec<Value>> {
        let client = self.get_client(session_id).await?;
        Ok(client.console_messages())
    }

    pub async fn close(&self, session_id: &str) -> ToolsetResult<bool> {
        let removed = self.sessions.write().await.remove(session_id);
        let Some(mut sess) = removed else {
            return Ok(false);
        };
        if let Some(mut child) = sess.child.take() {
            let _ = child.kill().await;
        }
        if let Some(dir) = sess.user_data_dir.take() {
            let _ = std::fs::remove_dir_all(dir);
        }
        Ok(true)
    }

    pub async fn list_sessions(&self) -> Vec<BrowserSessionInfo> {
        self.sessions
            .read()
            .await
            .iter()
            .map(|(id, sess)| BrowserSessionInfo {
                session_id: id.clone(),
                ws_url: sess.client.ws_url().to_string(),
                current_url: sess.current_url.clone(),
                managed_process: sess.child.is_some(),
            })
            .collect()
    }

    async fn get_client(&self, session_id: &str) -> ToolsetResult<Arc<CdpClient>> {
        self.sessions
            .read()
            .await
            .get(session_id)
            .map(|s| Arc::clone(&s.client))
            .ok_or_else(|| ToolsetError::SessionNotFound(session_id.to_string()))
    }

    fn allocate_session_id(&self, requested: Option<&str>) -> String {
        if let Some(id) = requested
            && !id.trim().is_empty()
        {
            return id.trim().to_string();
        }
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        format!("browser_{seq}")
    }
}

fn validate_browser_url(raw: &str) -> ToolsetResult<()> {
    let trimmed = raw.trim();
    if trimmed == "about:blank" {
        return Ok(());
    }
    let parsed = Url::parse(trimmed)
        .map_err(|e| ToolsetError::InvalidArg(format!("invalid browser URL '{raw}': {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https" | "data") {
        return Err(ToolsetError::InvalidArg(format!(
            "unsupported browser navigation scheme '{}'",
            parsed.scheme()
        )));
    }
    Ok(())
}

fn estimate_base64_decoded_len(b64: &str) -> usize {
    let clean_len = b64.bytes().filter(|b| !b.is_ascii_whitespace()).count();
    if clean_len == 0 {
        return 0;
    }
    let padding = b64
        .trim_end()
        .bytes()
        .rev()
        .take(2)
        .filter(|&b| b == b'=')
        .count();
    (clean_len / 4) * 3 - padding
}

fn render_dom_outline(node: &Value, depth: usize, out: &mut String) {
    use std::fmt::Write as _;

    let node_name = node
        .get("nodeName")
        .and_then(Value::as_str)
        .unwrap_or("#node");
    let node_value = node.get("nodeValue").and_then(Value::as_str).unwrap_or("");
    let indent = "  ".repeat(depth);

    if node_name == "#text" {
        let trimmed = node_value.trim();
        if !trimmed.is_empty() {
            let _ = writeln!(out, "{indent}\"{trimmed}\"");
        }
    } else {
        let attrs = format_dom_attrs(node.get("attributes"));
        if attrs.is_empty() {
            let _ = writeln!(out, "{indent}<{node_name}>");
        } else {
            let _ = writeln!(out, "{indent}<{node_name} {attrs}>");
        }
    }

    if let Some(children) = node.get("children").and_then(Value::as_array) {
        for child in children {
            render_dom_outline(child, depth + 1, out);
        }
    }
}

fn format_dom_attrs(attrs: Option<&Value>) -> String {
    let Some(arr) = attrs.and_then(Value::as_array) else {
        return String::new();
    };
    let mut pairs = Vec::new();
    for chunk in arr.chunks(2) {
        if let [k_val, v_val] = chunk
            && let (Some(k), Some(v)) = (k_val.as_str(), v_val.as_str())
        {
            pairs.push(format!("{k}=\"{v}\""));
        }
    }
    pairs.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_http_discovery(ws_url: String) -> (String, JoinHandle<()>) {
        let http_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind http");
        let http_addr = http_listener.local_addr().expect("http local_addr");
        let http_url = format!("http://{http_addr}");

        let http_task = tokio::spawn(async move {
            while let Ok((mut sock, _)) = http_listener.accept().await {
                let ws_target = ws_url.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let body = if req.starts_with("GET /json/version") {
                        json!({
                            "Browser": "MockChrome/130.0",
                            "Protocol-Version": "1.3",
                            "User-Agent": "MockChrome",
                            "webSocketDebuggerUrl": ws_target,
                        })
                        .to_string()
                    } else {
                        json!([{
                            "id": "page-1",
                            "title": "Mock Page",
                            "type": "page",
                            "url": "https://example.test/",
                            "webSocketDebuggerUrl": ws_target,
                        }])
                        .to_string()
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        (http_url, http_task)
    }

    async fn spawn_mock_cdp_server() -> (String, String, JoinHandle<()>) {
        let ws_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ws");
        let ws_addr = ws_listener.local_addr().expect("ws local_addr");
        let ws_url = format!("ws://{ws_addr}/devtools/page/1");
        let (http_url, http_task) = spawn_mock_http_discovery(ws_url.clone()).await;

        let ws_task = tokio::spawn(async move {
            let Ok((stream, _)) = ws_listener.accept().await else {
                http_task.abort();
                return;
            };
            let ws = tokio_tungstenite::accept_async(stream)
                .await
                .expect("accept ws");
            let (mut sink, mut source) = ws.split();

            let console_evt = json!({
                "method": "Runtime.consoleAPICalled",
                "params": { "type": "log", "args": [{ "value": "mock-ready" }] }
            });
            let _ = sink
                .send(Message::Text(console_evt.to_string().into()))
                .await;

            while let Some(Ok(msg)) = source.next().await {
                let Message::Text(txt) = msg else {
                    if matches!(msg, Message::Close(_)) {
                        break;
                    }
                    continue;
                };
                let req: Value = serde_json::from_str(txt.as_str()).expect("json rpc");
                let id = req.get("id").and_then(Value::as_u64).unwrap_or(0);
                let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                let params = req.get("params").cloned().unwrap_or(Value::Null);

                let result = match method {
                    "Page.navigate" => json!({
                        "frameId": "frame-1",
                        "loaderId": "loader-1"
                    }),
                    "Runtime.evaluate" => {
                        let expr = params
                            .get("expression")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if expr.contains("getBoundingClientRect") {
                            json!({ "result": { "type": "object", "value": { "found": true, "x": 120.5, "y": 42.0 } } })
                        } else {
                            json!({ "result": { "type": "string", "value": "evaluated-ok" } })
                        }
                    }
                    "Page.captureScreenshot" => json!({ "data": "iVBORw0KGgo=" }),
                    "DOM.getDocument" => json!({
                        "root": {
                            "nodeName": "#document",
                            "children": [{
                                "nodeName": "HTML",
                                "children": [{
                                    "nodeName": "BODY",
                                    "children": [{
                                        "nodeName": "BUTTON",
                                        "attributes": ["id", "submit"],
                                        "children": [{
                                            "nodeName": "#text",
                                            "nodeValue": "Click Me"
                                        }]
                                    }]
                                }]
                            }]
                        }
                    }),
                    _ => json!({}),
                };

                let resp = json!({ "id": id, "result": result });
                if sink
                    .send(Message::Text(resp.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
            http_task.abort();
        });

        (http_url, ws_url, ws_task)
    }

    #[tokio::test]
    async fn cdp_client_and_session_manager_e2e_over_mock_ws() {
        let (http_url, ws_url, server_handle) = spawn_mock_cdp_server().await;

        let version = discover_version(&http_url).await.expect("discover_version");
        assert_eq!(version.browser, "MockChrome/130.0");
        assert_eq!(
            version.web_socket_debugger_url.as_deref(),
            Some(ws_url.as_str())
        );

        let targets = discover_targets(&http_url).await.expect("discover_targets");
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].target_type, "page");

        let mgr = BrowserSessionManager::new();
        let sid = mgr
            .connect(Some("mock-sess"), &http_url)
            .await
            .expect("connect via http discovery");

        let nav = mgr
            .navigate(&sid, "https://example.test/dashboard")
            .await
            .expect("navigate");
        assert_eq!(nav.frame_id.as_deref(), Some("frame-1"));

        let click = mgr.click(&sid, "#submit").await.expect("click");
        assert!(click.clicked);
        assert!((click.x - 120.5).abs() < f64::EPSILON);

        let eval = mgr
            .eval_js(&sid, "document.title", true)
            .await
            .expect("eval_js");
        assert_eq!(eval, json!("evaluated-ok"));

        let shot = mgr.screenshot(&sid, true).await.expect("screenshot");
        assert_eq!(shot.format, "png");
        assert_eq!(shot.base64_data, "iVBORw0KGgo=");
        assert_eq!(shot.byte_len, 8);

        let dom = mgr.dom_snapshot(&sid, 4096).await.expect("dom_snapshot");
        assert!(!dom.truncated);
        assert!(dom.outline.contains("<BUTTON id=\"submit\">"));
        assert!(dom.outline.contains("Click Me"));

        let logs = mgr.console_messages(&sid).await.expect("console_messages");
        assert_eq!(logs.len(), 1);

        let listed = mgr.list_sessions().await;
        assert_eq!(listed.len(), 1);
        assert_eq!(
            listed[0].current_url.as_deref(),
            Some("https://example.test/dashboard")
        );

        assert!(mgr.close(&sid).await.expect("close"));
        assert!(mgr.list_sessions().await.is_empty());
        server_handle.abort();
    }
}
