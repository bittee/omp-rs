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
use crate::ledger::{Diagnostic, DiagnosticDelta, DiagnosticsLedger, Position, Range, path_to_uri};
use crate::pool::{LspPool, LspServerSpec, PoolStatus};

const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
const DEFAULT_DIAGNOSTICS_WAIT: Duration = Duration::from_millis(350);

/// LSP `TextEdit` returned inside a `WorkspaceEdit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextEdit {
    pub range: Range,
    #[serde(rename = "newText")]
    pub new_text: String,
}

/// LSP `TextDocumentEdit` entry inside `WorkspaceEdit::documentChanges`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextDocumentEdit {
    #[serde(rename = "textDocument")]
    pub text_document: VersionedUri,
    pub edits: Vec<TextEdit>,
}

/// Versioned URI reference in LSP `TextDocumentEdit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionedUri {
    pub uri: String,
    #[serde(default)]
    pub version: Option<i64>,
}

/// LSP `WorkspaceEdit` produced by `textDocument/rename`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceEdit {
    #[serde(default)]
    pub changes: Option<BTreeMap<String, Vec<TextEdit>>>,
    #[serde(default, rename = "documentChanges")]
    pub document_changes: Option<Vec<Value>>,
}

impl WorkspaceEdit {
    /// Collects all text edits grouped by target URI from both `changes` and `documentChanges`.
    pub fn normalized_changes(&self) -> BTreeMap<String, Vec<TextEdit>> {
        let mut out: BTreeMap<String, Vec<TextEdit>> = BTreeMap::new();
        if let Some(changes) = &self.changes {
            for (uri, edits) in changes {
                out.entry(uri.clone()).or_default().extend(edits.clone());
            }
        }
        if let Some(doc_changes) = &self.document_changes {
            for item in doc_changes {
                if let Ok(tde) = serde_json::from_value::<TextDocumentEdit>(item.clone()) {
                    out.entry(tde.text_document.uri)
                        .or_default()
                        .extend(tde.edits);
                }
            }
        }
        out
    }
}

/// LSP `textDocument/publishDiagnostics` notification payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublishDiagnosticsParams {
    pub uri: String,
    pub diagnostics: Vec<Diagnostic>,
    #[serde(default)]
    pub version: Option<i32>,
}

/// Async JSON-RPC 2.0 LSP client over bounded `Content-Length` framing.
pub struct LspClient {
    next_id: AtomicI64,
    alive: AtomicBool,
    writer: Arc<tokio::sync::Mutex<Box<dyn AsyncWrite + Unpin + Send>>>,
    pending: Arc<Mutex<HashMap<i64, oneshot::Sender<LspResult<Value>>>>>,
    diagnostics_queue: Arc<Mutex<VecDeque<PublishDiagnosticsParams>>>,
    diagnostics_notify: Arc<Notify>,
    reader_task: tokio::task::JoinHandle<()>,
    child: Mutex<Option<Child>>,
    request_timeout: Duration,
}

impl Drop for LspClient {
    fn drop(&mut self) {
        self.alive.store(false, Ordering::SeqCst);
        self.reader_task.abort();
    }
}

impl LspClient {
    /// Attaches an [`LspClient`] to arbitrary `AsyncRead` / `AsyncWrite` streams and performs
    /// the LSP `initialize` + `initialized` handshake.
    pub async fn from_streams<R, W>(
        reader: R,
        writer: W,
        workspace_root: &Path,
        initialization_options: Option<Value>,
    ) -> LspResult<Self>
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let writer_box: Box<dyn AsyncWrite + Unpin + Send> = Box::new(writer);
        let writer_arc = Arc::new(tokio::sync::Mutex::new(writer_box));
        let pending: Arc<Mutex<HashMap<i64, oneshot::Sender<LspResult<Value>>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let diagnostics_queue = Arc::new(Mutex::new(VecDeque::new()));
        let diagnostics_notify = Arc::new(Notify::new());
        let alive = Arc::new(AtomicBool::new(true));

        let reader_task = spawn_lsp_reader(
            reader,
            Arc::clone(&writer_arc),
            Arc::clone(&pending),
            Arc::clone(&diagnostics_queue),
            Arc::clone(&diagnostics_notify),
            Arc::clone(&alive),
        );

        let client = Self {
            next_id: AtomicI64::new(1),
            alive: AtomicBool::new(true),
            writer: writer_arc,
            pending,
            diagnostics_queue,
            diagnostics_notify,
            reader_task,
            child: Mutex::new(None),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
        };

        client
            .initialize_handshake(workspace_root, initialization_options)
            .await?;
        Ok(client)
    }

    /// Spawns a language server subprocess from `spec` and completes the `initialize` handshake.
    pub async fn spawn(spec: &LspServerSpec, workspace_root: &Path) -> LspResult<Self> {
        let mut cmd = Command::new(&spec.command);
        cmd.args(&spec.args)
            .current_dir(workspace_root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn().map_err(|err| LspError::ServerUnavailable {
            server: spec.name.clone(),
            reason: err.to_string(),
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| LspError::ServerUnavailable {
                server: spec.name.clone(),
                reason: "failed to capture stdin pipe".to_string(),
            })?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| LspError::ServerUnavailable {
                server: spec.name.clone(),
                reason: "failed to capture stdout pipe".to_string(),
            })?;

        let client = Self::from_streams(
            stdout,
            stdin,
            workspace_root,
            spec.initialization_options.clone(),
        )
        .await?;
        *client.child.lock() = Some(child);
        Ok(client)
    }

    /// Returns `true` if the underlying transport has not closed.
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::SeqCst) && !self.reader_task.is_finished()
    }

    async fn initialize_handshake(
        &self,
        workspace_root: &Path,
        initialization_options: Option<Value>,
    ) -> LspResult<()> {
        let root_uri = path_to_uri(workspace_root);
        let workspace_name = workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace");

        let params = json!({
            "processId": std::process::id(),
            "rootUri": root_uri,
            "workspaceFolders": [{
                "uri": root_uri,
                "name": workspace_name,
            }],
            "capabilities": {
                "textDocument": {
                    "synchronization": {
                        "didSave": true,
                        "dynamicRegistration": false,
                    },
                    "publishDiagnostics": {
                        "relatedInformation": true,
                    },
                    "rename": {
                        "prepareSupport": false,
                    }
                },
                "workspace": {
                    "workspaceFolders": true,
                }
            },
            "initializationOptions": initialization_options.unwrap_or(Value::Null),
        });

        let _ = self.request("initialize", params).await?;
        self.notify("initialized", json!({})).await?;
        Ok(())
    }

    /// Sends a JSON-RPC 2.0 request and awaits its response up to the client timeout.
    pub async fn request(&self, method: &str, params: Value) -> LspResult<Value> {
        if !self.is_alive() {
            return Err(LspError::Closed);
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().insert(id, tx);

        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });

        {
            let mut guard = self.writer.lock().await;
            if let Err(err) = write_frame(&mut *guard, &payload).await {
                self.pending.lock().remove(&id);
                self.alive.store(false, Ordering::SeqCst);
                return Err(err);
            }
        }

        match tokio::time::timeout(self.request_timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(LspError::Closed),
            Err(_) => {
                self.pending.lock().remove(&id);
                Err(LspError::Timeout(format!(
                    "LSP request '{method}' timed out"
                )))
            }
        }
    }

    /// Sends a JSON-RPC 2.0 notification (no response expected).
    pub async fn notify(&self, method: &str, params: Value) -> LspResult<()> {
        if !self.is_alive() {
            return Err(LspError::Closed);
        }
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let mut guard = self.writer.lock().await;
        if let Err(err) = write_frame(&mut *guard, &payload).await {
            self.alive.store(false, Ordering::SeqCst);
            return Err(err);
        }
        Ok(())
    }

    /// Sends `textDocument/didOpen`.
    pub async fn did_open(
        &self,
        uri: &str,
        language_id: &str,
        version: i32,
        text: &str,
    ) -> LspResult<()> {
        self.notify(
            "textDocument/didOpen",
            json!({
                "textDocument": {
                    "uri": uri,
                    "languageId": language_id,
                    "version": version,
                    "text": text,
                }
            }),
        )
        .await
    }

    /// Sends `textDocument/didChange` with full document text synchronization.
    pub async fn did_change(&self, uri: &str, version: i32, text: &str) -> LspResult<()> {
        self.notify(
            "textDocument/didChange",
            json!({
                "textDocument": {
                    "uri": uri,
                    "version": version,
                },
                "contentChanges": [{ "text": text }]
            }),
        )
        .await
    }

    /// Sends `textDocument/didClose`.
    pub async fn did_close(&self, uri: &str) -> LspResult<()> {
        self.notify(
            "textDocument/didClose",
            json!({
                "textDocument": { "uri": uri }
            }),
        )
        .await
    }

    /// Requests `textDocument/rename` at `position` and parses the resulting [`WorkspaceEdit`].
    pub async fn rename(
        &self,
        uri: &str,
        position: Position,
        new_name: &str,
    ) -> LspResult<WorkspaceEdit> {
        let value = self
            .request(
                "textDocument/rename",
                json!({
                    "textDocument": { "uri": uri },
                    "position": position,
                    "newName": new_name,
                }),
            )
            .await?;

        if value.is_null() {
            return Ok(WorkspaceEdit::default());
        }
        let edit: WorkspaceEdit = serde_json::from_value(value)?;
        Ok(edit)
    }

    /// Drains all buffered `publishDiagnostics` notifications received so far.
    pub fn drain_diagnostics(&self) -> Vec<PublishDiagnosticsParams> {
        self.diagnostics_queue.lock().drain(..).collect()
    }

    /// Waits up to `timeout` for diagnostics matching `expected_uris`, returning all drained notifications.
    pub async fn wait_for_diagnostics(
        &self,
        expected_uris: &[String],
        timeout: Duration,
    ) -> Vec<PublishDiagnosticsParams> {
        let mut collected = self.drain_diagnostics();
        if expected_uris.is_empty() || timeout.is_zero() {
            return collected;
        }

        let deadline = Instant::now() + timeout;
        let mut seen: std::collections::HashSet<String> =
            collected.iter().map(|d| d.uri.clone()).collect();

        while !expected_uris.iter().all(|u| seen.contains(u)) {
            let now = Instant::now();
            if now >= deadline || !self.is_alive() {
                break;
            }
            let remaining = deadline.saturating_duration_since(now);
            let _ = tokio::time::timeout(remaining, self.diagnostics_notify.notified()).await;
            let batch = self.drain_diagnostics();
            for item in batch {
                seen.insert(item.uri.clone());
                collected.push(item);
            }
        }
        collected
    }

    /// Sends LSP `shutdown` followed by `exit` and marks the client closed.
    pub async fn shutdown(&self) -> LspResult<()> {
        if self.is_alive() {
            let _ = self.request("shutdown", Value::Null).await;
            let _ = self.notify("exit", Value::Null).await;
        }
        self.alive.store(false, Ordering::SeqCst);
        if let Some(mut child) = self.child.lock().take() {
            let _ = child.start_kill();
        }
        Ok(())
    }
}

fn spawn_lsp_reader<R>(
    mut reader: R,
    writer: Arc<tokio::sync::Mutex<Box<dyn AsyncWrite + Unpin + Send>>>,
    pending: Arc<Mutex<HashMap<i64, oneshot::Sender<LspResult<Value>>>>>,
    diagnostics_queue: Arc<Mutex<VecDeque<PublishDiagnosticsParams>>>,
    diagnostics_notify: Arc<Notify>,
    alive: Arc<AtomicBool>,
) -> tokio::task::JoinHandle<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        while let Ok(Some(msg)) = read_frame(&mut reader).await {
            let has_id = msg.get("id").and_then(Value::as_i64);
            let has_method = msg.get("method").and_then(Value::as_str);

            match (has_id, has_method) {
                (Some(id), None) => {
                    if let Some(tx) = pending.lock().remove(&id) {
                        if let Some(err) = msg.get("error") {
                            let message = err
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown LSP error");
                            let _ = tx.send(Err(LspError::Protocol(message.to_string())));
                        } else {
                            let result = msg.get("result").cloned().unwrap_or(Value::Null);
                            let _ = tx.send(Ok(result));
                        }
                    }
                }
                (Some(id), Some(_method)) => {
                    // Server-to-client request: reply with null so real servers never stall.
                    let ack = json!({ "jsonrpc": "2.0", "id": id, "result": Value::Null });
                    let mut guard = writer.lock().await;
                    let _ = write_frame(&mut *guard, &ack).await;
                }
                (None, Some("textDocument/publishDiagnostics")) => {
                    if let Some(params) = msg.get("params")
                        && let Ok(parsed) =
                            serde_json::from_value::<PublishDiagnosticsParams>(params.clone())
                    {
                        diagnostics_queue.lock().push_back(parsed);
                        diagnostics_notify.notify_waiters();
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
        diagnostics_notify.notify_waiters();
    })
}

/// Input file descriptor for a [`WriteGatedLsp::on_write_batch`] flush.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenFile {
    pub path: PathBuf,
    pub content: Option<String>,
}

impl WrittenFile {
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            content: None,
        }
    }

    pub fn with_content(path: impl Into<PathBuf>, content: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            content: Some(content.into()),
        }
    }
}

/// Degradation notice recorded when a language server binary is unavailable or in crash backoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DegradedServer {
    pub server: String,
    pub reason: String,
    pub files: Vec<PathBuf>,
}

/// Result of a write-gated batch diagnostic flush across one or more mutated files.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchDiagnosticsReport {
    pub synced_files: usize,
    pub deltas: Vec<DiagnosticDelta>,
    pub degraded: Vec<DegradedServer>,
    pub skipped_files: Vec<PathBuf>,
}

impl BatchDiagnosticsReport {
    /// Returns `(new_errors_introduced, resolved_errors)` aggregated across all deltas.
    pub fn delta_counts(&self) -> (usize, usize) {
        self.deltas.iter().fold((0, 0), |(new_acc, res_acc), d| {
            (new_acc + d.new_error_count(), res_acc + d.resolved_count())
        })
    }

    /// Formats all non-empty diagnostic deltas concisely for LLM prompt injection.
    pub fn format_for_llm(&self) -> String {
        if self.deltas.is_empty() {
            if self.synced_files > 0 {
                return "LSP delta: 0 new errors".to_string();
            }
            return String::new();
        }
        let (new_errors, resolved_errors) = self.delta_counts();
        let mut parts = vec![format!(
            "New errors introduced: {new_errors} | Resolved errors: {resolved_errors}"
        )];
        parts.extend(
            self.deltas
                .iter()
                .filter(|d| !d.is_empty())
                .map(DiagnosticDelta::format_for_llm),
        );
        parts.join("\n")
    }
}

/// Write-gated LSP coordinator that runs batch `didOpen`/`didChange` once per write batch,
/// degrades gracefully when server binaries are absent, and feeds [`DiagnosticsLedger`].
pub struct WriteGatedLsp {
    pool: Arc<LspPool>,
    ledger: Arc<RwLock<DiagnosticsLedger>>,
    opened_versions: RwLock<HashMap<(String, String), i32>>,
    diagnostics_wait: Duration,
}

impl Default for WriteGatedLsp {
    fn default() -> Self {
        Self::new()
    }
}

impl WriteGatedLsp {
    pub fn new() -> Self {
        Self::with_pool(Arc::new(LspPool::new()), DEFAULT_DIAGNOSTICS_WAIT)
    }

    pub fn with_pool(pool: Arc<LspPool>, diagnostics_wait: Duration) -> Self {
        Self {
            pool,
            ledger: Arc::new(RwLock::new(DiagnosticsLedger::new())),
            opened_versions: RwLock::new(HashMap::new()),
            diagnostics_wait,
        }
    }

    pub fn pool(&self) -> &Arc<LspPool> {
        &self.pool
    }

    pub fn ledger(&self) -> &Arc<RwLock<DiagnosticsLedger>> {
        &self.ledger
    }

    /// Records pre-edit diagnostics into [`DiagnosticsLedger`] if `path` has not been opened yet.
    pub async fn baseline_if_untracked(&self, workspace: &Path, path: &Path) {
        let Some(spec) = self.pool.spec_for_path(path) else {
            return;
        };
        if !path.is_file() {
            return;
        }
        let uri = path_to_uri(path);
        let already_opened = self.opened_versions.read().contains_key(&(spec.name, uri));
        if !already_opened {
            let _ = self
                .on_write_batch(workspace, &[WrittenFile::from_path(path)])
                .await;
        }
    }

    /// Convenience wrapper over [`Self::on_write_batch`] that reads mutated paths from disk.
    pub async fn check_paths(&self, workspace: &Path, paths: &[PathBuf]) -> BatchDiagnosticsReport {
        let writes: Vec<WrittenFile> = paths.iter().map(WrittenFile::from_path).collect();
        self.on_write_batch(workspace, &writes).await
    }

    /// Synchronizes all mutated files once per write batch, waits briefly for published
    /// diagnostics, and returns only new/changed/cleared [`DiagnosticDelta`] entries.
    pub async fn on_write_batch(
        &self,
        workspace: &Path,
        writes: &[WrittenFile],
    ) -> BatchDiagnosticsReport {
        let mut report = BatchDiagnosticsReport::default();
        let mut grouped: BTreeMap<String, (LspServerSpec, Vec<&WrittenFile>)> = BTreeMap::new();

        for write in writes {
            if let Some(spec) = self.pool.spec_for_path(&write.path) {
                grouped
                    .entry(spec.name.clone())
                    .or_insert_with(|| (spec, Vec::new()))
                    .1
                    .push(write);
            } else {
                report.skipped_files.push(write.path.clone());
            }
        }

        for (_, (spec, files)) in grouped {
            let client = match self.pool.get_or_start(&spec, workspace).await {
                Ok(client) => client,
                Err(err) => {
                    report.degraded.push(DegradedServer {
                        server: spec.name.clone(),
                        reason: err.to_string(),
                        files: files.iter().map(|f| f.path.clone()).collect(),
                    });
                    continue;
                }
            };

            let mut expected_uris = Vec::with_capacity(files.len());
            let mut batch_failed: Option<String> = None;

            for file in &files {
                let text = if let Some(content) = &file.content {
                    content.clone()
                } else {
                    match tokio::fs::read_to_string(&file.path).await {
                        Ok(s) => s,
                        Err(err) => {
                            batch_failed =
                                Some(format!("failed to read '{}': {err}", file.path.display()));
                            break;
                        }
                    }
                };

                let uri = path_to_uri(&file.path);
                let doc_key = (spec.name.clone(), uri.clone());
                let next_ver = {
                    let versions = self.opened_versions.read();
                    versions.get(&doc_key).map_or(1, |v| v + 1)
                };

                let sync_res = if next_ver == 1 {
                    let lang_id = spec.language_id_for_path(&file.path);
                    client.did_open(&uri, &lang_id, 1, &text).await
                } else {
                    client.did_change(&uri, next_ver, &text).await
                };

                match sync_res {
                    Ok(()) => {
                        self.opened_versions.write().insert(doc_key, next_ver);
                        expected_uris.push(uri);
                        report.synced_files += 1;
                    }
                    Err(err) => {
                        let key = self.pool.make_key(&spec, workspace);
                        self.pool.record_failure(key, err.to_string());
                        batch_failed = Some(err.to_string());
                        break;
                    }
                }
            }

            if let Some(reason) = batch_failed {
                report.degraded.push(DegradedServer {
                    server: spec.name.clone(),
                    reason,
                    files: files.iter().map(|f| f.path.clone()).collect(),
                });
                continue;
            }

            let notifications = client
                .wait_for_diagnostics(&expected_uris, self.diagnostics_wait)
                .await;

            let mut ledger = self.ledger.write();
            for notif in notifications {
                let delta = ledger.update(&notif.uri, notif.diagnostics);
                if !delta.is_empty() {
                    report.deltas.push(delta);
                }
            }
        }

        report
    }

    /// Executes `textDocument/rename` on the appropriate pooled language server.
    pub async fn rename(
        &self,
        workspace: &Path,
        path: &Path,
        position: Position,
        new_name: &str,
    ) -> LspResult<WorkspaceEdit> {
        let spec = self
            .pool
            .spec_for_path(path)
            .ok_or_else(|| LspError::ServerUnavailable {
                server: "unknown".to_string(),
                reason: format!("no LSP spec registered for '{}'", path.display()),
            })?;
        let client = self.pool.get_or_start(&spec, workspace).await?;
        let uri = path_to_uri(path);

        let doc_key = (spec.name.clone(), uri.clone());
        if !self.opened_versions.read().contains_key(&doc_key)
            && let Ok(text) = tokio::fs::read_to_string(path).await
        {
            let lang_id = spec.language_id_for_path(path);
            if client.did_open(&uri, &lang_id, 1, &text).await.is_ok() {
                self.opened_versions.write().insert(doc_key, 1);
            }
        }

        client.rename(&uri, position, new_name).await
    }

    /// Returns current tracked diagnostics for `path_or_uri` from the internal ledger.
    pub fn current_diagnostics(&self, path_or_uri: &str) -> Vec<Diagnostic> {
        self.ledger.read().current_diagnostics(path_or_uri)
    }

    /// Returns the underlying pool status.
    pub fn status(&self) -> PoolStatus {
        self.pool.status()
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;
    use tokio::io::duplex;

    use super::*;
    use crate::ledger::{DiagnosticCode, DiagnosticSeverity};

    async fn spawn_mock_lsp_server(
        mut stream: tokio::io::DuplexStream,
        emit_same_diag_on_second_change: bool,
    ) {
        let mut change_count = 0usize;
        while let Ok(Some(msg)) = read_frame(&mut stream).await {
            let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
            let id = msg.get("id").and_then(Value::as_i64);

            match method {
                "initialize" => {
                    if let Some(req_id) = id {
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": { "capabilities": { "renameProvider": true } }
                        });
                        write_frame(&mut stream, &resp).await.unwrap();
                    }
                }
                "textDocument/didOpen" => {
                    let uri = msg["params"]["textDocument"]["uri"]
                        .as_str()
                        .unwrap()
                        .to_string();
                    let diag = json!({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {
                            "uri": uri,
                            "diagnostics": [{
                                "range": { "start": { "line": 2, "character": 4 }, "end": { "line": 2, "character": 8 } },
                                "severity": 1,
                                "code": "E0308",
                                "source": "rustc",
                                "message": "mismatched types"
                            }]
                        }
                    });
                    write_frame(&mut stream, &diag).await.unwrap();
                }
                "textDocument/didChange" => {
                    change_count += 1;
                    let uri = msg["params"]["textDocument"]["uri"]
                        .as_str()
                        .unwrap()
                        .to_string();
                    let diagnostics = if change_count == 1 && emit_same_diag_on_second_change {
                        json!([{
                            "range": { "start": { "line": 2, "character": 4 }, "end": { "line": 2, "character": 8 } },
                            "severity": 1,
                            "code": "E0308",
                            "source": "rustc",
                            "message": "mismatched types"
                        }])
                    } else {
                        json!([])
                    };
                    let diag = json!({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": {
                            "uri": uri,
                            "diagnostics": diagnostics
                        }
                    });
                    write_frame(&mut stream, &diag).await.unwrap();
                }
                "textDocument/rename" => {
                    if let Some(req_id) = id {
                        let uri = msg["params"]["textDocument"]["uri"].as_str().unwrap();
                        let new_name = msg["params"]["newName"].as_str().unwrap();
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "changes": {
                                    (uri): [{
                                        "range": { "start": { "line": 1, "character": 3 }, "end": { "line": 1, "character": 6 } },
                                        "newText": new_name
                                    }]
                                }
                            }
                        });
                        write_frame(&mut stream, &resp).await.unwrap();
                    }
                }
                "shutdown" => {
                    if let Some(req_id) = id {
                        let resp = json!({ "jsonrpc": "2.0", "id": req_id, "result": Value::Null });
                        let _ = write_frame(&mut stream, &resp).await;
                    }
                }
                "exit" => break,
                _ => {}
            }
        }
    }

    #[tokio::test]
    async fn write_gated_lsp_runs_did_open_did_change_delta_ledger_and_rename() {
        let dir = TempDir::new().unwrap();
        let file_path = dir.path().join("lib.rs");
        std::fs::write(&file_path, "fn foo() {}\n").unwrap();

        let (client_stream, server_stream) = duplex(64 * 1024);
        let server_task = tokio::spawn(spawn_mock_lsp_server(server_stream, true));

        let (reader, writer) = tokio::io::split(client_stream);
        let client = LspClient::from_streams(reader, writer, dir.path(), None)
            .await
            .expect("handshake");

        let pool = Arc::new(LspPool::new());
        let spec = pool.spec_by_name("rust-analyzer").unwrap();
        let key = pool.make_key(&spec, dir.path());
        pool.insert(key, Arc::new(client));

        let gated = WriteGatedLsp::with_pool(Arc::clone(&pool), Duration::from_millis(500));

        // Batch 1: didOpen -> emits initial E0308 delta.
        let r1 = gated
            .on_write_batch(
                dir.path(),
                &[WrittenFile::with_content(
                    &file_path,
                    "fn foo() { let x: u32 = \"a\"; }",
                )],
            )
            .await;
        assert_eq!(r1.synced_files, 1);
        assert_eq!(r1.deltas.len(), 1);
        assert!(r1.format_for_llm().contains("New errors introduced: 1"));
        assert_eq!(r1.deltas[0].changed.len(), 1);
        assert_eq!(
            r1.deltas[0].changed[0].diagnostic.code,
            Some(DiagnosticCode::String("E0308".to_string()))
        );
        assert_eq!(
            r1.deltas[0].changed[0].diagnostic.severity,
            Some(DiagnosticSeverity::Error)
        );

        // Batch 2: didChange with identical diagnostic -> ledger suppresses delta!
        let r2 = gated
            .on_write_batch(
                dir.path(),
                &[WrittenFile::with_content(
                    &file_path,
                    "fn foo() { let x: u32 = \"b\"; }",
                )],
            )
            .await;
        assert_eq!(r2.synced_files, 1);
        assert_eq!(r2.format_for_llm(), "LSP delta: 0 new errors");
        assert!(
            r2.deltas.is_empty(),
            "unchanged diagnostic must be suppressed"
        );

        // Batch 3: didChange fixes error -> delta reports cleared!
        let r3 = gated
            .on_write_batch(
                dir.path(),
                &[WrittenFile::with_content(
                    &file_path,
                    "fn foo() { let x: u32 = 1; }",
                )],
            )
            .await;
        assert_eq!(r3.deltas.len(), 1);
        assert!(r3.format_for_llm().contains("Resolved errors: 1"));
        assert!(r3.deltas[0].changed.is_empty());
        assert_eq!(r3.deltas[0].cleared.len(), 1);

        // Rename operation
        let edit = gated
            .rename(dir.path(), &file_path, Position::new(0, 3), "bar")
            .await
            .expect("rename");
        let norm = edit.normalized_changes();
        let uri = path_to_uri(&file_path);
        assert_eq!(norm[&uri][0].new_text, "bar");

        pool.shutdown_all().await;
        server_task.await.unwrap();
    }

    #[tokio::test]
    async fn write_gated_lsp_gracefully_degrades_when_binary_missing() {
        let dir = TempDir::new().unwrap();
        let file_path = dir.path().join("demo.custom");
        std::fs::write(&file_path, "hello").unwrap();

        let pool = Arc::new(LspPool::new());
        pool.register_spec(LspServerSpec {
            name: "missing-server".to_string(),
            command: "nonexistent-lsp-binary-for-omp-test".to_string(),
            args: Vec::new(),
            extensions: vec!["custom".to_string()],
            language_ids: vec!["custom".to_string()],
            initialization_options: None,
        });

        let gated = WriteGatedLsp::with_pool(pool, Duration::from_millis(50));
        let report = gated
            .on_write_batch(dir.path(), &[WrittenFile::from_path(&file_path)])
            .await;

        assert_eq!(report.synced_files, 0);
        assert_eq!(report.degraded.len(), 1);
        assert_eq!(report.degraded[0].server, "missing-server");
    }
}
