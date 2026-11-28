//! Persistent `ompd` daemon (`OmpDaemon`), IPC client (`OmpdClient`), revisioned
//! `DocumentLedger` with Compare-and-Swap / 3-way `DocumentRebaser`, and live `notify` FS watcher.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::net::SocketAddr;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use omp_lsp::{DiagnosticDelta, DiagnosticSeverity, WriteGatedLsp};
use omp_memory::{MemoryStore, MemoryTier, NewMemory, RecallQuery};
use omp_search::{RepoMap, RepoMapConfig, build_repo_map};
use omp_worktree::{DocumentRebaser, RebaseConflict, RebaseOutcome, RevisionedDocument};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
#[cfg(unix)]
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{Mutex as AsyncMutex, watch};
use tokio::task::JoinHandle;
use tracing::{debug, warn};

use crate::mcp::{McpError, McpRegistry, McpServerConfig};
use crate::protocol::{
    CommitStatus, ConflictSpanInfo, DaemonErrorCode, DaemonRequest, DaemonResponse, DaemonStatus,
    DiagnosticItem, DocumentCheckout, DocumentCommitOutcome, MAX_IPC_LINE_BYTES, McpToolEntry,
    MemoryHitDto, decode_json_line, encode_json_line,
};

/// Maximum per-document historical revisions kept for 3-way rebase common ancestors.
const MAX_DOC_HISTORY: usize = 64;

/// Default diagnostics wait budget per write batch inside `ompd`.
const DEFAULT_DIAGNOSTICS_WAIT: Duration = Duration::from_millis(350);

/// Errors returned by `OmpDaemon`, `OmpdClient`, and `DocumentLedger`.
#[derive(Debug, Error)]
pub enum DaemonError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("filesystem watcher error: {0}")]
    Notify(#[from] notify::Error),

    #[error("MCP bus error: {0}")]
    Mcp(#[from] McpError),

    #[error("memory store error: {0}")]
    Memory(#[from] omp_memory::MemoryError),

    #[error("rebase error: {0}")]
    Rebase(#[from] omp_worktree::RebaseError),

    #[error("path escapes workspace boundary: {0}")]
    UnsafePath(String),

    #[error("document not found: {0}")]
    NotFound(String),

    #[error("remote daemon error ({code:?}): {message}")]
    Remote {
        code: DaemonErrorCode,
        message: String,
    },

    #[error("IPC connection closed: {0}")]
    Closed(String),

    #[error("IPC frame exceeded maximum size ({MAX_IPC_LINE_BYTES} bytes)")]
    FrameTooLarge,

    #[error("repo map error: {0}")]
    RepoMap(String),

    #[error("unsupported IPC endpoint on this platform: {0}")]
    UnsupportedEndpoint(String),
}

/// IPC transport endpoint for connecting to an `OmpDaemon` instance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "addr", rename_all = "snake_case")]
pub enum DaemonEndpoint {
    Unix(PathBuf),
    Tcp(SocketAddr),
}

/// Discovery metadata persisted atomically in `.omp/ompd.json` (`0o600` on Unix).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonDiscoveryInfo {
    pub endpoint: DaemonEndpoint,
    #[serde(default)]
    pub session_token: Option<String>,
}

/// Runtime configuration for launching `OmpDaemon`.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub workspace_root: PathBuf,
    pub memory_db_path: Option<PathBuf>,
    pub enable_watcher: bool,
    pub diagnostics_wait: Duration,
}

impl DaemonConfig {
    /// Construct a default daemon configuration for `workspace_root`.
    pub fn new(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            memory_db_path: None,
            enable_watcher: true,
            diagnostics_wait: DEFAULT_DIAGNOSTICS_WAIT,
        }
    }

    #[must_use]
    pub fn with_memory_db(mut self, path: impl Into<PathBuf>) -> Self {
        self.memory_db_path = Some(path.into());
        self
    }

    #[must_use]
    pub const fn with_watcher(mut self, enabled: bool) -> Self {
        self.enable_watcher = enabled;
        self
    }

    #[must_use]
    pub const fn with_diagnostics_wait(mut self, wait: Duration) -> Self {
        self.diagnostics_wait = wait;
        self
    }
}

#[derive(Debug, Clone)]
struct DocumentHistory {
    current: RevisionedDocument,
    revisions: VecDeque<RevisionedDocument>,
}

impl DocumentHistory {
    fn from_initial(content: String) -> Self {
        let doc = RevisionedDocument::new(1, content);
        let mut revisions = VecDeque::with_capacity(MAX_DOC_HISTORY);
        revisions.push_back(doc.clone());
        Self {
            current: doc,
            revisions,
        }
    }

    fn push_revision(&mut self, content: String) -> &RevisionedDocument {
        let next_rev = self.current.revision + 1;
        let doc = RevisionedDocument::new(next_rev, content);
        if self.revisions.len() >= MAX_DOC_HISTORY {
            self.revisions.pop_front();
        }
        self.revisions.push_back(doc.clone());
        self.current = doc;
        &self.current
    }

    fn get_revision(&self, rev: u64) -> Option<&RevisionedDocument> {
        self.revisions.iter().find(|d| d.revision == rev)
    }
}

/// Revisioned document checkout ledger with Compare-and-Swap and 3-way `DocumentRebaser`.
#[derive(Debug, Default)]
pub struct DocumentLedger {
    rebaser: DocumentRebaser,
    docs: RwLock<HashMap<PathBuf, DocumentHistory>>,
}

impl DocumentLedger {
    /// Create an empty `DocumentLedger`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of tracked documents currently cached in the ledger.
    pub fn tracked_count(&self) -> usize {
        self.docs.read().len()
    }

    /// Current revision snapshot for a normalized workspace-relative `rel_path`, if tracked.
    pub fn current(&self, rel_path: &Path) -> Option<RevisionedDocument> {
        self.docs.read().get(rel_path).map(|h| h.current.clone())
    }

    /// Check out a file inside `workspace_root`, syncing any external disk edits into a new revision.
    pub fn checkout(
        &self,
        workspace_root: &Path,
        path: &Path,
    ) -> Result<DocumentCheckout, DaemonError> {
        let (rel, abs) = resolve_workspace_path(workspace_root, path)?;
        let disk_content = match std::fs::read_to_string(&abs) {
            Ok(content) => content,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(DaemonError::NotFound(rel.display().to_string()));
            }
            Err(err) => return Err(DaemonError::Io(err)),
        };
        let disk_hash = blake3::hash(disk_content.as_bytes()).to_hex().to_string();

        let mut guard = self.docs.write();
        let entry = match guard.get_mut(&rel) {
            Some(hist) => {
                if hist.current.blake3_hash != disk_hash {
                    hist.push_revision(disk_content);
                }
                hist
            }
            None => guard
                .entry(rel.clone())
                .or_insert_with(|| DocumentHistory::from_initial(disk_content)),
        };

        Ok(DocumentCheckout {
            path: rel,
            revision: entry.current.revision,
            blake3: entry.current.blake3_hash.clone(),
            content: entry.current.content.clone(),
        })
    }

    /// Sync an existing tracked document with disk if external edits occurred.
    pub fn refresh_from_disk(
        &self,
        workspace_root: &Path,
        path: &Path,
    ) -> Result<Option<u64>, DaemonError> {
        let (rel, abs) = resolve_workspace_path(workspace_root, path)?;
        let Ok(disk_content) = std::fs::read_to_string(&abs) else {
            return Ok(None);
        };
        let disk_hash = blake3::hash(disk_content.as_bytes()).to_hex().to_string();

        let mut guard = self.docs.write();
        let Some(hist) = guard.get_mut(&rel) else {
            return Ok(None);
        };
        if hist.current.blake3_hash != disk_hash {
            let rev = hist.push_revision(disk_content).revision;
            return Ok(Some(rev));
        }
        Ok(Some(hist.current.revision))
    }

    /// Commit `new_content` using Compare-and-Swap against `base_revision`.
    ///
    /// If another writer or external disk edit advanced the revision and `auto_rebase` is `true`,
    /// attempts a deterministic 3-way rebase via `DocumentRebaser`.
    pub fn commit(
        &self,
        workspace_root: &Path,
        path: &Path,
        base_revision: u64,
        new_content: String,
        auto_rebase: bool,
    ) -> Result<DocumentCommitOutcome, DaemonError> {
        let (rel, abs) = resolve_workspace_path(workspace_root, path)?;
        let disk_content = match std::fs::read_to_string(&abs) {
            Ok(c) => Some(c),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(DaemonError::Io(err)),
        };

        let mut guard = self.docs.write();
        if !guard.contains_key(&rel) {
            if let Some(existing_disk) = disk_content {
                guard.insert(rel.clone(), DocumentHistory::from_initial(existing_disk));
            } else if base_revision == 0 {
                write_file_atomically(&abs, &new_content)?;
                let hist = DocumentHistory::from_initial(new_content);
                let cur = hist.current.clone();
                guard.insert(rel.clone(), hist);
                return Ok(DocumentCommitOutcome {
                    status: CommitStatus::Applied,
                    path: rel,
                    revision: cur.revision,
                    blake3: cur.blake3_hash,
                    content: cur.content,
                    conflicts: Vec::new(),
                });
            } else {
                return Err(DaemonError::NotFound(rel.display().to_string()));
            }
        } else if let Some(existing_disk) = disk_content {
            let disk_hash = blake3::hash(existing_disk.as_bytes()).to_hex().to_string();
            if let Some(hist) = guard.get_mut(&rel)
                && hist.current.blake3_hash != disk_hash
            {
                hist.push_revision(existing_disk);
            }
        }

        let hist = guard
            .get_mut(&rel)
            .ok_or_else(|| DaemonError::NotFound(rel.display().to_string()))?;

        if base_revision == hist.current.revision {
            write_file_atomically(&abs, &new_content)?;
            let next = hist.push_revision(new_content).clone();
            return Ok(DocumentCommitOutcome {
                status: CommitStatus::Applied,
                path: rel,
                revision: next.revision,
                blake3: next.blake3_hash,
                content: next.content,
                conflicts: Vec::new(),
            });
        }

        if !auto_rebase {
            return Ok(conflict_without_rebase(
                rel,
                &hist.current,
                base_revision,
                &new_content,
            ));
        }

        let Some(base_doc) = hist.get_revision(base_revision).cloned() else {
            return Ok(conflict_without_rebase(
                rel,
                &hist.current,
                base_revision,
                &new_content,
            ));
        };

        match self.rebaser.rebase_three_way(
            &base_doc,
            &hist.current,
            base_revision,
            &new_content,
        )? {
            RebaseOutcome::Merged { content, .. } => {
                write_file_atomically(&abs, &content)?;
                let next = hist.push_revision(content).clone();
                Ok(DocumentCommitOutcome {
                    status: CommitStatus::Rebased,
                    path: rel,
                    revision: next.revision,
                    blake3: next.blake3_hash,
                    content: next.content,
                    conflicts: Vec::new(),
                })
            }
            RebaseOutcome::Conflict { conflicts } => {
                let mapped = conflicts
                    .iter()
                    .map(|c| map_rebase_conflict(&base_doc.content, c))
                    .collect();
                Ok(DocumentCommitOutcome {
                    status: CommitStatus::Conflict,
                    path: rel,
                    revision: hist.current.revision,
                    blake3: hist.current.blake3_hash.clone(),
                    content: hist.current.content.clone(),
                    conflicts: mapped,
                })
            }
        }
    }
}

fn conflict_without_rebase(
    rel: PathBuf,
    current: &RevisionedDocument,
    _base_revision: u64,
    incoming: &str,
) -> DocumentCommitOutcome {
    let end_line = current.content.lines().count().max(1);
    DocumentCommitOutcome {
        status: CommitStatus::Conflict,
        path: rel,
        revision: current.revision,
        blake3: current.blake3_hash.clone(),
        content: current.content.clone(),
        conflicts: vec![ConflictSpanInfo {
            base_start_line: 1,
            base_end_line: end_line,
            ours: incoming.to_string(),
            theirs: current.content.clone(),
        }],
    }
}

fn map_rebase_conflict(base_text: &str, conflict: &RebaseConflict) -> ConflictSpanInfo {
    let base_start_line = byte_offset_to_line(base_text, conflict.base_range.start);
    let base_end_line =
        byte_offset_to_line(base_text, conflict.base_range.end).max(base_start_line);
    ConflictSpanInfo {
        base_start_line,
        base_end_line,
        ours: conflict.incoming_text.clone(),
        theirs: conflict.current_text.clone(),
    }
}

fn byte_offset_to_line(text: &str, offset: usize) -> usize {
    let clamped = offset.min(text.len());
    text[..clamped].bytes().filter(|&b| b == b'\n').count() + 1
}

/// Shared runtime state held by `OmpDaemon` and `RunningDaemon`.
pub struct DaemonState {
    workspace_root: PathBuf,
    started_at: Instant,
    session_token: String,
    ledger: DocumentLedger,
    mcp_registry: McpRegistry,
    memory: MemoryStore,
    lsp: WriteGatedLsp,
    dirty_paths: Mutex<BTreeSet<PathBuf>>,
    repo_map_dirty: AtomicBool,
    repo_map_generation: AtomicU64,
    cached_repo_map: RwLock<Option<(RepoMap, usize, Vec<PathBuf>)>>,
    watcher_active: AtomicBool,
    shutdown_tx: watch::Sender<bool>,
}

impl std::fmt::Debug for DaemonState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonState")
            .field("workspace_root", &self.workspace_root)
            .field("tracked_docs", &self.ledger.tracked_count())
            .field(
                "repo_map_dirty",
                &self.repo_map_dirty.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl DaemonState {
    /// Mark a workspace path as dirty and invalidate the cached `repo_map`.
    pub fn mark_dirty(&self, path: &Path) {
        let normalized = normalize_dirty_path(&self.workspace_root, path);
        if should_ignore_watch_path(&normalized) {
            return;
        }
        self.dirty_paths.lock().insert(normalized.clone());
        self.repo_map_dirty.store(true, Ordering::Release);
        let _ = self
            .ledger
            .refresh_from_disk(&self.workspace_root, &normalized);
    }

    /// Snapshot currently tracked dirty workspace paths.
    pub fn dirty_paths(&self) -> Vec<PathBuf> {
        self.dirty_paths.lock().iter().cloned().collect()
    }

    /// Clear recorded dirty paths (e.g. after diagnostics/repo-map inspection).
    pub fn clear_dirty_paths(&self) {
        self.dirty_paths.lock().clear();
    }

    /// Whether the live FS watcher has invalidated the cached `repo_map`.
    pub fn is_repo_map_dirty(&self) -> bool {
        self.repo_map_dirty.load(Ordering::Acquire)
    }

    /// Trigger graceful shutdown across all accept and connection tasks.
    pub fn trigger_shutdown(&self) {
        let _ = self.shutdown_tx.send(true);
    }

    /// Access the daemon's `DocumentLedger`.
    pub fn ledger(&self) -> &DocumentLedger {
        &self.ledger
    }

    /// Access the daemon's `McpRegistry`.
    pub fn mcp_registry(&self) -> &McpRegistry {
        &self.mcp_registry
    }

    /// Access the daemon's `MemoryStore`.
    pub fn memory(&self) -> &MemoryStore {
        &self.memory
    }

    /// Access the daemon's `WriteGatedLsp`.
    pub fn lsp(&self) -> &WriteGatedLsp {
        &self.lsp
    }

    /// Handle to a running `OmpDaemon` request (`Authenticate` is handled in the connection handshake).
    pub async fn handle_request(&self, request: DaemonRequest) -> DaemonResponse {
        match request {
            DaemonRequest::Authenticate { .. } => DaemonResponse::Authenticated,
            DaemonRequest::Ping => DaemonResponse::Pong {
                uptime_ms: u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
                pid: std::process::id(),
            },
            DaemonRequest::Status => self.handle_status(),
            DaemonRequest::Shutdown => {
                self.trigger_shutdown();
                DaemonResponse::ShuttingDown
            }
            DaemonRequest::DocCheckout {
                path,
                session_id: _,
            } => match self.ledger.checkout(&self.workspace_root, &path) {
                Ok(checkout) => DaemonResponse::DocCheckedOut(checkout),
                Err(err) => error_to_response(&err),
            },
            DaemonRequest::DocCommit {
                path,
                session_id: _,
                base_revision,
                content,
                auto_rebase,
            } => match self.ledger.commit(
                &self.workspace_root,
                &path,
                base_revision,
                content,
                auto_rebase,
            ) {
                Ok(outcome) => {
                    if outcome.status != CommitStatus::Conflict {
                        self.mark_dirty(&outcome.path);
                    }
                    DaemonResponse::DocCommitted(outcome)
                }
                Err(err) => error_to_response(&err),
            },
            DaemonRequest::RepoMapQuery {
                token_budget,
                focus_files,
            } => self.handle_repo_map(token_budget, focus_files),
            DaemonRequest::BatchDiagnostics { paths } => self.handle_batch_diagnostics(paths).await,
            DaemonRequest::MemoryRetain {
                tier,
                title,
                content,
                tags,
                importance,
                session_id,
            } => self.handle_memory_retain(&tier, title, content, tags, importance, session_id),
            DaemonRequest::MemoryRecall {
                query,
                limit,
                min_tier,
                include_superseded,
            } => self.handle_memory_recall(query, limit, min_tier.as_deref(), include_superseded),
            DaemonRequest::McpConnect {
                name,
                command,
                args,
                env,
                cwd,
            } => self.handle_mcp_connect(name, command, args, env, cwd).await,
            DaemonRequest::McpDisconnect { name } => {
                let removed = self.mcp_registry.disconnect(&name).await;
                DaemonResponse::McpDisconnected { name, removed }
            }
            DaemonRequest::McpListTools { server } => {
                self.handle_mcp_list_tools(server.as_deref()).await
            }
            DaemonRequest::McpCall {
                server,
                tool,
                arguments,
            } => self.handle_mcp_call(&server, &tool, arguments).await,
        }
    }

    async fn handle_mcp_list_tools(&self, server: Option<&str>) -> DaemonResponse {
        match self.mcp_registry.list_tools(server).await {
            Ok(tools) => DaemonResponse::McpTools {
                tools: tools
                    .into_iter()
                    .map(|t| McpToolEntry {
                        server: t.server,
                        name: t.name,
                        description: t.description,
                        input_schema: t.input_schema,
                    })
                    .collect(),
            },
            Err(err) => DaemonResponse::Error {
                code: DaemonErrorCode::McpError,
                message: err.to_string(),
            },
        }
    }

    async fn handle_mcp_call(
        &self,
        server: &str,
        tool: &str,
        arguments: serde_json::Value,
    ) -> DaemonResponse {
        match self.mcp_registry.call_tool(server, tool, arguments).await {
            Ok(res) => DaemonResponse::McpCalled {
                server: res.server,
                tool: res.tool,
                content: res.content,
                structured_content: res.structured_content,
                is_error: res.is_error,
                text: res.text,
            },
            Err(err) => DaemonResponse::Error {
                code: DaemonErrorCode::McpError,
                message: err.to_string(),
            },
        }
    }

    fn handle_status(&self) -> DaemonResponse {
        let memory_entries = self.memory.stats().map_or(0, |s| s.total_active);
        let lsp_servers = self.lsp.pool().status().active_servers.len();
        let mcp_servers = self
            .mcp_registry
            .list_servers()
            .into_iter()
            .map(|s| s.name)
            .collect();
        DaemonResponse::Status(DaemonStatus {
            workspace_root: self.workspace_root.clone(),
            pid: std::process::id(),
            uptime_ms: u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX),
            dirty_paths: self.dirty_paths(),
            repo_map_dirty: self.is_repo_map_dirty(),
            repo_map_generation: self.repo_map_generation.load(Ordering::Acquire),
            tracked_docs: self.ledger.tracked_count(),
            mcp_servers,
            watcher_active: self.watcher_active.load(Ordering::Acquire),
            memory_entries,
            lsp_servers,
        })
    }

    fn handle_repo_map(&self, token_budget: usize, focus_files: Vec<PathBuf>) -> DaemonResponse {
        let stale_before_build = self.repo_map_dirty.load(Ordering::Acquire);
        let needs_rebuild = stale_before_build
            || self
                .cached_repo_map
                .read()
                .as_ref()
                .is_none_or(|(_, _, prev_focus)| *prev_focus != focus_files);

        if needs_rebuild {
            let mut cfg = RepoMapConfig::new(&self.workspace_root, token_budget);
            cfg.mentioned_files.clone_from(&focus_files);
            match build_repo_map(&cfg) {
                Ok(map) => {
                    let generation = self.repo_map_generation.fetch_add(1, Ordering::AcqRel) + 1;
                    self.repo_map_dirty.store(false, Ordering::Release);
                    let files_included = map.files.len();
                    let total_tokens = map.total_tokens_estimated;
                    let rendered = map.rendered.clone();
                    *self.cached_repo_map.write() = Some((map, token_budget, focus_files));
                    return DaemonResponse::RepoMap {
                        rendered,
                        generation,
                        stale_before_build,
                        files_included,
                        total_tokens,
                    };
                }
                Err(err) => {
                    return DaemonResponse::Error {
                        code: DaemonErrorCode::Internal,
                        message: err.to_string(),
                    };
                }
            }
        }

        let guard = self.cached_repo_map.read();
        if let Some((cached_map, prev_budget, _)) = guard.as_ref() {
            let rendered = if *prev_budget == token_budget {
                cached_map.rendered.clone()
            } else {
                cached_map.render_for_budget(token_budget)
            };
            let total_tokens = omp_search::estimate_tokens(&rendered);
            return DaemonResponse::RepoMap {
                rendered,
                generation: self.repo_map_generation.load(Ordering::Acquire),
                stale_before_build: false,
                files_included: cached_map.files.len(),
                total_tokens,
            };
        }

        DaemonResponse::Error {
            code: DaemonErrorCode::Internal,
            message: "repo map cache missing".to_string(),
        }
    }

    async fn handle_batch_diagnostics(&self, paths: Vec<PathBuf>) -> DaemonResponse {
        let mut resolved = Vec::with_capacity(paths.len());
        for p in paths {
            match resolve_workspace_path(&self.workspace_root, &p) {
                Ok((_, abs)) => resolved.push(abs),
                Err(err) => return error_to_response(&err),
            }
        }
        let report = self.lsp.check_paths(&self.workspace_root, &resolved).await;
        let items = flatten_diagnostic_deltas(&report.deltas);
        let mut summary = report.format_for_llm();
        if summary.is_empty() {
            if report.degraded.is_empty() {
                summary = "No diagnostic changes.".to_string();
            } else {
                let degraded_names: Vec<String> = report
                    .degraded
                    .iter()
                    .map(|d| format!("{} ({})", d.server, d.reason))
                    .collect();
                summary = format!("Degraded LSP servers: {}", degraded_names.join("; "));
            }
        }
        DaemonResponse::Diagnostics { items, summary }
    }

    fn handle_memory_retain(
        &self,
        tier: &str,
        title: String,
        content: String,
        tags: Vec<String>,
        importance: f32,
        session_id: Option<String>,
    ) -> DaemonResponse {
        let parsed_tier = match MemoryTier::parse(tier) {
            Ok(t) => t,
            Err(err) => {
                return DaemonResponse::Error {
                    code: DaemonErrorCode::MemoryError,
                    message: err.to_string(),
                };
            }
        };
        let before_count = self.memory.stats().map_or(0, |s| s.total_active);
        let mut mem = NewMemory::new(parsed_tier, content)
            .with_tags(tags)
            .with_importance(importance);
        if !title.trim().is_empty() {
            mem = mem.with_title(title);
        }
        if let Some(sid) = session_id {
            mem = mem.with_session_id(sid);
        }
        match self.memory.retain(mem) {
            Ok(record) => {
                let after_count = self.memory.stats().map_or(before_count, |s| s.total_active);
                DaemonResponse::MemoryRetained {
                    id: record.id,
                    deduplicated: after_count == before_count,
                }
            }
            Err(err) => DaemonResponse::Error {
                code: DaemonErrorCode::MemoryError,
                message: err.to_string(),
            },
        }
    }

    fn handle_memory_recall(
        &self,
        query: String,
        limit: usize,
        min_tier: Option<&str>,
        include_superseded: bool,
    ) -> DaemonResponse {
        let tiers = match min_tier {
            Some(raw) => match MemoryTier::parse(raw) {
                Ok(MemoryTier::Working) => Some(vec![
                    MemoryTier::Working,
                    MemoryTier::Episodic,
                    MemoryTier::Fact,
                ]),
                Ok(MemoryTier::Episodic) => Some(vec![MemoryTier::Episodic, MemoryTier::Fact]),
                Ok(MemoryTier::Fact) => Some(vec![MemoryTier::Fact]),
                Err(err) => {
                    return DaemonResponse::Error {
                        code: DaemonErrorCode::MemoryError,
                        message: err.to_string(),
                    };
                }
            },
            None => None,
        };

        let mut rq = RecallQuery::new(query)
            .with_limit(limit)
            .with_include_superseded(include_superseded);
        if let Some(tier_list) = tiers {
            rq = rq.with_tiers(tier_list);
        }

        match self.memory.recall(rq) {
            Ok(hits) => DaemonResponse::MemoryRecalled {
                hits: hits
                    .into_iter()
                    .map(|h| MemoryHitDto {
                        id: h.record.id,
                        tier: h.record.tier.as_str().to_string(),
                        title: h.record.title.unwrap_or_default(),
                        content: h.record.content,
                        tags: h.record.tags,
                        score: h.score,
                        importance: h.record.importance,
                    })
                    .collect(),
            },
            Err(err) => DaemonResponse::Error {
                code: DaemonErrorCode::MemoryError,
                message: err.to_string(),
            },
        }
    }

    async fn handle_mcp_connect(
        &self,
        name: String,
        command: String,
        args: Vec<String>,
        env: std::collections::BTreeMap<String, String>,
        cwd: Option<PathBuf>,
    ) -> DaemonResponse {
        let mut cfg = McpServerConfig::new(name, command, args);
        cfg.env = env;
        cfg.cwd = cwd;
        match self.mcp_registry.connect(cfg).await {
            Ok(summary) => DaemonResponse::McpConnected {
                name: summary.name,
                server_info: summary.server_info,
                tool_count: summary.tool_count,
            },
            Err(err) => DaemonResponse::Error {
                code: DaemonErrorCode::McpError,
                message: err.to_string(),
            },
        }
    }
}

/// Persistent `ompd` daemon builder and launcher.
pub struct OmpDaemon {
    state: Arc<DaemonState>,
    shutdown_rx: watch::Receiver<bool>,
    enable_watcher: bool,
}

impl OmpDaemon {
    /// Initialize daemon subsystems (memory store, LSP pool, MCP registry, document ledger).
    pub fn new(config: DaemonConfig) -> Result<Self, DaemonError> {
        let workspace_root =
            std::fs::canonicalize(&config.workspace_root).unwrap_or(config.workspace_root);
        let memory = match config.memory_db_path {
            Some(path) => MemoryStore::open(path)?,
            None => MemoryStore::open_in_memory()?,
        };
        let lsp =
            WriteGatedLsp::with_pool(Arc::new(omp_lsp::LspPool::new()), config.diagnostics_wait);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        let state = Arc::new(DaemonState {
            workspace_root,
            started_at: Instant::now(),
            session_token: uuid::Uuid::new_v4().simple().to_string(),
            ledger: DocumentLedger::new(),
            mcp_registry: McpRegistry::new(),
            memory,
            lsp,
            dirty_paths: Mutex::new(BTreeSet::new()),
            repo_map_dirty: AtomicBool::new(true),
            repo_map_generation: AtomicU64::new(0),
            cached_repo_map: RwLock::new(None),
            watcher_active: AtomicBool::new(false),
            shutdown_tx,
        });

        Ok(Self {
            state,
            shutdown_rx,
            enable_watcher: config.enable_watcher,
        })
    }

    /// Access underlying `DaemonState` before or after starting.
    pub fn state(&self) -> &Arc<DaemonState> {
        &self.state
    }

    /// Start listening on a loopback TCP socket (e.g. `127.0.0.1:0`).
    pub async fn start_tcp(self, addr: SocketAddr) -> Result<RunningDaemon, DaemonError> {
        let listener = TcpListener::bind(addr).await?;
        let bound_addr = listener.local_addr()?;
        let endpoint = DaemonEndpoint::Tcp(bound_addr);
        let watcher = start_optional_watcher(self.enable_watcher, &self.state)?;
        let accept_task =
            spawn_tcp_accept_loop(listener, Arc::clone(&self.state), self.shutdown_rx);

        Ok(RunningDaemon {
            endpoint,
            state: self.state,
            watcher: Mutex::new(watcher),
            accept_task: Mutex::new(Some(accept_task)),
            uds_cleanup_path: None,
        })
    }

    /// Start listening on a Unix domain socket at `socket_path`.
    #[cfg(unix)]
    #[allow(clippy::unused_async)]
    pub async fn start_uds(self, socket_path: &Path) -> Result<RunningDaemon, DaemonError> {
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        if socket_path.exists() {
            let _ = std::fs::remove_file(socket_path);
        }
        let listener = UnixListener::bind(socket_path)?;
        set_owner_only_permissions(socket_path)?;
        let endpoint = DaemonEndpoint::Unix(socket_path.to_path_buf());
        let watcher = start_optional_watcher(self.enable_watcher, &self.state)?;
        let accept_task =
            spawn_uds_accept_loop(listener, Arc::clone(&self.state), self.shutdown_rx);

        Ok(RunningDaemon {
            endpoint,
            state: self.state,
            watcher: Mutex::new(watcher),
            accept_task: Mutex::new(Some(accept_task)),
            uds_cleanup_path: Some(socket_path.to_path_buf()),
        })
    }

    /// Prefer a Unix domain socket on Unix when `preferred_socket` is given,
    /// falling back cleanly to loopback TCP (`127.0.0.1:0`) if UDS bind fails or on non-Unix.
    pub async fn start_auto(
        self,
        preferred_socket: Option<&Path>,
    ) -> Result<RunningDaemon, DaemonError> {
        #[cfg(unix)]
        if let Some(sock_path) = preferred_socket {
            if let Some(parent) = sock_path.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            if sock_path.exists() {
                let _ = std::fs::remove_file(sock_path);
            }
            match UnixListener::bind(sock_path) {
                Ok(listener) => {
                    set_owner_only_permissions(sock_path)?;
                    let watcher = start_optional_watcher(self.enable_watcher, &self.state)?;
                    let accept_task =
                        spawn_uds_accept_loop(listener, Arc::clone(&self.state), self.shutdown_rx);
                    return Ok(RunningDaemon {
                        endpoint: DaemonEndpoint::Unix(sock_path.to_path_buf()),
                        state: self.state,
                        watcher: Mutex::new(watcher),
                        accept_task: Mutex::new(Some(accept_task)),
                        uds_cleanup_path: Some(sock_path.to_path_buf()),
                    });
                }
                Err(err) => {
                    warn!(
                        path = %sock_path.display(),
                        error = %err,
                        "UDS bind failed; falling back to loopback TCP"
                    );
                }
            }
        }
        #[cfg(not(unix))]
        let _ = preferred_socket;

        let loopback: SocketAddr = ([127, 0, 0, 1], 0).into();
        self.start_tcp(loopback).await
    }
}

/// Handle to a running `OmpDaemon` server with graceful shutdown.
pub struct RunningDaemon {
    endpoint: DaemonEndpoint,
    state: Arc<DaemonState>,
    watcher: Mutex<Option<RecommendedWatcher>>,
    accept_task: Mutex<Option<JoinHandle<()>>>,
    uds_cleanup_path: Option<PathBuf>,
}

impl RunningDaemon {
    /// Endpoint (`Unix` socket or loopback `Tcp`) this daemon is listening on.
    pub fn endpoint(&self) -> &DaemonEndpoint {
        &self.endpoint
    }

    /// Access shared `DaemonState` for inspection or direct calls.
    pub fn state(&self) -> &Arc<DaemonState> {
        &self.state
    }

    /// Random per-daemon IPC session token required on connection handshake.
    pub fn session_token(&self) -> &str {
        &self.state.session_token
    }

    /// Connect and authenticate a fresh `OmpdClient` to this daemon's active endpoint.
    pub async fn connect_client(&self) -> Result<OmpdClient, DaemonError> {
        OmpdClient::connect_with_token(&self.endpoint, self.session_token()).await
    }

    /// Gracefully shut down the IPC listener, active MCP/LSP pools, FS watcher, and UDS file.
    pub async fn shutdown(&self) {
        self.state.trigger_shutdown();
        self.state.watcher_active.store(false, Ordering::Release);
        drop(self.watcher.lock().take());

        let task = self.accept_task.lock().take();
        if let Some(handle) = task
            && tokio::time::timeout(Duration::from_secs(2), handle)
                .await
                .is_err()
        {
            debug!("timed out waiting for daemon accept loop; continuing cleanup");
        }

        self.state.mcp_registry.disconnect_all().await;
        self.state.lsp.pool().shutdown_all().await;
        if let Some(path) = &self.uds_cleanup_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Drop for RunningDaemon {
    fn drop(&mut self) {
        self.state.trigger_shutdown();
        self.state.watcher_active.store(false, Ordering::Release);
        drop(self.watcher.lock().take());
        if let Some(handle) = self.accept_task.lock().take() {
            handle.abort();
        }
        if let Some(path) = &self.uds_cleanup_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

struct ClientStream {
    reader: BufReader<Box<dyn AsyncRead + Unpin + Send>>,
    writer: Box<dyn AsyncWrite + Unpin + Send>,
}

/// Async JSON-line IPC client connected to an `OmpDaemon` over UDS or loopback TCP.
pub struct OmpdClient {
    endpoint: DaemonEndpoint,
    stream: AsyncMutex<ClientStream>,
}

impl std::fmt::Debug for OmpdClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OmpdClient")
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

impl OmpdClient {
    /// Connect to a `DaemonEndpoint` (UDS on Unix or TCP everywhere) and authenticate if token is provided.
    pub async fn connect_with_token(
        endpoint: &DaemonEndpoint,
        token: &str,
    ) -> Result<Self, DaemonError> {
        let client = Self::connect(endpoint).await?;
        client.authenticate(token).await?;
        Ok(client)
    }

    /// Sends `DaemonRequest::Authenticate` over this connection.
    pub async fn authenticate(&self, token: &str) -> Result<(), DaemonError> {
        match self
            .request(DaemonRequest::Authenticate {
                token: token.to_string(),
            })
            .await?
        {
            DaemonResponse::Authenticated => Ok(()),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected authenticate response: {other:?}"
            ))),
        }
    }

    /// Connect to a `DaemonEndpoint` (UDS on Unix or TCP everywhere).
    pub async fn connect(endpoint: &DaemonEndpoint) -> Result<Self, DaemonError> {
        match endpoint {
            DaemonEndpoint::Tcp(addr) => Self::connect_tcp(*addr).await,
            #[cfg(unix)]
            DaemonEndpoint::Unix(path) => Self::connect_uds(path).await,
            #[cfg(not(unix))]
            DaemonEndpoint::Unix(path) => {
                Err(DaemonError::UnsupportedEndpoint(path.display().to_string()))
            }
        }
    }

    /// Connect over loopback/local TCP.
    pub async fn connect_tcp(addr: SocketAddr) -> Result<Self, DaemonError> {
        let stream = TcpStream::connect(addr).await?;
        let (read_half, write_half) = stream.into_split();
        Ok(Self::from_parts(
            DaemonEndpoint::Tcp(addr),
            Box::new(read_half),
            Box::new(write_half),
        ))
    }

    /// Connect over a Unix domain socket.
    #[cfg(unix)]
    pub async fn connect_uds(path: &Path) -> Result<Self, DaemonError> {
        let stream = UnixStream::connect(path).await?;
        let (read_half, write_half) = stream.into_split();
        Ok(Self::from_parts(
            DaemonEndpoint::Unix(path.to_path_buf()),
            Box::new(read_half),
            Box::new(write_half),
        ))
    }

    fn from_parts(
        endpoint: DaemonEndpoint,
        reader: Box<dyn AsyncRead + Unpin + Send>,
        writer: Box<dyn AsyncWrite + Unpin + Send>,
    ) -> Self {
        Self {
            endpoint,
            stream: AsyncMutex::new(ClientStream {
                reader: BufReader::new(reader),
                writer,
            }),
        }
    }

    /// Endpoint this client is connected to.
    pub fn endpoint(&self) -> &DaemonEndpoint {
        &self.endpoint
    }

    /// Send a raw `DaemonRequest` and await the corresponding `DaemonResponse`.
    pub async fn request(&self, req: DaemonRequest) -> Result<DaemonResponse, DaemonError> {
        let payload = encode_json_line(&req)?;
        let mut guard = self.stream.lock().await;
        guard.writer.write_all(payload.as_bytes()).await?;
        guard.writer.flush().await?;

        let mut buf = Vec::with_capacity(512);
        let n = read_bounded_ipc_line(&mut guard.reader, &mut buf, MAX_IPC_LINE_BYTES).await?;
        if n == 0 {
            return Err(DaemonError::Closed(
                "EOF reading daemon response".to_string(),
            ));
        }
        let line = String::from_utf8_lossy(&buf);
        let resp: DaemonResponse = decode_json_line(&line)?;
        Ok(resp)
    }

    /// Send `Ping` and return `(uptime_ms, pid)`.
    pub async fn ping(&self) -> Result<(u64, u32), DaemonError> {
        match self.request(DaemonRequest::Ping).await? {
            DaemonResponse::Pong { uptime_ms, pid } => Ok((uptime_ms, pid)),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected ping response: {other:?}"
            ))),
        }
    }

    /// Query daemon status.
    pub async fn status(&self) -> Result<DaemonStatus, DaemonError> {
        match self.request(DaemonRequest::Status).await? {
            DaemonResponse::Status(status) => Ok(status),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected status response: {other:?}"
            ))),
        }
    }

    /// Request graceful daemon shutdown.
    pub async fn shutdown(&self) -> Result<(), DaemonError> {
        match self.request(DaemonRequest::Shutdown).await? {
            DaemonResponse::ShuttingDown => Ok(()),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected shutdown response: {other:?}"
            ))),
        }
    }

    /// Check out a revisioned document from the daemon ledger.
    pub async fn doc_checkout(
        &self,
        path: impl Into<PathBuf>,
        session_id: impl Into<String>,
    ) -> Result<DocumentCheckout, DaemonError> {
        match self
            .request(DaemonRequest::DocCheckout {
                path: path.into(),
                session_id: session_id.into(),
            })
            .await?
        {
            DaemonResponse::DocCheckedOut(doc) => Ok(doc),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected checkout response: {other:?}"
            ))),
        }
    }

    /// Commit document edits with Compare-and-Swap + optional 3-way rebase.
    pub async fn doc_commit(
        &self,
        path: impl Into<PathBuf>,
        session_id: impl Into<String>,
        base_revision: u64,
        content: impl Into<String>,
        auto_rebase: bool,
    ) -> Result<DocumentCommitOutcome, DaemonError> {
        match self
            .request(DaemonRequest::DocCommit {
                path: path.into(),
                session_id: session_id.into(),
                base_revision,
                content: content.into(),
                auto_rebase,
            })
            .await?
        {
            DaemonResponse::DocCommitted(outcome) => Ok(outcome),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected commit response: {other:?}"
            ))),
        }
    }

    /// Query a token-budgeted repository map.
    pub async fn repo_map_query(
        &self,
        token_budget: usize,
        focus_files: Vec<PathBuf>,
    ) -> Result<DaemonResponse, DaemonError> {
        let resp = self
            .request(DaemonRequest::RepoMapQuery {
                token_budget,
                focus_files,
            })
            .await?;
        if let DaemonResponse::Error { code, message } = resp {
            return Err(DaemonError::Remote { code, message });
        }
        Ok(resp)
    }

    /// Run write-gated batch LSP diagnostics.
    pub async fn batch_diagnostics(
        &self,
        paths: Vec<PathBuf>,
    ) -> Result<(Vec<DiagnosticItem>, String), DaemonError> {
        match self
            .request(DaemonRequest::BatchDiagnostics { paths })
            .await?
        {
            DaemonResponse::Diagnostics { items, summary } => Ok((items, summary)),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected diagnostics response: {other:?}"
            ))),
        }
    }

    /// Retain a memory entry in the daemon's hybrid `SQLite` store.
    pub async fn memory_retain(
        &self,
        tier: impl Into<String>,
        title: impl Into<String>,
        content: impl Into<String>,
        tags: Vec<String>,
        importance: f32,
        session_id: Option<String>,
    ) -> Result<(String, bool), DaemonError> {
        match self
            .request(DaemonRequest::MemoryRetain {
                tier: tier.into(),
                title: title.into(),
                content: content.into(),
                tags,
                importance,
                session_id,
            })
            .await?
        {
            DaemonResponse::MemoryRetained { id, deduplicated } => Ok((id, deduplicated)),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected retain response: {other:?}"
            ))),
        }
    }

    /// Recall memories from the daemon's hybrid `SQLite` store.
    pub async fn memory_recall(
        &self,
        query: impl Into<String>,
        limit: usize,
        min_tier: Option<String>,
        include_superseded: bool,
    ) -> Result<Vec<MemoryHitDto>, DaemonError> {
        match self
            .request(DaemonRequest::MemoryRecall {
                query: query.into(),
                limit,
                min_tier,
                include_superseded,
            })
            .await?
        {
            DaemonResponse::MemoryRecalled { hits } => Ok(hits),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected recall response: {other:?}"
            ))),
        }
    }

    /// Connect an MCP stdio server inside the daemon.
    pub async fn mcp_connect(&self, cfg: McpServerConfig) -> Result<(String, usize), DaemonError> {
        match self
            .request(DaemonRequest::McpConnect {
                name: cfg.name,
                command: cfg.command,
                args: cfg.args,
                env: cfg.env,
                cwd: cfg.cwd,
            })
            .await?
        {
            DaemonResponse::McpConnected {
                name, tool_count, ..
            } => Ok((name, tool_count)),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected mcp connect response: {other:?}"
            ))),
        }
    }

    /// List tools registered in the daemon's `McpRegistry`.
    pub async fn mcp_list_tools(
        &self,
        server: Option<String>,
    ) -> Result<Vec<McpToolEntry>, DaemonError> {
        match self.request(DaemonRequest::McpListTools { server }).await? {
            DaemonResponse::McpTools { tools } => Ok(tools),
            DaemonResponse::Error { code, message } => Err(DaemonError::Remote { code, message }),
            other => Err(DaemonError::Closed(format!(
                "unexpected mcp list response: {other:?}"
            ))),
        }
    }

    /// Call an MCP tool hosted by the daemon.
    pub async fn mcp_call(
        &self,
        server: impl Into<String>,
        tool: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Result<DaemonResponse, DaemonError> {
        let resp = self
            .request(DaemonRequest::McpCall {
                server: server.into(),
                tool: tool.into(),
                arguments,
            })
            .await?;
        if let DaemonResponse::Error { code, message } = resp {
            return Err(DaemonError::Remote { code, message });
        }
        Ok(resp)
    }
}

fn start_optional_watcher(
    enabled: bool,
    state: &Arc<DaemonState>,
) -> Result<Option<RecommendedWatcher>, DaemonError> {
    if !enabled {
        return Ok(None);
    }

    let weak_state = Arc::downgrade(state);
    let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| match res {
        Ok(event) => {
            let is_mutating = matches!(
                event.kind,
                EventKind::Create(_) | EventKind::Modify(_) | EventKind::Remove(_)
            );
            if is_mutating && let Some(strong) = weak_state.upgrade() {
                for path in event.paths {
                    strong.mark_dirty(&path);
                }
            }
        }
        Err(err) => {
            warn!(error = %err, "notify FS watcher event error");
        }
    })?;

    watcher.watch(&state.workspace_root, RecursiveMode::Recursive)?;
    state.watcher_active.store(true, Ordering::Release);
    Ok(Some(watcher))
}

fn spawn_tcp_accept_loop(
    listener: TcpListener,
    state: Arc<DaemonState>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut conn_handles: Vec<JoinHandle<()>> = Vec::new();
        loop {
            tokio::select! {
                res = listener.accept() => {
                    match res {
                        Ok((stream, _addr)) => {
                            let (r, w) = stream.into_split();
                            conn_handles.push(spawn_connection_handler(
                                r,
                                w,
                                Arc::clone(&state),
                                shutdown_rx.clone(),
                            ));
                        }
                        Err(err) => {
                            warn!(error = %err, "TCP accept error");
                            break;
                        }
                    }
                }
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
        for handle in conn_handles {
            let _ = tokio::time::timeout(Duration::from_millis(250), handle).await;
        }
    })
}

#[cfg(unix)]
fn spawn_uds_accept_loop(
    listener: UnixListener,
    state: Arc<DaemonState>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut conn_handles: Vec<JoinHandle<()>> = Vec::new();
        loop {
            tokio::select! {
                res = listener.accept() => {
                    match res {
                        Ok((stream, _addr)) => {
                            let (r, w) = stream.into_split();
                            conn_handles.push(spawn_connection_handler(
                                r,
                                w,
                                Arc::clone(&state),
                                shutdown_rx.clone(),
                            ));
                        }
                        Err(err) => {
                            warn!(error = %err, "UDS accept error");
                            break;
                        }
                    }
                }
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
        for handle in conn_handles {
            let _ = tokio::time::timeout(Duration::from_millis(250), handle).await;
        }
    })
}

fn spawn_connection_handler<R, W>(
    reader: R,
    mut writer: W,
    state: Arc<DaemonState>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> JoinHandle<()>
where
    R: AsyncRead + Unpin + Send + 'static,
    W: AsyncWrite + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut buf_reader = BufReader::new(reader);
        let mut buf = Vec::with_capacity(512);
        let mut authenticated = false;

        loop {
            buf.clear();
            let read_res = tokio::select! {
                res = read_bounded_ipc_line(&mut buf_reader, &mut buf, MAX_IPC_LINE_BYTES) => res,
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    continue;
                }
            };

            match read_res {
                Ok(0) => break,
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buf);
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let resp = match decode_json_line::<DaemonRequest>(trimmed) {
                        Ok(DaemonRequest::Authenticate { token }) => {
                            if constant_time_eq(token.as_bytes(), state.session_token.as_bytes()) {
                                authenticated = true;
                                DaemonResponse::Authenticated
                            } else {
                                DaemonResponse::Error {
                                    code: DaemonErrorCode::Unauthorized,
                                    message: "invalid daemon session token".to_string(),
                                }
                            }
                        }
                        Ok(req) => {
                            if authenticated {
                                state.handle_request(req).await
                            } else {
                                DaemonResponse::Error {
                                    code: DaemonErrorCode::Unauthorized,
                                    message: "missing daemon authentication handshake".to_string(),
                                }
                            }
                        }
                        Err(err) => DaemonResponse::Error {
                            code: DaemonErrorCode::InvalidRequest,
                            message: err.to_string(),
                        },
                    };
                    let is_shutdown = matches!(resp, DaemonResponse::ShuttingDown);
                    match encode_json_line(&resp) {
                        Ok(encoded) => {
                            if writer.write_all(encoded.as_bytes()).await.is_err()
                                || writer.flush().await.is_err()
                            {
                                break;
                            }
                        }
                        Err(err) => {
                            warn!(error = %err, "failed to encode daemon response");
                            break;
                        }
                    }
                    if is_shutdown {
                        break;
                    }
                }
                Err(err) => {
                    debug!(error = %err, "IPC connection closed");
                    break;
                }
            }
        }
    })
}

async fn read_bounded_ipc_line<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> Result<usize, DaemonError> {
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total);
        }
        let newline_pos = available.iter().position(|&b| b == b'\n');
        let take = newline_pos.map_or(available.len(), |idx| idx + 1);
        if total + take > max_bytes {
            return Err(DaemonError::FrameTooLarge);
        }
        out.extend_from_slice(&available[..take]);
        reader.consume(take);
        total += take;
        if newline_pos.is_some() {
            return Ok(total);
        }
    }
}

fn resolve_workspace_path(
    workspace_root: &Path,
    raw: &Path,
) -> Result<(PathBuf, PathBuf), DaemonError> {
    let canonical_root =
        std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let candidate = if raw.is_absolute() {
        if let Ok(stripped) = raw.strip_prefix(&canonical_root) {
            stripped.to_path_buf()
        } else if let Ok(stripped) = raw.strip_prefix(workspace_root) {
            stripped.to_path_buf()
        } else {
            return Err(DaemonError::UnsafePath(raw.display().to_string()));
        }
    } else {
        raw.to_path_buf()
    };

    let mut rel = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => rel.push(seg),
            Component::ParentDir => {
                if !rel.pop() {
                    return Err(DaemonError::UnsafePath(raw.display().to_string()));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(DaemonError::UnsafePath(raw.display().to_string()));
            }
        }
    }

    if rel.as_os_str().is_empty() {
        return Err(DaemonError::UnsafePath(raw.display().to_string()));
    }

    let abs = canonical_root.join(&rel);
    if abs.exists()
        && let Ok(real_abs) = std::fs::canonicalize(&abs)
        && !real_abs.starts_with(&canonical_root)
    {
        return Err(DaemonError::UnsafePath(raw.display().to_string()));
    }
    Ok((rel, abs))
}

fn normalize_dirty_path(workspace_root: &Path, path: &Path) -> PathBuf {
    if let Ok(stripped) = path.strip_prefix(workspace_root) {
        return stripped.to_path_buf();
    }
    if let Ok(canon) = std::fs::canonicalize(path)
        && let Ok(stripped) = canon.strip_prefix(workspace_root)
    {
        return stripped.to_path_buf();
    }
    path.to_path_buf()
}

fn should_ignore_watch_path(rel: &Path) -> bool {
    if rel.as_os_str().is_empty() {
        return true;
    }
    if rel.extension().and_then(|e| e.to_str()) == Some("sock") {
        return true;
    }
    if rel
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.contains(".omp_tmp_"))
    {
        return true;
    }
    rel.components().any(|comp| {
        matches!(
            comp.as_os_str().to_str(),
            Some(".git" | "target" | "node_modules" | ".omp")
        )
    })
}

fn write_file_atomically(path: &Path, content: &str) -> Result<(), DaemonError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("omp_tmp_{}", uuid::Uuid::new_v4()));
    std::fs::write(&tmp, content.as_bytes())?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn flatten_diagnostic_deltas(deltas: &[DiagnosticDelta]) -> Vec<DiagnosticItem> {
    let mut items = Vec::new();
    for delta in deltas {
        let path = uri_to_path(&delta.uri);
        for rec in &delta.changed {
            items.push(DiagnosticItem {
                path: path.clone(),
                line: rec.diagnostic.range.start.line + 1,
                column: rec.diagnostic.range.start.character + 1,
                severity: rec
                    .diagnostic
                    .severity
                    .map_or("diagnostic", DiagnosticSeverity::label)
                    .to_string(),
                code: rec
                    .diagnostic
                    .code
                    .as_ref()
                    .map(omp_lsp::DiagnosticCode::as_key),
                source: rec.diagnostic.source.clone(),
                message: rec.diagnostic.message.clone(),
                cleared: false,
            });
        }
        for cleared in &delta.cleared {
            items.push(DiagnosticItem {
                path: path.clone(),
                line: cleared.key.range.start.line + 1,
                column: cleared.key.range.start.character + 1,
                severity: "cleared".to_string(),
                code: cleared.key.code.clone(),
                source: cleared.key.source.clone(),
                message: cleared.previous_message.clone(),
                cleared: true,
            });
        }
    }
    items
}

fn uri_to_path(uri: &str) -> PathBuf {
    uri.strip_prefix("file://")
        .map_or_else(|| PathBuf::from(uri), PathBuf::from)
}

fn error_to_response(err: &DaemonError) -> DaemonResponse {
    let code = match err {
        DaemonError::UnsafePath(_) => DaemonErrorCode::UnsafePath,
        DaemonError::NotFound(_) => DaemonErrorCode::NotFound,
        DaemonError::Mcp(_) => DaemonErrorCode::McpError,
        DaemonError::Memory(_) => DaemonErrorCode::MemoryError,
        DaemonError::Rebase(_) => DaemonErrorCode::Conflict,
        DaemonError::Json(_) | DaemonError::FrameTooLarge | DaemonError::UnsupportedEndpoint(_) => {
            DaemonErrorCode::InvalidRequest
        }
        DaemonError::Remote { code, .. } => *code,
        DaemonError::Io(_)
        | DaemonError::Notify(_)
        | DaemonError::Closed(_)
        | DaemonError::RepoMap(_) => DaemonErrorCode::Internal,
    };
    DaemonResponse::Error {
        code,
        message: err.to_string(),
    }
}

fn set_owner_only_permissions(path: &Path) -> Result<(), DaemonError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[tokio::test]
    async fn daemon_tcp_checkout_rebase_conflict_and_path_guard() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/lib.rs"),
            "pub fn alpha() -> i32 {\n    1\n}\n\npub fn beta() -> i32 {\n    2\n}\n",
        )
        .unwrap();

        let daemon = OmpDaemon::new(DaemonConfig::new(root).with_watcher(false))
            .unwrap()
            .start_auto(None)
            .await
            .unwrap();
        let client = daemon.connect_client().await.unwrap();

        let (_uptime, pid) = client.ping().await.unwrap();
        assert_eq!(pid, std::process::id());

        // Checkout by two concurrent sessions at rev 1.
        let co_a = client.doc_checkout("src/lib.rs", "sess-a").await.unwrap();
        let co_b = client.doc_checkout("src/lib.rs", "sess-b").await.unwrap();
        assert_eq!(co_a.revision, 1);
        assert_eq!(co_b.revision, 1);

        // Session A edits alpha -> CAS succeeds at rev 2.
        let edit_a = co_a.content.replace("    1\n", "    10\n");
        let res_a = client
            .doc_commit("src/lib.rs", "sess-a", co_a.revision, edit_a, true)
            .await
            .unwrap();
        assert_eq!(res_a.status, CommitStatus::Applied);
        assert_eq!(res_a.revision, 2);

        // Session B edits non-overlapping beta against stale rev 1 -> auto-rebased to rev 3!
        let edit_b = co_b.content.replace("    2\n", "    20\n");
        let res_b = client
            .doc_commit("src/lib.rs", "sess-b", co_b.revision, edit_b, true)
            .await
            .unwrap();
        assert_eq!(res_b.status, CommitStatus::Rebased);
        assert_eq!(res_b.revision, 3);
        assert!(res_b.content.contains("    10\n"));
        assert!(res_b.content.contains("    20\n"));

        // Conflicting overlapping edit at stale rev 1 returns Conflict without overwriting disk.
        let edit_conflict = co_b.content.replace("    1\n", "    999\n");
        let res_c = client
            .doc_commit("src/lib.rs", "sess-c", co_b.revision, edit_conflict, true)
            .await
            .unwrap();
        assert_eq!(res_c.status, CommitStatus::Conflict);
        assert!(!res_c.conflicts.is_empty());

        // Path traversal is rejected.
        let err = client
            .doc_checkout("../secret.txt", "sess-a")
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            DaemonError::Remote {
                code: DaemonErrorCode::UnsafePath,
                ..
            }
        ));

        let status = client.status().await.unwrap();
        assert_eq!(status.tracked_docs, 1);

        client.shutdown().await.unwrap();
        daemon.shutdown().await;
    }

    #[tokio::test]
    async fn daemon_tcp_repo_map_memory_and_diagnostics() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/lib.rs"), "pub fn alpha() -> i32 { 1 }\n").unwrap();

        let daemon = OmpDaemon::new(DaemonConfig::new(root).with_watcher(false))
            .unwrap()
            .start_auto(None)
            .await
            .unwrap();
        let client = daemon.connect_client().await.unwrap();

        let DaemonResponse::RepoMap {
            rendered,
            generation,
            ..
        } = client.repo_map_query(400, Vec::new()).await.unwrap()
        else {
            panic!("expected RepoMap response");
        };
        assert_eq!(generation, 1);
        assert!(rendered.contains("pub fn alpha() -> i32"));

        let (mem_id, dedup_first) = client
            .memory_retain(
                "fact",
                "Daemon IPC",
                "ompd uses JSON-line IPC over Unix domain sockets with TCP fallback",
                vec!["daemon".to_string(), "ipc".to_string()],
                0.9,
                Some("sess-a".to_string()),
            )
            .await
            .unwrap();
        assert!(!dedup_first);

        let (_dup_id, dedup_second) = client
            .memory_retain(
                "fact",
                "Daemon IPC",
                "ompd uses JSON-line IPC over Unix domain sockets with TCP fallback",
                vec!["daemon".to_string()],
                0.9,
                None,
            )
            .await
            .unwrap();
        assert!(dedup_second);

        let hits = client
            .memory_recall("Unix domain sockets", 5, None, false)
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, mem_id);

        let (_items, summary) = client
            .batch_diagnostics(vec![PathBuf::from("src/lib.rs")])
            .await
            .unwrap();
        assert!(!summary.is_empty());

        let status = client.status().await.unwrap();
        assert_eq!(status.memory_entries, 1);

        client.shutdown().await.unwrap();
        daemon.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn daemon_uds_ipc_and_live_notify_watcher() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("src/main.rs"), "pub fn initial() {}\n").unwrap();

        let sock_path = root.join(".omp/test.sock");
        let daemon = OmpDaemon::new(DaemonConfig::new(root).with_watcher(true))
            .unwrap()
            .start_auto(Some(&sock_path))
            .await
            .unwrap();

        assert!(matches!(daemon.endpoint(), DaemonEndpoint::Unix(_)));
        let client = daemon.connect_client().await.unwrap();

        // Build initial repo map so repo_map_dirty flips to false.
        let _ = client.repo_map_query(400, Vec::new()).await.unwrap();
        let st_clean = client.status().await.unwrap();
        assert!(st_clean.watcher_active);
        assert!(!st_clean.repo_map_dirty);

        // Mutate a source file on disk and wait for live notify watcher to invalidate repo_map.
        std::fs::write(
            root.join("src/main.rs"),
            "pub fn initial() {}\npub fn added_by_watcher() {}\n",
        )
        .unwrap();

        let mut saw_dirty = false;
        for _ in 0..40 {
            let st = client.status().await.unwrap();
            if st.repo_map_dirty && !st.dirty_paths.is_empty() {
                saw_dirty = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(saw_dirty, "live notify watcher should mark repo_map_dirty");

        // Re-querying repo_map should pick up the new symbol and clear repo_map_dirty.
        let DaemonResponse::RepoMap {
            rendered,
            stale_before_build,
            generation,
            ..
        } = client.repo_map_query(400, Vec::new()).await.unwrap()
        else {
            panic!("expected RepoMap response");
        };
        assert!(stale_before_build);
        assert_eq!(generation, 2);
        assert!(rendered.contains("added_by_watcher"));

        daemon.shutdown().await;
        assert!(!sock_path.exists());
    }

    #[tokio::test]
    async fn ipc_rejects_unauthenticated_requests_and_enforces_owner_only_uds_permissions() {
        let temp = tempfile::tempdir().unwrap();
        let sock_path = temp.path().join(".omp/sec.sock");
        let daemon = OmpDaemon::new(DaemonConfig::new(temp.path()).with_watcher(false))
            .unwrap()
            .start_auto(Some(&sock_path))
            .await
            .unwrap();

        #[cfg(unix)]
        if let DaemonEndpoint::Unix(ref path) = *daemon.endpoint() {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let raw_client = OmpdClient::connect(daemon.endpoint()).await.unwrap();
        let unauth = raw_client.ping().await.expect_err("must reject unauth");
        assert!(matches!(
            unauth,
            DaemonError::Remote {
                code: DaemonErrorCode::Unauthorized,
                ..
            }
        ));

        let authed = daemon.connect_client().await.unwrap();
        let (_, pid) = authed.ping().await.unwrap();
        assert_eq!(pid, std::process::id());

        daemon.shutdown().await;
    }
}
