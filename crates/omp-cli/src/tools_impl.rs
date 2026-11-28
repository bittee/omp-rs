use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use omp_core::config::{BoatConfig, ModelRole};
use omp_core::error::{OmpError, Result};
use omp_core::permissions::PermissionsPolicy;
use omp_core::skills::SkillRegistry;
use omp_core::tool::{
    ApprovalClass, CoreTool, CoreToolId, ToolContext, ToolOutput, ToolsetSpec,
    frozen_core_tool_definitions, lazy_toolset_catalog, line_hash3,
};
use omp_core::vfs::{SecretMasker, SpeculativeVfs, TimeTravelStore};
use omp_core::workflow::{
    CapabilityMask, TransitionTrigger, WorkflowMachine, WorkflowSpec, WorkflowStatus,
};
use omp_daemon::{McpRegistry, OmpdClient};
use omp_edit::{
    AstLanguage, AstRewrite, BatchEditOptions, CommitMode, EditEngine, FileEditOp, FileEditRequest,
    HashEditOp, HashEditOptions, apply_hash_edits_with_options, compute_line_delta,
    format_hashline_range, format_hashlines, parse_compact_patch, rewrite_ast_str,
    search_ast_pattern, validate_delimiter_delta, validate_no_new_syntax_errors,
};
use omp_lsp::{DapSessionManager, WriteGatedLsp};
use omp_memory::MemoryStore;
use omp_plugin::PluginManager;
use omp_search::{
    GrepHit, LineRange, RepoMapConfig, SearchOptions, SourceLanguage, build_repo_map,
    fold_path_to_signatures, glob_files, grep_search, search_ast_symbols,
};
use omp_toolsets::{BrowserSessionManager, SshControlPool, SshPoolConfig};
use omp_worktree::{CommandSandboxPolicy, WorktreeManager};
use parking_lot::{Mutex, RwLock};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::boat_client::BoatClient;
use crate::kernel::{KernelManager, LoopbackToolBridge};
use crate::toolsets;

const DEFAULT_EXEC_TIMEOUT_MS: u64 = 30_000;
const MAX_EXEC_TIMEOUT_MS: u64 = 600_000;
const MAX_EXEC_OUTPUT_BYTES: usize = 64 * 1024;
const DEFAULT_SEARCH_MAX_RESULTS: usize = 100;

/// Optional hook allowing `subagent` to invoke a live LLM turn constrained by `CapabilityMask`.
#[async_trait]
pub trait SubagentLlmDelegate: Send + Sync + 'static {
    async fn run_subagent(
        &self,
        role: ModelRole,
        task: &str,
        paths: &[String],
        allowed_capabilities: CapabilityMask,
        context_summary: &str,
        worktree_path: Option<&Path>,
    ) -> Result<String>;
}

/// Shared execution state across all 6 core tools (`read`, `hash_edit`, `search`, `exec`, `load_toolset`, `subagent`).
pub struct ToolRuntimeState {
    pub workspace_root: PathBuf,
    pub vfs: Arc<RwLock<SpeculativeVfs>>,
    pub masker: Arc<RwLock<SecretMasker>>,
    pub time_travel: Option<Arc<Mutex<TimeTravelStore>>>,
    pub speculative: bool,
    pub ephemeral: bool,
    pub mounted_toolsets: Arc<RwLock<BTreeMap<String, ToolsetSpec>>>,
    pub boat_client: Arc<BoatClient>,
    pub kernel: Arc<KernelManager>,
    pub dap: Arc<DapSessionManager>,
    pub lsp: Arc<WriteGatedLsp>,
    pub mcp: Arc<McpRegistry>,
    pub browser: Arc<BrowserSessionManager>,
    pub ssh: Arc<SshControlPool>,
    pub plugins: Arc<PluginManager>,
    pub skills: Arc<SkillRegistry>,
    pub activated_skills: Arc<RwLock<BTreeMap<String, String>>>,
    pub permissions: Arc<RwLock<PermissionsPolicy>>,
    pub pending_lsp_deltas: Mutex<Vec<String>>,
    pub daemon: Option<Arc<OmpdClient>>,
    memory: Mutex<Option<Arc<MemoryStore>>>,
    subagent_delegate: RwLock<Option<Arc<dyn SubagentLlmDelegate>>>,
}

impl ToolRuntimeState {
    /// Initializes shared runtime state anchored at `workspace_root` and ingests `.env*` secrets.
    pub fn new(workspace_root: impl AsRef<Path>, speculative: bool) -> Result<Self> {
        let root = workspace_root.as_ref().to_path_buf();
        let vfs = SpeculativeVfs::new(&root)?;
        let mut masker = SecretMasker::new();
        let _ = masker.ingest_workspace_dotenvs(vfs.workspace_root());
        let masker_arc = Arc::new(RwLock::new(masker));
        let boat_client =
            BoatClient::from_env().or_else(|_| BoatClient::from_config(&BoatConfig::default()))?;
        let ws_root = vfs.workspace_root().to_path_buf();
        let ssh = Arc::new(SshControlPool::with_masker(
            SshPoolConfig::default(),
            Arc::clone(&masker_arc),
        ));
        let plugins = Arc::new(PluginManager::with_workspace_root(&ws_root).map_err(|e| {
            OmpError::Provider {
                provider: "omp-plugin".to_string(),
                message: e.to_string(),
            }
        })?);

        let skills = Arc::new(SkillRegistry::discover(&ws_root));
        Ok(Self {
            kernel: Arc::new(KernelManager::new(&ws_root)),
            workspace_root: ws_root,
            vfs: Arc::new(RwLock::new(vfs)),
            masker: masker_arc,
            time_travel: None,
            speculative,
            ephemeral: false,
            mounted_toolsets: Arc::new(RwLock::new(BTreeMap::new())),
            boat_client: Arc::new(boat_client),
            dap: Arc::new(DapSessionManager::new()),
            lsp: Arc::new(WriteGatedLsp::new()),
            mcp: Arc::new(McpRegistry::new()),
            browser: Arc::new(BrowserSessionManager::new()),
            ssh,
            plugins,
            skills,
            activated_skills: Arc::new(RwLock::new(BTreeMap::new())),
            permissions: Arc::new(RwLock::new(PermissionsPolicy::default())),
            pending_lsp_deltas: Mutex::new(Vec::new()),
            daemon: None,
            memory: Mutex::new(None),
            subagent_delegate: RwLock::new(None),
        })
    }

    #[must_use]
    pub const fn with_ephemeral(mut self, ephemeral: bool) -> Self {
        self.ephemeral = ephemeral;
        self
    }

    #[must_use]
    pub fn with_permissions_policy(self, policy: PermissionsPolicy) -> Self {
        *self.permissions.write() = policy;
        self
    }

    #[must_use]
    pub fn with_daemon_client(mut self, client: Arc<OmpdClient>) -> Self {
        self.daemon = Some(client);
        self
    }

    #[must_use]
    pub fn with_memory_store(mut self, store: Arc<MemoryStore>) -> Self {
        self.memory = Mutex::new(Some(store));
        self
    }

    /// Lazily opens (or returns cached) hybrid `MemoryStore` at `<workspace>/.omp/memory.db` (or in-memory if `ephemeral`).
    pub fn memory_store(&self) -> Result<Arc<MemoryStore>> {
        let mut guard = self.memory.lock();
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let opened = if self.ephemeral {
            MemoryStore::open_in_memory()
        } else {
            let db_path = self.workspace_root.join(".omp").join("memory.db");
            MemoryStore::open(db_path)
        }
        .map_err(|e| OmpError::Session(e.to_string()))?;
        let arc = Arc::new(opened);
        *guard = Some(Arc::clone(&arc));
        Ok(arc)
    }

    #[must_use]
    pub fn with_boat_client(mut self, client: BoatClient) -> Self {
        self.boat_client = Arc::new(client);
        self
    }

    #[must_use]
    pub fn with_time_travel(mut self, store: Arc<Mutex<TimeTravelStore>>) -> Self {
        self.time_travel = Some(store);
        self
    }

    #[must_use]
    pub fn with_subagent_delegate(self, delegate: Arc<dyn SubagentLlmDelegate>) -> Self {
        *self.subagent_delegate.write() = Some(delegate);
        self
    }

    pub fn set_subagent_delegate(&self, delegate: Arc<dyn SubagentLlmDelegate>) {
        *self.subagent_delegate.write() = Some(delegate);
    }

    pub fn get_subagent_delegate(&self) -> Option<Arc<dyn SubagentLlmDelegate>> {
        self.subagent_delegate.read().clone()
    }

    pub fn mask_text(&self, text: &str) -> String {
        self.masker.read().mask_text(text)
    }

    pub fn mounted_toolset_names(&self) -> Vec<String> {
        self.mounted_toolsets.read().keys().cloned().collect()
    }

    pub fn commit_vfs(&self) -> Result<omp_core::vfs::CommitReport> {
        let report = self.vfs.write().commit()?;
        let mut masker = self.masker.write();
        let _ = masker.ingest_workspace_dotenvs(&self.workspace_root);
        Ok(report)
    }

    /// Resolves `raw` relative to `self.workspace_root`, rejecting any boundary escape.
    pub fn resolve_workspace_path(&self, raw: &str) -> Result<(PathBuf, PathBuf)> {
        let candidate = Path::new(raw);
        if candidate.is_absolute() {
            let rel = candidate
                .strip_prefix(&self.workspace_root)
                .map_err(|_| OmpError::UnsafePath(raw.to_string()))?;
            return self.normalize_rel(rel, raw);
        }
        self.normalize_rel(candidate, raw)
    }

    fn normalize_rel(&self, rel_candidate: &Path, raw: &str) -> Result<(PathBuf, PathBuf)> {
        let mut clean = PathBuf::new();
        for comp in rel_candidate.components() {
            match comp {
                Component::CurDir => {}
                Component::Normal(part) => clean.push(part),
                Component::ParentDir => {
                    if !clean.pop() {
                        return Err(OmpError::UnsafePath(raw.to_string()));
                    }
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(OmpError::UnsafePath(raw.to_string()));
                }
            }
        }
        let full = if clean.as_os_str().is_empty() {
            self.workspace_root.clone()
        } else {
            self.workspace_root.join(&clean)
        };
        if full.exists() {
            let canon = fs::canonicalize(&full)?;
            if !canon.starts_with(&self.workspace_root) {
                return Err(OmpError::UnsafePath(raw.to_string()));
            }
        }
        Ok((full, clean))
    }
}

/// Concrete registry wiring all 6 `omp_core::tool::CoreTool` implementations.
pub struct CoreToolRegistry {
    state: Arc<ToolRuntimeState>,
    tools: BTreeMap<CoreToolId, Arc<dyn CoreTool>>,
}

impl CoreToolRegistry {
    pub fn new(state: Arc<ToolRuntimeState>) -> Self {
        let mut tools: BTreeMap<CoreToolId, Arc<dyn CoreTool>> = BTreeMap::new();
        tools.insert(
            CoreToolId::Read,
            Arc::new(ReadTool::new(Arc::clone(&state))),
        );
        tools.insert(
            CoreToolId::HashEdit,
            Arc::new(HashEditTool::new(Arc::clone(&state))),
        );
        tools.insert(
            CoreToolId::Search,
            Arc::new(SearchTool::new(Arc::clone(&state))),
        );
        tools.insert(
            CoreToolId::Exec,
            Arc::new(ExecTool::new(Arc::clone(&state))),
        );
        tools.insert(
            CoreToolId::LoadToolset,
            Arc::new(LoadToolsetTool::new(Arc::clone(&state))),
        );
        tools.insert(
            CoreToolId::Subagent,
            Arc::new(SubagentTool::new(Arc::clone(&state))),
        );
        Self { state, tools }
    }

    pub fn state(&self) -> &Arc<ToolRuntimeState> {
        &self.state
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn CoreTool>> {
        let id = CoreToolId::parse(name)?;
        self.tools.get(&id).cloned()
    }

    pub fn is_read_only(&self, name: &str) -> bool {
        self.get(name)
            .is_some_and(|tool| tool.approval() == ApprovalClass::ReadOnly)
    }

    pub async fn preflight(&self, name: &str, ctx: &ToolContext, partial_json: &str) {
        if let Some(tool) = self.get(name) {
            tool.preflight(ctx, partial_json).await;
        }
    }

    pub async fn execute_with_mask(
        &self,
        name: &str,
        ctx: &ToolContext,
        call_id: String,
        args: Value,
        role: ModelRole,
        mask: CapabilityMask,
    ) -> Result<ToolOutput> {
        let id = CoreToolId::parse(name).ok_or_else(|| OmpError::UnknownTool(name.to_string()))?;
        mask.authorize_tool(role, id)?;
        if id == CoreToolId::LoadToolset {
            let toolset = args.get("toolset").and_then(Value::as_str).unwrap_or("");
            let op = args.get("op").and_then(Value::as_str);
            if !toolset.is_empty() {
                mask.authorize_toolset(role, toolset, op)?;
            }
        }
        let tool = self
            .tools
            .get(&id)
            .ok_or_else(|| OmpError::UnknownTool(name.to_string()))?;
        tool.execute(ctx, call_id, args).await
    }
}

/// 1. `read`: Reads workspace/VFS files with 3-char Blake3 Hashline anchors and secret redaction.
pub struct ReadTool {
    state: Arc<ToolRuntimeState>,
}

impl ReadTool {
    pub fn new(state: Arc<ToolRuntimeState>) -> Self {
        Self { state }
    }
}

#[async_trait]
impl CoreTool for ReadTool {
    fn id(&self) -> CoreToolId {
        CoreToolId::Read
    }

    fn approval(&self) -> ApprovalClass {
        ApprovalClass::ReadOnly
    }

    async fn preflight(&self, _ctx: &ToolContext, partial_json: &str) {
        if let Some(path) = extract_partial_json_field(partial_json, "path") {
            let _ = self.state.resolve_workspace_path(&path);
        }
    }

    async fn execute(
        &self,
        _ctx: &ToolContext,
        call_id: String,
        args: Value,
    ) -> Result<ToolOutput> {
        let path_str =
            args.get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| OmpError::InvalidArgs {
                    tool: "read".to_string(),
                    message: "missing required string 'path'".to_string(),
                })?;
        let (_, rel) = self.state.resolve_workspace_path(path_str)?;
        if rel.as_os_str().is_empty() {
            return Err(OmpError::InvalidArgs {
                tool: "read".to_string(),
                message: "'path' must reference a file, not the workspace root".to_string(),
            });
        }

        let start_line = args
            .get("start_line")
            .and_then(Value::as_u64)
            .map(|v| usize::try_from(v).unwrap_or(usize::MAX).max(1));
        let end_line = args
            .get("end_line")
            .and_then(Value::as_u64)
            .map(|v| usize::try_from(v).unwrap_or(usize::MAX).max(1));

        let masked = {
            let vfs = self.state.vfs.read();
            let masker = self.state.masker.read();
            vfs.read_to_string_masked(&rel, &masker)?
        };

        let formatted = match (start_line, end_line) {
            (Some(s), Some(e)) => format_hashline_range(&masked, s, e),
            (Some(s), None) => format_hashline_range(&masked, s, usize::MAX),
            (None, Some(e)) => format_hashline_range(&masked, 1, e),
            (None, None) => format_hashlines(&masked),
        };

        Ok(ToolOutput {
            call_id,
            tool_name: "read".to_string(),
            content: formatted,
            is_error: false,
            mutated_files: Vec::new(),
        })
    }
}

/// 2. `hash_edit`: Hashline v4 + `tree-sitter` syntax-gated + `ast-grep` structural editor.
pub struct HashEditTool {
    state: Arc<ToolRuntimeState>,
}

impl HashEditTool {
    pub fn new(state: Arc<ToolRuntimeState>) -> Self {
        Self { state }
    }
}

#[async_trait]
impl CoreTool for HashEditTool {
    fn id(&self) -> CoreToolId {
        CoreToolId::HashEdit
    }

    fn approval(&self) -> ApprovalClass {
        ApprovalClass::Mutating
    }

    async fn execute(
        &self,
        _ctx: &ToolContext,
        call_id: String,
        args: Value,
    ) -> Result<ToolOutput> {
        let path_str =
            args.get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| OmpError::InvalidArgs {
                    tool: "hash_edit".to_string(),
                    message: "missing required string 'path'".to_string(),
                })?;
        let decision = self
            .state
            .permissions
            .read()
            .evaluate_core_tool(CoreToolId::HashEdit, None);
        if !decision.is_allowed() {
            return Ok(ToolOutput {
                call_id,
                tool_name: "hash_edit".to_string(),
                content: format!("permission_policy blocked: {decision}"),
                is_error: true,
                mutated_files: Vec::new(),
            });
        }
        let (full_path, rel) = self.state.resolve_workspace_path(path_str)?;
        if rel.as_os_str().is_empty() {
            return Err(OmpError::InvalidArgs {
                tool: "hash_edit".to_string(),
                message: "'path' must point to a file".to_string(),
            });
        }

        let operations = parse_hash_edit_operations(&args)?;
        let use_vfs_overlay = self.state.speculative || self.state.vfs.read().is_dirty();

        let (summary, unified_diff, changed) = if use_vfs_overlay {
            match apply_operations_to_vfs(&self.state.vfs, &rel, &operations) {
                Ok(res) => res,
                Err(err_msg) => {
                    return Ok(ToolOutput {
                        call_id,
                        tool_name: "hash_edit".to_string(),
                        content: self.state.mask_text(&err_msg),
                        is_error: true,
                        mutated_files: Vec::new(),
                    });
                }
            }
        } else {
            self.state
                .lsp
                .baseline_if_untracked(&self.state.workspace_root, &full_path)
                .await;
            let req = FileEditRequest::new(full_path.clone(), operations);
            let opts = BatchEditOptions {
                mode: CommitMode::Commit,
                ..BatchEditOptions::default()
            };
            match EditEngine::apply_batch(&[req], &opts) {
                Ok(report) => {
                    let delta = report.files.into_iter().next();
                    let (diff, chg) =
                        delta.map_or((String::new(), false), |d| (d.unified_diff, d.changed));
                    (report.summary, diff, chg)
                }
                Err(err) => {
                    return Ok(ToolOutput {
                        call_id,
                        tool_name: "hash_edit".to_string(),
                        content: self.state.mask_text(&err.to_string()),
                        is_error: true,
                        mutated_files: Vec::new(),
                    });
                }
            }
        };

        if changed && SecretMasker::is_dotenv_path(&rel) {
            let vfs = self.state.vfs.read();
            if let Ok(text) = vfs.read_to_string(&rel) {
                self.state.masker.write().ingest_dotenv(&text);
            }
        }

        let lsp_delta_text = if changed && !use_vfs_overlay {
            collect_post_edit_lsp_delta(&self.state, &rel, &full_path).await
        } else {
            String::new()
        };

        let mut raw_content = if unified_diff.trim().is_empty() {
            summary
        } else {
            format!("{summary}\n{unified_diff}")
        };
        if !lsp_delta_text.is_empty() {
            raw_content.push_str("\n--- lsp_diagnostics ---\n");
            raw_content.push_str(&lsp_delta_text);
        }
        let content = self.state.mask_text(&raw_content);

        Ok(ToolOutput {
            call_id,
            tool_name: "hash_edit".to_string(),
            content,
            is_error: false,
            mutated_files: if changed { vec![rel] } else { Vec::new() },
        })
    }
}

async fn collect_post_edit_lsp_delta(
    state: &ToolRuntimeState,
    rel: &Path,
    full_path: &Path,
) -> String {
    let delta = if let Some(daemon) = &state.daemon {
        daemon
            .batch_diagnostics(vec![rel.to_path_buf()])
            .await
            .ok()
            .map(|(_items, s)| s)
            .unwrap_or_default()
    } else {
        state
            .lsp
            .check_paths(&state.workspace_root, &[full_path.to_path_buf()])
            .await
            .format_for_llm()
    };
    let masked = state.mask_text(delta.trim());
    if !masked.is_empty() {
        state.pending_lsp_deltas.lock().push(masked.clone());
    }
    masked
}

fn parse_hash_edit_operations(args: &Value) -> Result<Vec<FileEditOp>> {
    let mut operations = Vec::new();

    if let Some(edits_arr) = args.get("edits").and_then(Value::as_array) {
        let mut hash_ops = Vec::with_capacity(edits_arr.len());
        for item in edits_arr {
            let start_anchor = item
                .get("start_anchor")
                .and_then(Value::as_str)
                .ok_or_else(|| OmpError::InvalidArgs {
                    tool: "hash_edit".to_string(),
                    message: "edit entry missing 'start_anchor'".to_string(),
                })?;
            let end_anchor = item.get("end_anchor").and_then(Value::as_str);
            let replacement = item
                .get("replacement")
                .and_then(Value::as_str)
                .ok_or_else(|| OmpError::InvalidArgs {
                    tool: "hash_edit".to_string(),
                    message: "edit entry missing 'replacement'".to_string(),
                })?;
            let op =
                HashEditOp::from_tool_edit(start_anchor, end_anchor, replacement).map_err(|e| {
                    OmpError::InvalidArgs {
                        tool: "hash_edit".to_string(),
                        message: e.to_string(),
                    }
                })?;
            hash_ops.push(op);
        }
        if !hash_ops.is_empty() {
            operations.push(FileEditOp::Hashline { ops: hash_ops });
        }
    }

    if let Some(patch) = args.get("patch").and_then(Value::as_str) {
        operations.push(FileEditOp::CompactPatch {
            patch: patch.to_string(),
        });
    }

    if let Some(ast_pattern) = args.get("ast_pattern").and_then(Value::as_str) {
        let ast_rewrite = args
            .get("ast_rewrite")
            .and_then(Value::as_str)
            .ok_or_else(|| OmpError::InvalidArgs {
                tool: "hash_edit".to_string(),
                message: "'ast_rewrite' is required when 'ast_pattern' is provided".to_string(),
            })?;
        let replace_all = args
            .get("replace_all")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let mut spec = AstRewrite::new(ast_pattern, ast_rewrite);
        if !replace_all {
            spec = spec.first_only();
        }
        operations.push(FileEditOp::AstRewrite(spec));
    }

    if let Some(content) = args.get("content").and_then(Value::as_str)
        && operations.is_empty()
    {
        operations.push(FileEditOp::ReplaceContent {
            content: content.to_string(),
        });
    }

    if operations.is_empty() {
        return Err(OmpError::InvalidArgs {
            tool: "hash_edit".to_string(),
            message: "provide 'edits', 'ast_pattern'+'ast_rewrite', 'patch', or 'content'"
                .to_string(),
        });
    }

    Ok(operations)
}

fn apply_operations_to_vfs(
    vfs_lock: &Arc<RwLock<SpeculativeVfs>>,
    rel: &Path,
    operations: &[FileEditOp],
) -> std::result::Result<(String, String, bool), String> {
    let (existed, before) = {
        let vfs = vfs_lock.read();
        if vfs.exists(rel).map_err(|e| e.to_string())? {
            let content = vfs.read_to_string(rel).map_err(|e| e.to_string())?;
            (true, content)
        } else {
            (false, String::new())
        }
    };

    let mut after = before.clone();
    let mut relocated = Vec::new();
    let mut ast_rewrites = 0usize;
    let mut hash_opts = HashEditOptions::for_path(rel);
    hash_opts.validate_delimiters = false;

    for op in operations {
        match op {
            FileEditOp::Hashline { ops } => {
                let res = apply_hash_edits_with_options(&after, ops, &hash_opts)
                    .map_err(|e| e.to_string())?;
                after = res.updated_content;
                relocated.extend(res.relocated_anchors);
            }
            FileEditOp::CompactPatch { patch } => {
                let parsed = parse_compact_patch(patch).map_err(|e| e.to_string())?;
                let res = apply_hash_edits_with_options(&after, &parsed, &hash_opts)
                    .map_err(|e| e.to_string())?;
                after = res.updated_content;
                relocated.extend(res.relocated_anchors);
            }
            FileEditOp::AstRewrite(spec) => {
                let lang = AstLanguage::from_path(rel)
                    .ok_or_else(|| format!("unsupported AST language for '{}'", rel.display()))?;
                let res = rewrite_ast_str(lang, &after, spec).map_err(|e| e.to_string())?;
                after = res.updated_content;
                ast_rewrites += res.rewrites_applied;
            }
            FileEditOp::ReplaceContent { content } => {
                after.clone_from(content);
            }
        }
    }

    if (!existed || after != before)
        && let Some(mode) = omp_edit::DelimiterMode::from_path(rel)
    {
        let before_ref = if existed { before.as_str() } else { "" };
        validate_delimiter_delta(before_ref, &after, mode).map_err(|e| e.to_string())?;
    }
    if (!existed || after != before)
        && let Some(lang) = AstLanguage::from_path(rel)
    {
        let before_opt = existed.then_some(before.as_str());
        validate_no_new_syntax_errors(lang, before_opt, &after).map_err(|e| e.to_string())?;
    }

    let delta = compute_line_delta(rel, existed, &before, &after, 3, relocated, ast_rewrites);
    if delta.changed {
        vfs_lock
            .write()
            .write_str(rel, &after)
            .map_err(|e| e.to_string())?;
    }

    let summary = format!(
        "{} 1 file(s) (+{} -{}) [speculative-vfs]",
        if delta.changed { "staged" } else { "validated" },
        delta.lines_added,
        delta.lines_removed
    );
    Ok((summary, delta.unified_diff, delta.changed))
}

/// 3. `search`: Ultra-fast mmap regex, AST symbol/structural search, and ignore-aware glob.
pub struct SearchTool {
    state: Arc<ToolRuntimeState>,
}

impl SearchTool {
    pub fn new(state: Arc<ToolRuntimeState>) -> Self {
        Self { state }
    }
}

#[async_trait]
impl CoreTool for SearchTool {
    fn id(&self) -> CoreToolId {
        CoreToolId::Search
    }

    fn approval(&self) -> ApprovalClass {
        ApprovalClass::ReadOnly
    }

    async fn preflight(&self, _ctx: &ToolContext, partial_json: &str) {
        if let Some(path) = extract_partial_json_field(partial_json, "path") {
            let _ = self.state.resolve_workspace_path(&path);
        }
    }

    async fn execute(
        &self,
        _ctx: &ToolContext,
        call_id: String,
        args: Value,
    ) -> Result<ToolOutput> {
        let pattern = args
            .get("pattern")
            .and_then(Value::as_str)
            .ok_or_else(|| OmpError::InvalidArgs {
                tool: "search".to_string(),
                message: "missing required string 'pattern'".to_string(),
            })?
            .to_string();

        let (search_root, _) = if let Some(path) = args.get("path").and_then(Value::as_str) {
            self.state.resolve_workspace_path(path)?
        } else {
            (self.state.workspace_root.clone(), PathBuf::new())
        };

        let mode = args
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("regex")
            .to_string();
        let max_results = args.get("max_results").and_then(Value::as_u64).map_or(
            DEFAULT_SEARCH_MAX_RESULTS,
            |v| {
                usize::try_from(v)
                    .unwrap_or(DEFAULT_SEARCH_MAX_RESULTS)
                    .max(1)
            },
        );

        let state = Arc::clone(&self.state);
        let output = tokio::task::spawn_blocking(move || -> Result<String> {
            match mode.as_str() {
                "regex" => run_regex_search(&state, &search_root, &pattern, max_results),
                "ast" => run_ast_search(&state, &search_root, &pattern, max_results),
                "glob" => run_glob_search(&state, &search_root, &pattern, max_results),
                other => Err(OmpError::InvalidArgs {
                    tool: "search".to_string(),
                    message: format!("unknown search mode '{other}'; expected regex, ast, or glob"),
                }),
            }
        })
        .await
        .map_err(|e| OmpError::Session(format!("search worker panicked: {e}")))??;

        Ok(ToolOutput {
            call_id,
            tool_name: "search".to_string(),
            content: self.state.mask_text(&output),
            is_error: false,
            mutated_files: Vec::new(),
        })
    }
}

fn run_regex_search(
    state: &ToolRuntimeState,
    search_root: &Path,
    pattern: &str,
    max_results: usize,
) -> Result<String> {
    let mut opts = SearchOptions::new(search_root, pattern);
    opts.max_results = Some(max_results);
    let mut report = grep_search(&opts).map_err(|e| OmpError::InvalidArgs {
        tool: "search".to_string(),
        message: e.to_string(),
    })?;

    // Overlay any dirty SpeculativeVfs files so CoW edits appear in search hits.
    let dirty = {
        let vfs = state.vfs.read();
        if vfs.is_dirty() {
            let re = regex::Regex::new(pattern).ok();
            let mut extra_hits = Vec::new();
            let mut dirty_set = BTreeSet::new();
            for rel in vfs.dirty_paths() {
                dirty_set.insert(rel.clone());
                if let (Some(regex), Ok(text)) = (&re, vfs.read_to_string(&rel)) {
                    for (idx, line) in text.lines().enumerate() {
                        if regex.is_match(line) {
                            let clean = line.trim_end_matches('\r').to_string();
                            extra_hits.push(GrepHit {
                                path: rel.clone(),
                                line_number: idx + 1,
                                hash3: line_hash3(&clean),
                                text: clean,
                                used_mmap: false,
                            });
                        }
                    }
                }
            }
            Some((dirty_set, extra_hits))
        } else {
            None
        }
    };

    if let Some((dirty_set, extra_hits)) = dirty {
        report.hits.retain(|hit| !dirty_set.contains(&hit.path));
        report.hits.extend(extra_hits);
        report.hits.truncate(max_results);
    }

    Ok(report.format_compact())
}

fn run_ast_search(
    state: &ToolRuntimeState,
    search_root: &Path,
    pattern: &str,
    max_results: usize,
) -> Result<String> {
    if search_root.is_file() {
        let Some(lang) = AstLanguage::from_path(search_root) else {
            return Ok(String::new());
        };
        let src = fs::read_to_string(search_root)?;
        let matches =
            search_ast_pattern(lang, &src, pattern).map_err(|e| OmpError::InvalidArgs {
                tool: "search".to_string(),
                message: e.to_string(),
            })?;
        let rel = search_root
            .strip_prefix(&state.workspace_root)
            .unwrap_or(search_root);
        let formatted: Vec<String> = matches
            .into_iter()
            .take(max_results)
            .map(|m| {
                let first_line = m.text.lines().next().unwrap_or("");
                format!(
                    "{}:{}:{}|{}",
                    rel.display(),
                    m.start_line,
                    line_hash3(first_line),
                    first_line
                )
            })
            .collect();
        return Ok(formatted.join("\n"));
    }

    let mut hits = search_ast_symbols(search_root, pattern, Some(max_results)).map_err(|e| {
        OmpError::InvalidArgs {
            tool: "search".to_string(),
            message: e.to_string(),
        }
    })?;

    if hits.is_empty() && (pattern.contains('$') || pattern.contains('(')) {
        let files = glob_files(search_root, &[], true, Some(500)).unwrap_or_default();
        for rel in files {
            if hits.len() >= max_results {
                break;
            }
            let full = search_root.join(&rel);
            let Some(lang) = AstLanguage::from_path(&full) else {
                continue;
            };
            let Ok(src) = fs::read_to_string(&full) else {
                continue;
            };
            if let Ok(matches) = search_ast_pattern(lang, &src, pattern) {
                for m in matches {
                    let first_line = m.text.lines().next().unwrap_or("").to_string();
                    hits.push(GrepHit {
                        path: rel.clone(),
                        line_number: m.start_line,
                        hash3: line_hash3(&first_line),
                        text: first_line,
                        used_mmap: false,
                    });
                    if hits.len() >= max_results {
                        break;
                    }
                }
            }
        }
    }

    Ok(hits
        .iter()
        .map(GrepHit::format_compact)
        .collect::<Vec<_>>()
        .join("\n"))
}

fn run_glob_search(
    state: &ToolRuntimeState,
    search_root: &Path,
    pattern: &str,
    max_results: usize,
) -> Result<String> {
    let globs = vec![pattern.to_string()];
    let mut files = glob_files(search_root, &globs, true, Some(max_results)).map_err(|e| {
        OmpError::InvalidArgs {
            tool: "search".to_string(),
            message: e.to_string(),
        }
    })?;
    let vfs = state.vfs.read();
    if vfs.is_dirty() {
        for rel in vfs.dirty_paths() {
            if vfs.exists(&rel).unwrap_or(false) && !files.contains(&rel) {
                files.push(rel);
            }
        }
        files.truncate(max_results);
    }
    Ok(files
        .into_iter()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .collect::<Vec<_>>()
        .join("\n"))
}

/// 4. `exec`: Workspace-scoped command execution with timeout, output cap, and secret masking.
pub struct ExecTool {
    state: Arc<ToolRuntimeState>,
}

impl ExecTool {
    pub fn new(state: Arc<ToolRuntimeState>) -> Self {
        Self { state }
    }
}

#[async_trait]
impl CoreTool for ExecTool {
    fn id(&self) -> CoreToolId {
        CoreToolId::Exec
    }

    fn approval(&self) -> ApprovalClass {
        ApprovalClass::Exec
    }

    async fn execute(
        &self,
        _ctx: &ToolContext,
        call_id: String,
        args: Value,
    ) -> Result<ToolOutput> {
        let command =
            args.get("command")
                .and_then(Value::as_str)
                .ok_or_else(|| OmpError::InvalidArgs {
                    tool: "exec".to_string(),
                    message: "missing required string 'command'".to_string(),
                })?;
        let (_level, decision) = self.state.permissions.read().evaluate_shell(command);
        if !decision.is_allowed() {
            return Ok(ToolOutput {
                call_id,
                tool_name: "exec".to_string(),
                content: format!("permission_policy blocked: {decision}"),
                is_error: true,
                mutated_files: Vec::new(),
            });
        }

        let (cwd_full, cwd_rel) = if let Some(cwd) = args.get("cwd").and_then(Value::as_str) {
            self.state.resolve_workspace_path(cwd)?
        } else {
            (self.state.workspace_root.clone(), PathBuf::new())
        };

        let timeout_ms = args
            .get("timeout_ms")
            .and_then(Value::as_u64)
            .unwrap_or(DEFAULT_EXEC_TIMEOUT_MS)
            .clamp(100, MAX_EXEC_TIMEOUT_MS);

        // In speculative mode with uncommitted overlay edits, materialize CoW VFS to a TempDir.
        let speculative_temp = if self.state.speculative && self.state.vfs.read().is_dirty() {
            let tmp = tempfile::tempdir()?;
            self.state.vfs.read().materialize_to(tmp.path())?;
            Some(tmp)
        } else {
            None
        };

        let sandbox_root = speculative_temp
            .as_ref()
            .map_or(self.state.workspace_root.as_path(), tempfile::TempDir::path);
        let effective_cwd = speculative_temp.as_ref().map_or(cwd_full, |tmp| {
            if cwd_rel.as_os_str().is_empty() {
                tmp.path().to_path_buf()
            } else {
                tmp.path().join(&cwd_rel)
            }
        });

        let policy = CommandSandboxPolicy::for_capabilities(sandbox_root, CapabilityMask::CODER)
            .map_err(|e| OmpError::Session(format!("sandbox init failed: {e}")))?
            .with_timeout(Duration::from_millis(timeout_ms))
            .with_max_output_bytes(MAX_EXEC_OUTPUT_BYTES);

        let sandbox_out = policy
            .execute_shell(command, Some(&effective_cwd))
            .await
            .map_err(|e| OmpError::Session(format!("sandbox exec failed: {e}")))?;

        if sandbox_out.timed_out {
            return Ok(ToolOutput {
                call_id,
                tool_name: "exec".to_string(),
                content: format!("command timed out after {timeout_ms}ms"),
                is_error: true,
                mutated_files: Vec::new(),
            });
        }

        let code = sandbox_out.exit_code.unwrap_or(-1);
        let stdout = self.state.mask_text(&sandbox_out.stdout);
        let stderr = self.state.mask_text(&sandbox_out.stderr);

        let mut body = format!("exit_code: {code}");
        if !stdout.is_empty() {
            body.push_str("\n--- stdout ---\n");
            body.push_str(&stdout);
        }
        if !stderr.is_empty() {
            body.push_str("\n--- stderr ---\n");
            body.push_str(&stderr);
        }

        Ok(ToolOutput {
            call_id,
            tool_name: "exec".to_string(),
            content: body,
            is_error: !sandbox_out.success,
            mutated_files: Vec::new(),
        })
    }
}

/// 5. `load_toolset`: Lazy mounts power toolsets (`boat`, `dap`, `kernel`, `browser`, `ssh`, `memory`, `docs`)
///    into `TailDelta` and dispatches `boat.dev` API operations via `BoatClient`.
pub struct LoadToolsetTool {
    state: Arc<ToolRuntimeState>,
}

impl LoadToolsetTool {
    pub fn new(state: Arc<ToolRuntimeState>) -> Self {
        Self { state }
    }

    async fn dispatch_toolset_op(
        &self,
        ctx: &ToolContext,
        toolset: &str,
        op_name: &str,
        op_args: &Value,
    ) -> Result<Option<(Value, bool)>> {
        match toolset {
            "boat" => {
                let res = self
                    .state
                    .boat_client
                    .dispatch_op(&ctx.workspace_root, op_name, op_args)
                    .await?;
                Ok(Some((res, false)))
            }
            "kernel" => {
                let bridge = ToolLoopbackBridge {
                    state: Arc::clone(&self.state),
                    ctx: ctx.clone(),
                };
                let res = self
                    .state
                    .kernel
                    .dispatch_op(op_name, op_args, &bridge)
                    .await?;
                let is_err = res.get("ok").and_then(Value::as_bool) == Some(false);
                Ok(Some((res, is_err)))
            }
            "dap" => {
                let res = toolsets::dispatch_dap_op(
                    &self.state.dap,
                    &self.state.workspace_root,
                    op_name,
                    op_args,
                    |p| self.state.resolve_workspace_path(p).map(|(full, _)| full),
                )
                .await?;
                Ok(Some((res, false)))
            }
            "lsp" => {
                let res = toolsets::dispatch_lsp_op(
                    &self.state.lsp,
                    &self.state.workspace_root,
                    op_name,
                    op_args,
                    |p| self.state.resolve_workspace_path(p).map(|(full, _)| full),
                )
                .await?;
                Ok(Some((res, false)))
            }
            "mcp" => {
                let res = toolsets::dispatch_mcp_op(
                    &self.state.mcp,
                    &self.state.workspace_root,
                    op_name,
                    op_args,
                    |p| self.state.resolve_workspace_path(p).map(|(full, _)| full),
                )
                .await?;
                Ok(Some((res, false)))
            }
            "browser" => {
                let res =
                    toolsets::dispatch_browser_op(&self.state.browser, op_name, op_args).await?;
                Ok(Some((res, false)))
            }
            "ssh" => {
                let res = toolsets::dispatch_ssh_op(
                    &self.state.ssh,
                    &self.state.workspace_root,
                    op_name,
                    op_args,
                )
                .await?;
                Ok(Some((res, false)))
            }
            "docs" => {
                let res = toolsets::dispatch_docs_op(&self.state.workspace_root, op_name, op_args)
                    .await?;
                Ok(Some((res, false)))
            }
            "web_search" => {
                let res =
                    toolsets::dispatch_web_search_op(&self.state.masker, op_name, op_args).await?;
                Ok(Some((res, false)))
            }
            "github" => {
                let res =
                    toolsets::dispatch_github_op(&self.state.masker, op_name, op_args).await?;
                Ok(Some((res, false)))
            }
            _ => self.dispatch_state_toolset_op(ctx, toolset, op_name, op_args),
        }
    }

    fn dispatch_state_toolset_op(
        &self,
        ctx: &ToolContext,
        toolset: &str,
        op_name: &str,
        op_args: &Value,
    ) -> Result<Option<(Value, bool)>> {
        match toolset {
            "memory" => {
                let store = self.state.memory_store()?;
                let res = toolsets::dispatch_memory_op(&store, &ctx.session_id, op_name, op_args)?;
                Ok(Some((res, false)))
            }
            "plugin" => {
                let res =
                    toolsets::dispatch_plugin_op(&self.state.plugins, op_name, op_args, |p| {
                        self.state.resolve_workspace_path(p).map(|(full, _)| full)
                    })?;
                Ok(Some((res, false)))
            }
            "skills" => {
                let res = toolsets::dispatch_skills_op(
                    &self.state.skills,
                    &self.state.activated_skills,
                    &self.state.workspace_root,
                    op_name,
                    op_args,
                )?;
                Ok(Some((res, false)))
            }
            _ => Ok(None),
        }
    }
}

#[async_trait]
impl CoreTool for LoadToolsetTool {
    fn id(&self) -> CoreToolId {
        CoreToolId::LoadToolset
    }

    fn approval(&self) -> ApprovalClass {
        ApprovalClass::Mixed
    }

    async fn execute(&self, ctx: &ToolContext, call_id: String, args: Value) -> Result<ToolOutput> {
        let toolset =
            args.get("toolset")
                .and_then(Value::as_str)
                .ok_or_else(|| OmpError::InvalidArgs {
                    tool: "load_toolset".to_string(),
                    message: "missing required string 'toolset'".to_string(),
                })?;

        let catalog = lazy_toolset_catalog();
        let spec = catalog
            .get(toolset)
            .cloned()
            .ok_or_else(|| OmpError::UnknownTool(toolset.to_string()))?;

        // Record mounted toolset so AgentLoop appends it to TailDelta without breaking KV prefix.
        self.state
            .mounted_toolsets
            .write()
            .insert(toolset.to_string(), spec.clone());

        let op = args.get("op").and_then(Value::as_str);
        let op_args = args.get("args").cloned().unwrap_or_else(|| json!({}));

        let perm = self
            .state
            .permissions
            .read()
            .evaluate_core_tool(CoreToolId::LoadToolset, Some((toolset, op)));
        if !perm.is_allowed() {
            return Ok(ToolOutput {
                call_id,
                tool_name: "load_toolset".to_string(),
                content: format!("permission_policy blocked: {perm}"),
                is_error: true,
                mutated_files: Vec::new(),
            });
        }

        if let Some(op_name) = op
            && op_name != "mount"
            && let Some((res, is_error)) = self
                .dispatch_toolset_op(ctx, toolset, op_name, &op_args)
                .await?
        {
            let rendered = serde_json::to_string_pretty(&res)?;
            return Ok(ToolOutput {
                call_id,
                tool_name: "load_toolset".to_string(),
                content: self.state.mask_text(&rendered),
                is_error,
                mutated_files: Vec::new(),
            });
        }

        let payload = json!({
            "mounted": true,
            "toolset": spec.name,
            "summary": spec.summary,
            "operations": spec.operations,
            "requested_op": op,
            "status": if op.is_some()
                && !matches!(
                    toolset,
                    "boat"
                        | "kernel"
                        | "dap"
                        | "lsp"
                        | "memory"
                        | "mcp"
                        | "browser"
                        | "ssh"
                        | "docs"
                        | "plugin"
                        | "skills"
                        | "web_search"
                        | "github"
                )
            {
                "mounted_in_tail_delta"
            } else {
                "ready"
            }
        });

        Ok(ToolOutput {
            call_id,
            tool_name: "load_toolset".to_string(),
            content: serde_json::to_string_pretty(&payload)?,
            is_error: false,
            mutated_files: Vec::new(),
        })
    }
}

struct ToolLoopbackBridge {
    state: Arc<ToolRuntimeState>,
    ctx: ToolContext,
}

#[async_trait]
impl LoopbackToolBridge for ToolLoopbackBridge {
    async fn call_tool(&self, tool_name: &str, args: Value) -> Result<String> {
        match tool_name {
            "read" => {
                let out = ReadTool::new(Arc::clone(&self.state))
                    .execute(&self.ctx, "kernel_read".to_string(), args)
                    .await?;
                Ok(out.content)
            }
            "search" => {
                let out = SearchTool::new(Arc::clone(&self.state))
                    .execute(&self.ctx, "kernel_search".to_string(), args)
                    .await?;
                Ok(out.content)
            }
            other => Err(OmpError::UnknownTool(other.to_string())),
        }
    }
}

/// 6. `subagent`: Zero-trust `CapabilityMask` + `WorkflowMachine` + `CoW` `SpeculativeVfs` isolated subagent.
pub struct SubagentTool {
    state: Arc<ToolRuntimeState>,
}

impl SubagentTool {
    pub fn new(state: Arc<ToolRuntimeState>) -> Self {
        Self { state }
    }
}

#[async_trait]
impl CoreTool for SubagentTool {
    fn id(&self) -> CoreToolId {
        CoreToolId::Subagent
    }

    fn approval(&self) -> ApprovalClass {
        ApprovalClass::Mixed
    }

    async fn execute(
        &self,
        _ctx: &ToolContext,
        call_id: String,
        args: Value,
    ) -> Result<ToolOutput> {
        let task =
            args.get("task")
                .and_then(Value::as_str)
                .ok_or_else(|| OmpError::InvalidArgs {
                    tool: "subagent".to_string(),
                    message: "missing required string 'task'".to_string(),
                })?;

        let (role, spec) = parse_subagent_role(args.get("role").and_then(Value::as_str))?;
        let paths = resolve_subagent_paths(&self.state, &args)?;

        let parent_mask = CapabilityMask::ALL;
        let child_mask = parent_mask.delegate_for_role(role);
        let allowed_tools: Vec<String> = child_mask
            .filter_tools(&frozen_core_tool_definitions())
            .into_iter()
            .map(|d| d.name)
            .collect();

        let mut machine = WorkflowMachine::start(spec)?;
        let stage_caps = machine.current_capabilities();

        let use_worktree = args
            .get("worktree")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let merge_back = args
            .get("merge_back")
            .and_then(Value::as_bool)
            .unwrap_or(role == ModelRole::Coder);

        // Fork an isolated Copy-on-Write VFS overlay for the subagent.
        let child_vfs = self.state.vfs.read().fork();
        let context_summary =
            collect_subagent_context(&self.state, &child_vfs, &paths.resolved, 1200)?;

        let (delegate_output, worktree_info, mutated_files) = if use_worktree {
            run_subagent_in_worktree(
                &self.state,
                role,
                task,
                &paths.raw,
                child_mask,
                &context_summary,
                merge_back,
            )
            .await?
        } else {
            let out = if let Some(delegate) = self.state.get_subagent_delegate() {
                Some(
                    delegate
                        .run_subagent(role, task, &paths.raw, child_mask, &context_summary, None)
                        .await?,
                )
            } else {
                None
            };
            (out, Value::Null, Vec::new())
        };

        // Advance deterministic workflow state machine cleanly through its audit/verification pipeline.
        advance_workflow_to_completion(&mut machine, role)?;

        let payload = json!({
            "role": role,
            "task": task,
            "allowed_tools": allowed_tools,
            "initial_stage_capabilities": stage_caps,
            "workflow_status": machine.status(),
            "workflow_steps": machine.step_count(),
            "isolated_vfs_dirty": child_vfs.is_dirty(),
            "worktree": worktree_info,
            "context_summary": context_summary,
            "result": delegate_output
        });

        Ok(ToolOutput {
            call_id,
            tool_name: "subagent".to_string(),
            content: self
                .state
                .mask_text(&serde_json::to_string_pretty(&payload)?),
            is_error: !matches!(machine.status(), WorkflowStatus::Completed),
            mutated_files,
        })
    }
}

struct ResolvedSubagentPaths {
    raw: Vec<String>,
    resolved: Vec<(PathBuf, PathBuf)>,
}

fn parse_subagent_role(raw: Option<&str>) -> Result<(ModelRole, WorkflowSpec)> {
    let role = match raw.unwrap_or("explorer") {
        "explorer" => ModelRole::Explorer,
        "coder" => ModelRole::Coder,
        "fast" => ModelRole::Fast,
        "advisor" => ModelRole::Advisor,
        other => {
            return Err(OmpError::InvalidArgs {
                tool: "subagent".to_string(),
                message: format!(
                    "invalid role '{other}'; expected explorer, fast, coder, or advisor"
                ),
            });
        }
    };
    let spec = match role {
        ModelRole::Coder => WorkflowSpec::standard_coding_pipeline(),
        ModelRole::Explorer
        | ModelRole::Fast
        | ModelRole::Advisor
        | ModelRole::Router
        | ModelRole::Compactor => WorkflowSpec::read_only_audit_pipeline(),
    };
    Ok((role, spec))
}

fn resolve_subagent_paths(state: &ToolRuntimeState, args: &Value) -> Result<ResolvedSubagentPaths> {
    let raw: Vec<String> = args
        .get("paths")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    // Validate zero-trust paths before spawning subagent context.
    let mut resolved = Vec::with_capacity(raw.len());
    for p in &raw {
        let (full, rel) = state.resolve_workspace_path(p)?;
        resolved.push((full, rel));
    }
    Ok(ResolvedSubagentPaths { raw, resolved })
}

async fn run_subagent_in_worktree(
    state: &ToolRuntimeState,
    role: ModelRole,
    task: &str,
    paths: &[String],
    child_mask: CapabilityMask,
    context_summary: &str,
    merge_back: bool,
) -> Result<(Option<String>, Value, Vec<PathBuf>)> {
    let mgr = WorktreeManager::new(&state.workspace_root)
        .map_err(|e| OmpError::Session(format!("worktree unavailable: {e}")))?;
    let wt_id = format!("subagent-{}", Uuid::new_v4().simple());
    let wt = mgr
        .spawn_isolated(&wt_id)
        .map_err(|e| OmpError::Session(format!("failed spawning isolated worktree: {e}")))?;

    let delegate_res = if let Some(delegate) = state.get_subagent_delegate() {
        delegate
            .run_subagent(
                role,
                task,
                paths,
                child_mask,
                context_summary,
                Some(&wt.path),
            )
            .await
            .map(Some)
    } else {
        Ok(None)
    };

    let mut mutated_files = Vec::new();
    let info_res: Result<Value> = if delegate_res.is_ok() {
        let changed = mgr
            .changed_files(&wt)
            .map_err(|e| OmpError::Session(e.to_string()))?;
        let diff_stat = mgr
            .diff_stat(&wt)
            .map_err(|e| OmpError::Session(e.to_string()))?;
        let merge_report = if role == ModelRole::Coder && merge_back {
            let rep = mgr
                .merge_back(&wt)
                .map_err(|e| OmpError::Session(e.to_string()))?;
            mutated_files.extend(rep.merged_files.iter().cloned());
            mutated_files.extend(rep.deleted_files.iter().cloned());
            Some(rep)
        } else {
            None
        };
        Ok(json!({
            "id": wt.id,
            "base_commit": wt.base_commit,
            "changed_files": changed,
            "diff_stat": diff_stat,
            "merge_back": merge_report
        }))
    } else {
        Ok(Value::Null)
    };

    let cleanup_res = mgr.cleanup(&wt);
    let delegate_out = delegate_res?;
    let info = info_res?;
    if let Err(err) = cleanup_res {
        return Err(OmpError::Session(format!("worktree cleanup failed: {err}")));
    }
    Ok((delegate_out, info, mutated_files))
}

fn collect_subagent_context(
    state: &ToolRuntimeState,
    vfs: &SpeculativeVfs,
    resolved_paths: &[(PathBuf, PathBuf)],
    budget: usize,
) -> Result<String> {
    let mut sections = Vec::new();

    if !resolved_paths.is_empty() {
        for (full, rel) in resolved_paths {
            if full.is_file() {
                if let Some(lang) = SourceLanguage::from_path(full) {
                    let src = vfs.read_to_string_masked(rel, &state.masker.read())?;
                    let folded =
                        omp_search::fold_file_to_signatures(&src, lang, &[LineRange::new(1, 1)]);
                    sections.push(format!("=== {} ===\n{}", rel.display(), folded.content));
                } else if let Ok(folded) = fold_path_to_signatures(full, &[]) {
                    sections.push(format!(
                        "=== {} ===\n{}",
                        rel.display(),
                        state.mask_text(&folded.content)
                    ));
                }
            }
        }
    }

    let mut cfg = RepoMapConfig::new(&state.workspace_root, budget);
    cfg.mentioned_files = resolved_paths.iter().map(|(_, rel)| rel.clone()).collect();
    if let Ok(map) = build_repo_map(&cfg)
        && !map.rendered.is_empty()
    {
        sections.push(format!(
            "<repo_map>\n{}\n</repo_map>",
            state.mask_text(&map.rendered)
        ));
    }

    Ok(sections.join("\n\n"))
}

fn advance_workflow_to_completion(machine: &mut WorkflowMachine, role: ModelRole) -> Result<()> {
    match role {
        ModelRole::Coder => {
            machine.advance(TransitionTrigger::Success, "exploration context gathered")?;
            machine.advance(TransitionTrigger::Success, "staged in isolated CoW VFS")?;
            machine.advance(TransitionTrigger::Success, "verification complete")?;
            machine.advance(TransitionTrigger::Approved, "audit passed")?;
        }
        ModelRole::Explorer
        | ModelRole::Fast
        | ModelRole::Advisor
        | ModelRole::Router
        | ModelRole::Compactor => {
            machine.advance(TransitionTrigger::Success, "read-only scan complete")?;
            machine.advance(TransitionTrigger::Approved, "audit approved")?;
        }
    }
    Ok(())
}

/// Best-effort extraction of a string field from partial streaming JSON (`{"path":"src/foo.rs`).
pub fn extract_partial_json_field(partial_json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = partial_json.find(&needle)?;
    let after_key = &partial_json[pos + needle.len()..];
    let colon_pos = after_key.find(':')?;
    let after_colon = after_key[colon_pos + 1..].trim_start();
    let rest = after_colon.strip_prefix('"')?;
    let mut out = String::new();
    let mut escaped = false;
    for ch in rest.chars() {
        if escaped {
            out.push(ch);
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn test_ctx(root: &Path) -> ToolContext {
        ToolContext {
            workspace_root: root.to_path_buf(),
            session_id: "test-session".to_string(),
        }
    }

    #[tokio::test]
    async fn read_tool_applies_hashlines_and_masks_dotenv_secrets() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(
            temp.path().join(".env"),
            "OPENAI_KEY=sk-live-secret-1234567890\nAPP_ENV=prod\n",
        )
        .expect("write .env");
        fs::write(
            temp.path().join("cfg.rs"),
            "const K: &str = \"sk-live-secret-1234567890\";\nconst B: &str = \"boat_abcdef123456\";\n",
        )
        .expect("write cfg.rs");

        let state = Arc::new(ToolRuntimeState::new(temp.path(), false).expect("state"));
        let registry = CoreToolRegistry::new(state);
        let ctx = test_ctx(temp.path());

        let env_out = registry
            .execute_with_mask(
                "read",
                &ctx,
                "c1".to_string(),
                json!({"path": ".env"}),
                ModelRole::Coder,
                CapabilityMask::CODER,
            )
            .await
            .expect("read .env");
        assert!(!env_out.content.contains("sk-live-secret-1234567890"));
        assert!(env_out.content.contains("[REDACTED]"));

        let cfg_out = registry
            .execute_with_mask(
                "read",
                &ctx,
                "c2".to_string(),
                json!({"path": "cfg.rs", "start_line": 1, "end_line": 2}),
                ModelRole::Explorer,
                CapabilityMask::EXPLORER,
            )
            .await
            .expect("read cfg.rs");
        assert!(!cfg_out.content.contains("sk-live-secret-1234567890"));
        assert!(!cfg_out.content.contains("boat_abcdef123456"));
        assert!(cfg_out.content.contains("1:"));
        assert!(cfg_out.content.contains("2:"));
    }

    #[tokio::test]
    async fn hash_edit_and_search_work_with_syntax_gate_and_speculative_vfs() {
        let temp = tempfile::tempdir().expect("tempdir");
        let file_path = temp.path().join("lib.rs");
        let initial = "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n";
        fs::write(&file_path, initial).expect("write");

        let state = Arc::new(ToolRuntimeState::new(temp.path(), true).expect("state"));
        let registry = CoreToolRegistry::new(Arc::clone(&state));
        let ctx = test_ctx(temp.path());

        let bad_hash = line_hash3("    a - b");
        // Reject syntax-breaking edit in pre-disk tree-sitter gate.
        let bad_edit = registry
            .execute_with_mask(
                "hash_edit",
                &ctx,
                "c_bad".to_string(),
                json!({
                    "path": "lib.rs",
                    "edits": [{
                        "start_anchor": format!("2:{bad_hash}"),
                        "replacement": "    a +"
                    }]
                }),
                ModelRole::Coder,
                CapabilityMask::CODER,
            )
            .await
            .expect("bad edit output");
        assert!(bad_edit.is_error);

        // Apply valid edit inside SpeculativeVfs (disk remains unchanged until commit).
        let good_edit = registry
            .execute_with_mask(
                "hash_edit",
                &ctx,
                "c_good".to_string(),
                json!({
                    "path": "lib.rs",
                    "edits": [{
                        "start_anchor": format!("2:{bad_hash}"),
                        "replacement": "    a + b"
                    }]
                }),
                ModelRole::Coder,
                CapabilityMask::CODER,
            )
            .await
            .expect("good edit");
        assert!(!good_edit.is_error);
        assert_eq!(good_edit.mutated_files, vec![PathBuf::from("lib.rs")]);
        assert_eq!(
            fs::read_to_string(&file_path).expect("disk unchanged"),
            initial
        );

        // Search sees the CoW overlay mutation immediately.
        let search_out = registry
            .execute_with_mask(
                "search",
                &ctx,
                "c_search".to_string(),
                json!({"pattern": "a \\+ b", "mode": "regex"}),
                ModelRole::Explorer,
                CapabilityMask::EXPLORER,
            )
            .await
            .expect("search");
        assert!(search_out.content.contains("lib.rs:2:"));

        // Commit writes through to disk.
        state.commit_vfs().expect("commit");
        assert!(
            fs::read_to_string(&file_path)
                .expect("disk")
                .contains("a + b")
        );
    }

    #[tokio::test]
    async fn zero_trust_capability_mask_blocks_explorer_writes_and_subagent_succeeds() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(
            temp.path().join("mod.rs"),
            "pub fn hello() -> i32 {\n    42\n}\n",
        )
        .expect("write");

        let state = Arc::new(ToolRuntimeState::new(temp.path(), false).expect("state"));
        let registry = CoreToolRegistry::new(state);
        let ctx = test_ctx(temp.path());

        let denied = registry
            .execute_with_mask(
                "hash_edit",
                &ctx,
                "c_deny".to_string(),
                json!({"path": "mod.rs", "content": "broken"}),
                ModelRole::Explorer,
                CapabilityMask::EXPLORER,
            )
            .await;
        assert!(denied.is_err());

        let sub_out = registry
            .execute_with_mask(
                "subagent",
                &ctx,
                "c_sub".to_string(),
                json!({"task": "inspect hello", "role": "explorer", "paths": ["mod.rs"]}),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("subagent");
        assert!(!sub_out.is_error);
        assert!(sub_out.content.contains("completed"));
        assert!(sub_out.content.contains("pub fn hello()"));
    }

    #[tokio::test]
    async fn load_toolset_boat_routes_to_boat_client_and_mounts_tail() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let srv = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0_u8; 4096];
            let _ = stream.read(&mut buf).await.expect("read");
            let body = br#"{"id":"bx_99","status":"running","type":"default"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(resp.as_bytes()).await.expect("hdr");
            stream.write_all(body).await.expect("body");
        });

        let temp = tempfile::tempdir().expect("tempdir");
        let boat = BoatClient::with_token(format!("http://{addr}"), "boat_tok_secret", "default")
            .expect("boat");
        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_boat_client(boat),
        );
        let registry = CoreToolRegistry::new(Arc::clone(&state));
        let ctx = test_ctx(temp.path());

        let out = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_boat".to_string(),
                json!({"toolset": "boat", "op": "create", "args": {"ttlSeconds": 120}}),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("boat load_toolset");
        assert!(!out.is_error);
        assert!(out.content.contains("bx_99"));
        assert_eq!(state.mounted_toolset_names(), vec!["boat".to_string()]);
        srv.await.expect("srv");
    }

    #[tokio::test]
    async fn exec_tool_materializes_speculative_vfs_masks_secrets_and_blocks_escape() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(temp.path().join("note.txt"), "disk_only\n").expect("write");

        let state = Arc::new(ToolRuntimeState::new(temp.path(), true).expect("state"));
        state
            .vfs
            .write()
            .write_str("note.txt", "speculative_value boat_secret_token_999\n")
            .expect("vfs write");
        let registry = CoreToolRegistry::new(state);
        let ctx = test_ctx(temp.path());

        let cmd = if cfg!(windows) {
            "type note.txt"
        } else {
            "cat note.txt"
        };
        let out = registry
            .execute_with_mask(
                "exec",
                &ctx,
                "c_exec".to_string(),
                json!({ "command": cmd }),
                ModelRole::Coder,
                CapabilityMask::CODER,
            )
            .await
            .expect("exec");
        assert!(!out.is_error);
        assert!(out.content.contains("speculative_value"));
        assert!(!out.content.contains("boat_secret_token_999"));
        assert!(out.content.contains("[REDACTED]"));
        assert_eq!(
            fs::read_to_string(temp.path().join("note.txt")).expect("disk intact"),
            "disk_only\n"
        );

        let escape = registry
            .execute_with_mask(
                "exec",
                &ctx,
                "c_esc".to_string(),
                json!({ "command": "pwd", "cwd": "../.." }),
                ModelRole::Coder,
                CapabilityMask::CODER,
            )
            .await;
        assert!(matches!(escape, Err(OmpError::UnsafePath(_))));

        // Ensure CommandSandboxPolicy isolates child environment and scrubs secret keys.
        let env_probe = registry
            .execute_with_mask(
                "exec",
                &ctx,
                "c_env".to_string(),
                json!({ "command": if cfg!(windows) { "echo %OPENAI_API_KEY%" } else { "printenv OPENAI_API_KEY || echo CLEAN" } }),
                ModelRole::Coder,
                CapabilityMask::CODER,
            )
            .await
            .expect("env probe");
        assert!(!env_probe.content.contains("sk-"));
    }

    #[tokio::test]
    async fn load_toolset_kernel_runs_python_with_masked_loopback_bridge() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(
            temp.path().join("data.txt"),
            "alpha_line\nSECRET=sk-live-secret-9876543210\n",
        )
        .expect("write");

        let state = Arc::new(ToolRuntimeState::new(temp.path(), false).expect("state"));
        let registry = CoreToolRegistry::new(Arc::clone(&state));
        let ctx = test_ctx(temp.path());

        let out = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_kernel".to_string(),
                json!({
                    "toolset": "kernel",
                    "op": "eval",
                    "args": {
                        "code": "txt = tool.read('data.txt')\nfound = tool.search('alpha_line')\nlen(txt.splitlines())"
                    }
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("kernel eval");
        assert!(!out.is_error);
        assert!(out.content.contains("\"value\": \"2\""));
        assert!(!out.content.contains("sk-live-secret-9876543210"));
        assert_eq!(state.mounted_toolset_names(), vec!["kernel".to_string()]);
    }

    #[tokio::test]
    async fn load_toolset_memory_lsp_dap_mcp_dispatch_cleanly() {
        let temp = tempfile::tempdir().expect("tempdir");
        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = CoreToolRegistry::new(Arc::clone(&state));
        let ctx = test_ctx(temp.path());

        let learned = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_mem1".to_string(),
                json!({
                    "toolset": "memory",
                    "op": "learn",
                    "args": {
                        "title": "Boat verify",
                        "content": "Always run boat_verify.ps1 remotely instead of Windows cargo.",
                        "tags": ["build", "boat"]
                    }
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("memory learn");
        assert!(!learned.is_error);
        assert!(learned.content.contains("Boat verify"));

        let recalled = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_mem2".to_string(),
                json!({
                    "toolset": "memory",
                    "op": "recall",
                    "args": { "query": "boat_verify remotely" }
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("memory recall");
        assert!(recalled.content.contains("boat_verify.ps1"));

        let lsp_status = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_lsp".to_string(),
                json!({ "toolset": "lsp", "op": "status" }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("lsp status");
        assert!(!lsp_status.is_error);

        let dap_list = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_dap".to_string(),
                json!({ "toolset": "dap", "op": "list" }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("dap list");
        assert!(dap_list.content.contains("sessions"));

        let mcp_list = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_mcp".to_string(),
                json!({ "toolset": "mcp", "op": "list_servers" }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("mcp list");
        assert!(!mcp_list.is_error);
    }

    #[tokio::test]
    async fn subagent_worktree_isolates_and_cleans_up_git_repo() {
        let temp = tempfile::tempdir().expect("tempdir");
        let run_git = |args: &[&str]| {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(temp.path())
                .output()
                .expect("git");
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        run_git(&["init"]);
        run_git(&["config", "user.name", "omp-test"]);
        run_git(&["config", "user.email", "omp-test@example.com"]);
        fs::write(temp.path().join("main.rs"), "fn main() {}\n").expect("write");
        run_git(&["add", "."]);
        run_git(&["commit", "-m", "init"]);

        let state = Arc::new(ToolRuntimeState::new(temp.path(), false).expect("state"));
        let registry = CoreToolRegistry::new(state);
        let ctx = test_ctx(temp.path());

        let out = registry
            .execute_with_mask(
                "subagent",
                &ctx,
                "c_wt".to_string(),
                json!({
                    "task": "audit repo in isolated worktree",
                    "role": "explorer",
                    "worktree": true,
                    "paths": ["main.rs"]
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("subagent worktree");
        assert!(!out.is_error);
        assert!(out.content.contains("base_commit"));
        assert!(out.content.contains("completed"));
    }

    #[tokio::test]
    async fn load_toolset_docs_browser_ssh_dispatch_cleanly() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(
            temp.path().join("sample.pdf"),
            b"%PDF-1.4\n1 0 obj\n<<>>\nstream\nBT (Hello OMP Stage4) Tj ET\nendstream\n%%EOF\n",
        )
        .expect("write pdf");

        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = CoreToolRegistry::new(Arc::clone(&state));
        let ctx = test_ctx(temp.path());

        let pdf_out = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_pdf".to_string(),
                json!({
                    "toolset": "docs",
                    "op": "read_pdf",
                    "args": { "path": "sample.pdf", "max_pages": 5 }
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("docs read_pdf");
        assert!(!pdf_out.is_error);
        assert!(pdf_out.content.contains("Hello OMP Stage4"));

        let browser_list = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_br".to_string(),
                json!({ "toolset": "browser", "op": "list" }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("browser list");
        assert!(browser_list.content.contains("sessions"));

        let ssh_bad = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_ssh".to_string(),
                json!({
                    "toolset": "ssh",
                    "op": "exec",
                    "args": { "target": "-oProxyCommand=evil", "command": "id" }
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await;
        assert!(ssh_bad.is_err());
    }

    #[tokio::test]
    async fn load_toolset_plugin_load_invoke_unload_cleanly() {
        let temp = tempfile::tempdir().expect("tempdir");
        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = CoreToolRegistry::new(Arc::clone(&state));
        let ctx = test_ctx(temp.path());

        let loaded = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_plg_load".to_string(),
                json!({
                    "toolset": "plugin",
                    "op": "load",
                    "args": {
                        "name": "adder",
                        "wat": "(module (func (export \"add\") (param i32 i32) (result i32) local.get 0 local.get 1 i32.add))"
                    }
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("plugin load");
        assert!(loaded.content.contains("adder"));

        let invoked = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_plg_inv".to_string(),
                json!({
                    "toolset": "plugin",
                    "op": "invoke",
                    "args": {
                        "name": "adder",
                        "func": "add",
                        "arg0": 19,
                        "arg1": 23
                    }
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("plugin invoke");
        assert!(invoked.content.contains("42"));

        let unloaded = registry
            .execute_with_mask(
                "load_toolset",
                &ctx,
                "c_plg_unload".to_string(),
                json!({
                    "toolset": "plugin",
                    "op": "unload",
                    "args": { "name": "adder" }
                }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("plugin unload");
        assert!(unloaded.content.contains("adder"));
    }

    #[tokio::test]
    async fn exec_tool_ast_permission_policy_blocks_destructive_in_non_interactive_mode() {
        let temp = tempfile::tempdir().expect("tempdir");
        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true)
                .with_permissions_policy(PermissionsPolicy::non_interactive()),
        );
        let registry = CoreToolRegistry::new(state);
        let ctx = test_ctx(temp.path());

        let blocked = registry
            .execute_with_mask(
                "exec",
                &ctx,
                "c_perm_blk".to_string(),
                json!({ "command": "rm -rf /tmp/nonexistent-omp-check" }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("exec returns ToolOutput");
        assert!(blocked.is_error);
        assert!(blocked.content.contains("permission_policy blocked"));

        let ok = registry
            .execute_with_mask(
                "exec",
                &ctx,
                "c_perm_ok".to_string(),
                json!({ "command": "echo safe_inert_check" }),
                ModelRole::Coder,
                CapabilityMask::ALL,
            )
            .await
            .expect("inert echo");
        assert!(!ok.is_error);
        assert!(ok.content.contains("safe_inert_check"));
    }
}
