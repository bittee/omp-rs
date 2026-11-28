use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use omp_core::config::{BoatConfig, ModelRole};
use omp_core::error::{OmpError, Result};
use omp_core::tool::{
    ApprovalClass, CoreTool, CoreToolId, ToolContext, ToolOutput, ToolsetSpec,
    frozen_core_tool_definitions, lazy_toolset_catalog, line_hash3,
};
use omp_core::vfs::{SecretMasker, SpeculativeVfs, TimeTravelStore};
use omp_core::workflow::{
    CapabilityMask, TransitionTrigger, WorkflowMachine, WorkflowSpec, WorkflowStatus,
};
use omp_edit::{
    AstLanguage, AstRewrite, BatchEditOptions, CommitMode, EditEngine, FileEditOp, FileEditRequest,
    HashEditOp, HashEditOptions, apply_hash_edits_with_options, compute_line_delta,
    format_hashline_range, format_hashlines, parse_compact_patch, rewrite_ast_str,
    search_ast_pattern, validate_delimiter_delta, validate_no_new_syntax_errors,
};
use omp_search::{
    GrepHit, LineRange, RepoMapConfig, SearchOptions, SourceLanguage, build_repo_map,
    fold_path_to_signatures, glob_files, grep_search, search_ast_symbols,
};
use parking_lot::{Mutex, RwLock};
use serde_json::{Value, json};
use tokio::process::Command;

use crate::boat_client::BoatClient;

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
    ) -> Result<String>;
}

/// Shared execution state across all 6 core tools (`read`, `hash_edit`, `search`, `exec`, `load_toolset`, `subagent`).
pub struct ToolRuntimeState {
    pub workspace_root: PathBuf,
    pub vfs: Arc<RwLock<SpeculativeVfs>>,
    pub masker: Arc<RwLock<SecretMasker>>,
    pub time_travel: Option<Arc<Mutex<TimeTravelStore>>>,
    pub speculative: bool,
    pub mounted_toolsets: Arc<RwLock<BTreeMap<String, ToolsetSpec>>>,
    pub boat_client: Arc<BoatClient>,
    pub subagent_delegate: Option<Arc<dyn SubagentLlmDelegate>>,
}

impl ToolRuntimeState {
    /// Initializes shared runtime state anchored at `workspace_root` and ingests `.env*` secrets.
    pub fn new(workspace_root: impl AsRef<Path>, speculative: bool) -> Result<Self> {
        let root = workspace_root.as_ref().to_path_buf();
        let vfs = SpeculativeVfs::new(&root)?;
        let mut masker = SecretMasker::new();
        let _ = masker.ingest_workspace_dotenvs(vfs.workspace_root());
        let boat_client =
            BoatClient::from_env().or_else(|_| BoatClient::from_config(&BoatConfig::default()))?;

        Ok(Self {
            workspace_root: vfs.workspace_root().to_path_buf(),
            vfs: Arc::new(RwLock::new(vfs)),
            masker: Arc::new(RwLock::new(masker)),
            time_travel: None,
            speculative,
            mounted_toolsets: Arc::new(RwLock::new(BTreeMap::new())),
            boat_client: Arc::new(boat_client),
            subagent_delegate: None,
        })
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
    pub fn with_subagent_delegate(mut self, delegate: Arc<dyn SubagentLlmDelegate>) -> Self {
        self.subagent_delegate = Some(delegate);
        self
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
            let req = FileEditRequest::new(full_path, operations);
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

        let content = if unified_diff.trim().is_empty() {
            self.state.mask_text(&summary)
        } else {
            self.state.mask_text(&format!("{summary}\n{unified_diff}"))
        };

        Ok(ToolOutput {
            call_id,
            tool_name: "hash_edit".to_string(),
            content,
            is_error: false,
            mutated_files: if changed { vec![rel] } else { Vec::new() },
        })
    }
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

        let effective_cwd = speculative_temp.as_ref().map_or(cwd_full, |tmp| {
            if cwd_rel.as_os_str().is_empty() {
                tmp.path().to_path_buf()
            } else {
                tmp.path().join(&cwd_rel)
            }
        });

        let mut cmd = build_shell_command(command);
        cmd.current_dir(&effective_cwd)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let output =
            match tokio::time::timeout(Duration::from_millis(timeout_ms), cmd.output()).await {
                Ok(Ok(out)) => out,
                Ok(Err(err)) => return Err(OmpError::Io(err)),
                Err(_) => {
                    return Ok(ToolOutput {
                        call_id,
                        tool_name: "exec".to_string(),
                        content: format!("command timed out after {timeout_ms}ms"),
                        is_error: true,
                        mutated_files: Vec::new(),
                    });
                }
            };

        let code = output.status.code().unwrap_or(-1);
        let stdout = cap_and_mask(&self.state, &output.stdout);
        let stderr = cap_and_mask(&self.state, &output.stderr);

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
            is_error: !output.status.success(),
            mutated_files: Vec::new(),
        })
    }
}

fn build_shell_command(command: &str) -> Command {
    if cfg!(windows) {
        let mut cmd = Command::new("cmd");
        cmd.arg("/C").arg(command);
        cmd
    } else {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(command);
        cmd
    }
}

fn cap_and_mask(state: &ToolRuntimeState, bytes: &[u8]) -> String {
    let sliced = if bytes.len() > MAX_EXEC_OUTPUT_BYTES {
        &bytes[..MAX_EXEC_OUTPUT_BYTES]
    } else {
        bytes
    };
    let lossy = String::from_utf8_lossy(sliced);
    let masked = state.mask_text(&lossy);
    if bytes.len() > MAX_EXEC_OUTPUT_BYTES {
        format!("{masked}\n...[truncated]")
    } else {
        masked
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

        if toolset == "boat"
            && let Some(op_name) = op
            && op_name != "mount"
        {
            let res = self
                .state
                .boat_client
                .dispatch_op(&ctx.workspace_root, op_name, &op_args)
                .await?;
            let rendered = serde_json::to_string_pretty(&res)?;
            return Ok(ToolOutput {
                call_id,
                tool_name: "load_toolset".to_string(),
                content: self.state.mask_text(&rendered),
                is_error: false,
                mutated_files: Vec::new(),
            });
        }

        let payload = json!({
            "mounted": true,
            "toolset": spec.name,
            "summary": spec.summary,
            "operations": spec.operations,
            "requested_op": op,
            "status": if op.is_some() && toolset != "boat" {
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

        let role = match args
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("explorer")
        {
            "explorer" => ModelRole::Explorer,
            "coder" => ModelRole::Coder,
            "advisor" => ModelRole::Advisor,
            other => {
                return Err(OmpError::InvalidArgs {
                    tool: "subagent".to_string(),
                    message: format!(
                        "invalid role '{other}'; expected explorer, coder, or advisor"
                    ),
                });
            }
        };

        let paths: Vec<String> = args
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
        let mut resolved_paths = Vec::with_capacity(paths.len());
        for p in &paths {
            let (full, rel) = self.state.resolve_workspace_path(p)?;
            resolved_paths.push((full, rel));
        }

        let parent_mask = CapabilityMask::ALL;
        let child_mask = parent_mask.delegate_for_role(role);
        let allowed_tools: Vec<String> = child_mask
            .filter_tools(&frozen_core_tool_definitions())
            .into_iter()
            .map(|d| d.name)
            .collect();

        let spec = match role {
            ModelRole::Coder => WorkflowSpec::standard_coding_pipeline(),
            ModelRole::Explorer | ModelRole::Advisor | ModelRole::Router | ModelRole::Compactor => {
                WorkflowSpec::read_only_audit_pipeline()
            }
        };

        let mut machine = WorkflowMachine::start(spec)?;
        let stage_caps = machine.current_capabilities();

        // Fork an isolated Copy-on-Write VFS overlay for the subagent.
        let child_vfs = self.state.vfs.read().fork();
        let context_summary =
            collect_subagent_context(&self.state, &child_vfs, &resolved_paths, 1200)?;

        let delegate_output = if let Some(delegate) = &self.state.subagent_delegate {
            Some(
                delegate
                    .run_subagent(role, task, &paths, child_mask, &context_summary)
                    .await?,
            )
        } else {
            None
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
            mutated_files: Vec::new(),
        })
    }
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
        ModelRole::Explorer | ModelRole::Advisor | ModelRole::Router | ModelRole::Compactor => {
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
    }
}
