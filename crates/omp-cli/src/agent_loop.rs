use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use omp_core::config::{
    CommitAttribution, ModelEndpoint, ModelRole, TieredModelConfig, WireProtocol,
};
use omp_core::error::{OmpError, Result};
use omp_core::permissions::PermissionMode;
use omp_core::protocol::{AgentEvent, UiCommand};
use omp_core::session::{SessionStore, TurnRole};
use omp_core::skills::load_project_context_hierarchy;
use omp_core::tool::{ToolContext, ToolOutput};
use omp_core::vfs::TimeTravelStore;
use omp_core::workflow::CapabilityMask;
use omp_llm::{
    ClientConfig, PrefixLockedRequestBuilder, RoutingContext, StreamEvent, StreamOutcome,
    TailDelta, TieredRouter, TokenUsage, ToolCallRecord, TtsrWatcher, TurnPhase,
};
use omp_memory::RecallQuery;
use omp_search::{RepoMapConfig, build_repo_map};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinSet;

use crate::tools_impl::{CoreToolRegistry, SubagentLlmDelegate, ToolRuntimeState};

const DEFAULT_SYSTEM_PROMPT: &str = "You are omp-rs, a fast precision coding agent. \
Use the 6 frozen core tools (`read`, `hash_edit`, `search`, `exec`, `load_toolset`, `subagent`). \
Always read files with Hashline anchors before editing, prefer `hash_edit` over shell text rewriting, \
and mount specialized power toolsets (`boat`, `dap`, `kernel`, `browser`, `ssh`, `memory`, `docs`) lazily via `load_toolset`.";

const DEFAULT_MAX_TOKENS: u32 = 4096;
const DEFAULT_MAX_TOOL_ITERATIONS: usize = 24;
const DEFAULT_MAX_TTSR_RETRIES: usize = 3;

/// Configuration for [`AgentRuntime`].
#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub workspace_root: PathBuf,
    pub session_db_path: Option<PathBuf>,
    pub resume_session_id: Option<String>,
    pub speculative: bool,
    pub system_prompt: String,
    pub initial_repo_map: Option<String>,
    pub model_override: Option<String>,
    pub models: TieredModelConfig,
    pub max_tokens: u32,
    pub max_tool_iterations: usize,
    pub forced_role: Option<ModelRole>,
    pub enable_subagent_delegate: bool,
    pub enable_advisor_pre_finish_audit: bool,
    pub context_window_tokens: usize,
    pub auto_compact_threshold_pct: usize,
    pub commit_attribution: CommitAttribution,
}

impl AgentConfig {
    /// Builds an [`AgentConfig`] anchored at `workspace_root` with optional env overrides.
    pub fn from_env(workspace_root: impl AsRef<Path>) -> Self {
        let mut models = TieredModelConfig::default();

        // Allow standard env overrides while preserving default tiered endpoints.
        if std::env::var(&models.coder.api_key_env)
            .ok()
            .is_none_or(|v| v.trim().is_empty())
            && std::env::var("OPENAI_API_KEY").is_ok_and(|v| !v.trim().is_empty())
        {
            models.coder.api_key_env = "OPENAI_API_KEY".to_string();
            models.explorer.api_key_env = "OPENAI_API_KEY".to_string();
        }
        if let Ok(base) =
            std::env::var("OMP_BASE_URL").or_else(|_| std::env::var("OPENAI_BASE_URL"))
        {
            let trimmed = base.trim();
            if !trimmed.is_empty() {
                models.coder.base_url = trimmed.to_string();
                models.explorer.base_url = trimmed.to_string();
            }
        }
        if let Ok(base) = std::env::var("ANTHROPIC_BASE_URL") {
            let trimmed = base.trim();
            if !trimmed.is_empty() {
                models.advisor.base_url = trimmed.to_string();
            }
        }
        if let Ok(model) = std::env::var("OMP_MODEL") {
            let trimmed = model.trim();
            if !trimmed.is_empty() {
                apply_model_override(&mut models.coder, trimmed);
            }
        }

        Self {
            workspace_root: workspace_root.as_ref().to_path_buf(),
            session_db_path: None,
            resume_session_id: None,
            speculative: false,
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            initial_repo_map: None,
            model_override: None,
            models,
            max_tokens: DEFAULT_MAX_TOKENS,
            max_tool_iterations: DEFAULT_MAX_TOOL_ITERATIONS,
            forced_role: None,
            enable_subagent_delegate: true,
            enable_advisor_pre_finish_audit: true,
            context_window_tokens: 128_000,
            auto_compact_threshold_pct: 75,
            commit_attribution: CommitAttribution::from_env(),
        }
    }

    #[must_use]
    pub const fn with_commit_attribution(mut self, attribution: CommitAttribution) -> Self {
        self.commit_attribution = attribution;
        self
    }

    #[must_use]
    pub const fn with_advisor_pre_finish_audit(mut self, enabled: bool) -> Self {
        self.enable_advisor_pre_finish_audit = enabled;
        self
    }

    #[must_use]
    pub const fn with_context_window_tokens(mut self, tokens: usize) -> Self {
        self.context_window_tokens = tokens;
        self
    }

    #[must_use]
    pub const fn with_auto_compact_threshold_pct(mut self, pct: usize) -> Self {
        self.auto_compact_threshold_pct = pct;
        self
    }

    #[must_use]
    pub fn with_model_override(mut self, model: Option<String>) -> Self {
        if let Some(m) = model {
            apply_model_override(&mut self.models.coder, &m);
            self.model_override = Some(m);
        }
        self
    }

    #[must_use]
    pub fn with_session_db(mut self, path: Option<PathBuf>) -> Self {
        self.session_db_path = path;
        self
    }

    #[must_use]
    pub fn with_speculative(mut self, speculative: bool) -> Self {
        self.speculative = speculative;
        self
    }

    #[must_use]
    pub fn with_initial_repo_map(mut self, repo_map: Option<String>) -> Self {
        self.initial_repo_map = repo_map;
        self
    }
}

fn apply_model_override(endpoint: &mut ModelEndpoint, model: &str) {
    endpoint.model = model.to_string();
    let lower = model.to_ascii_lowercase();
    if lower.starts_with("claude") {
        endpoint.provider = "anthropic".to_string();
        endpoint.base_url = "https://api.anthropic.com/v1".to_string();
        endpoint.api_key_env = "ANTHROPIC_API_KEY".to_string();
        endpoint.wire = WireProtocol::AnthropicMessages;
    } else if lower.starts_with("gemini") {
        endpoint.provider = "gemini".to_string();
        endpoint.base_url = "https://generativelanguage.googleapis.com/v1beta".to_string();
        endpoint.api_key_env = "GEMINI_API_KEY".to_string();
        endpoint.wire = WireProtocol::GeminiGenerate;
    }
}

/// Per-role token breakdown captured in [`ExecutionTrace`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoleTokenUsage {
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
}

/// Per-prompt phase/intervention/cost telemetry trace attached to [`PromptTurnReport`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExecutionTrace {
    pub wall_ms: f64,
    pub ttft_ms: Option<f64>,
    pub advisor_interventions: usize,
    pub advisor_catches: usize,
    pub loop_detections: usize,
    pub compaction_count: usize,
    pub per_role_tokens: BTreeMap<String, RoleTokenUsage>,
    pub estimated_cost_usd: f64,
}

impl ExecutionTrace {
    fn record_role(&mut self, role: ModelRole, usage: &TokenUsage, ttft_ms: Option<f64>) {
        if self.ttft_ms.is_none() {
            self.ttft_ms = ttft_ms;
        }
        let key = format!("{role:?}").to_ascii_lowercase();
        let entry = self.per_role_tokens.entry(key).or_default();
        entry.input_tokens = entry.input_tokens.saturating_add(usage.input_tokens);
        entry.cached_tokens = entry.cached_tokens.saturating_add(usage.cached_tokens);
        entry.output_tokens = entry.output_tokens.saturating_add(usage.output_tokens);
    }

    fn finalize_cost(&mut self) {
        let mut usd = 0.0f64;
        for (role, counts) in &self.per_role_tokens {
            let (in_per_m, cached_per_m, out_per_m) = match role.as_str() {
                "explorer" | "fast" => (0.15, 0.015, 0.60),
                "advisor" => (3.00, 0.30, 15.00),
                _ => (2.00, 0.20, 8.00),
            };
            let uncached_in = counts.input_tokens.saturating_sub(counts.cached_tokens) as f64;
            usd += (uncached_in * in_per_m
                + (counts.cached_tokens as f64) * cached_per_m
                + (counts.output_tokens as f64) * out_per_m)
                / 1_000_000.0;
        }
        self.estimated_cost_usd = usd;
    }
}

/// Summary telemetry produced by running a prompt turn to completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptTurnReport {
    pub session_id: String,
    pub prefix_blake3: String,
    pub turns_executed: usize,
    pub final_text: String,
    pub stop_reason: String,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
    pub kv_cache_hit_pct: f64,
    pub stream_ahead_dispatched: usize,
    pub stream_ahead_overlap_ms: f64,
    pub ttsr_aborts: usize,
    pub mutated_files: Vec<PathBuf>,
    pub trace: ExecutionTrace,
}

/// Sink abstraction for emitting [`AgentEvent`]s into TUI, NDJSON, ACP, or test collectors.
pub trait EventSink: Send + Sync {
    fn emit(&self, event: AgentEvent);
}

/// Crossbeam-backed sink used by `omp-tui`.
pub struct CrossbeamEventSink {
    pub tx: crossbeam_channel::Sender<AgentEvent>,
}

impl EventSink for CrossbeamEventSink {
    fn emit(&self, event: AgentEvent) {
        let _ = self.tx.send(event);
    }
}

/// Tokio MPSC-backed sink used by JSON/RPC/ACP/text streams.
pub struct TokioEventSink {
    pub tx: mpsc::UnboundedSender<AgentEvent>,
}

impl EventSink for TokioEventSink {
    fn emit(&self, event: AgentEvent) {
        let _ = self.tx.send(event);
    }
}

struct DispatchedReadResult {
    call_id: String,
    tool_name: String,
    dispatched_at: Instant,
    elapsed_ms: f64,
    output: Result<ToolOutput>,
}

struct TurnCheckpoint {
    previous_node_id: Option<String>,
    builder_turn_len: usize,
}

/// Stream-ahead agent loop integrating `omp-llm`, `CoreToolRegistry`, `SessionStore`, and `TimeTravelStore`.
pub struct AgentRuntime {
    config: AgentConfig,
    tools: Arc<CoreToolRegistry>,
    session_store: SessionStore,
    session_id: String,
    time_travel: Option<Arc<Mutex<TimeTravelStore>>>,
    prefix_builder: PrefixLockedRequestBuilder,
    baseline_prefix_blake3: String,
    router: TieredRouter,
    ttsr: TtsrWatcher,
    checkpoints: Vec<TurnCheckpoint>,
    turn_counter: usize,
    consecutive_failures: usize,
    last_emitted_role: Option<ModelRole>,
    compaction_checkpoint: Option<String>,
    abort_flag: Arc<AtomicBool>,
    abort_notify: Arc<Notify>,
}

struct NoopEventSink;

impl EventSink for NoopEventSink {
    fn emit(&self, _event: AgentEvent) {}
}

struct RuntimeSubagentDelegate {
    workspace_root: PathBuf,
    models: TieredModelConfig,
    clients: HashMap<ModelRole, ClientConfig>,
    max_tokens: u32,
}

#[async_trait::async_trait]
impl SubagentLlmDelegate for RuntimeSubagentDelegate {
    async fn run_subagent(
        &self,
        role: ModelRole,
        task: &str,
        paths: &[String],
        allowed_capabilities: CapabilityMask,
        context_summary: &str,
        worktree_path: Option<&Path>,
    ) -> Result<String> {
        let effective_root = worktree_path.unwrap_or(&self.workspace_root);
        let child_state =
            Arc::new(ToolRuntimeState::new(effective_root, false)?.with_ephemeral(true));
        let child_registry = Arc::new(CoreToolRegistry::new(child_state));

        let mut cfg = AgentConfig::from_env(effective_root).with_session_db(None);
        cfg.models = self.models.clone();
        cfg.forced_role = Some(role);
        cfg.enable_subagent_delegate = false;
        cfg.enable_advisor_pre_finish_audit = false;
        cfg.max_tool_iterations = 8;
        cfg.max_tokens = self.max_tokens;
        cfg.system_prompt = format!(
            "You are an isolated omp-rs {role:?} subagent with capabilities {:?}. \
             Focus strictly on the assigned task and return a concise, verified result.",
            allowed_capabilities.capabilities()
        );

        let router = if let (Some(coder), Some(explorer), Some(advisor)) = (
            self.clients.get(&ModelRole::Coder),
            self.clients.get(&ModelRole::Explorer),
            self.clients.get(&ModelRole::Advisor),
        ) {
            TieredRouter::with_client_configs(coder.clone(), explorer.clone(), advisor.clone())?
        } else {
            TieredRouter::from_config(&cfg.models)?
        };

        let mut child = AgentRuntime::new(cfg, child_registry, router)?;
        let scoped_prompt = if paths.is_empty() && context_summary.is_empty() {
            task.to_string()
        } else {
            format!(
                "Task: {task}\nTarget paths: {}\n\nContext:\n{context_summary}",
                paths.join(", ")
            )
        };
        let report = child.run_prompt(&scoped_prompt, &NoopEventSink).await?;
        Ok(report.final_text)
    }
}

impl AgentRuntime {
    /// Creates a new [`AgentRuntime`] with frozen static repo map + KV-cache prefix lock.
    pub fn new(
        config: AgentConfig,
        tools: Arc<CoreToolRegistry>,
        router: TieredRouter,
    ) -> Result<Self> {
        let static_repo_map = if let Some(precomputed) = &config.initial_repo_map {
            precomputed.clone()
        } else {
            let map_cfg = RepoMapConfig::new(&config.workspace_root, 1500);
            build_repo_map(&map_cfg).map_or_default(|m| m.rendered)
        };

        let prefix_builder =
            PrefixLockedRequestBuilder::new(&config.system_prompt, static_repo_map);
        let baseline_prefix_blake3 = prefix_builder.prefix_blake3().to_string();

        let session_store = match &config.session_db_path {
            Some(path) => {
                if let Some(parent) = path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                SessionStore::open(path)?
            }
            None => SessionStore::open_in_memory()?,
        };

        let session_id = match &config.resume_session_id {
            Some(existing) => existing.clone(),
            None => session_store.create_session(&baseline_prefix_blake3)?,
        };

        let mut runtime = Self {
            time_travel: tools.state().time_travel.clone(),
            config,
            tools,
            session_store,
            session_id,
            prefix_builder,
            baseline_prefix_blake3,
            router,
            ttsr: TtsrWatcher::with_default_coding_rules()?,
            checkpoints: Vec::new(),
            turn_counter: 0,
            consecutive_failures: 0,
            last_emitted_role: None,
            compaction_checkpoint: None,
            abort_flag: Arc::new(AtomicBool::new(false)),
            abort_notify: Arc::new(Notify::new()),
        };

        if runtime.config.enable_subagent_delegate
            && runtime.tools.state().get_subagent_delegate().is_none()
        {
            let mut clients = HashMap::new();
            for role in [ModelRole::Coder, ModelRole::Explorer, ModelRole::Advisor] {
                if let Some(cfg) = runtime.router.client_config(role) {
                    clients.insert(role, cfg.clone());
                }
            }
            runtime
                .tools
                .state()
                .set_subagent_delegate(Arc::new(RuntimeSubagentDelegate {
                    workspace_root: runtime.config.workspace_root.clone(),
                    models: runtime.config.models.clone(),
                    clients,
                    max_tokens: runtime.config.max_tokens,
                }));
        }

        if runtime.config.resume_session_id.is_some() {
            let lineage = runtime.session_store.active_lineage(&runtime.session_id)?;
            runtime.prefix_builder.sync_from_lineage(&lineage)?;
        }

        Ok(runtime)
    }

    /// Creates an [`AgentRuntime`] using default `TieredRouter::from_config(&config.models)`.
    pub fn with_default_router(config: AgentConfig, tools: Arc<CoreToolRegistry>) -> Result<Self> {
        let router = TieredRouter::from_config(&config.models)?;
        Self::new(config, tools, router)
    }

    /// Helper for building a [`TieredRouter`] where all 3 tiers point at explicit `ClientConfig`s.
    pub fn router_from_single_client(client: ClientConfig) -> Result<TieredRouter> {
        TieredRouter::with_client_configs(client.clone(), client.clone(), client)
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    pub fn prefix_blake3(&self) -> &str {
        &self.baseline_prefix_blake3
    }

    pub fn abort_handle(&self) -> Arc<Notify> {
        Arc::clone(&self.abort_notify)
    }

    pub fn request_abort(&self) {
        self.abort_flag.store(true, Ordering::Release);
        self.abort_notify.notify_waiters();
    }

    pub fn session_store(&self) -> &SessionStore {
        &self.session_store
    }

    pub fn prefix_builder(&self) -> &PrefixLockedRequestBuilder {
        &self.prefix_builder
    }

    /// Rewinds both `SessionStore` and `PrefixLockedRequestBuilder` (plus `TimeTravelStore` if set)
    /// to the checkpoint prior to the last user prompt.
    pub fn rewind_last_turn(&mut self) -> Result<bool> {
        let Some(cp) = self.checkpoints.pop() else {
            return Ok(false);
        };
        if let Some(node_id) = &cp.previous_node_id {
            self.session_store.rewind_to(&self.session_id, node_id)?;
            if let Some(tt) = &self.time_travel {
                let _ = tt.lock().rewind_to_session_node(node_id);
            }
        }
        self.prefix_builder = self.prefix_builder.fork_at(cp.builder_turn_len)?;
        self.prefix_builder.assert_prefix_invariant()?;
        Ok(true)
    }

    /// Executes a user prompt through the multi-turn stream-ahead agent loop until final text answer.
    #[allow(clippy::too_many_lines)]
    pub async fn run_prompt(
        &mut self,
        user_prompt: &str,
        sink: &dyn EventSink,
    ) -> Result<PromptTurnReport> {
        self.abort_flag.store(false, Ordering::Release);
        self.ttsr.reset_all();
        self.sync_mounted_toolsets_into_builder()?;

        let prev_head = self
            .session_store
            .active_lineage(&self.session_id)?
            .last()
            .map(|n| n.id.clone());
        let builder_len_before = self.prefix_builder.turns().len();
        self.checkpoints.push(TurnCheckpoint {
            previous_node_id: prev_head,
            builder_turn_len: builder_len_before,
        });

        let masked_prompt = self.tools.state().mask_text(user_prompt);
        let user_node = self.session_store.append_node(
            &self.session_id,
            TurnRole::User,
            &masked_prompt,
            None,
        )?;
        self.prefix_builder.append_user(masked_prompt)?;

        if let Some(tt) = &self.time_travel {
            let vfs = self.tools.state().vfs.read();
            let _ = tt
                .lock()
                .capture_vfs(&vfs, "before_turn", Some(&user_node.id));
        }

        let prompt_started_at = Instant::now();
        let mut tail_delta = TailDelta::new();
        populate_initial_tail_delta(
            &self.config.workspace_root,
            &self.tools,
            user_prompt,
            &mut tail_delta,
            sink,
        );
        let mut total_input_tokens = 0u64;
        let mut total_cached_tokens = 0u64;
        let mut total_output_tokens = 0u64;
        let mut stream_ahead_dispatched = 0usize;
        let mut stream_ahead_overlap_ms = 0.0f64;
        let mut ttsr_aborts = 0usize;
        let mut mutated_files_all = BTreeSet::new();
        let mut turns_executed = 0usize;
        let mut advisor_fix_rounds = 0usize;
        let mut stall_guard = LoopStallGuard::default();
        let mut force_advisor_next_turn = false;
        let mut active_compaction_checkpoint: Option<String> = self.compaction_checkpoint.clone();
        let mut trace = ExecutionTrace::default();
        let mut final_text = String::new();
        let mut final_stop_reason = "stop".to_string();

        let tool_ctx = ToolContext {
            workspace_root: self.config.workspace_root.clone(),
            session_id: self.session_id.clone(),
        };

        for _iteration in 0..self.config.max_tool_iterations {
            if self.abort_flag.load(Ordering::Acquire) {
                sink.emit(AgentEvent::TurnFinished {
                    stop_reason: "aborted".to_string(),
                });
                final_stop_reason = "aborted".to_string();
                break;
            }

            self.turn_counter += 1;
            turns_executed += 1;
            self.sync_mounted_toolsets_into_builder()?;
            if let Some(cp) = &active_compaction_checkpoint {
                tail_delta.set_compaction_checkpoint(Some(cp.clone()));
            }
            if let Some(new_cp) = self
                .maybe_auto_compact(
                    &mut tail_delta,
                    &mut total_input_tokens,
                    &mut total_cached_tokens,
                    &mut total_output_tokens,
                    sink,
                )
                .await?
            {
                trace.compaction_count += 1;
                active_compaction_checkpoint = Some(new_cp);
            }
            self.prefix_builder.assert_prefix_invariant()?;

            let locked_req = self.prefix_builder.build(&tail_delta)?;
            locked_req.assert_prefix_matches(&self.baseline_prefix_blake3)?;

            let forced_override = if force_advisor_next_turn {
                force_advisor_next_turn = false;
                self.config.forced_role.or(Some(ModelRole::Advisor))
            } else {
                self.config.forced_role
            };
            let routing_ctx = RoutingContext {
                phase: Some(
                    if forced_override == Some(ModelRole::Advisor) && self.consecutive_failures > 0
                    {
                        TurnPhase::RecoveryAfterFailure
                    } else {
                        TurnPhase::Implementation
                    },
                ),
                consecutive_failures: self.consecutive_failures,
                forced_role: forced_override,
                ..RoutingContext::default()
            };
            let selected_decision = self.router.select_role(&routing_ctx);
            let active_role = selected_decision.role;
            let active_mask = if active_role == ModelRole::Coder {
                CapabilityMask::ALL
            } else {
                CapabilityMask::for_role(active_role)
            };

            if self.last_emitted_role != Some(active_role) {
                self.last_emitted_role = Some(active_role);
                sink.emit(AgentEvent::RoleChanged { role: active_role });
            }

            sink.emit(AgentEvent::TurnStarted {
                turn_index: self.turn_counter,
                model: selected_decision.endpoint.model.clone(),
            });

            let (stream_tx, mut stream_rx) = mpsc::channel::<StreamEvent>(128);
            let mut read_join_set: JoinSet<DispatchedReadResult> = JoinSet::new();
            let mut early_dispatched_ids = BTreeSet::new();
            let mut preflighted_ids = BTreeSet::new();
            let mut earliest_dispatch: Option<Instant> = None;

            let router_ref = &mut self.router;
            let ttsr_ref = &mut self.ttsr;
            let abort_notify = Arc::clone(&self.abort_notify);
            let max_tokens = self.config.max_tokens;
            let tools_ref = Arc::clone(&self.tools);
            let ctx_ref = &tool_ctx;

            let stream_fut = async {
                tokio::select! {
                    biased;
                    () = abort_notify.notified() => {
                        Err(OmpError::Session("stream aborted by user".to_string()))
                    }
                    res = async {
                        let tx = stream_tx;
                        router_ref
                            .stream_turn(&routing_ctx, &locked_req, max_tokens, Some(ttsr_ref), Some(&tx))
                            .await
                    } => res
                }
            };

            let consumer_fut = async {
                while let Some(ev) = stream_rx.recv().await {
                    match ev {
                        StreamEvent::TextDelta { text } => {
                            sink.emit(AgentEvent::TextDelta { text });
                        }
                        StreamEvent::ToolCallStarted { call_id, name, .. } => {
                            if tools_ref.is_read_only(&name) {
                                sink.emit(AgentEvent::ToolPreflightStarted {
                                    call_id,
                                    tool_name: name,
                                });
                            }
                        }
                        StreamEvent::ToolCallDelta {
                            call_id,
                            name,
                            accumulated_arguments,
                            ..
                        } => {
                            if tools_ref.is_read_only(&name) && preflighted_ids.insert(call_id) {
                                tools_ref
                                    .preflight(&name, ctx_ref, &accumulated_arguments)
                                    .await;
                            }
                        }
                        StreamEvent::ToolCallReady(ready) => {
                            if tools_ref.is_read_only(&ready.name)
                                && early_dispatched_ids.insert(ready.call_id.clone())
                            {
                                let dispatched_at = Instant::now();
                                if earliest_dispatch.is_none() {
                                    earliest_dispatch = Some(dispatched_at);
                                }
                                let tools_clone = Arc::clone(&tools_ref);
                                let ctx_clone = ctx_ref.clone();
                                let call_id = ready.call_id.clone();
                                let tool_name = ready.name.clone();
                                let args = ready.arguments.clone();
                                read_join_set.spawn(async move {
                                    let t0 = Instant::now();
                                    let output = tools_clone
                                        .execute_with_mask(
                                            &tool_name,
                                            &ctx_clone,
                                            call_id.clone(),
                                            args,
                                            active_role,
                                            active_mask,
                                        )
                                        .await;
                                    DispatchedReadResult {
                                        call_id,
                                        tool_name,
                                        dispatched_at,
                                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        output,
                                    }
                                });
                            }
                        }
                        StreamEvent::ThinkingDelta { .. }
                        | StreamEvent::Usage(_)
                        | StreamEvent::Done { .. }
                        | StreamEvent::Error { .. } => {}
                    }
                }
            };

            let (stream_result, ()) = tokio::join!(stream_fut, consumer_fut);
            let stream_ended_at = Instant::now();

            let (_decision, outcome) = match stream_result {
                Ok(pair) => pair,
                Err(err) => {
                    read_join_set.abort_all();
                    while read_join_set.join_next().await.is_some() {}
                    sink.emit(AgentEvent::Error {
                        message: err.to_string(),
                    });
                    return Err(err);
                }
            };

            match outcome {
                StreamOutcome::TtsrAborted { trigger, .. } => {
                    read_join_set.abort_all();
                    while read_join_set.join_next().await.is_some() {}
                    ttsr_aborts += 1;
                    TtsrWatcher::reinject_into_tail(&mut tail_delta, &trigger);
                    self.ttsr.reset_stream_buffers();
                    if ttsr_aborts > DEFAULT_MAX_TTSR_RETRIES {
                        let msg = format!(
                            "TTSR aborted {ttsr_aborts} times on rule '{}'",
                            trigger.rule_id
                        );
                        sink.emit(AgentEvent::Error {
                            message: msg.clone(),
                        });
                        return Err(OmpError::Provider {
                            provider: "ttsr".to_string(),
                            message: msg,
                        });
                    }
                }
                StreamOutcome::Completed {
                    text,
                    tool_calls,
                    usage,
                    stop_reason,
                    ttft_ms,
                    ..
                } => {
                    // Reset ephemeral tail delta for next turn while keeping skills/context index.
                    let prev_diagnostics = std::mem::take(&mut tail_delta.diagnostics);
                    tail_delta = TailDelta::new();
                    refresh_tail_delta(&self.config.workspace_root, &self.tools, &mut tail_delta);
                    trace.record_role(active_role, &usage, ttft_ms);
                    record_usage_metrics(
                        sink,
                        &usage,
                        &mut total_input_tokens,
                        &mut total_cached_tokens,
                        &mut total_output_tokens,
                    );

                    // Collect early stream-ahead read-only tool outputs.
                    let mut early_outputs: HashMap<String, ToolOutput> = HashMap::new();
                    let mut turn_had_error = false;

                    while let Some(joined) = read_join_set.join_next().await {
                        match joined {
                            Ok(res) => {
                                stream_ahead_dispatched += 1;
                                let finished_at = Instant::now();
                                let overlap = stream_ended_at
                                    .min(finished_at)
                                    .saturating_duration_since(res.dispatched_at)
                                    .as_secs_f64()
                                    * 1000.0;
                                stream_ahead_overlap_ms += overlap;

                                let out = normalize_tool_result(
                                    &res.call_id,
                                    &res.tool_name,
                                    res.output,
                                    self.tools.state(),
                                );
                                if out.is_error {
                                    turn_had_error = true;
                                }
                                sink.emit(AgentEvent::ToolCompleted {
                                    call_id: res.call_id.clone(),
                                    tool_name: res.tool_name,
                                    elapsed_ms: res.elapsed_ms,
                                    is_error: out.is_error,
                                });
                                early_outputs.insert(res.call_id, out);
                            }
                            Err(join_err) => {
                                turn_had_error = true;
                                sink.emit(AgentEvent::Error {
                                    message: format!("read-only tool task failed: {join_err}"),
                                });
                            }
                        }
                    }

                    // Persist assistant turn + tool calls into SessionStore and PrefixLockedRequestBuilder.
                    let records: Vec<ToolCallRecord> = tool_calls
                        .iter()
                        .map(|tc| ToolCallRecord {
                            id: tc.call_id.clone(),
                            name: tc.name.clone(),
                            arguments_json: tc.arguments_raw.clone(),
                        })
                        .collect();
                    let masked_text = self.tools.state().mask_text(&text);
                    let calls_json = if records.is_empty() {
                        None
                    } else {
                        Some(serde_json::to_string(&records)?)
                    };
                    self.session_store.append_node(
                        &self.session_id,
                        TurnRole::Assistant,
                        &masked_text,
                        calls_json.as_deref(),
                    )?;
                    self.prefix_builder
                        .append_assistant(masked_text.clone(), records)?;

                    if tool_calls.is_empty() {
                        if self.config.enable_advisor_pre_finish_audit
                            && !mutated_files_all.is_empty()
                        {
                            let mutated_list: Vec<PathBuf> =
                                mutated_files_all.iter().cloned().collect();
                            let audit_outcome = self
                                .run_advisor_pre_finish_audit(
                                    user_prompt,
                                    &mutated_list,
                                    &prev_diagnostics,
                                    sink,
                                )
                                .await;
                            if let Ok((passed, summary, usage)) = audit_outcome {
                                trace.advisor_interventions += 1;
                                if !passed {
                                    trace.advisor_catches += 1;
                                }
                                trace.record_role(ModelRole::Advisor, &usage, None);
                                record_usage_metrics(
                                    sink,
                                    &usage,
                                    &mut total_input_tokens,
                                    &mut total_cached_tokens,
                                    &mut total_output_tokens,
                                );
                                sink.emit(AgentEvent::AdvisorVerdict {
                                    passed,
                                    summary: summary.clone(),
                                });
                                if !passed && advisor_fix_rounds < 1 {
                                    advisor_fix_rounds += 1;
                                    let fix_prompt = format!(
                                        "Advisor pre-finish audit reported BLOCKING_ISSUES. Fix only these issues accurately in one pass:\n{summary}"
                                    );
                                    tail_delta.push_note(summary);
                                    self.session_store.append_node(
                                        &self.session_id,
                                        TurnRole::User,
                                        &fix_prompt,
                                        None,
                                    )?;
                                    self.prefix_builder.append_user(fix_prompt)?;
                                    continue;
                                }
                            }
                        }
                        final_text = masked_text;
                        final_stop_reason.clone_from(&stop_reason);
                        sink.emit(AgentEvent::TurnFinished { stop_reason });
                        break;
                    }

                    // Execute any remaining (mutating or non-early) tool calls in deterministic order.
                    let mut ordered_outputs = Vec::with_capacity(tool_calls.len());
                    let mut turn_mutated_files = Vec::new();
                    for tc in &tool_calls {
                        if let Some(already) = early_outputs.remove(&tc.call_id) {
                            ordered_outputs.push(already);
                            continue;
                        }
                        let t0 = Instant::now();
                        let res = self
                            .tools
                            .execute_with_mask(
                                &tc.name,
                                &tool_ctx,
                                tc.call_id.clone(),
                                tc.arguments.clone(),
                                active_role,
                                active_mask,
                            )
                            .await;
                        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let out =
                            normalize_tool_result(&tc.call_id, &tc.name, res, self.tools.state());
                        if out.is_error {
                            turn_had_error = true;
                        }
                        for path in &out.mutated_files {
                            mutated_files_all.insert(path.clone());
                            turn_mutated_files.push(path.clone());
                        }
                        sink.emit(AgentEvent::ToolCompleted {
                            call_id: out.call_id.clone(),
                            tool_name: out.tool_name.clone(),
                            elapsed_ms,
                            is_error: out.is_error,
                        });
                        ordered_outputs.push(out);
                    }

                    // Collect non-hash_edit LSP deltas (hash_edit already captures pre/post delta directly).
                    {
                        let pending: Vec<String> = self
                            .tools
                            .state()
                            .pending_lsp_deltas
                            .lock()
                            .drain(..)
                            .collect();
                        for diag in pending {
                            tail_delta.push_diagnostic(diag);
                        }
                    }
                    let extra_mutated: Vec<PathBuf> = ordered_outputs
                        .iter()
                        .filter(|o| o.tool_name != "hash_edit")
                        .flat_map(|o| o.mutated_files.iter().cloned())
                        .collect();
                    if !extra_mutated.is_empty() && !self.config.speculative {
                        let daemon_summary = if let Some(daemon) = &self.tools.state().daemon {
                            daemon
                                .batch_diagnostics(extra_mutated.clone())
                                .await
                                .ok()
                                .map(|(_items, summary)| summary)
                        } else {
                            None
                        };
                        let diag_delta = if let Some(summary) = daemon_summary {
                            summary
                        } else {
                            let abs_paths: Vec<PathBuf> = extra_mutated
                                .iter()
                                .map(|rel| self.config.workspace_root.join(rel))
                                .collect();
                            self.tools
                                .state()
                                .lsp
                                .check_paths(&self.config.workspace_root, &abs_paths)
                                .await
                                .format_for_llm()
                        };
                        if !diag_delta.trim().is_empty() {
                            tail_delta.push_diagnostic(self.tools.state().mask_text(&diag_delta));
                        }
                    }

                    if turn_had_error {
                        self.consecutive_failures += 1;
                    } else {
                        self.consecutive_failures = 0;
                        stall_guard.clear();
                    }

                    let call_args: HashMap<&str, &serde_json::Value> = tool_calls
                        .iter()
                        .map(|tc| (tc.call_id.as_str(), &tc.arguments))
                        .collect();
                    let loops_added = apply_loop_stall_guard(
                        &mut stall_guard,
                        &ordered_outputs,
                        &call_args,
                        &mut tail_delta,
                        &mut force_advisor_next_turn,
                        sink,
                    );
                    trace.loop_detections += loops_added;

                    for out in ordered_outputs {
                        let masked_out = self.tools.state().mask_text(&out.content);
                        self.session_store.append_node(
                            &self.session_id,
                            TurnRole::ToolResult,
                            &masked_out,
                            None,
                        )?;
                        self.prefix_builder.append_tool_result(
                            out.call_id,
                            out.tool_name,
                            masked_out,
                        )?;
                    }

                    self.sync_mounted_toolsets_into_builder()?;
                    if let Some(tt) = &self.time_travel
                        && !mutated_files_all.is_empty()
                    {
                        let head = self
                            .session_store
                            .active_lineage(&self.session_id)?
                            .last()
                            .map(|n| n.id.clone());
                        let vfs = self.tools.state().vfs.read();
                        let _ = tt.lock().capture_vfs(&vfs, "after_tools", head.as_deref());
                    }
                }
            }
        }

        let kv_cache_hit_pct = if total_input_tokens == 0 {
            0.0
        } else {
            (total_cached_tokens as f64 / total_input_tokens as f64) * 100.0
        };
        trace.wall_ms = prompt_started_at.elapsed().as_secs_f64() * 1000.0;
        trace.finalize_cost();

        Ok(PromptTurnReport {
            session_id: self.session_id.clone(),
            prefix_blake3: self.baseline_prefix_blake3.clone(),
            turns_executed,
            final_text,
            stop_reason: final_stop_reason,
            total_input_tokens,
            total_cached_tokens,
            total_output_tokens,
            kv_cache_hit_pct,
            stream_ahead_dispatched,
            stream_ahead_overlap_ms,
            ttsr_aborts,
            mutated_files: mutated_files_all.into_iter().collect(),
            trace,
        })
    }

    /// Forks the active `SQLite` session branch while preserving the byte-immutable KV prefix.
    pub fn fork_current_session(&mut self, label: Option<&str>) -> Result<String> {
        let head = self
            .session_store
            .active_lineage(&self.session_id)?
            .last()
            .map(|n| n.id.clone());
        let new_sid = self
            .session_store
            .fork_from(&self.session_id, head.as_deref())?;
        let turns = self.prefix_builder.turns().len();
        self.prefix_builder = self.prefix_builder.fork_at(turns)?;
        self.prefix_builder.assert_prefix_invariant()?;
        self.session_id.clone_from(&new_sid);
        self.checkpoints.clear();
        let _ = label;
        Ok(new_sid)
    }

    /// Starts a fresh session sharing the locked baseline prefix.
    pub fn new_fresh_session(&mut self) -> Result<String> {
        let new_sid = self
            .session_store
            .create_session(&self.baseline_prefix_blake3)?;
        self.prefix_builder = self.prefix_builder.fork_at(0)?;
        self.prefix_builder.assert_prefix_invariant()?;
        self.session_id.clone_from(&new_sid);
        self.checkpoints.clear();
        self.turn_counter = 0;
        self.consecutive_failures = 0;
        self.last_emitted_role = None;
        self.compaction_checkpoint = None;
        Ok(new_sid)
    }

    /// Flushes staged `CoW` `SpeculativeVfs` mutations to disk and runs write-gated batch LSP checks.
    pub async fn commit_speculative_vfs(&self) -> Result<serde_json::Value> {
        let report = self.tools.state().commit_vfs()?;
        let mut committed = Vec::new();
        committed.extend(report.written.iter().cloned());
        committed.extend(report.deleted.iter().cloned());
        let diag = if committed.is_empty() {
            String::new()
        } else if let Some(daemon) = &self.tools.state().daemon {
            daemon
                .batch_diagnostics(committed.clone())
                .await
                .ok()
                .map_or_default(|(_items, s)| s)
        } else {
            let abs: Vec<PathBuf> = committed
                .iter()
                .map(|rel| self.config.workspace_root.join(rel))
                .collect();
            self.tools
                .state()
                .lsp
                .check_paths(&self.config.workspace_root, &abs)
                .await
                .format_for_llm()
        };
        Ok(serde_json::json!({
            "written": report.written,
            "deleted": report.deleted,
            "diagnostics": diag
        }))
    }

    /// Discards all uncommitted `SpeculativeVfs` edits and returns their relative paths.
    pub fn discard_speculative_vfs(&self) -> Vec<PathBuf> {
        let mut vfs = self.tools.state().vfs.write();
        let dirty = vfs.dirty_paths();
        vfs.discard();
        dirty
    }

    /// Queries the session's hybrid `MemoryStore` and returns top matching hits.
    pub fn recall_memory_text(&self, query: &str) -> Result<Vec<omp_memory::RecallHit>> {
        let store = self.tools.state().memory_store()?;
        store
            .recall(RecallQuery::new(query).with_limit(5))
            .map_err(|e| OmpError::Session(e.to_string()))
    }

    /// Formats a concise runtime status summary for `/status`.
    pub fn status_summary(&self) -> String {
        let dirty_count = self.tools.state().vfs.read().dirty_paths().len();
        let mounted = self.tools.state().mounted_toolset_names();
        format!(
            "session={} turns={} prefix={} vfs_dirty={} mounted_toolsets={:?}",
            self.session_id,
            self.turn_counter,
            &self.baseline_prefix_blake3[..12],
            dirty_count,
            mounted
        )
    }

    /// Interactive event loop handling [`UiCommand`]s from TUI or RPC bridges.
    pub async fn run_command_loop(
        &mut self,
        cmd_rx: crossbeam_channel::Receiver<UiCommand>,
        sink: &dyn EventSink,
    ) -> Result<()> {
        loop {
            let cmd = tokio::task::spawn_blocking({
                let rx = cmd_rx.clone();
                move || rx.recv()
            })
            .await
            .map_err(|e| OmpError::Session(format!("command recv join error: {e}")))?;

            let Ok(ui_cmd) = cmd else {
                break;
            };
            if !self.execute_ui_command(ui_cmd, sink).await? {
                break;
            }
        }
        Ok(())
    }

    /// Executes a single [`UiCommand`] and returns `Ok(false)` when the runtime should exit.
    pub async fn execute_ui_command(
        &mut self,
        cmd: UiCommand,
        sink: &dyn EventSink,
    ) -> Result<bool> {
        match cmd {
            UiCommand::SubmitPrompt { text } => {
                if let Err(err) = self.run_prompt(&text, sink).await {
                    sink.emit(AgentEvent::Error {
                        message: err.to_string(),
                    });
                }
            }
            UiCommand::RewindLastTurn => match self.rewind_last_turn() {
                Ok(rewound) => sink.emit(AgentEvent::SystemNotice {
                    message: if rewound {
                        "Rewound to previous turn checkpoint.".to_string()
                    } else {
                        "Nothing to rewind.".to_string()
                    },
                }),
                Err(err) => sink.emit(AgentEvent::Error {
                    message: err.to_string(),
                }),
            },
            UiCommand::ForkSession { label } => match self.fork_current_session(label.as_deref()) {
                Ok(new_sid) => {
                    let tag = label.as_deref().unwrap_or("branch");
                    sink.emit(AgentEvent::SystemNotice {
                        message: format!("Forked session ({tag}) -> {new_sid}"),
                    });
                }
                Err(err) => sink.emit(AgentEvent::Error {
                    message: err.to_string(),
                }),
            },
            UiCommand::NewSession => match self.new_fresh_session() {
                Ok(new_sid) => sink.emit(AgentEvent::SystemNotice {
                    message: format!("Started fresh session: {new_sid}"),
                }),
                Err(err) => sink.emit(AgentEvent::Error {
                    message: err.to_string(),
                }),
            },
            UiCommand::CommitVfs => match self.commit_speculative_vfs().await {
                Ok(rep) => sink.emit(AgentEvent::SystemNotice {
                    message: format!("Committed VFS: {rep}"),
                }),
                Err(err) => sink.emit(AgentEvent::Error {
                    message: err.to_string(),
                }),
            },
            UiCommand::DiscardVfs => {
                let paths = self.discard_speculative_vfs();
                sink.emit(AgentEvent::SystemNotice {
                    message: format!("Discarded {} staged file(s).", paths.len()),
                });
            }
            UiCommand::ShowStatus => {
                sink.emit(AgentEvent::SystemNotice {
                    message: self.status_summary(),
                });
            }
            UiCommand::RecallMemory { query } => self.handle_recall_memory_command(&query, sink),
            UiCommand::SetModel { model } => self.handle_set_model_command(model.as_deref(), sink),
            UiCommand::SetRole { role } => self.handle_set_role_command(role.as_deref(), sink),
            UiCommand::ManageSkills { action, name } => {
                self.handle_manage_skills_command(&action, name.as_deref(), sink);
            }
            UiCommand::CompactContext => self.handle_compact_command(sink),
            UiCommand::InitProjectGuide { force } => {
                match crate::modes::execute_init_command(
                    &self.config.workspace_root,
                    "AGENTS.md",
                    force,
                ) {
                    Ok(path) => sink.emit(AgentEvent::SystemNotice {
                        message: format!("Generated project context guide: {}", path.display()),
                    }),
                    Err(err) => sink.emit(AgentEvent::SystemNotice {
                        message: err.to_string(),
                    }),
                }
            }
            UiCommand::ToggleAudit { enabled } => {
                let next = enabled.unwrap_or(!self.config.enable_advisor_pre_finish_audit);
                self.config.enable_advisor_pre_finish_audit = next;
                sink.emit(AgentEvent::SystemNotice {
                    message: format!(
                        "Advisor pre-finish audit: {}",
                        if next { "ON" } else { "OFF" }
                    ),
                });
            }
            UiCommand::SetPermissions { mode } => {
                self.handle_permissions_command(mode.as_deref(), sink);
            }
            UiCommand::AbortStream => self.request_abort(),
            UiCommand::Quit => return Ok(false),
        }
        Ok(true)
    }

    fn handle_recall_memory_command(&self, query: &str, sink: &dyn EventSink) {
        match self.recall_memory_text(query) {
            Ok(hits) => {
                let summary = if hits.is_empty() {
                    format!("No memory hits for '{query}'.")
                } else {
                    hits.iter()
                        .map(|h| {
                            format!(
                                "- [{}] {}",
                                h.record.title.as_deref().unwrap_or("memory"),
                                h.record.content
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                sink.emit(AgentEvent::SystemNotice { message: summary });
            }
            Err(err) => sink.emit(AgentEvent::Error {
                message: err.to_string(),
            }),
        }
    }

    fn handle_set_model_command(&mut self, model: Option<&str>, sink: &dyn EventSink) {
        let Some(name) = model.map(str::trim).filter(|s| !s.is_empty()) else {
            let fast = self
                .config
                .models
                .fast
                .as_ref()
                .map_or("auto (explorer)", |ep| ep.model.as_str());
            sink.emit(AgentEvent::SystemNotice {
                message: format!(
                    "Active models — coder: {} ({}), explorer: {}, advisor: {}, fast: {}.\nSwitch with: /model <name> (e.g. gpt-5.2-codex, claude-sonnet-4-5, claude-opus-4-6, gemini-2.5-pro, deepseek-chat)",
                    self.config.models.coder.model,
                    self.config.models.coder.provider,
                    self.config.models.explorer.model,
                    self.config.models.advisor.model,
                    fast
                ),
            });
            return;
        };

        let mut updated_models = self.config.models.clone();
        apply_model_override(&mut updated_models.coder, name);
        match TieredRouter::from_config(&updated_models) {
            Ok(new_router) => {
                self.config.models = updated_models;
                self.config.model_override = Some(name.to_string());
                self.router = new_router;
                sink.emit(AgentEvent::SystemNotice {
                    message: format!(
                        "Switched coder model -> {} ({} / {})",
                        self.config.models.coder.model,
                        self.config.models.coder.provider,
                        self.config.models.coder.api_key_env
                    ),
                });
            }
            Err(err) => sink.emit(AgentEvent::Error {
                message: err.to_string(),
            }),
        }
    }

    fn handle_set_role_command(&mut self, role: Option<&str>, sink: &dyn EventSink) {
        let Some(raw) = role.map(str::trim).filter(|s| !s.is_empty()) else {
            let cur = self.config.forced_role.map_or_else(
                || "auto".to_string(),
                |r| format!("{r:?}").to_ascii_lowercase(),
            );
            sink.emit(AgentEvent::SystemNotice {
                message: format!(
                    "Role routing: {cur}. Usage: /role [auto|explorer|fast|coder|advisor]"
                ),
            });
            return;
        };
        match raw.to_ascii_lowercase().as_str() {
            "auto" | "reset" | "default" => {
                self.config.forced_role = None;
                self.last_emitted_role = Some(ModelRole::Coder);
                sink.emit(AgentEvent::RoleChanged {
                    role: ModelRole::Coder,
                });
                sink.emit(AgentEvent::SystemNotice {
                    message: "Role routing reset to auto.".to_string(),
                });
            }
            "explorer" => self.apply_forced_role(ModelRole::Explorer, sink),
            "fast" => self.apply_forced_role(ModelRole::Fast, sink),
            "coder" => self.apply_forced_role(ModelRole::Coder, sink),
            "advisor" => self.apply_forced_role(ModelRole::Advisor, sink),
            _ => sink.emit(AgentEvent::SystemNotice {
                message: format!(
                    "Unknown role '{raw}'. Expected: auto, explorer, fast, coder, or advisor."
                ),
            }),
        }
    }

    fn apply_forced_role(&mut self, role: ModelRole, sink: &dyn EventSink) {
        self.config.forced_role = Some(role);
        self.last_emitted_role = Some(role);
        sink.emit(AgentEvent::RoleChanged { role });
        sink.emit(AgentEvent::SystemNotice {
            message: format!("Forced active role -> {role:?}"),
        });
    }

    fn handle_manage_skills_command(
        &mut self,
        action: &str,
        name: Option<&str>,
        sink: &dyn EventSink,
    ) {
        if action.eq_ignore_ascii_case("activate") {
            let Some(skill_name) = name.map(str::trim).filter(|s| !s.is_empty()) else {
                sink.emit(AgentEvent::SystemNotice {
                    message: "Usage: /skills activate <name>".to_string(),
                });
                return;
            };
            let Some(doc) = self.tools.state().skills.get(skill_name) else {
                sink.emit(AgentEvent::SystemNotice {
                    message: format!(
                        "Skill '{skill_name}' not found. Run /skills to list all discovered skills."
                    ),
                });
                return;
            };
            self.tools
                .state()
                .activated_skills
                .write()
                .insert(doc.meta.name.clone(), doc.body.clone());
            sink.emit(AgentEvent::SkillActivated {
                name: doc.meta.name.clone(),
            });
            return;
        }

        let index = self.tools.state().skills.index();
        let active = self.tools.state().activated_skills.read();
        let mut lines = vec![format!("Discovered skills ({}):", index.len())];
        for entry in index {
            let marker = if active.contains_key(&entry.name) {
                " [active]"
            } else {
                ""
            };
            lines.push(format!(
                "  - {}{}: {}",
                entry.name, marker, entry.description
            ));
        }
        lines.push("Activate with: /skills activate <name>".to_string());
        sink.emit(AgentEvent::SystemNotice {
            message: lines.join("\n"),
        });
    }

    fn handle_compact_command(&mut self, sink: &dyn EventSink) {
        const KEEP_RECENT_TURNS: usize = 2;
        let turns_len = self.prefix_builder.turns().len();
        if turns_len <= KEEP_RECENT_TURNS {
            sink.emit(AgentEvent::SystemNotice {
                message: format!(
                    "Nothing to compact yet ({turns_len} turn(s) in buffer; keeps {KEEP_RECENT_TURNS} most recent)."
                ),
            });
            return;
        }
        let summary = build_deterministic_compaction_summary(
            &self.prefix_builder.turns()[..turns_len - KEEP_RECENT_TURNS],
        );
        let masked = self.tools.state().mask_text(&summary);
        match self.prefix_builder.compact_oldest_turns(KEEP_RECENT_TURNS) {
            Ok(removed_turns) if removed_turns > 0 => {
                self.compaction_checkpoint = Some(masked.clone());
                sink.emit(AgentEvent::ContextCompacted {
                    removed_turns,
                    summary_bytes: masked.len(),
                });
            }
            Ok(_) => sink.emit(AgentEvent::SystemNotice {
                message: "No turns were compacted.".to_string(),
            }),
            Err(err) => sink.emit(AgentEvent::Error {
                message: err.to_string(),
            }),
        }
    }

    fn handle_permissions_command(&mut self, mode: Option<&str>, sink: &dyn EventSink) {
        let mut guard = self.tools.state().permissions.write();
        match mode.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            None | Some("") => {
                sink.emit(AgentEvent::SystemNotice {
                    message: format!(
                        "Permissions mode: {:?} (usage: /permissions [interactive|non-interactive])",
                        guard.mode
                    ),
                });
            }
            Some("interactive" | "i") => {
                guard.mode = PermissionMode::Interactive;
                sink.emit(AgentEvent::SystemNotice {
                    message: "Switched permissions mode -> Interactive".to_string(),
                });
            }
            Some("non-interactive" | "non_interactive" | "noninteractive" | "strict") => {
                guard.mode = PermissionMode::NonInteractive;
                sink.emit(AgentEvent::SystemNotice {
                    message: "Switched permissions mode -> NonInteractive (fail-closed)"
                        .to_string(),
                });
            }
            Some(other) => {
                sink.emit(AgentEvent::SystemNotice {
                    message: format!(
                        "Unknown permissions mode '{other}'. Expected: interactive or non-interactive."
                    ),
                });
            }
        }
    }

    fn sync_mounted_toolsets_into_builder(&mut self) -> Result<()> {
        let mounted: Vec<(String, String)> = {
            let guard = self.tools.state().mounted_toolsets.read();
            guard
                .iter()
                .map(|(name, spec)| (name.clone(), spec.summary.clone()))
                .collect()
        };
        for (name, summary) in mounted {
            if !self.prefix_builder.mounted_toolsets().contains_key(&name) {
                self.prefix_builder
                    .mount_toolset(&name, Some(summary), None)?;
            }
        }
        self.prefix_builder.assert_prefix_invariant()
    }

    async fn run_advisor_pre_finish_audit(
        &mut self,
        user_prompt: &str,
        mutated_files: &[PathBuf],
        recent_diagnostics: &[String],
        sink: &dyn EventSink,
    ) -> Result<(bool, String, TokenUsage)> {
        const ADVISOR_AUDIT_PROMPT: &str = "You are the mandatory pre-finish Advisor diff critic. \
Inspect ONLY the mutated git diff, initial user task, and latest diagnostics/test context. \
Do NOT rewrite unrelated code or suggest cosmetic refactoring. \
Return ONLY either:\n\
- `PASS: <short confirmation>`\n\
- `BLOCKING_ISSUES:` followed by concrete file:line bugs, unhandled errors, regressions, secret leaks, or out-of-scope edits.";

        let diff_text = collect_audit_diff(
            &self.config.workspace_root,
            mutated_files,
            self.tools.state(),
        );
        let files_list = mutated_files
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let diag_block = if recent_diagnostics.is_empty() {
            "none".to_string()
        } else {
            recent_diagnostics.join("\n")
        };

        let mut audit_builder = PrefixLockedRequestBuilder::new(ADVISOR_AUDIT_PROMPT, "");
        audit_builder.append_user(format!(
            "User Task:\n{}\n\nMutated Files: {files_list}\n\nDiagnostics:\n{diag_block}\n\nDiff / File Snapshot:\n{diff_text}",
            self.tools.state().mask_text(user_prompt)
        ))?;
        let audit_req = audit_builder.build(&TailDelta::new())?;
        let audit_ctx = RoutingContext {
            phase: Some(TurnPhase::FinalAudit),
            is_final_audit: true,
            forced_role: Some(ModelRole::Advisor),
            ..RoutingContext::default()
        };

        sink.emit(AgentEvent::RoleChanged {
            role: ModelRole::Advisor,
        });
        let (_, outcome) = self
            .router
            .stream_turn(&audit_ctx, &audit_req, 1024, None, None)
            .await?;
        self.last_emitted_role = Some(ModelRole::Advisor);

        match outcome {
            StreamOutcome::Completed { text, usage, .. } => {
                let (passed, summary) = parse_advisor_verdict(&self.tools.state().mask_text(&text));
                Ok((passed, summary, usage))
            }
            StreamOutcome::TtsrAborted { .. } => Ok((
                true,
                "PASS (audit stream interrupted)".to_string(),
                TokenUsage::default(),
            )),
        }
    }

    async fn maybe_auto_compact(
        &mut self,
        tail_delta: &mut TailDelta,
        total_input_tokens: &mut u64,
        total_cached_tokens: &mut u64,
        total_output_tokens: &mut u64,
        sink: &dyn EventSink,
    ) -> Result<Option<String>> {
        const KEEP_RECENT_TURNS: usize = 4;
        let fallback_summary = {
            let turns = self.prefix_builder.turns();
            if turns.len() < KEEP_RECENT_TURNS + 2 {
                return Ok(None);
            }
            let threshold_tokens = self
                .config
                .context_window_tokens
                .saturating_mul(self.config.auto_compact_threshold_pct)
                / 100;
            if self.prefix_builder.estimate_total_tokens() < threshold_tokens {
                return Ok(None);
            }
            build_deterministic_compaction_summary(&turns[..turns.len() - KEEP_RECENT_TURNS])
        };

        let fast_summary = self
            .try_summarize_turns_with_fast(
                &fallback_summary,
                total_input_tokens,
                total_cached_tokens,
                total_output_tokens,
                sink,
            )
            .await
            .unwrap_or(fallback_summary);
        let masked_summary = self.tools.state().mask_text(&fast_summary);
        let removed_turns = self
            .prefix_builder
            .compact_oldest_turns(KEEP_RECENT_TURNS)?;
        if removed_turns == 0 {
            return Ok(None);
        }
        tail_delta.set_compaction_checkpoint(Some(masked_summary.clone()));
        sink.emit(AgentEvent::ContextCompacted {
            removed_turns,
            summary_bytes: masked_summary.len(),
        });
        Ok(Some(masked_summary))
    }

    async fn try_summarize_turns_with_fast(
        &mut self,
        transcript: &str,
        total_input_tokens: &mut u64,
        total_cached_tokens: &mut u64,
        total_output_tokens: &mut u64,
        sink: &dyn EventSink,
    ) -> Option<String> {
        const COMPACT_PROMPT: &str = "Compress these completed agent conversation turns into a crisp checkpoint with keys: \
GOAL, MODIFIED_FILES, KEY_DECISIONS, VERIFICATION_STATE, REMAINING_WORK.";
        let mut req_builder = PrefixLockedRequestBuilder::new(COMPACT_PROMPT, "");
        req_builder.append_user(transcript).ok()?;
        let req = req_builder.build(&TailDelta::new()).ok()?;
        let ctx = RoutingContext {
            forced_role: Some(ModelRole::Fast),
            prefer_low_latency: true,
            ..RoutingContext::default()
        };
        let (_, outcome) = self
            .router
            .stream_turn(&ctx, &req, 768, None, None)
            .await
            .ok()?;
        match outcome {
            StreamOutcome::Completed { text, usage, .. } => {
                record_usage_metrics(
                    sink,
                    &usage,
                    total_input_tokens,
                    total_cached_tokens,
                    total_output_tokens,
                );
                let trimmed = text.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            }
            StreamOutcome::TtsrAborted { .. } => None,
        }
    }
}

#[derive(Debug, Default)]
struct LoopStallGuard {
    counts: HashMap<String, usize>,
}

impl LoopStallGuard {
    fn clear(&mut self) {
        self.counts.clear();
    }

    fn record_error(
        &mut self,
        tool_name: &str,
        path_hint: &str,
        error_text: &str,
    ) -> (String, usize) {
        let first_line = error_text
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("unknown-error");
        let capped = truncate_utf8_bytes(first_line, 120);
        let digest = blake3::hash(format!("{tool_name}|{path_hint}|{capped}").as_bytes());
        let sig = digest.to_hex()[..12].to_string();
        let entry = self.counts.entry(sig.clone()).or_insert(0);
        *entry += 1;
        (sig, *entry)
    }
}

fn apply_loop_stall_guard(
    guard: &mut LoopStallGuard,
    ordered_outputs: &[ToolOutput],
    args_by_id: &HashMap<&str, &serde_json::Value>,
    tail_delta: &mut TailDelta,
    force_advisor_next_turn: &mut bool,
    sink: &dyn EventSink,
) -> usize {
    let mut detections = 0usize;
    for out in ordered_outputs {
        if !out.is_error {
            continue;
        }
        let path_hint = args_by_id
            .get(out.call_id.as_str())
            .and_then(|v| {
                v.get("path")
                    .or_else(|| v.get("file"))
                    .or_else(|| v.get("command"))
                    .and_then(serde_json::Value::as_str)
            })
            .unwrap_or("-");
        let (signature, repeat_count) = guard.record_error(&out.tool_name, path_hint, &out.content);
        if repeat_count >= 2 {
            detections += 1;
            sink.emit(AgentEvent::LoopStallDetected {
                signature: signature.clone(),
                repeat_count,
            });
            if repeat_count == 2 {
                tail_delta.push_note(format!(
                    "LOOP_STALL_GUARD (2x sig {signature}): Repeated failure on `{}` ({path_hint}). \
Do NOT repeat the same failing call; re-read target lines or change approach.",
                    out.tool_name
                ));
            } else {
                *force_advisor_next_turn = true;
                tail_delta.push_note(format!(
                    "LOOP_STALL_ESCALATION ({repeat_count}x sig {signature}): Escalated next turn to Advisor \
to diagnose repeated failures on `{}` ({path_hint}).",
                    out.tool_name
                ));
            }
        }
    }
    detections
}

fn build_deterministic_compaction_summary(turns: &[omp_llm::TurnMessage]) -> String {
    use std::fmt::Write as _;
    let mut out = format!("COMPACTED_TURNS ({} turns):", turns.len());
    for (idx, turn) in turns.iter().enumerate() {
        let preview = truncate_utf8_bytes(turn.content.trim(), 160);
        if preview.is_empty() && !turn.tool_calls.is_empty() {
            let names: Vec<&str> = turn.tool_calls.iter().map(|c| c.name.as_str()).collect();
            let _ = write!(out, "\n- [{idx}] {:?} calls={:?}", turn.role, names);
        } else {
            let _ = write!(out, "\n- [{idx}] {:?}: {preview}", turn.role);
        }
    }
    truncate_utf8_bytes(&out, 4096)
}

fn populate_initial_tail_delta(
    workspace_root: &Path,
    tools: &CoreToolRegistry,
    user_prompt: &str,
    tail: &mut TailDelta,
    sink: &dyn EventSink,
) {
    let context = load_project_context_hierarchy(workspace_root, workspace_root);
    tail.set_project_context(context);

    let state = tools.state();
    tail.set_skill_index(state.skills.index());

    let matched = state.skills.match_relevant(user_prompt, &[], 2);
    for doc in matched {
        let mut already = state.activated_skills.write();
        if !already.contains_key(&doc.meta.name) {
            already.insert(doc.meta.name.clone(), doc.body.clone());
            sink.emit(AgentEvent::SkillActivated {
                name: doc.meta.name.clone(),
            });
        }
        tail.activate_skill(doc.meta.name.clone(), doc.body.clone());
    }
    for (name, body) in state.activated_skills.read().iter() {
        tail.activate_skill(name.clone(), body.clone());
    }
}

fn refresh_tail_delta(workspace_root: &Path, tools: &CoreToolRegistry, tail: &mut TailDelta) {
    let context = load_project_context_hierarchy(workspace_root, workspace_root);
    tail.set_project_context(context);
    let state = tools.state();
    tail.set_skill_index(state.skills.index());
    for (name, body) in state.activated_skills.read().iter() {
        tail.activate_skill(name.clone(), body.clone());
    }
}

fn collect_audit_diff(
    workspace_root: &Path,
    mutated_files: &[PathBuf],
    state: &ToolRuntimeState,
) -> String {
    let mut args = vec!["diff".to_string(), "HEAD".to_string(), "--".to_string()];
    for rel in mutated_files {
        args.push(rel.to_string_lossy().to_string());
    }
    if let Ok(output) = std::process::Command::new("git")
        .args(&args)
        .current_dir(workspace_root)
        .output()
        && output.status.success()
    {
        let diff = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !diff.is_empty() {
            return truncate_utf8_bytes(&state.mask_text(&diff), 16 * 1024);
        }
    }

    let mut fallback = String::new();
    for rel in mutated_files {
        let full = workspace_root.join(rel);
        if let Ok(content) = std::fs::read_to_string(&full) {
            use std::fmt::Write as _;
            let _ = write!(fallback, "=== {} ===\n{content}\n", rel.display());
        }
    }
    truncate_utf8_bytes(&state.mask_text(&fallback), 16 * 1024)
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n...[truncated]", &s[..end])
}

fn parse_advisor_verdict(raw: &str) -> (bool, String) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (true, "PASS".to_string());
    }
    let upper = trimmed.to_ascii_uppercase();
    if upper.contains("BLOCKING_ISSUES") && !upper.starts_with("PASS") {
        (false, trimmed.to_string())
    } else {
        (true, trimmed.to_string())
    }
}

fn record_usage_metrics(
    sink: &dyn EventSink,
    usage: &TokenUsage,
    total_input: &mut u64,
    total_cached: &mut u64,
    total_output: &mut u64,
) {
    *total_input = total_input.saturating_add(usage.input_tokens);
    *total_cached = total_cached.saturating_add(usage.cached_tokens);
    *total_output = total_output.saturating_add(usage.output_tokens);
    sink.emit(AgentEvent::TurnMetrics {
        input_tokens: usage.input_tokens,
        cached_tokens: usage.cached_tokens,
        output_tokens: usage.output_tokens,
        kv_cache_hit_pct: usage.kv_cache_hit_pct(),
    });
}

fn normalize_tool_result(
    call_id: &str,
    tool_name: &str,
    result: Result<ToolOutput>,
    state: &crate::tools_impl::ToolRuntimeState,
) -> ToolOutput {
    match result {
        Ok(mut out) => {
            out.content = state.mask_text(&out.content);
            out
        }
        Err(err) => ToolOutput {
            call_id: call_id.to_string(),
            tool_name: tool_name.to_string(),
            content: state.mask_text(&err.to_string()),
            is_error: true,
            mutated_files: Vec::new(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omp_core::tool::line_hash3;
    use std::fs;
    use std::sync::Mutex as StdMutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[derive(Default)]
    struct CollectSink {
        events: StdMutex<Vec<AgentEvent>>,
    }

    impl EventSink for CollectSink {
        fn emit(&self, event: AgentEvent) {
            self.events.lock().expect("lock").push(event);
        }
    }

    struct MockSseScript {
        chunks: Vec<(u64, String)>,
    }

    async fn spawn_sse_server(
        scripts: Vec<MockSseScript>,
    ) -> (String, tokio::task::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let mut bodies = Vec::new();
            for script in scripts {
                let (mut stream, _) = listener.accept().await.expect("accept");
                let mut req_buf = Vec::new();
                let mut tmp = [0_u8; 4096];
                loop {
                    let n = stream.read(&mut tmp).await.expect("read");
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let hdr_str = String::from_utf8_lossy(&req_buf[..pos]);
                        let content_len = hdr_str
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.eq_ignore_ascii_case("content-length") {
                                    v.trim().parse::<usize>().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        let body_start = pos + 4;
                        while req_buf.len() < body_start + content_len {
                            let m = stream.read(&mut tmp).await.expect("read body");
                            if m == 0 {
                                break;
                            }
                            req_buf.extend_from_slice(&tmp[..m]);
                        }
                        bodies.push(String::from_utf8_lossy(&req_buf[body_start..]).to_string());
                        break;
                    }
                }

                let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                stream.write_all(header.as_bytes()).await.expect("hdr");
                for (delay_ms, chunk) in script.chunks {
                    if delay_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                    }
                    stream.write_all(chunk.as_bytes()).await.expect("chunk");
                    stream.flush().await.expect("flush");
                }
            }
            bodies
        });
        (format!("http://{addr}/v1"), handle)
    }

    use std::time::Duration;

    fn openai_tool_chunk(idx: usize, id: Option<&str>, name: Option<&str>, args: &str) -> String {
        let tc = match (id, name) {
            (Some(cid), Some(n)) => serde_json::json!({
                "index": idx,
                "id": cid,
                "type": "function",
                "function": { "name": n, "arguments": args }
            }),
            _ => serde_json::json!({
                "index": idx,
                "function": { "arguments": args }
            }),
        };
        let payload = serde_json::json!({
            "choices": [{
                "index": 0,
                "delta": { "tool_calls": [tc] }
            }]
        });
        format!("data: {payload}\n\n")
    }

    fn openai_done_chunk(reason: &str, input: u64, cached: u64, output: u64) -> String {
        let payload = serde_json::json!({
            "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }],
            "usage": {
                "prompt_tokens": input,
                "completion_tokens": output,
                "prompt_tokens_details": { "cached_tokens": cached }
            }
        });
        format!("data: {payload}\n\ndata: [DONE]\n\n")
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn stream_ahead_early_read_dispatch_ttsr_and_kv_prefix_lock_work_end_to_end() {
        let temp = tempfile::tempdir().expect("tempdir");
        let file_path = temp.path().join("src.rs");
        fs::write(&file_path, "pub fn val() -> i32 {\n    1\n}\n").expect("write");
        let h2 = line_hash3("    1");

        // Turn 1: Triggers TTSR with `sed -i` -> aborted mid-stream before exec!
        // Turn 2: Emits read tool call #0 (balanced early!), sleeps 40ms while prose streams,
        //         then emits load_toolset("docs") call #1.
        // Turn 3: Emits hash_edit call #2 fixing line 2.
        // Turn 4: Emits final assistant text.
        let (base_url, srv) = spawn_sse_server(vec![
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(
                            0,
                            Some("call_bad"),
                            Some("exec"),
                            r#"{"command":"sed -i 's/1/2/' src.rs"}"#,
                        ),
                    ),
                    (0, openai_done_chunk("tool_calls", 500, 0, 20)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(0, Some("call_read"), Some("read"), r#"{"path":"src.rs"}"#),
                    ),
                    // Simulate remaining LLM stream tail while read executes concurrently.
                    (
                        45,
                        openai_tool_chunk(
                            1,
                            Some("call_mount"),
                            Some("load_toolset"),
                            r#"{"toolset":"docs"}"#,
                        ),
                    ),
                    (0, openai_done_chunk("tool_calls", 1000, 900, 35)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(
                            0,
                            Some("call_edit"),
                            Some("hash_edit"),
                            &format!(
                                r#"{{"path":"src.rs","edits":[{{"start_anchor":"2:{h2}","replacement":"    2"}}]}}"#
                            ),
                        ),
                    ),
                    (0, openai_done_chunk("tool_calls", 1200, 1100, 40)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        format!(
                            "data: {}\n\n",
                            serde_json::json!({
                                "choices": [{"index": 0, "delta": {"content": "Updated val() to 2."}}]
                            })
                        ),
                    ),
                    (0, openai_done_chunk("stop", 1300, 1220, 15)),
                ],
            },
        ])
        .await;

        let endpoint = ModelEndpoint {
            provider: "mock".to_string(),
            model: "gpt-5.2-codex".to_string(),
            base_url,
            api_key_env: "OMP_API_KEY".to_string(),
            wire: WireProtocol::OpenAiChat,
        };
        let client_cfg = ClientConfig::with_api_key(&endpoint, "mock-key");
        let router = AgentRuntime::router_from_single_client(client_cfg).expect("router");

        let state =
            Arc::new(crate::tools_impl::ToolRuntimeState::new(temp.path(), false).expect("state"));
        let registry = Arc::new(CoreToolRegistry::new(state));
        let cfg = AgentConfig::from_env(temp.path()).with_advisor_pre_finish_audit(false);
        let mut runtime = AgentRuntime::new(cfg, registry, router).expect("runtime");
        let baseline_hash = runtime.prefix_blake3().to_string();

        let sink = CollectSink::default();
        let report = runtime
            .run_prompt("Update src.rs to return 2", &sink)
            .await
            .expect("run_prompt");

        assert_eq!(report.ttsr_aborts, 1);
        assert!(report.stream_ahead_dispatched >= 1);
        assert!(
            report.stream_ahead_overlap_ms > 0.0,
            "expected stream-ahead overlap > 0ms, got {}",
            report.stream_ahead_overlap_ms
        );
        assert_eq!(report.prefix_blake3, baseline_hash);
        assert_eq!(report.final_text, "Updated val() to 2.");
        assert!(
            fs::read_to_string(&file_path)
                .expect("read")
                .contains("    2")
        );

        {
            let events = sink.events.lock().expect("events");
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, AgentEvent::ToolPreflightStarted { tool_name, .. } if tool_name == "read"))
            );
        }

        // Verify SessionStore persisted turns and rewind restores cleanly.
        let lineage_before = runtime
            .session_store()
            .active_lineage(runtime.session_id())
            .expect("lineage");
        assert!(lineage_before.len() >= 4);
        assert!(runtime.rewind_last_turn().expect("rewind"));
        assert_eq!(runtime.prefix_builder().prefix_blake3(), baseline_hash);

        let recorded_bodies = srv.await.expect("srv");
        assert_eq!(recorded_bodies.len(), 4);
        // Verify TTSR reinjection landed in TailDelta on retry (body #1).
        assert!(recorded_bodies[1].contains("stream_rule_corrections"));
        // Verify lazy toolset mount landed in TailDelta on turn #3 (body #2).
        assert!(recorded_bodies[2].contains("mounted_toolsets"));
        assert!(recorded_bodies[2].contains("docs"));
    }

    fn init_git_repo_with_file(dir: &Path, name: &str, content: &str) -> PathBuf {
        for args in [
            ["init", "."].as_slice(),
            ["config", "user.name", "omp-test"].as_slice(),
            ["config", "user.email", "omp-test@example.com"].as_slice(),
        ] {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(dir)
                .output()
                .expect("git");
            assert!(out.status.success(), "git {args:?} failed");
        }
        let target_file = dir.join(name);
        fs::write(&target_file, content).expect("write");
        for args in [["add", "."].as_slice(), ["commit", "-m", "init"].as_slice()] {
            let out = std::process::Command::new("git")
                .args(args)
                .current_dir(dir)
                .output()
                .expect("git");
            assert!(out.status.success(), "git {args:?} failed");
        }
        target_file
    }

    #[tokio::test]
    async fn subagent_delegates_to_child_runtime_in_isolated_worktree_and_merges_back() {
        let temp = tempfile::tempdir().expect("tempdir");
        let target_file = init_git_repo_with_file(
            temp.path(),
            "lib.rs",
            "pub fn answer() -> i32 {\n    10\n}\n",
        );

        let h2 = line_hash3("    10");
        // Request 0 (parent turn 1): parent invokes subagent(role="coder", worktree=true)
        // Request 1 (child subagent turn 1): child edits lib.rs via hash_edit in isolated worktree
        // Request 2 (child subagent turn 2): child returns summary text
        // Request 3 (parent turn 2): parent acknowledges merged worktree edit
        let (base_url, srv) = spawn_sse_server(vec![
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(
                            0,
                            Some("call_sub"),
                            Some("subagent"),
                            r#"{"task":"Change answer() to return 42","role":"coder","worktree":true,"paths":["lib.rs"]}"#,
                        ),
                    ),
                    (0, openai_done_chunk("tool_calls", 400, 0, 20)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(
                            0,
                            Some("call_child_edit"),
                            Some("hash_edit"),
                            &format!(
                                r#"{{"path":"lib.rs","edits":[{{"start_anchor":"2:{h2}","replacement":"    42"}}]}}"#
                            ),
                        ),
                    ),
                    (0, openai_done_chunk("tool_calls", 300, 0, 18)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        format!(
                            "data: {}\n\n",
                            serde_json::json!({
                                "choices": [{"index": 0, "delta": {"content": "Child updated answer() to 42."}}]
                            })
                        ),
                    ),
                    (0, openai_done_chunk("stop", 350, 280, 12)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        format!(
                            "data: {}\n\n",
                            serde_json::json!({
                                "choices": [{"index": 0, "delta": {"content": "Subagent completed and merged."}}]
                            })
                        ),
                    ),
                    (0, openai_done_chunk("stop", 600, 380, 10)),
                ],
            },
        ])
        .await;

        let endpoint = ModelEndpoint {
            provider: "mock".to_string(),
            model: "gpt-5.2-codex".to_string(),
            base_url,
            api_key_env: "OMP_API_KEY".to_string(),
            wire: WireProtocol::OpenAiChat,
        };
        let client_cfg = ClientConfig::with_api_key(&endpoint, "mock-key");
        let router = AgentRuntime::router_from_single_client(client_cfg).expect("router");
        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = Arc::new(CoreToolRegistry::new(state));
        let cfg = AgentConfig::from_env(temp.path()).with_advisor_pre_finish_audit(false);
        let mut runtime = AgentRuntime::new(cfg, registry, router).expect("runtime");

        let sink = CollectSink::default();
        let report = runtime
            .run_prompt("Delegate lib.rs fix to coder worktree subagent", &sink)
            .await
            .expect("run_prompt");
        srv.await.expect("srv");

        assert_eq!(report.final_text, "Subagent completed and merged.");
        assert!(
            fs::read_to_string(&target_file)
                .expect("read")
                .contains("    42")
        );
    }

    #[tokio::test]
    async fn command_loop_supports_fork_commit_vfs_discard_and_status() {
        let temp = tempfile::tempdir().expect("tempdir");
        let target = temp.path().join("note.txt");
        fs::write(&target, "before\n").expect("write");

        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), true)
                .expect("state")
                .with_ephemeral(true),
        );
        state
            .vfs
            .write()
            .write_str("note.txt", "after\n")
            .expect("stage");
        let registry = Arc::new(CoreToolRegistry::new(state));
        let cfg = AgentConfig::from_env(temp.path()).with_speculative(true);
        let mut runtime = AgentRuntime::with_default_router(cfg, registry).expect("runtime");

        let initial_sid = runtime.session_id().to_string();
        let forked_sid = runtime.fork_current_session(Some("alt")).expect("fork");
        assert_ne!(forked_sid, initial_sid);

        let committed = runtime.commit_speculative_vfs().await.expect("commit");
        assert!(
            committed["written"]
                .as_array()
                .is_some_and(|a| !a.is_empty())
        );
        assert_eq!(fs::read_to_string(&target).expect("disk"), "after\n");

        assert!(runtime.status_summary().contains(&forked_sid));
    }

    #[tokio::test]
    async fn skills_and_project_context_inject_into_tail_delta_without_mutating_prefix() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(temp.path().join("AGENTS.md"), "Always run cargo fmt.").expect("agents");
        let skill_dir = temp.path().join(".omp/skills/perf-bench");
        fs::create_dir_all(&skill_dir).expect("mkdir skill");
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: perf-bench\ndescription: Benchmark hot loops cleanly\n---\nUse criterion microbenchmarks.\n",
        )
        .expect("write skill");

        let (base_url, srv) = spawn_sse_server(vec![MockSseScript {
            chunks: vec![
                (
                    0,
                    format!(
                        "data: {}\n\n",
                        serde_json::json!({
                            "choices": [{"index": 0, "delta": {"content": "Ready to benchmark."}}]
                        })
                    ),
                ),
                (0, openai_done_chunk("stop", 400, 300, 10)),
            ],
        }])
        .await;

        let endpoint = ModelEndpoint {
            provider: "mock".to_string(),
            model: "gpt-5.2-codex".to_string(),
            base_url,
            api_key_env: "OMP_API_KEY".to_string(),
            wire: WireProtocol::OpenAiChat,
        };
        let router =
            AgentRuntime::router_from_single_client(ClientConfig::with_api_key(&endpoint, "k"))
                .expect("router");
        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = Arc::new(CoreToolRegistry::new(state));
        let mut runtime =
            AgentRuntime::new(AgentConfig::from_env(temp.path()), registry, router).expect("rt");
        let baseline_hash = runtime.prefix_blake3().to_string();

        let sink = CollectSink::default();
        let report = runtime
            .run_prompt("Benchmark hot loops in search crate", &sink)
            .await
            .expect("run_prompt");
        let bodies = srv.await.expect("srv");

        assert_eq!(report.prefix_blake3, baseline_hash);
        assert_eq!(bodies.len(), 1);
        assert!(bodies[0].contains("<project_context>"));
        assert!(bodies[0].contains("Always run cargo fmt."));
        assert!(bodies[0].contains("<available_skills>"));
        assert!(bodies[0].contains("perf-bench"));
        assert!(bodies[0].contains("<activated_skills>"));
        assert!(bodies[0].contains("Use criterion microbenchmarks."));
    }

    fn openai_text_script(text: &str, input: u64, cached: u64, output: u64) -> MockSseScript {
        MockSseScript {
            chunks: vec![
                (
                    0,
                    format!(
                        "data: {}\n\n",
                        serde_json::json!({
                            "choices": [{"index": 0, "delta": {"content": text}}]
                        })
                    ),
                ),
                (0, openai_done_chunk("stop", input, cached, output)),
            ],
        }
    }

    #[tokio::test]
    async fn advisor_pre_finish_audit_blocks_once_then_passes_after_fix() {
        let temp = tempfile::tempdir().expect("tempdir");
        let target = temp.path().join("math.rs");
        fs::write(&target, "pub fn add() -> i32 {\n    0\n}\n").expect("write");
        let h2_init = line_hash3("    0");
        let h2_bug = line_hash3("    1");

        // 0: coder writes buggy 1 -> 1: finishes -> 2: advisor BLOCKING_ISSUES
        // 3: coder fixes to 2 -> 4: finishes -> 5: advisor PASS
        let (base_url, srv) = spawn_sse_server(vec![
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(
                            0,
                            Some("c1"),
                            Some("hash_edit"),
                            &format!(
                                r#"{{"path":"math.rs","edits":[{{"start_anchor":"2:{h2_init}","replacement":"    1"}}]}}"#
                            ),
                        ),
                    ),
                    (0, openai_done_chunk("tool_calls", 400, 0, 15)),
                ],
            },
            openai_text_script("Initial change complete.", 450, 350, 10),
            openai_text_script(
                "BLOCKING_ISSUES: math.rs:2 returns 1 instead of 2",
                300,
                0,
                14,
            ),
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(
                            0,
                            Some("c2"),
                            Some("hash_edit"),
                            &format!(
                                r#"{{"path":"math.rs","edits":[{{"start_anchor":"2:{h2_bug}","replacement":"    2"}}]}}"#
                            ),
                        ),
                    ),
                    (0, openai_done_chunk("tool_calls", 550, 420, 15)),
                ],
            },
            openai_text_script("Fixed math.rs to return 2.", 600, 500, 12),
            openai_text_script("PASS: math.rs:2 returns 2 accurately.", 310, 0, 10),
        ])
        .await;

        let endpoint = ModelEndpoint {
            provider: "mock".to_string(),
            model: "gpt-5.2-codex".to_string(),
            base_url,
            api_key_env: "OMP_API_KEY".to_string(),
            wire: WireProtocol::OpenAiChat,
        };
        let router =
            AgentRuntime::router_from_single_client(ClientConfig::with_api_key(&endpoint, "k"))
                .expect("router");
        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = Arc::new(CoreToolRegistry::new(state));
        let mut runtime =
            AgentRuntime::new(AgentConfig::from_env(temp.path()), registry, router).expect("rt");

        let sink = CollectSink::default();
        let report = runtime
            .run_prompt("Make add() return 2 in math.rs", &sink)
            .await
            .expect("run_prompt");
        let bodies = srv.await.expect("srv");

        assert_eq!(bodies.len(), 6);
        assert_eq!(report.final_text, "Fixed math.rs to return 2.");
        assert!(fs::read_to_string(&target).expect("read").contains("    2"));
        assert_eq!(report.trace.advisor_interventions, 2);
        assert_eq!(report.trace.advisor_catches, 1);
        assert!(report.trace.estimated_cost_usd > 0.0);
        assert!(report.trace.per_role_tokens.contains_key("advisor"));

        let events = sink.events.lock().expect("events");
        let verdicts: Vec<bool> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::AdvisorVerdict { passed, .. } => Some(*passed),
                _ => None,
            })
            .collect();
        assert_eq!(verdicts, vec![false, true]);
    }

    #[tokio::test]
    async fn loop_stall_guard_hints_on_second_repeat_and_escalates_advisor_on_third() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(temp.path().join("lib.rs"), "pub fn x() -> i32 { 1 }\n").expect("write");

        let bad_edit = r#"{"path":"lib.rs","edits":[{"start_anchor":"1:zzz","replacement":"pub fn x() -> i32 { 2 }"}]}"#;
        let (base_url, srv) = spawn_sse_server(vec![
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(0, Some("e1"), Some("hash_edit"), bad_edit),
                    ),
                    (0, openai_done_chunk("tool_calls", 200, 0, 10)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(0, Some("e2"), Some("hash_edit"), bad_edit),
                    ),
                    (0, openai_done_chunk("tool_calls", 300, 180, 10)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (
                        0,
                        openai_tool_chunk(0, Some("e3"), Some("hash_edit"), bad_edit),
                    ),
                    (0, openai_done_chunk("tool_calls", 400, 260, 10)),
                ],
            },
            openai_text_script("Advisor diagnosed hash mismatch and stopped.", 500, 340, 12),
        ])
        .await;

        let endpoint = ModelEndpoint {
            provider: "mock".to_string(),
            model: "coder-m".to_string(),
            base_url: base_url.clone(),
            api_key_env: "OMP_API_KEY".to_string(),
            wire: WireProtocol::OpenAiChat,
        };
        let mut advisor_ep = endpoint.clone();
        advisor_ep.model = "advisor-m".to_string();
        let router = TieredRouter::with_client_configs(
            ClientConfig::with_api_key(&endpoint, "k"),
            ClientConfig::with_api_key(&endpoint, "k"),
            ClientConfig::with_api_key(&advisor_ep, "k"),
        )
        .expect("router")
        .with_advisor_failure_threshold(5);

        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = Arc::new(CoreToolRegistry::new(state));
        let mut runtime = AgentRuntime::new(
            AgentConfig::from_env(temp.path()).with_advisor_pre_finish_audit(false),
            registry,
            router,
        )
        .expect("rt");

        let sink = CollectSink::default();
        let report = runtime
            .run_prompt("Fix lib.rs safely", &sink)
            .await
            .expect("run_prompt");
        let bodies = srv.await.expect("srv");

        assert_eq!(bodies.len(), 4);
        assert!(bodies[2].contains("LOOP_STALL_GUARD"));
        assert!(bodies[3].contains("LOOP_STALL_ESCALATION"));
        assert!(bodies[3].contains("advisor-m"));
        assert_eq!(
            report.final_text,
            "Advisor diagnosed hash mismatch and stopped."
        );

        let events = sink.events.lock().expect("events");
        let repeats: Vec<usize> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::LoopStallDetected { repeat_count, .. } => Some(*repeat_count),
                _ => None,
            })
            .collect();
        assert_eq!(repeats, vec![2, 3]);
    }

    #[tokio::test]
    async fn auto_compaction_uses_fast_role_and_keeps_frozen_prefix_invariant() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(temp.path().join("app.rs"), "pub fn f() -> i32 { 1 }\n").expect("write");

        let (fast_url, fast_srv) = spawn_sse_server(vec![openai_text_script(
            "GOAL: inspect app.rs | MODIFIED_FILES: none | REMAINING_WORK: finalize",
            120,
            0,
            18,
        )])
        .await;

        let read_arg = r#"{"path":"app.rs"}"#;
        let (main_url, main_srv) = spawn_sse_server(vec![
            MockSseScript {
                chunks: vec![
                    (0, openai_tool_chunk(0, Some("r1"), Some("read"), read_arg)),
                    (0, openai_done_chunk("tool_calls", 200, 0, 10)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (0, openai_tool_chunk(0, Some("r2"), Some("read"), read_arg)),
                    (0, openai_done_chunk("tool_calls", 350, 150, 10)),
                ],
            },
            MockSseScript {
                chunks: vec![
                    (0, openai_tool_chunk(0, Some("r3"), Some("read"), read_arg)),
                    (0, openai_done_chunk("tool_calls", 500, 200, 10)),
                ],
            },
            openai_text_script("Done after compaction.", 260, 180, 9),
        ])
        .await;

        let main_ep = ModelEndpoint {
            provider: "mock".to_string(),
            model: "coder-m".to_string(),
            base_url: main_url,
            api_key_env: "OMP_API_KEY".to_string(),
            wire: WireProtocol::OpenAiChat,
        };
        let fast_ep = ModelEndpoint {
            provider: "mock".to_string(),
            model: "fast-m".to_string(),
            base_url: fast_url,
            api_key_env: "OMP_API_KEY".to_string(),
            wire: WireProtocol::OpenAiChat,
        };
        let router = TieredRouter::with_client_configs(
            ClientConfig::with_api_key(&main_ep, "k"),
            ClientConfig::with_api_key(&main_ep, "k"),
            ClientConfig::with_api_key(&main_ep, "k"),
        )
        .expect("router")
        .with_fast_client(ClientConfig::with_api_key(&fast_ep, "k"));

        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = Arc::new(CoreToolRegistry::new(state));
        let cfg = AgentConfig::from_env(temp.path())
            .with_advisor_pre_finish_audit(false)
            .with_context_window_tokens(220)
            .with_auto_compact_threshold_pct(50);
        let mut runtime = AgentRuntime::new(cfg, registry, router).expect("rt");
        let baseline = runtime.prefix_blake3().to_string();

        let sink = CollectSink::default();
        let report = runtime
            .run_prompt("Read app.rs repeatedly and summarize", &sink)
            .await
            .expect("run_prompt");

        let fast_bodies = fast_srv.await.expect("fast srv");
        let main_bodies = main_srv.await.expect("main srv");
        assert_eq!(fast_bodies.len(), 1);
        assert_eq!(report.prefix_blake3, baseline);
        assert_eq!(report.final_text, "Done after compaction.");
        assert!(
            main_bodies
                .last()
                .expect("last body")
                .contains("<compaction_checkpoint>")
        );

        let events = sink.events.lock().expect("events");
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::ContextCompacted { removed_turns, .. } if *removed_turns >= 2))
        );
    }

    #[tokio::test]
    async fn ui_commands_switch_model_role_skills_audit_permissions_and_compact() {
        let temp = tempfile::tempdir().expect("tempdir");
        let state = Arc::new(
            ToolRuntimeState::new(temp.path(), false)
                .expect("state")
                .with_ephemeral(true),
        );
        let registry = Arc::new(CoreToolRegistry::new(state));
        let cfg = AgentConfig::from_env(temp.path());
        let mut runtime = AgentRuntime::with_default_router(cfg, registry).expect("rt");
        let sink = CollectSink::default();

        runtime
            .execute_ui_command(
                UiCommand::SetModel {
                    model: Some("claude-sonnet-4-5".to_string()),
                },
                &sink,
            )
            .await
            .expect("set model");
        assert_eq!(runtime.config.models.coder.model, "claude-sonnet-4-5");
        assert_eq!(runtime.config.models.coder.provider, "anthropic");

        runtime
            .execute_ui_command(
                UiCommand::SetRole {
                    role: Some("advisor".to_string()),
                },
                &sink,
            )
            .await
            .expect("set role");
        assert_eq!(runtime.config.forced_role, Some(ModelRole::Advisor));

        runtime
            .execute_ui_command(
                UiCommand::ManageSkills {
                    action: "activate".to_string(),
                    name: Some("omp-configure".to_string()),
                },
                &sink,
            )
            .await
            .expect("activate skill");
        assert!(
            runtime
                .tools
                .state()
                .activated_skills
                .read()
                .contains_key("omp-configure")
        );

        runtime
            .execute_ui_command(
                UiCommand::ToggleAudit {
                    enabled: Some(false),
                },
                &sink,
            )
            .await
            .expect("toggle audit");
        assert!(!runtime.config.enable_advisor_pre_finish_audit);

        runtime
            .execute_ui_command(
                UiCommand::SetPermissions {
                    mode: Some("non-interactive".to_string()),
                },
                &sink,
            )
            .await
            .expect("set permissions");
        assert_eq!(
            runtime.tools.state().permissions.read().mode,
            PermissionMode::NonInteractive
        );

        for i in 0..4 {
            runtime
                .prefix_builder
                .append_user(format!("turn {i}"))
                .expect("append");
        }
        runtime
            .execute_ui_command(UiCommand::CompactContext, &sink)
            .await
            .expect("compact");
        assert_eq!(runtime.prefix_builder.turns().len(), 2);
        assert!(runtime.compaction_checkpoint.is_some());
    }
}
