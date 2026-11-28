use std::collections::HashMap;
use std::fmt;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use omp_core::config::{ModelEndpoint, ModelRole, TieredModelConfig, WireProtocol};
use omp_core::error::{OmpError, Result};
use regex::Regex;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::kv_cache::{CacheLockedRequest, TailDelta};
use crate::stream_scanner::{StreamEvent, StreamScanner, TokenUsage, ToolCallReady};

const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";
const TTSR_MAX_BUFFER_BYTES: usize = 128 * 1024;
const TTSR_KEEP_TAIL_BYTES: usize = 64 * 1024;

/// Pooled `reqwest` client configuration with environment-backed authentication.
#[derive(Clone)]
pub struct ClientConfig {
    pub endpoint: ModelEndpoint,
    pub api_key: Option<String>,
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    pub pool_max_idle_per_host: usize,
    pub pool_idle_timeout: Duration,
    pub tcp_keepalive: Duration,
    pub anthropic_version: String,
}

impl fmt::Debug for ClientConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientConfig")
            .field("endpoint", &self.endpoint)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("connect_timeout", &self.connect_timeout)
            .field("request_timeout", &self.request_timeout)
            .field("pool_max_idle_per_host", &self.pool_max_idle_per_host)
            .field("pool_idle_timeout", &self.pool_idle_timeout)
            .field("tcp_keepalive", &self.tcp_keepalive)
            .field("anthropic_version", &self.anthropic_version)
            .finish()
    }
}

impl ClientConfig {
    /// Builds a `ClientConfig` by resolving `endpoint.api_key_env` from the process environment.
    pub fn from_endpoint(endpoint: &ModelEndpoint) -> Result<Self> {
        Self::from_endpoint_with_env(endpoint, |key| std::env::var(key).ok())
    }

    /// Builds a `ClientConfig` using a custom env lookup closure (ideal for deterministic tests).
    pub fn from_endpoint_with_env<F>(endpoint: &ModelEndpoint, env_lookup: F) -> Result<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let api_key = env_lookup(&endpoint.api_key_env)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .ok_or_else(|| OmpError::Provider {
                provider: endpoint.provider.clone(),
                message: format!(
                    "missing required API key env var '{}'",
                    endpoint.api_key_env
                ),
            })?;
        Ok(Self::with_api_key(endpoint, api_key))
    }

    /// Builds a `ClientConfig` without failing upfront if the env var is currently unset.
    /// Live HTTP execution will still validate the key before sending requests.
    pub fn from_endpoint_lazy(endpoint: &ModelEndpoint) -> Self {
        let api_key = std::env::var(&endpoint.api_key_env)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        Self {
            endpoint: endpoint.clone(),
            api_key,
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_mins(2),
            pool_max_idle_per_host: 16,
            pool_idle_timeout: Duration::from_secs(90),
            tcp_keepalive: Duration::from_secs(30),
            anthropic_version: DEFAULT_ANTHROPIC_VERSION.to_string(),
        }
    }

    pub fn with_api_key(endpoint: &ModelEndpoint, api_key: impl Into<String>) -> Self {
        let mut cfg = Self::from_endpoint_lazy(endpoint);
        cfg.api_key = Some(api_key.into());
        cfg
    }

    #[must_use]
    pub const fn with_timeouts(mut self, connect: Duration, request: Duration) -> Self {
        self.connect_timeout = connect;
        self.request_timeout = request;
        self
    }

    #[must_use]
    pub const fn with_pool(mut self, max_idle_per_host: usize, idle_timeout: Duration) -> Self {
        self.pool_max_idle_per_host = max_idle_per_host;
        self.pool_idle_timeout = idle_timeout;
        self
    }

    pub fn require_api_key(&self) -> Result<&str> {
        self.api_key
            .as_deref()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| OmpError::Provider {
                provider: self.endpoint.provider.clone(),
                message: format!(
                    "API key not configured (env var '{}')",
                    self.endpoint.api_key_env
                ),
            })
    }

    /// Computes the streaming endpoint URL for the configured `WireProtocol`.
    pub fn stream_url(&self) -> String {
        let base = self.endpoint.base_url.trim_end_matches('/');
        match self.endpoint.wire {
            WireProtocol::OpenAiChat => format!("{base}/chat/completions"),
            WireProtocol::AnthropicMessages => format!("{base}/messages"),
            WireProtocol::GeminiGenerate => format!(
                "{base}/models/{}:streamGenerateContent?alt=sse",
                self.endpoint.model
            ),
        }
    }

    /// Builds provider authentication and content headers without exposing keys in logs.
    pub fn build_headers(&self) -> Result<HeaderMap> {
        let key = self.require_api_key()?;
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        match self.endpoint.wire {
            WireProtocol::OpenAiChat => {
                let val = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|e| {
                    OmpError::Provider {
                        provider: self.endpoint.provider.clone(),
                        message: format!("invalid auth header: {e}"),
                    }
                })?;
                headers.insert(AUTHORIZATION, val);
            }
            WireProtocol::AnthropicMessages => {
                let val = HeaderValue::from_str(key).map_err(|e| OmpError::Provider {
                    provider: self.endpoint.provider.clone(),
                    message: format!("invalid x-api-key header: {e}"),
                })?;
                headers.insert(HeaderName::from_static("x-api-key"), val);
                let ver = HeaderValue::from_str(&self.anthropic_version).map_err(|e| {
                    OmpError::Provider {
                        provider: self.endpoint.provider.clone(),
                        message: format!("invalid anthropic-version header: {e}"),
                    }
                })?;
                headers.insert(HeaderName::from_static("anthropic-version"), ver);
            }
            WireProtocol::GeminiGenerate => {
                let val = HeaderValue::from_str(key).map_err(|e| OmpError::Provider {
                    provider: self.endpoint.provider.clone(),
                    message: format!("invalid x-goog-api-key header: {e}"),
                })?;
                headers.insert(HeaderName::from_static("x-goog-api-key"), val);
            }
        }

        Ok(headers)
    }
}

/// Scope of stream tokens inspected by a `TtsrRule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TtsrScope {
    All,
    TextOnly,
    ToolArgsOnly,
    ThinkingAndText,
}

/// Time-Traveling Stream Rule matching regex patterns mid-token stream to trigger
/// immediate abort + `TailDelta` reinjection without mutating the KV-cache prefix.
#[derive(Debug, Clone)]
pub struct TtsrRule {
    pub id: String,
    pub pattern: String,
    regex: Regex,
    pub reinject_instruction: String,
    pub scope: TtsrScope,
    pub max_triggers: usize,
}

impl TtsrRule {
    pub fn new(
        id: impl Into<String>,
        pattern: impl Into<String>,
        reinject_instruction: impl Into<String>,
    ) -> Result<Self> {
        let id = id.into();
        let pattern = pattern.into();
        let regex = Regex::new(&pattern).map_err(|e| OmpError::InvalidArgs {
            tool: "ttsr_rule".to_string(),
            message: format!("invalid TTSR regex for '{id}': {e}"),
        })?;
        Ok(Self {
            id,
            pattern,
            regex,
            reinject_instruction: reinject_instruction.into(),
            scope: TtsrScope::All,
            max_triggers: 1,
        })
    }

    #[must_use]
    pub const fn with_scope(mut self, scope: TtsrScope) -> Self {
        self.scope = scope;
        self
    }

    #[must_use]
    pub const fn with_max_triggers(mut self, max_triggers: usize) -> Self {
        self.max_triggers = max_triggers;
        self
    }
}

/// Trigger payload produced the instant a `TtsrRule` matches mid-stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsrTrigger {
    pub rule_id: String,
    pub matched_snippet: String,
    pub byte_offset: usize,
    pub reinject_instruction: String,
}

/// Stateful mid-stream regex watcher for Time-Traveling Stream Rules (TTSR).
#[derive(Debug, Clone, Default)]
pub struct TtsrWatcher {
    rules: Vec<TtsrRule>,
    trigger_counts: HashMap<String, usize>,
    text_buf: String,
    thinking_text_buf: String,
    tool_args_buf: String,
    all_buf: String,
}

impl TtsrWatcher {
    pub fn new(rules: Vec<TtsrRule>) -> Self {
        Self {
            rules,
            ..Self::default()
        }
    }

    pub fn empty() -> Self {
        Self::default()
    }

    /// Default coding agent guardrails (e.g., enforcing `hash_edit` instead of `sed -i`).
    pub fn with_default_coding_rules() -> Result<Self> {
        let rules = vec![
            TtsrRule::new(
                "no_sed_inplace",
                r"(?i)\bsed\s+-i\b",
                "TTSR Abort: Do NOT modify files with `sed -i` via `exec`; use `hash_edit` with Hashline anchors or AST rewrite.",
            )?
            .with_scope(TtsrScope::ToolArgsOnly),
            TtsrRule::new(
                "no_heredoc_overwrite",
                r"cat\s+<<['\x22]?\w+['\x22]?\s*>\s*\S+",
                "TTSR Abort: Do NOT overwrite files with shell heredocs; use `hash_edit` so tree-sitter AST validation runs before disk write.",
            )?
            .with_scope(TtsrScope::ToolArgsOnly),
        ];
        Ok(Self::new(rules))
    }

    pub fn add_rule(&mut self, rule: TtsrRule) {
        self.rules.push(rule);
    }

    pub fn rules(&self) -> &[TtsrRule] {
        &self.rules
    }

    /// Clears rolling per-stream text buffers before re-issuing a time-traveled retry turn,
    /// while preserving `trigger_counts` so one-shot rules do not loop infinitely.
    pub fn reset_stream_buffers(&mut self) {
        self.text_buf.clear();
        self.thinking_text_buf.clear();
        self.tool_args_buf.clear();
        self.all_buf.clear();
    }

    /// Resets both buffers and trigger counters (e.g., for a brand new user task).
    pub fn reset_all(&mut self) {
        self.reset_stream_buffers();
        self.trigger_counts.clear();
    }

    pub fn observe_text(&mut self, delta: &str) -> Option<TtsrTrigger> {
        append_bounded(&mut self.text_buf, delta);
        append_bounded(&mut self.thinking_text_buf, delta);
        append_bounded(&mut self.all_buf, delta);
        self.check_scopes(&[
            TtsrScope::TextOnly,
            TtsrScope::ThinkingAndText,
            TtsrScope::All,
        ])
    }

    pub fn observe_thinking(&mut self, delta: &str) -> Option<TtsrTrigger> {
        append_bounded(&mut self.thinking_text_buf, delta);
        append_bounded(&mut self.all_buf, delta);
        self.check_scopes(&[TtsrScope::ThinkingAndText, TtsrScope::All])
    }

    pub fn observe_tool_args(&mut self, delta: &str) -> Option<TtsrTrigger> {
        append_bounded(&mut self.tool_args_buf, delta);
        append_bounded(&mut self.all_buf, delta);
        self.check_scopes(&[TtsrScope::ToolArgsOnly, TtsrScope::All])
    }

    /// Inspects any `StreamEvent` mid-stream and returns `Some(TtsrTrigger)` immediately on match.
    pub fn observe_event(&mut self, event: &StreamEvent) -> Option<TtsrTrigger> {
        match event {
            StreamEvent::TextDelta { text } => self.observe_text(text),
            StreamEvent::ThinkingDelta { text } => self.observe_thinking(text),
            StreamEvent::ToolCallDelta {
                arguments_delta, ..
            } => self.observe_tool_args(arguments_delta),
            StreamEvent::ToolCallReady(ready) => {
                // Ensure complete ready args are checked if emitted without prior deltas (e.g. Gemini).
                self.observe_tool_args(&ready.arguments_raw)
            }
            StreamEvent::ToolCallStarted { .. }
            | StreamEvent::Usage(_)
            | StreamEvent::Done { .. }
            | StreamEvent::Error { .. } => None,
        }
    }

    /// Injects a `TtsrTrigger`'s corrective guidance into `TailDelta` without mutating the frozen prefix.
    pub fn reinject_into_tail(tail: &mut TailDelta, trigger: &TtsrTrigger) {
        tail.push_ttsr_injection(format!(
            "[rule:{} matched:{:?}] {}",
            trigger.rule_id, trigger.matched_snippet, trigger.reinject_instruction
        ));
    }

    fn check_scopes(&mut self, scopes: &[TtsrScope]) -> Option<TtsrTrigger> {
        for rule in &self.rules {
            if !scopes.contains(&rule.scope) {
                continue;
            }
            let fired = self.trigger_counts.get(&rule.id).copied().unwrap_or(0);
            if fired >= rule.max_triggers {
                continue;
            }
            let haystack = match rule.scope {
                TtsrScope::All => &self.all_buf,
                TtsrScope::TextOnly => &self.text_buf,
                TtsrScope::ToolArgsOnly => &self.tool_args_buf,
                TtsrScope::ThinkingAndText => &self.thinking_text_buf,
            };
            if let Some(m) = rule.regex.find(haystack) {
                let trigger = TtsrTrigger {
                    rule_id: rule.id.clone(),
                    matched_snippet: m.as_str().to_string(),
                    byte_offset: m.start(),
                    reinject_instruction: rule.reinject_instruction.clone(),
                };
                self.trigger_counts
                    .insert(rule.id.clone(), fired.saturating_add(1));
                return Some(trigger);
            }
        }
        None
    }
}

fn append_bounded(buf: &mut String, delta: &str) {
    buf.push_str(delta);
    if buf.len() > TTSR_MAX_BUFFER_BYTES {
        let mut drain_to = buf.len() - TTSR_KEEP_TAIL_BYTES;
        while !buf.is_char_boundary(drain_to) && drain_to < buf.len() {
            drain_to += 1;
        }
        buf.drain(..drain_to);
    }
}

/// Result of streaming an LLM turn through `StreamScanner` + optional `TtsrWatcher`.
#[derive(Debug, Clone)]
pub enum StreamOutcome {
    Completed {
        text: String,
        tool_calls: Vec<ToolCallReady>,
        usage: TokenUsage,
        stop_reason: String,
        ttft_ms: Option<f64>,
        total_ms: f64,
    },
    TtsrAborted {
        trigger: TtsrTrigger,
        partial_text: String,
        emitted_events: Vec<StreamEvent>,
        ttft_ms: Option<f64>,
        total_ms: f64,
    },
}

/// Pooled HTTP client shared across model tiers.
#[derive(Debug, Clone)]
pub struct LlmHttpClient {
    client: reqwest::Client,
}

impl LlmHttpClient {
    pub fn from_config(config: &ClientConfig) -> Result<Self> {
        let client = reqwest::Client::builder()
            .use_rustls_tls()
            .gzip(true)
            .brotli(true)
            .connect_timeout(config.connect_timeout)
            .timeout(config.request_timeout)
            .pool_max_idle_per_host(config.pool_max_idle_per_host)
            .pool_idle_timeout(config.pool_idle_timeout)
            .tcp_keepalive(config.tcp_keepalive)
            .tcp_nodelay(true)
            .build()
            .map_err(|e| OmpError::Provider {
                provider: config.endpoint.provider.clone(),
                message: format!("failed to construct pooled HTTP client: {e}"),
            })?;
        Ok(Self { client })
    }

    pub fn client(&self) -> &reqwest::Client {
        &self.client
    }

    /// Sends a KV-cache-locked streaming request and feeds chunks into `StreamScanner` + `TtsrWatcher`.
    pub async fn stream_request(
        &self,
        config: &ClientConfig,
        request: &CacheLockedRequest,
        max_tokens: u32,
        ttsr: Option<&mut TtsrWatcher>,
        event_tx: Option<&mpsc::Sender<StreamEvent>>,
    ) -> Result<StreamOutcome> {
        let url = config.stream_url();
        let headers = config.build_headers()?;
        let body =
            request.to_wire_payload(config.endpoint.wire, &config.endpoint.model, max_tokens);

        let response = self
            .client
            .post(&url)
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|e| OmpError::Provider {
                provider: config.endpoint.provider.clone(),
                message: format!("HTTP request failed: {e}"),
            })?;

        let status = response.status();
        if !status.is_success() {
            let err_body = response.text().await.unwrap_or_default();
            return Err(OmpError::Provider {
                provider: config.endpoint.provider.clone(),
                message: format!("HTTP {status}: {err_body}"),
            });
        }

        let byte_stream = response.bytes_stream();
        Self::drive_stream(config.endpoint.wire, byte_stream, ttsr, event_tx).await
    }

    /// Drives any async `Bytes` chunk stream through `StreamScanner` and `TtsrWatcher`.
    ///
    /// Dropping the stream on `TtsrTrigger` cancels upstream generation immediately.
    pub async fn drive_stream<S, E>(
        wire: WireProtocol,
        mut byte_stream: S,
        mut ttsr: Option<&mut TtsrWatcher>,
        event_tx: Option<&mpsc::Sender<StreamEvent>>,
    ) -> Result<StreamOutcome>
    where
        S: Stream<Item = std::result::Result<Bytes, E>> + Unpin,
        E: fmt::Display,
    {
        let start = Instant::now();
        let mut ttft_ms: Option<f64> = None;
        let mut scanner = StreamScanner::new(wire);
        let mut full_text = String::new();
        let mut tool_calls = Vec::new();
        let mut usage = TokenUsage::default();
        let mut stop_reason = String::new();
        let mut emitted_events = Vec::new();
        let mut scratch = Vec::new();

        while let Some(next_chunk) = byte_stream.next().await {
            let chunk = next_chunk.map_err(|e| OmpError::Provider {
                provider: format!("{wire:?}"),
                message: format!("stream chunk error: {e}"),
            })?;

            scratch.clear();
            scanner.feed_into(&chunk, &mut scratch)?;

            if let Some(trigger) = process_stream_events(
                &scratch,
                start,
                &mut ttft_ms,
                &mut full_text,
                &mut tool_calls,
                &mut usage,
                &mut stop_reason,
                &mut ttsr,
                &mut emitted_events,
                event_tx,
            )
            .await?
            {
                return Ok(StreamOutcome::TtsrAborted {
                    trigger,
                    partial_text: full_text,
                    emitted_events,
                    ttft_ms,
                    total_ms: start.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }

        let final_events = scanner.finish()?;
        if let Some(trigger) = process_stream_events(
            &final_events,
            start,
            &mut ttft_ms,
            &mut full_text,
            &mut tool_calls,
            &mut usage,
            &mut stop_reason,
            &mut ttsr,
            &mut emitted_events,
            event_tx,
        )
        .await?
        {
            return Ok(StreamOutcome::TtsrAborted {
                trigger,
                partial_text: full_text,
                emitted_events,
                ttft_ms,
                total_ms: start.elapsed().as_secs_f64() * 1000.0,
            });
        }

        if stop_reason.is_empty() {
            stop_reason = "stop".to_string();
        }

        Ok(StreamOutcome::Completed {
            text: full_text,
            tool_calls,
            usage,
            stop_reason,
            ttft_ms,
            total_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

#[allow(clippy::too_many_arguments)]
async fn process_stream_events(
    events: &[StreamEvent],
    start: Instant,
    ttft_ms: &mut Option<f64>,
    full_text: &mut String,
    tool_calls: &mut Vec<ToolCallReady>,
    usage: &mut TokenUsage,
    stop_reason: &mut String,
    ttsr: &mut Option<&mut TtsrWatcher>,
    emitted_events: &mut Vec<StreamEvent>,
    event_tx: Option<&mpsc::Sender<StreamEvent>>,
) -> Result<Option<TtsrTrigger>> {
    for ev in events {
        if ttft_ms.is_none()
            && matches!(
                ev,
                StreamEvent::TextDelta { .. }
                    | StreamEvent::ThinkingDelta { .. }
                    | StreamEvent::ToolCallStarted { .. }
                    | StreamEvent::ToolCallReady(_)
            )
        {
            *ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }

        if let Some(watcher) = ttsr.as_deref_mut()
            && let Some(trigger) = watcher.observe_event(ev)
        {
            return Ok(Some(trigger));
        }

        match ev {
            StreamEvent::TextDelta { text } => full_text.push_str(text),
            StreamEvent::ToolCallReady(ready) => tool_calls.push(ready.clone()),
            StreamEvent::Usage(u) => *usage = *u,
            StreamEvent::Done {
                stop_reason: reason,
                usage: final_u,
            } => {
                stop_reason.clone_from(reason);
                *usage = *final_u;
            }
            StreamEvent::Error { message } => {
                return Err(OmpError::Provider {
                    provider: "sse_stream".to_string(),
                    message: message.clone(),
                });
            }
            StreamEvent::ThinkingDelta { .. }
            | StreamEvent::ToolCallStarted { .. }
            | StreamEvent::ToolCallDelta { .. } => {}
        }

        emitted_events.push(ev.clone());
        if let Some(tx) = event_tx {
            let _ = tx.send(ev.clone()).await;
        }
    }
    Ok(None)
}

/// Phase hint used by `TieredRouter` to pick `Explorer`, `Coder`, or `Advisor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnPhase {
    Exploration,
    Planning,
    Implementation,
    RecoveryAfterFailure,
    FinalAudit,
}

/// Context evaluated on every turn for latency-aware 3-tier routing.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct RoutingContext {
    pub phase: Option<TurnPhase>,
    pub consecutive_failures: usize,
    pub needs_planning: bool,
    pub is_final_audit: bool,
    pub read_only_only: bool,
    pub estimated_complexity_files: usize,
    pub prefer_low_latency: bool,
    pub latency_budget_ms: Option<u64>,
    pub forced_role: Option<ModelRole>,
}

/// Live EWMA latency & health telemetry recorded per model tier.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TierMetrics {
    pub total_requests: u64,
    pub error_count: u64,
    pub consecutive_errors: usize,
    pub last_ttft_ms: Option<f64>,
    pub ewma_ttft_ms: Option<f64>,
    pub ewma_tokens_per_sec: Option<f64>,
}

/// Selected tier, endpoint, and human-readable routing rationale.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub role: ModelRole,
    pub endpoint: ModelEndpoint,
    pub reason: String,
    pub estimated_ttft_ms: Option<f64>,
}

/// Latency-aware 3-tier model router (`Explorer` / `Coder` / `Advisor`) with pooled HTTP client.
#[derive(Debug)]
pub struct TieredRouter {
    config: TieredModelConfig,
    clients: HashMap<ModelRole, ClientConfig>,
    http_client: LlmHttpClient,
    metrics: HashMap<ModelRole, TierMetrics>,
    advisor_failure_threshold: usize,
    circuit_breaker_failures: usize,
    ewma_alpha: f64,
}

impl TieredRouter {
    pub fn from_config(config: &TieredModelConfig) -> Result<Self> {
        let mut router = Self::with_client_configs(
            ClientConfig::from_endpoint_lazy(&config.explorer),
            ClientConfig::from_endpoint_lazy(&config.coder),
            ClientConfig::from_endpoint_lazy(&config.advisor),
        )?;
        if let Some(fast) = &config.fast {
            router = router.with_fast_client(ClientConfig::from_endpoint_lazy(fast));
        }
        Ok(router)
    }

    pub fn with_client_configs(
        explorer: ClientConfig,
        coder: ClientConfig,
        advisor: ClientConfig,
    ) -> Result<Self> {
        let http_client = LlmHttpClient::from_config(&coder)?;
        let config = TieredModelConfig {
            explorer: explorer.endpoint.clone(),
            coder: coder.endpoint.clone(),
            advisor: advisor.endpoint.clone(),
            fast: None,
        };
        let mut clients = HashMap::new();
        clients.insert(ModelRole::Explorer, explorer);
        clients.insert(ModelRole::Coder, coder);
        clients.insert(ModelRole::Advisor, advisor);

        let mut metrics = HashMap::new();
        metrics.insert(ModelRole::Explorer, TierMetrics::default());
        metrics.insert(ModelRole::Coder, TierMetrics::default());
        metrics.insert(ModelRole::Advisor, TierMetrics::default());

        Ok(Self {
            config,
            clients,
            http_client,
            metrics,
            advisor_failure_threshold: 2,
            circuit_breaker_failures: 3,
            ewma_alpha: 0.3,
        })
    }

    /// Attaches an optional dedicated [`ModelRole::Fast`] client for cheap/fast summarization & skill ranking.
    #[must_use]
    pub fn with_fast_client(mut self, fast: ClientConfig) -> Self {
        self.config.fast = Some(fast.endpoint.clone());
        self.clients.insert(ModelRole::Fast, fast);
        self.metrics.insert(ModelRole::Fast, TierMetrics::default());
        self
    }

    #[must_use]
    pub const fn with_advisor_failure_threshold(mut self, threshold: usize) -> Self {
        self.advisor_failure_threshold = threshold;
        self
    }

    pub fn config(&self) -> &TieredModelConfig {
        &self.config
    }

    pub fn client_config(&self, role: ModelRole) -> Option<&ClientConfig> {
        let key = self.resolve_effective_role(role);
        self.clients.get(&key)
    }

    pub fn http_client(&self) -> &LlmHttpClient {
        &self.http_client
    }

    pub fn tier_metrics(&self, role: ModelRole) -> Option<&TierMetrics> {
        let key = self.resolve_effective_role(role);
        self.metrics.get(&key)
    }

    fn resolve_effective_role(&self, role: ModelRole) -> ModelRole {
        if role == ModelRole::Fast && self.clients.contains_key(&ModelRole::Fast) {
            return ModelRole::Fast;
        }
        normalize_tier(role)
    }

    /// Selects the optimal tier (`Explorer`, `Fast`, `Coder`, or `Advisor`) using task phase,
    /// repeated-failure escalation, audit flags, and measured EWMA latency.
    pub fn select_role(&self, ctx: &RoutingContext) -> RoutingDecision {
        if let Some(forced) = ctx.forced_role {
            let role = self.resolve_effective_role(forced);
            return self.decision(role, "explicit caller override");
        }

        if ctx.is_final_audit || matches!(ctx.phase, Some(TurnPhase::FinalAudit)) {
            return self.decision(
                ModelRole::Advisor,
                "final audit requires deep Advisor critic",
            );
        }

        if ctx.needs_planning || matches!(ctx.phase, Some(TurnPhase::Planning)) {
            return self.decision(
                ModelRole::Advisor,
                "architecture/planning routed to Advisor",
            );
        }

        if ctx.consecutive_failures >= self.advisor_failure_threshold
            || matches!(ctx.phase, Some(TurnPhase::RecoveryAfterFailure))
        {
            return self.decision(
                ModelRole::Advisor,
                format!(
                    "escalated to Advisor after {} consecutive failures",
                    ctx.consecutive_failures
                ),
            );
        }

        if matches!(ctx.phase, Some(TurnPhase::Exploration)) || ctx.read_only_only {
            if self.is_healthy(ModelRole::Explorer) {
                return self.decision(
                    ModelRole::Explorer,
                    "read-only exploration routed to low-latency Explorer",
                );
            }
            return self.decision(
                ModelRole::Coder,
                "Explorer circuit-broken; falling back to Coder",
            );
        }

        if ctx.prefer_low_latency
            && ctx.estimated_complexity_files <= 2
            && ctx.consecutive_failures == 0
            && self.is_healthy(ModelRole::Explorer)
        {
            return self.decision(
                ModelRole::Explorer,
                "low-latency small task routed to Explorer",
            );
        }

        if let Some(budget_ms) = ctx.latency_budget_ms
            && let Some(coder_ttft) = self
                .metrics
                .get(&ModelRole::Coder)
                .and_then(|m| m.ewma_ttft_ms)
            && coder_ttft > budget_ms as f64
            && ctx.estimated_complexity_files <= 2
            && self.is_healthy(ModelRole::Explorer)
        {
            return self.decision(
                ModelRole::Explorer,
                format!(
                    "Coder EWMA TTFT ({coder_ttft:.1}ms) exceeded budget ({budget_ms}ms); routed to Explorer"
                ),
            );
        }

        if !self.is_healthy(ModelRole::Coder) && self.is_healthy(ModelRole::Advisor) {
            return self.decision(
                ModelRole::Advisor,
                "Coder circuit-broken; escalating to Advisor",
            );
        }

        self.decision(ModelRole::Coder, "primary implementation routed to Coder")
    }

    /// Updates live latency and error-streak telemetry for `role`.
    pub fn record_telemetry(
        &mut self,
        role: ModelRole,
        ttft_ms: f64,
        total_ms: f64,
        output_tokens: u64,
        succeeded: bool,
    ) {
        let role = normalize_tier(role);
        let alpha = self.ewma_alpha;
        let entry = self.metrics.entry(role).or_default();
        entry.total_requests += 1;

        if succeeded {
            entry.consecutive_errors = 0;
            entry.last_ttft_ms = Some(ttft_ms);
            entry.ewma_ttft_ms = Some(match entry.ewma_ttft_ms {
                Some(prev) => alpha.mul_add(ttft_ms, (1.0 - alpha) * prev),
                None => ttft_ms,
            });
            if total_ms > 0.0 && output_tokens > 0 {
                let tps = (output_tokens as f64) / (total_ms / 1000.0);
                entry.ewma_tokens_per_sec = Some(match entry.ewma_tokens_per_sec {
                    Some(prev) => alpha.mul_add(tps, (1.0 - alpha) * prev),
                    None => tps,
                });
            }
        } else {
            entry.error_count += 1;
            entry.consecutive_errors += 1;
        }
    }

    /// Routes `req` to the chosen tier, streams over the pooled HTTP client, and records telemetry.
    pub async fn stream_turn(
        &mut self,
        ctx: &RoutingContext,
        req: &CacheLockedRequest,
        max_tokens: u32,
        ttsr: Option<&mut TtsrWatcher>,
        event_tx: Option<&mpsc::Sender<StreamEvent>>,
    ) -> Result<(RoutingDecision, StreamOutcome)> {
        let decision = self.select_role(ctx);
        let client_cfg =
            self.clients
                .get(&decision.role)
                .cloned()
                .ok_or_else(|| OmpError::Provider {
                    provider: "tiered_router".to_string(),
                    message: format!("missing client config for tier {:?}", decision.role),
                })?;

        let result = self
            .http_client
            .stream_request(&client_cfg, req, max_tokens, ttsr, event_tx)
            .await;

        match result {
            Ok(outcome) => {
                match &outcome {
                    StreamOutcome::Completed {
                        usage,
                        ttft_ms,
                        total_ms,
                        ..
                    } => {
                        self.record_telemetry(
                            decision.role,
                            ttft_ms.unwrap_or(*total_ms),
                            *total_ms,
                            usage.output_tokens,
                            true,
                        );
                    }
                    StreamOutcome::TtsrAborted {
                        ttft_ms, total_ms, ..
                    } => {
                        self.record_telemetry(
                            decision.role,
                            ttft_ms.unwrap_or(*total_ms),
                            *total_ms,
                            0,
                            true,
                        );
                    }
                }
                Ok((decision, outcome))
            }
            Err(err) => {
                self.record_telemetry(decision.role, 0.0, 0.0, 0, false);
                Err(err)
            }
        }
    }

    fn is_healthy(&self, role: ModelRole) -> bool {
        self.metrics
            .get(&normalize_tier(role))
            .is_none_or(|m| m.consecutive_errors < self.circuit_breaker_failures)
    }

    fn decision(&self, role: ModelRole, reason: impl Into<String>) -> RoutingDecision {
        let endpoint = match role {
            ModelRole::Fast => self
                .config
                .fast
                .clone()
                .unwrap_or_else(|| self.config.explorer.clone()),
            ModelRole::Explorer | ModelRole::Router | ModelRole::Compactor => {
                self.config.explorer.clone()
            }
            ModelRole::Coder => self.config.coder.clone(),
            ModelRole::Advisor => self.config.advisor.clone(),
        };
        let estimated_ttft_ms = self.metrics.get(&role).and_then(|m| m.ewma_ttft_ms);
        RoutingDecision {
            role,
            endpoint,
            reason: reason.into(),
            estimated_ttft_ms,
        }
    }
}

const fn normalize_tier(role: ModelRole) -> ModelRole {
    match role {
        ModelRole::Explorer | ModelRole::Router | ModelRole::Compactor | ModelRole::Fast => {
            ModelRole::Explorer
        }
        ModelRole::Coder => ModelRole::Coder,
        ModelRole::Advisor => ModelRole::Advisor,
    }
}

#[cfg(test)]
mod tests {
    use futures_util::stream;

    use super::*;
    use crate::kv_cache::PrefixLockedRequestBuilder;

    #[test]
    fn client_config_resolves_auth_from_env_and_redacts_debug() {
        let cfg = TieredModelConfig::default();
        let resolved = ClientConfig::from_endpoint_with_env(&cfg.advisor, |k| {
            if k == "ANTHROPIC_API_KEY" {
                Some("sk-ant-secret-123".to_string())
            } else {
                None
            }
        })
        .expect("resolved advisor config");

        assert_eq!(
            resolved.require_api_key().expect("key"),
            "sk-ant-secret-123"
        );
        assert_eq!(
            resolved.stream_url(),
            "https://api.anthropic.com/v1/messages"
        );
        let headers = resolved.build_headers().expect("headers");
        assert_eq!(headers["x-api-key"], "sk-ant-secret-123");
        assert_eq!(headers["anthropic-version"], DEFAULT_ANTHROPIC_VERSION);

        let dbg = format!("{resolved:?}");
        assert!(!dbg.contains("sk-ant-secret-123"));
        assert!(dbg.contains("[REDACTED]"));

        let missing = ClientConfig::from_endpoint_with_env(&cfg.coder, |_| None)
            .expect_err("missing env var must fail");
        assert!(missing.to_string().contains("OMP_API_KEY"));
    }

    #[test]
    fn tiered_router_routes_by_phase_failures_audit_and_latency_budget() {
        let mut router =
            TieredRouter::from_config(&TieredModelConfig::default()).expect("router init");

        // Exploration -> Explorer
        let d1 = router.select_role(&RoutingContext {
            phase: Some(TurnPhase::Exploration),
            read_only_only: true,
            ..RoutingContext::default()
        });
        assert_eq!(d1.role, ModelRole::Explorer);

        // Implementation -> Coder
        let d2 = router.select_role(&RoutingContext {
            phase: Some(TurnPhase::Implementation),
            estimated_complexity_files: 3,
            ..RoutingContext::default()
        });
        assert_eq!(d2.role, ModelRole::Coder);

        // Planning / Repeated failures / Final audit -> Advisor
        let d_plan = router.select_role(&RoutingContext {
            needs_planning: true,
            ..RoutingContext::default()
        });
        assert_eq!(d_plan.role, ModelRole::Advisor);

        let d_fail = router.select_role(&RoutingContext {
            phase: Some(TurnPhase::Implementation),
            consecutive_failures: 2,
            ..RoutingContext::default()
        });
        assert_eq!(d_fail.role, ModelRole::Advisor);

        let d_audit = router.select_role(&RoutingContext {
            is_final_audit: true,
            ..RoutingContext::default()
        });
        assert_eq!(d_audit.role, ModelRole::Advisor);

        // Latency budget spillover: if Coder EWMA TTFT > budget, small tasks route to Explorer.
        router.record_telemetry(ModelRole::Coder, 1800.0, 2500.0, 120, true);
        let d_lat = router.select_role(&RoutingContext {
            estimated_complexity_files: 1,
            latency_budget_ms: Some(900),
            ..RoutingContext::default()
        });
        assert_eq!(d_lat.role, ModelRole::Explorer);
    }

    #[tokio::test]
    async fn ttsr_triggers_mid_stream_abort_and_reinjects_into_tail_preserving_prefix() {
        let mut builder =
            PrefixLockedRequestBuilder::new("You are omp-rs.", "crates/omp-llm/src/lib.rs: router");
        builder.append_user("Update lib.rs").expect("user turn");
        let baseline_prefix = builder.prefix_blake3().to_string();
        let req0 = builder.build(&TailDelta::new()).expect("req0");
        assert_eq!(req0.prefix_blake3(), baseline_prefix);

        let mut watcher = TtsrWatcher::with_default_coding_rules().expect("default rules");
        watcher.add_rule(
            TtsrRule::new(
                "forbid_unwrap",
                r"\.unwrap\(\)",
                "TTSR Abort: Replace `.unwrap()` with `?` or `.expect(...)`.",
            )
            .expect("rule")
            .with_scope(TtsrScope::TextOnly),
        );

        // Simulated SSE chunks where `.unwrap()` spans across chunk boundaries mid-stream,
        // followed by trailing prose that should NEVER be processed after abort.
        let chunks: Vec<std::result::Result<Bytes, std::io::Error>> = vec![
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"let x = val.unw\"},\"finish_reason\":null}]}\n\n",
            )),
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"rap();\"},\"finish_reason\":null}]}\n\n",
            )),
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"SHOULD_NOT_REACH_AFTER_ABORT\"},\"finish_reason\":\"stop\"}]}\n\n",
            )),
            Ok(Bytes::from_static(b"data: [DONE]\n\n")),
        ];

        let outcome = LlmHttpClient::drive_stream(
            WireProtocol::OpenAiChat,
            stream::iter(chunks),
            Some(&mut watcher),
            None,
        )
        .await
        .expect("stream runs");

        let trigger = match outcome {
            StreamOutcome::TtsrAborted {
                trigger,
                partial_text,
                ..
            } => {
                assert_eq!(trigger.rule_id, "forbid_unwrap");
                assert_eq!(trigger.matched_snippet, ".unwrap()");
                assert!(!partial_text.contains("SHOULD_NOT_REACH_AFTER_ABORT"));
                trigger
            }
            StreamOutcome::Completed { .. } => panic!("expected TTSR mid-stream abort"),
        };

        // Time-travel: reset stream buffers, reinject corrective rule ONLY into TailDelta,
        // rebuild request, and verify frozen prefix hash stays 100% immutable!
        watcher.reset_stream_buffers();
        let mut tail = TailDelta::new();
        TtsrWatcher::reinject_into_tail(&mut tail, &trigger);
        let req_retry = builder.build(&tail).expect("retry req");
        assert_eq!(req_retry.prefix_blake3(), baseline_prefix);
        assert_eq!(
            req_retry.wire_prefix_blake3(WireProtocol::OpenAiChat),
            req0.wire_prefix_blake3(WireProtocol::OpenAiChat)
        );
        let wire_retry = req_retry.to_wire_payload(WireProtocol::OpenAiChat, "gpt-5.2-codex", 1024);
        assert!(wire_retry.to_string().contains("<stream_rule_corrections>"));
        assert!(wire_retry.to_string().contains("forbid_unwrap"));

        // Second attempt stream succeeds without triggering the one-shot rule again.
        let clean_chunks: Vec<std::result::Result<Bytes, std::io::Error>> = vec![
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"let x = val?;\"},\"finish_reason\":\"stop\"}]}\n\n",
            )),
            Ok(Bytes::from_static(b"data: [DONE]\n\n")),
        ];
        let retry_outcome = LlmHttpClient::drive_stream(
            WireProtocol::OpenAiChat,
            stream::iter(clean_chunks),
            Some(&mut watcher),
            None,
        )
        .await
        .expect("retry succeeds");

        match retry_outcome {
            StreamOutcome::Completed {
                text, stop_reason, ..
            } => {
                assert_eq!(text, "let x = val?;");
                assert_eq!(stop_reason, "stop");
            }
            StreamOutcome::TtsrAborted { .. } => panic!("retry should complete cleanly"),
        }
    }

    #[tokio::test]
    async fn ttsr_catches_sed_inplace_inside_streaming_tool_args() {
        let mut watcher = TtsrWatcher::with_default_coding_rules().expect("default rules");
        let chunks: Vec<std::result::Result<Bytes, std::io::Error>> = vec![
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_exec\",\"type\":\"function\",\"function\":{\"name\":\"exec\",\"arguments\":\"{\\\"command\\\":\\\"sed -\"}}]},\"finish_reason\":null}]}\n\n",
            )),
            Ok(Bytes::from_static(
                b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"i 's/a/b/' src/lib.rs\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            )),
            Ok(Bytes::from_static(b"data: [DONE]\n\n")),
        ];

        let outcome = LlmHttpClient::drive_stream(
            WireProtocol::OpenAiChat,
            stream::iter(chunks),
            Some(&mut watcher),
            None,
        )
        .await
        .expect("stream drives");

        match outcome {
            StreamOutcome::TtsrAborted { trigger, .. } => {
                assert_eq!(trigger.rule_id, "no_sed_inplace");
                assert!(trigger.reinject_instruction.contains("hash_edit"));
            }
            StreamOutcome::Completed { .. } => panic!("expected no_sed_inplace abort"),
        }
    }
}
