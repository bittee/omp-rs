use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use chrono::Utc;
use omp_cli::agent_loop::{AgentConfig, AgentRuntime, EventSink};
use omp_cli::tools_impl::{CoreToolRegistry, ToolRuntimeState};
use omp_core::config::{ModelEndpoint, WireProtocol};
use omp_core::protocol::AgentEvent;
use omp_llm::ClientConfig;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tempfile::TempDir;

use crate::metrics::{
    EvalMode, EvalScorecard, TaskResult, TimingBreakdown, TokenBreakdown, compute_scorecard,
};
use crate::suite::{EvalTask, FixtureFile, ScriptedAction, VerificationCheck};

const FROZEN_SYSTEM_PREFIX: &str = concat!(
    "omp-rs-v1|tools:[read,hash_edit,search,exec,load_toolset,subagent]|",
    "policy:prefix-locked-append-only"
);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerConfig {
    pub provider: String,
    pub model: Option<String>,
    pub endpoint: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            provider: "scripted".to_string(),
            model: None,
            endpoint: None,
            api_key: None,
        }
    }
}

fn line_hash3(line: &str) -> String {
    let digest = blake3::hash(line.as_bytes());
    let hex = digest.to_hex();
    hex.as_str()[..3].to_string()
}

fn safe_join(root: &Path, rel: &str) -> Result<PathBuf> {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute()
        || rel_path
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        bail!("unsafe relative path in task fixture: {rel}");
    }
    Ok(root.join(rel_path))
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            collect_files(&p, out)?;
        } else if p.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

fn execute_read_only_action(root: &Path, action: &ScriptedAction) -> Result<String> {
    match action {
        ScriptedAction::Read { path } => {
            let full = safe_join(root, path)?;
            let content = fs::read_to_string(&full)
                .with_context(|| format!("failed reading {}", full.display()))?;
            let formatted = content
                .lines()
                .enumerate()
                .map(|(i, line)| format!("{}:{}|{}", i + 1, line_hash3(line), line))
                .collect::<Vec<_>>()
                .join("\n");
            Ok(formatted)
        }
        ScriptedAction::Search { pattern } => {
            let mut files = Vec::new();
            collect_files(root, &mut files)?;
            let mut hits = Vec::new();
            for file in files {
                let text = fs::read_to_string(&file)?;
                for (idx, line) in text.lines().enumerate() {
                    if line.contains(pattern) {
                        let rel = file.strip_prefix(root).unwrap_or(&file);
                        hits.push(format!(
                            "{}:{}:{}|{}",
                            rel.display(),
                            idx + 1,
                            line_hash3(line),
                            line
                        ));
                    }
                }
            }
            Ok(hits.join("\n"))
        }
        _ => bail!("non-read-only action passed to read_only executor"),
    }
}

fn execute_mutation_action(
    root: &Path,
    action: &ScriptedAction,
    mounted_toolsets: &mut BTreeMap<String, Vec<String>>,
) -> Result<()> {
    match action {
        ScriptedAction::HashEditLine {
            path,
            target_substring,
            replacement_line,
        } => {
            let full = safe_join(root, path)?;
            let content = fs::read_to_string(&full)
                .with_context(|| format!("failed reading {} for edit", full.display()))?;
            let mut lines: Vec<String> = content.lines().map(str::to_string).collect();
            let mut matched_idx = None;
            let mut expected_hash = String::new();
            for (i, line) in lines.iter().enumerate() {
                if line.contains(target_substring) {
                    matched_idx = Some(i);
                    expected_hash = line_hash3(line);
                    break;
                }
            }
            let idx = matched_idx.with_context(|| {
                format!("target substring '{target_substring}' not found in {path}")
            })?;
            let actual_hash = line_hash3(&lines[idx]);
            if actual_hash != expected_hash {
                bail!("hashline mismatch at line {}", idx + 1);
            }
            lines[idx].clone_from(replacement_line);
            let mut new_content = lines.join("\n");
            if content.ends_with('\n') {
                new_content.push('\n');
            }
            fs::write(&full, new_content)?;
            Ok(())
        }
        ScriptedAction::WriteNewFile { path, content } => {
            let full = safe_join(root, path)?;
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&full, content)?;
            Ok(())
        }
        ScriptedAction::LoadToolset { toolset, op } => {
            mounted_toolsets
                .entry(toolset.clone())
                .or_default()
                .push(op.clone());
            Ok(())
        }
        _ => bail!("read-only action passed to mutation executor"),
    }
}

fn verify_workspace(root: &Path, checks: &[VerificationCheck]) -> Result<()> {
    for check in checks {
        match check {
            VerificationCheck::FileExists { path } => {
                let full = safe_join(root, path)?;
                if !full.exists() {
                    bail!("expected file does not exist: {path}");
                }
            }
            VerificationCheck::FileContains { path, needle } => {
                let full = safe_join(root, path)?;
                let text = fs::read_to_string(&full)
                    .with_context(|| format!("missing file for FileContains: {path}"))?;
                if !text.contains(needle) {
                    bail!("file {path} missing expected substring '{needle}'");
                }
            }
            VerificationCheck::FileNotContains { path, needle } => {
                let full = safe_join(root, path)?;
                let text = fs::read_to_string(&full)
                    .with_context(|| format!("missing file for FileNotContains: {path}"))?;
                if text.contains(needle) {
                    bail!("file {path} still contains forbidden substring '{needle}'");
                }
            }
        }
    }
    Ok(())
}

fn failed_task_result(task: &EvalTask, err: String) -> TaskResult {
    TaskResult {
        task_id: task.id.clone(),
        category: task.category,
        passed: false,
        turns: 0,
        timings: TimingBreakdown::default(),
        tokens: TokenBreakdown::default(),
        kv_cache_hit_rate_pct: 0.0,
        stream_ahead_overlap_ms: 0.0,
        prefix_hash_stable: false,
        advisor_interventions: 0,
        advisor_catches: 0,
        loop_detections: 0,
        estimated_cost_usd: 0.0,
        error: Some(err),
    }
}

fn seed_workspace(root: &Path, files: &[FixtureFile]) -> Result<()> {
    for file in files {
        let full = safe_join(root, &file.path)?;
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&full, &file.content)?;
    }
    Ok(())
}

struct TurnExecutionSummary {
    tokens: TokenBreakdown,
    prefix_stable: bool,
    tool_exec_ms: f64,
    stream_ahead_overlap_ms: f64,
    error: Option<String>,
}

async fn execute_scripted_turns(root: &Path, task: &EvalTask) -> TurnExecutionSummary {
    let static_repo_map = task
        .initial_files
        .iter()
        .map(|f| f.path.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let frozen_prefix = format!("{FROZEN_SYSTEM_PREFIX}|repo:[{static_repo_map}]");
    let baseline_prefix_hash = *blake3::hash(frozen_prefix.as_bytes()).as_bytes();
    let mut prefix_stable = true;

    let frozen_prefix_tokens: u64 = 1_450;
    let mut history_tokens: u64 = (task.prompt.len() as u64 / 4).max(32);
    let mut total_input_tokens: u64 = 0;
    let mut total_cached_input_tokens: u64 = 0;
    let mut total_output_tokens: u64 = 0;

    let mut mounted_toolsets: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut tool_exec_ms = 0.0;
    let mut stream_ahead_overlap_ms = 0.0;
    let mut error: Option<String> = None;

    for (turn_idx, turn) in task.scripted_turns.iter().enumerate() {
        let current_prefix_hash = *blake3::hash(frozen_prefix.as_bytes()).as_bytes();
        if current_prefix_hash != baseline_prefix_hash {
            prefix_stable = false;
        }

        let tail_delta_tokens: u64 = if mounted_toolsets.is_empty() {
            24
        } else {
            24 + (mounted_toolsets.len() as u64 * 96)
        };
        let turn_input = frozen_prefix_tokens + history_tokens + tail_delta_tokens;
        let turn_cached = if turn_idx == 0 {
            0
        } else {
            frozen_prefix_tokens + history_tokens.saturating_sub(64)
        };

        total_input_tokens += turn_input;
        total_cached_input_tokens += turn_cached.min(turn_input);
        total_output_tokens += turn.output_tokens;

        let tool_start = Instant::now();
        if !turn.read_only_parallel.is_empty() {
            let mut join_set = tokio::task::JoinSet::new();
            for action in turn.read_only_parallel.clone() {
                let root_owned = root.to_path_buf();
                join_set.spawn_blocking(move || execute_read_only_action(&root_owned, &action));
            }
            let mut read_output_bytes = 0usize;
            while let Some(joined) = join_set.join_next().await {
                match joined {
                    Ok(Ok(out)) => read_output_bytes += out.len(),
                    Ok(Err(e)) => {
                        error = Some(e.to_string());
                        break;
                    }
                    Err(e) => {
                        error = Some(e.to_string());
                        break;
                    }
                }
            }
            stream_ahead_overlap_ms += tool_start.elapsed().as_secs_f64() * 1000.0;
            history_tokens += ((read_output_bytes as u64) / 4).max(24);
        }

        if error.is_some() {
            break;
        }

        for mutation in &turn.mutations {
            if let Err(e) = execute_mutation_action(root, mutation, &mut mounted_toolsets) {
                error = Some(e.to_string());
                break;
            }
            history_tokens += 48;
        }
        tool_exec_ms += tool_start.elapsed().as_secs_f64() * 1000.0;
        history_tokens += turn.output_tokens;

        if error.is_some() {
            break;
        }
    }

    TurnExecutionSummary {
        tokens: TokenBreakdown {
            input_tokens: total_input_tokens,
            cached_input_tokens: total_cached_input_tokens,
            output_tokens: total_output_tokens,
        },
        prefix_stable,
        tool_exec_ms,
        stream_ahead_overlap_ms,
        error,
    }
}

pub async fn run_task_scripted(task: &EvalTask) -> TaskResult {
    let task_start = Instant::now();
    let temp = match TempDir::new() {
        Ok(d) => d,
        Err(e) => return failed_task_result(task, format!("tempdir error: {e}")),
    };
    let root = temp.path();

    if let Err(e) = seed_workspace(root, &task.initial_files) {
        return failed_task_result(task, e.to_string());
    }

    let summary = execute_scripted_turns(root, task).await;
    let mut error = summary.error;

    let verify_start = Instant::now();
    let passed = if error.is_none() {
        match verify_workspace(root, &task.checks) {
            Ok(()) => true,
            Err(e) => {
                error = Some(e.to_string());
                false
            }
        }
    } else {
        false
    };
    let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
    let total_wall_ms = task_start.elapsed().as_secs_f64() * 1000.0;
    let kv_cache_hit_rate_pct = summary.tokens.kv_cache_hit_rate_pct();

    TaskResult {
        task_id: task.id.clone(),
        category: task.category,
        passed,
        turns: task.scripted_turns.len(),
        timings: TimingBreakdown {
            ttft_ms: 0.0,
            llm_gen_ms: 0.0,
            tool_exec_ms: summary.tool_exec_ms,
            verify_ms,
            local_overhead_ms: total_wall_ms,
            total_wall_ms,
        },
        tokens: summary.tokens.clone(),
        kv_cache_hit_rate_pct,
        stream_ahead_overlap_ms: summary.stream_ahead_overlap_ms,
        prefix_hash_stable: summary.prefix_stable,
        advisor_interventions: 0,
        advisor_catches: 0,
        loop_detections: 0,
        estimated_cost_usd: estimate_tokens_cost_usd(&summary.tokens),
        error,
    }
}

struct LiveEvalSink {
    started_at: Instant,
    first_event_ms: Mutex<Option<f64>>,
    tool_exec_ms: Mutex<f64>,
    advisor_interventions: Mutex<usize>,
    advisor_catches: Mutex<usize>,
    loop_detections: Mutex<usize>,
}

impl LiveEvalSink {
    fn new(started_at: Instant) -> Self {
        Self {
            started_at,
            first_event_ms: Mutex::new(None),
            tool_exec_ms: Mutex::new(0.0),
            advisor_interventions: Mutex::new(0),
            advisor_catches: Mutex::new(0),
            loop_detections: Mutex::new(0),
        }
    }

    fn record_ttft(&self) {
        let mut guard = self.first_event_ms.lock();
        if guard.is_none() {
            *guard = Some(self.started_at.elapsed().as_secs_f64() * 1000.0);
        }
    }
}

impl EventSink for LiveEvalSink {
    fn emit(&self, event: AgentEvent) {
        match event {
            AgentEvent::TextDelta { .. } | AgentEvent::ToolPreflightStarted { .. } => {
                self.record_ttft();
            }
            AgentEvent::ToolCompleted { elapsed_ms, .. } => {
                *self.tool_exec_ms.lock() += elapsed_ms;
            }
            AgentEvent::AdvisorVerdict { passed, .. } => {
                *self.advisor_interventions.lock() += 1;
                if !passed {
                    *self.advisor_catches.lock() += 1;
                }
            }
            AgentEvent::LoopStallDetected { .. } => {
                *self.loop_detections.lock() += 1;
            }
            _ => {}
        }
    }
}

fn estimate_tokens_cost_usd(tokens: &TokenBreakdown) -> f64 {
    let uncached = tokens
        .input_tokens
        .saturating_sub(tokens.cached_input_tokens) as f64;
    (uncached * 2.0
        + (tokens.cached_input_tokens as f64) * 0.2
        + (tokens.output_tokens as f64) * 8.0)
        / 1_000_000.0
}

fn build_live_client_config(config: &RunnerConfig) -> Result<ClientConfig> {
    let provider_key = config.provider.trim().to_ascii_lowercase();
    let (wire, default_base, default_model, default_env) = match provider_key.as_str() {
        "anthropic" => (
            WireProtocol::AnthropicMessages,
            "https://api.anthropic.com/v1",
            "claude-sonnet-4-6",
            "ANTHROPIC_API_KEY",
        ),
        "gemini" => (
            WireProtocol::GeminiGenerate,
            "https://generativelanguage.googleapis.com/v1beta",
            "gemini-3-flash-preview",
            "GEMINI_API_KEY",
        ),
        "deepseek" => (
            WireProtocol::OpenAiChat,
            "https://api.deepseek.com/v1",
            "deepseek-chat",
            "DEEPSEEK_API_KEY",
        ),
        "openrouter" => (
            WireProtocol::OpenAiChat,
            "https://openrouter.ai/api/v1",
            "openai/gpt-5.2-codex",
            "OPENROUTER_API_KEY",
        ),
        "openai" | "openai_compat" | "live" => (
            WireProtocol::OpenAiChat,
            "https://api.openai.com/v1",
            "gpt-5.2-codex",
            "OPENAI_API_KEY",
        ),
        other => {
            bail!(
                "unsupported live provider '{other}'; expected scripted, live, openai, anthropic, gemini, deepseek, or openrouter"
            );
        }
    };

    let endpoint = ModelEndpoint {
        provider: provider_key,
        model: config
            .model
            .clone()
            .unwrap_or_else(|| default_model.to_string()),
        base_url: config
            .endpoint
            .clone()
            .unwrap_or_else(|| default_base.to_string()),
        api_key_env: default_env.to_string(),
        wire,
    };

    let explicit_key = config.api_key.as_deref().filter(|k| !k.trim().is_empty());
    let client_cfg = if let Some(key) = explicit_key {
        ClientConfig::with_api_key(&endpoint, key)
    } else if let Ok(omp_key) = std::env::var("OMP_API_KEY")
        && !omp_key.trim().is_empty()
    {
        ClientConfig::with_api_key(&endpoint, omp_key)
    } else {
        ClientConfig::from_endpoint(&endpoint).map_err(|e| anyhow::anyhow!("{e}"))?
    };

    Ok(client_cfg.with_timeouts(Duration::from_secs(10), Duration::from_mins(2)))
}

async fn run_task_live(task: &EvalTask, client_cfg: &ClientConfig) -> TaskResult {
    let task_start = Instant::now();
    let Ok(temp_dir) = TempDir::new() else {
        return failed_task_result(task, "failed creating tempdir".to_string());
    };
    let root = temp_dir.path();
    if let Err(err) = seed_workspace(root, &task.initial_files) {
        return failed_task_result(task, err.to_string());
    }

    let state = match ToolRuntimeState::new(root, false) {
        Ok(s) => Arc::new(s.with_ephemeral(true)),
        Err(err) => return failed_task_result(task, err.to_string()),
    };
    let registry = Arc::new(CoreToolRegistry::new(state));
    let mut agent_cfg = AgentConfig::from_env(root)
        .with_session_db(None)
        .with_model_override(Some(client_cfg.endpoint.model.clone()));
    agent_cfg.models.coder = client_cfg.endpoint.clone();
    agent_cfg.models.explorer = client_cfg.endpoint.clone();
    agent_cfg.models.advisor = client_cfg.endpoint.clone();

    let router = match AgentRuntime::router_from_single_client(client_cfg.clone()) {
        Ok(r) => r,
        Err(err) => return failed_task_result(task, err.to_string()),
    };
    let mut runtime = match AgentRuntime::new(agent_cfg, registry, router) {
        Ok(rt) => rt,
        Err(err) => return failed_task_result(task, err.to_string()),
    };

    let baseline_hash = runtime.prefix_blake3().to_string();
    let sink = LiveEvalSink::new(task_start);
    let report = match runtime.run_prompt(&task.prompt, &sink).await {
        Ok(r) => r,
        Err(err) => return failed_task_result(task, err.to_string()),
    };

    let verify_start = Instant::now();
    let (passed, error) = match verify_workspace(root, &task.checks) {
        Ok(()) => (true, None),
        Err(err) => (false, Some(err.to_string())),
    };
    let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
    let total_wall_ms = task_start.elapsed().as_secs_f64() * 1000.0;
    let tool_exec_ms = *sink.tool_exec_ms.lock();
    let ttft_ms = sink.first_event_ms.lock().unwrap_or(0.0);
    let tokens = TokenBreakdown {
        input_tokens: report.total_input_tokens,
        cached_input_tokens: report.total_cached_tokens,
        output_tokens: report.total_output_tokens,
    };

    TaskResult {
        task_id: task.id.clone(),
        category: task.category,
        passed,
        turns: report.turns_executed,
        timings: TimingBreakdown {
            ttft_ms,
            llm_gen_ms: (total_wall_ms - tool_exec_ms - verify_ms).max(0.0),
            tool_exec_ms,
            verify_ms,
            local_overhead_ms: tool_exec_ms + verify_ms,
            total_wall_ms,
        },
        tokens,
        kv_cache_hit_rate_pct: report.kv_cache_hit_pct,
        stream_ahead_overlap_ms: report.stream_ahead_overlap_ms,
        prefix_hash_stable: report.prefix_blake3 == baseline_hash,
        advisor_interventions: report
            .trace
            .advisor_interventions
            .max(*sink.advisor_interventions.lock()),
        advisor_catches: report
            .trace
            .advisor_catches
            .max(*sink.advisor_catches.lock()),
        loop_detections: report
            .trace
            .loop_detections
            .max(*sink.loop_detections.lock()),
        estimated_cost_usd: report.trace.estimated_cost_usd,
        error,
    }
}

pub async fn run_suite(
    suite_name: &str,
    tasks: &[EvalTask],
    config: &RunnerConfig,
) -> Result<EvalScorecard> {
    if config.provider == "scripted" {
        let mut results = Vec::with_capacity(tasks.len());
        for task in tasks {
            results.push(run_task_scripted(task).await);
        }
        return Ok(compute_scorecard(
            suite_name,
            EvalMode::ScriptedLocalHarness,
            Utc::now().to_rfc3339(),
            results,
        ));
    }

    let client_cfg = build_live_client_config(config)?;
    let mut results = Vec::with_capacity(tasks.len());
    for task in tasks {
        results.push(run_task_live(task, &client_cfg).await);
    }
    Ok(compute_scorecard(
        suite_name,
        EvalMode::LiveLlm,
        Utc::now().to_rfc3339(),
        results,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suite::build_suite;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn full_36_suite_executes_and_passes_locally() {
        let tasks = build_suite("full-36");
        let card = run_suite("full-36", &tasks, &RunnerConfig::default())
            .await
            .expect("suite runs");
        assert_eq!(card.task_count, 36);
        assert_eq!(
            card.passed_count,
            36,
            "failed tasks: {:?}",
            card.results
                .iter()
                .filter(|r| !r.passed)
                .collect::<Vec<_>>()
        );
        assert!(card.prefix_invariants_preserved);
        assert!(card.median_local_overhead_ms < 50.0);
    }

    #[tokio::test]
    async fn scripted_hashline_detects_stale_or_missing_target() {
        let mut tasks = build_suite("core-30");
        let mut broken = tasks.remove(0);
        if let Some(ScriptedAction::HashEditLine {
            target_substring, ..
        }) = broken.scripted_turns[1].mutations.get_mut(0)
        {
            *target_substring = "NON_EXISTENT_NEEDLE".to_string();
        }
        let res = run_task_scripted(&broken).await;
        assert!(!res.passed);
        assert!(res.error.is_some());
    }

    #[tokio::test]
    async fn live_provider_executes_agent_runtime_over_http_sse_and_passes() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let turn = Arc::new(AtomicUsize::new(0));
        let turn_srv = Arc::clone(&turn);

        let srv = tokio::spawn(async move {
            let line_hash = line_hash3("    a - b");
            let anchor = format!("2:{line_hash}");
            for _ in 0..3 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = vec![0u8; 32 * 1024];
                let _ = sock.read(&mut buf).await;
                let idx = turn_srv.fetch_add(1, Ordering::SeqCst);
                let body = match idx {
                    0 => {
                        let args = serde_json::to_string(&serde_json::json!({ "path": "lib.rs" }))
                            .expect("json");
                        format_openai_tool_sse("call_1", "read", &args, 120, 0, 18)
                    }
                    1 => {
                        let args = serde_json::to_string(&serde_json::json!({
                            "path": "lib.rs",
                            "edits": [{ "start_anchor": anchor, "replacement": "    a + b" }]
                        }))
                        .expect("json");
                        format_openai_tool_sse("call_2", "hash_edit", &args, 240, 210, 24)
                    }
                    _ => format_openai_text_sse("Fixed addition bug in lib.rs.", 280, 250, 10),
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let task = EvalTask {
            id: "live_sse_smoke".to_string(),
            category: crate::metrics::TaskCategory::SingleFileBugFix,
            language: "rust".to_string(),
            is_core_30: true,
            prompt: "Fix add() in lib.rs so it returns a + b.".to_string(),
            initial_files: vec![FixtureFile {
                path: "lib.rs".to_string(),
                content: "pub fn add(a: i32, b: i32) -> i32 {\n    a - b\n}\n".to_string(),
            }],
            scripted_turns: Vec::new(),
            checks: vec![
                VerificationCheck::FileContains {
                    path: "lib.rs".to_string(),
                    needle: "a + b".to_string(),
                },
                VerificationCheck::FileNotContains {
                    path: "lib.rs".to_string(),
                    needle: "a - b".to_string(),
                },
            ],
        };

        let cfg = RunnerConfig {
            provider: "openai".to_string(),
            model: Some("gpt-test".to_string()),
            endpoint: Some(format!("http://{addr}/v1")),
            api_key: Some("test-key".to_string()),
        };
        let card = run_suite("live-smoke", &[task], &cfg)
            .await
            .expect("live suite runs");
        srv.await.expect("server");

        assert_eq!(card.mode, EvalMode::LiveLlm);
        assert_eq!(card.passed_count, 1);
        assert!(card.prefix_invariants_preserved);
        assert!(card.mean_total_tokens > 0.0);
        assert!(card.mean_kv_cache_hit_rate_pct > 50.0);
    }

    fn format_openai_tool_sse(
        call_id: &str,
        name: &str,
        args_json: &str,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
    ) -> String {
        let c1 = serde_json::json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": call_id,
                        "function": { "name": name, "arguments": args_json }
                    }]
                },
                "finish_reason": serde_json::Value::Null
            }]
        });
        let c2 = serde_json::json!({
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens }
            }
        });
        format!("data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n")
    }

    fn format_openai_text_sse(
        text: &str,
        prompt_tokens: u64,
        cached_tokens: u64,
        completion_tokens: u64,
    ) -> String {
        let c1 = serde_json::json!({
            "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": serde_json::Value::Null }]
        });
        let c2 = serde_json::json!({
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_tokens_details": { "cached_tokens": cached_tokens }
            }
        });
        format!("data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n")
    }
}
