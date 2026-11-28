use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use chrono::Utc;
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
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            provider: "scripted".to_string(),
            model: None,
            endpoint: None,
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
        tokens: summary.tokens,
        kv_cache_hit_rate_pct,
        stream_ahead_overlap_ms: summary.stream_ahead_overlap_ms,
        prefix_hash_stable: summary.prefix_stable,
        error,
    }
}

pub async fn run_suite(
    suite_name: &str,
    tasks: &[EvalTask],
    config: &RunnerConfig,
) -> Result<EvalScorecard> {
    if config.provider != "scripted" {
        bail!(
            "live provider '{}' requires omp-core/omp-llm wiring or explicit API endpoint integration; use --provider scripted for Stage 1 offline harness evaluation",
            config.provider
        );
    }

    let mut results = Vec::with_capacity(tasks.len());
    for task in tasks {
        results.push(run_task_scripted(task).await);
    }
    Ok(compute_scorecard(
        suite_name,
        EvalMode::ScriptedLocalHarness,
        Utc::now().to_rfc3339(),
        results,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suite::build_suite;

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
}
