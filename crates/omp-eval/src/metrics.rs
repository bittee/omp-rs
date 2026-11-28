use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskCategory {
    SingleFileBugFix,
    MultiFileRefactor,
    NewFeature,
    RuntimeDebugging,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalMode {
    ScriptedLocalHarness,
    LiveLlm,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TimingBreakdown {
    pub ttft_ms: f64,
    pub llm_gen_ms: f64,
    pub tool_exec_ms: f64,
    pub verify_ms: f64,
    pub local_overhead_ms: f64,
    pub total_wall_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenBreakdown {
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub output_tokens: u64,
}

impl TokenBreakdown {
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }

    pub fn uncached_tokens(&self) -> u64 {
        self.input_tokens.saturating_sub(self.cached_input_tokens) + self.output_tokens
    }

    pub fn kv_cache_hit_rate_pct(&self) -> f64 {
        if self.input_tokens == 0 {
            0.0
        } else {
            (self.cached_input_tokens as f64 / self.input_tokens as f64) * 100.0
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResult {
    pub task_id: String,
    pub category: TaskCategory,
    pub passed: bool,
    pub turns: usize,
    pub timings: TimingBreakdown,
    pub tokens: TokenBreakdown,
    pub kv_cache_hit_rate_pct: f64,
    pub stream_ahead_overlap_ms: f64,
    pub prefix_hash_stable: bool,
    #[serde(default)]
    pub advisor_interventions: usize,
    #[serde(default)]
    pub advisor_catches: usize,
    #[serde(default)]
    pub loop_detections: usize,
    #[serde(default)]
    pub estimated_cost_usd: f64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalScorecard {
    pub suite_name: String,
    pub mode: EvalMode,
    pub timestamp: String,
    pub task_count: usize,
    pub passed_count: usize,
    pub pass_at_1_pct: f64,
    pub avg_turns_per_task: f64,
    pub median_wall_s: f64,
    pub p95_wall_s: f64,
    pub median_local_overhead_ms: f64,
    pub p95_local_overhead_ms: f64,
    pub mean_ttft_ms: f64,
    pub mean_llm_gen_ms: f64,
    pub mean_tool_exec_ms: f64,
    pub mean_verify_ms: f64,
    pub mean_total_tokens: f64,
    pub mean_uncached_tokens: f64,
    pub mean_kv_cache_hit_rate_pct: f64,
    pub mean_stream_ahead_overlap_ms: f64,
    pub advisor_interventions: usize,
    pub advisor_catches: usize,
    pub loop_detections: usize,
    pub total_estimated_cost_usd: f64,
    pub prefix_invariants_preserved: bool,
    pub results: Vec<TaskResult>,
}

pub fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = pct.clamp(0.0, 100.0);
    if (clamped - 50.0).abs() < f64::EPSILON {
        let mid = sorted.len() / 2;
        if sorted.len().is_multiple_of(2) {
            return f64::midpoint(sorted[mid - 1], sorted[mid]);
        }
        return sorted[mid];
    }
    let rank = ((clamped / 100.0) * (sorted.len() as f64)).ceil() as usize;
    let idx = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[idx]
}

pub fn compute_scorecard(
    suite_name: impl Into<String>,
    mode: EvalMode,
    timestamp: impl Into<String>,
    results: Vec<TaskResult>,
) -> EvalScorecard {
    let task_count = results.len();
    let passed_count = results.iter().filter(|r| r.passed).count();
    let pass_at_1_pct = if task_count == 0 {
        0.0
    } else {
        (passed_count as f64 / task_count as f64) * 100.0
    };

    let mut walls_s: Vec<f64> = results
        .iter()
        .map(|r| r.timings.total_wall_ms / 1000.0)
        .collect();
    walls_s.sort_by(f64::total_cmp);

    let mut overheads_ms: Vec<f64> = results
        .iter()
        .map(|r| r.timings.local_overhead_ms)
        .collect();
    overheads_ms.sort_by(f64::total_cmp);

    let denom = task_count.max(1) as f64;
    let mean_ttft_ms = results.iter().map(|r| r.timings.ttft_ms).sum::<f64>() / denom;
    let mean_llm_gen_ms = results.iter().map(|r| r.timings.llm_gen_ms).sum::<f64>() / denom;
    let mean_tool_exec_ms = results.iter().map(|r| r.timings.tool_exec_ms).sum::<f64>() / denom;
    let mean_verify_ms = results.iter().map(|r| r.timings.verify_ms).sum::<f64>() / denom;

    let mean_total_tokens = results
        .iter()
        .map(|r| r.tokens.total_tokens() as f64)
        .sum::<f64>()
        / denom;
    let mean_uncached_tokens = results
        .iter()
        .map(|r| r.tokens.uncached_tokens() as f64)
        .sum::<f64>()
        / denom;
    let mean_kv_cache_hit_rate_pct =
        results.iter().map(|r| r.kv_cache_hit_rate_pct).sum::<f64>() / denom;
    let mean_stream_ahead_overlap_ms = results
        .iter()
        .map(|r| r.stream_ahead_overlap_ms)
        .sum::<f64>()
        / denom;

    let prefix_invariants_preserved = results.iter().all(|r| r.prefix_hash_stable);
    let avg_turns_per_task = results.iter().map(|r| r.turns as f64).sum::<f64>() / denom;
    let advisor_interventions = results.iter().map(|r| r.advisor_interventions).sum();
    let advisor_catches = results.iter().map(|r| r.advisor_catches).sum();
    let loop_detections = results.iter().map(|r| r.loop_detections).sum();
    let total_estimated_cost_usd = results.iter().map(|r| r.estimated_cost_usd).sum();

    EvalScorecard {
        suite_name: suite_name.into(),
        mode,
        timestamp: timestamp.into(),
        task_count,
        passed_count,
        pass_at_1_pct,
        avg_turns_per_task,
        median_wall_s: percentile(&walls_s, 50.0),
        p95_wall_s: percentile(&walls_s, 95.0),
        median_local_overhead_ms: percentile(&overheads_ms, 50.0),
        p95_local_overhead_ms: percentile(&overheads_ms, 95.0),
        mean_ttft_ms,
        mean_llm_gen_ms,
        mean_tool_exec_ms,
        mean_verify_ms,
        mean_total_tokens,
        mean_uncached_tokens,
        mean_kv_cache_hit_rate_pct,
        mean_stream_ahead_overlap_ms,
        advisor_interventions,
        advisor_catches,
        loop_detections,
        total_estimated_cost_usd,
        prefix_invariants_preserved,
        results,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_handles_even_odd_and_empty() {
        assert!((percentile(&[], 50.0) - 0.0).abs() < f64::EPSILON);
        assert!((percentile(&[42.0], 95.0) - 42.0).abs() < f64::EPSILON);
        assert!((percentile(&[10.0, 20.0, 30.0, 40.0], 50.0) - 25.0).abs() < f64::EPSILON);
        assert!((percentile(&[10.0, 20.0, 30.0], 50.0) - 20.0).abs() < f64::EPSILON);
        let vals: Vec<f64> = (1..=20).map(f64::from).collect();
        assert!((percentile(&vals, 95.0) - 19.0).abs() < f64::EPSILON);
    }

    #[test]
    fn token_breakdown_calculates_cache_hit_rate_and_uncached() {
        let tokens = TokenBreakdown {
            input_tokens: 10_000,
            cached_input_tokens: 9_200,
            output_tokens: 500,
        };
        assert_eq!(tokens.total_tokens(), 10_500);
        assert_eq!(tokens.uncached_tokens(), 1_300);
        assert!((tokens.kv_cache_hit_rate_pct() - 92.0).abs() < 0.001);
    }
}
