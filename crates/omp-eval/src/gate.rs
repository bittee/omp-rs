use serde::{Deserialize, Serialize};

use crate::metrics::{EvalMode, EvalScorecard};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineReference {
    pub name: String,
    pub is_live_llm_baseline: bool,
    pub pass_at_1_pct: f64,
    pub median_wall_s: f64,
    pub median_local_overhead_ms: Option<f64>,
    pub mean_total_tokens: f64,
    pub mean_kv_cache_hit_rate_pct: f64,
}

impl BaselineReference {
    pub fn pi_132s() -> Self {
        Self {
            name: "pi-132s".to_string(),
            is_live_llm_baseline: true,
            pass_at_1_pct: 70.0,
            median_wall_s: 132.2,
            median_local_overhead_ms: None,
            mean_total_tokens: 18_500.0,
            mean_kv_cache_hit_rate_pct: 75.0,
        }
    }

    pub fn omp_272s() -> Self {
        Self {
            name: "omp-272s".to_string(),
            is_live_llm_baseline: true,
            pass_at_1_pct: 72.0,
            median_wall_s: 272.4,
            median_local_overhead_ms: None,
            mean_total_tokens: 24_600.0,
            mean_kv_cache_hit_rate_pct: 48.0,
        }
    }

    pub fn from_scorecard(name: impl Into<String>, card: &EvalScorecard) -> Self {
        Self {
            name: name.into(),
            is_live_llm_baseline: card.mode == EvalMode::LiveLlm,
            pass_at_1_pct: card.pass_at_1_pct,
            median_wall_s: card.median_wall_s,
            median_local_overhead_ms: Some(card.median_local_overhead_ms),
            mean_total_tokens: card.mean_total_tokens,
            mean_kv_cache_hit_rate_pct: card.mean_kv_cache_hit_rate_pct,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatePolicy {
    pub max_pass_drop_pct: f64,
    pub max_wall_regression_ratio: f64,
    pub max_local_overhead_regression_ratio: f64,
    pub max_token_regression_ratio: f64,
    pub min_kv_cache_hit_rate_pct: f64,
    pub pass_gain_tradeoff_pct: f64,
    pub max_tradeoff_regression_ratio: f64,
}

impl Default for GatePolicy {
    fn default() -> Self {
        Self {
            max_pass_drop_pct: 0.0,
            max_wall_regression_ratio: 1.02,
            max_local_overhead_regression_ratio: 1.15,
            max_token_regression_ratio: 1.02,
            min_kv_cache_hit_rate_pct: 90.0,
            pass_gain_tradeoff_pct: 3.0,
            max_tradeoff_regression_ratio: 1.10,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateVerdict {
    pub passed: bool,
    pub baseline_name: String,
    pub failures: Vec<String>,
    pub notes: Vec<String>,
}

pub fn evaluate_gate(
    baseline: &BaselineReference,
    candidate: &EvalScorecard,
    policy: &GatePolicy,
) -> GateVerdict {
    let mut failures = Vec::new();
    let mut notes = Vec::new();

    if candidate.task_count == 0 {
        failures.push("candidate scorecard evaluated 0 tasks".to_string());
    }

    if !candidate.prefix_invariants_preserved {
        failures.push(
            "KV-cache prefix immutability invariant violated on one or more tasks".to_string(),
        );
    }

    let pass_delta = candidate.pass_at_1_pct - baseline.pass_at_1_pct;
    if pass_delta < -policy.max_pass_drop_pct {
        failures.push(format!(
            "Pass@1 regressed: {:.2}% < baseline {:.2}% (delta {:+.2}%)",
            candidate.pass_at_1_pct, baseline.pass_at_1_pct, pass_delta
        ));
    }

    if candidate.mean_kv_cache_hit_rate_pct < policy.min_kv_cache_hit_rate_pct {
        failures.push(format!(
            "KV-cache hit rate {:.2}% below floor {:.2}%",
            candidate.mean_kv_cache_hit_rate_pct, policy.min_kv_cache_hit_rate_pct
        ));
    }

    let offsetting_pass_gain = pass_delta >= policy.pass_gain_tradeoff_pct;
    let wall_limit = if offsetting_pass_gain {
        policy.max_tradeoff_regression_ratio
    } else {
        policy.max_wall_regression_ratio
    };
    let token_limit = if offsetting_pass_gain {
        policy.max_tradeoff_regression_ratio
    } else {
        policy.max_token_regression_ratio
    };

    if baseline.mean_total_tokens > 0.0 {
        let token_ratio = candidate.mean_total_tokens / baseline.mean_total_tokens;
        if token_ratio > token_limit {
            failures.push(format!(
                "Mean tokens regressed: {:.1} vs baseline {:.1} ({:.3}x > limit {:.3}x)",
                candidate.mean_total_tokens, baseline.mean_total_tokens, token_ratio, token_limit
            ));
        }
    }

    if candidate.mode == EvalMode::LiveLlm || !baseline.is_live_llm_baseline {
        if baseline.median_wall_s > 0.0 {
            let wall_ratio = candidate.median_wall_s / baseline.median_wall_s;
            if wall_ratio > wall_limit {
                failures.push(format!(
                    "Median wall-clock regressed: {:.3}s vs baseline {:.3}s ({:.3}x > limit {:.3}x)",
                    candidate.median_wall_s, baseline.median_wall_s, wall_ratio, wall_limit
                ));
            }
        }
        if let Some(base_local) = baseline.median_local_overhead_ms
            && base_local > 0.0
        {
            let local_ratio = candidate.median_local_overhead_ms / base_local;
            if local_ratio > policy.max_local_overhead_regression_ratio {
                failures.push(format!(
                    "Median local overhead regressed: {:.2}ms vs baseline {:.2}ms ({:.3}x > limit {:.3}x)",
                    candidate.median_local_overhead_ms,
                    base_local,
                    local_ratio,
                    policy.max_local_overhead_regression_ratio
                ));
            }
        }
    } else {
        notes.push(format!(
            "Candidate ran in ScriptedLocalHarness mode (median local overhead {:.2}ms); live LLM wall-clock comparison against '{}' ({:.1}s) requires --provider live HTTP execution.",
            candidate.median_local_overhead_ms, baseline.name, baseline.median_wall_s
        ));
    }

    GateVerdict {
        passed: failures.is_empty(),
        baseline_name: baseline.name.clone(),
        failures,
        notes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{
        TaskCategory, TaskResult, TimingBreakdown, TokenBreakdown, compute_scorecard,
    };

    fn sample_card(
        mode: EvalMode,
        pass_count: usize,
        wall_ms: f64,
        total_in: u64,
        cached_in: u64,
    ) -> EvalScorecard {
        let mut results = Vec::new();
        for i in 0..10 {
            results.push(TaskResult {
                task_id: format!("task-{i}"),
                category: TaskCategory::SingleFileBugFix,
                passed: i < pass_count,
                turns: 3,
                timings: TimingBreakdown {
                    ttft_ms: 200.0,
                    llm_gen_ms: 800.0,
                    tool_exec_ms: 4.0,
                    verify_ms: 10.0,
                    local_overhead_ms: 4.0,
                    total_wall_ms: wall_ms,
                },
                tokens: TokenBreakdown {
                    input_tokens: total_in,
                    cached_input_tokens: cached_in,
                    output_tokens: 400,
                },
                kv_cache_hit_rate_pct: (cached_in as f64 / total_in as f64) * 100.0,
                stream_ahead_overlap_ms: 150.0,
                prefix_hash_stable: true,
                advisor_interventions: 0,
                advisor_catches: 0,
                loop_detections: 0,
                estimated_cost_usd: 0.0,
                error: None,
            });
        }
        compute_scorecard("test", mode, "2026-11-27T00:00:00Z", results)
    }

    #[test]
    fn gate_rejects_pass_drop_and_cache_drop() {
        let baseline = BaselineReference::pi_132s();
        let bad_pass = sample_card(EvalMode::LiveLlm, 6, 80_000.0, 10_000, 9_500);
        let verdict = evaluate_gate(&baseline, &bad_pass, &GatePolicy::default());
        assert!(!verdict.passed);
        assert!(
            verdict
                .failures
                .iter()
                .any(|f| f.contains("Pass@1 regressed"))
        );

        let bad_cache = sample_card(EvalMode::LiveLlm, 8, 80_000.0, 10_000, 7_000);
        let verdict2 = evaluate_gate(&baseline, &bad_cache, &GatePolicy::default());
        assert!(!verdict2.passed);
        assert!(
            verdict2
                .failures
                .iter()
                .any(|f| f.contains("KV-cache hit rate"))
        );
    }

    #[test]
    fn gate_allows_modest_token_tradeoff_when_pass_improves_significantly() {
        let baseline = BaselineReference::pi_132s();
        // Pass@1 = 80% (+10% over 70%), wall = 100s (< 132.2s), tokens = 19_400 (+4.8% < 10% tradeoff cap)
        let card = sample_card(EvalMode::LiveLlm, 8, 100_000.0, 19_000, 18_000);
        let verdict = evaluate_gate(&baseline, &card, &GatePolicy::default());
        assert!(verdict.passed, "expected pass, got {:?}", verdict.failures);
    }

    #[test]
    fn gate_passes_when_fast_and_high_cache_hit() {
        let baseline = BaselineReference::pi_132s();
        let card = sample_card(EvalMode::LiveLlm, 9, 65_000.0, 11_000, 10_450);
        let verdict = evaluate_gate(&baseline, &card, &GatePolicy::default());
        assert!(verdict.passed, "failures: {:?}", verdict.failures);
    }
}
