use std::fs;
use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use omp_eval::gate::{BaselineReference, GatePolicy, evaluate_gate};
use omp_eval::metrics::EvalScorecard;
use omp_eval::runner::{RunnerConfig, run_suite};
use omp_eval::suite::build_suite;

#[derive(Debug, Parser)]
#[command(
    name = "omp-eval",
    about = "omp-rs automated coding benchmark & regression gate"
)]
struct Cli {
    #[arg(long, default_value = "core-30")]
    suite: String,

    #[arg(long, default_value = "scripted")]
    provider: String,

    #[arg(long)]
    model: Option<String>,

    #[arg(long)]
    endpoint: Option<String>,

    #[arg(long, default_value = "pi-132s")]
    compare_baseline: String,

    #[arg(long)]
    baseline_file: Option<PathBuf>,

    #[arg(long)]
    json_out: Option<PathBuf>,

    #[arg(long)]
    strict_kv_floor: Option<f64>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let tasks = build_suite(&cli.suite);
    let config = RunnerConfig {
        provider: cli.provider,
        model: cli.model,
        endpoint: cli.endpoint,
        api_key: None,
    };
    let scorecard = run_suite(&cli.suite, &tasks, &config).await?;

    if let Some(path) = &cli.json_out {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, serde_json::to_string_pretty(&scorecard)?)?;
    }

    let baseline = if let Some(path) = &cli.baseline_file {
        let raw = fs::read_to_string(path)?;
        let prev: EvalScorecard = serde_json::from_str(&raw)?;
        BaselineReference::from_scorecard(path.display().to_string(), &prev)
    } else if cli.compare_baseline == "omp-272s" {
        BaselineReference::omp_272s()
    } else {
        BaselineReference::pi_132s()
    };

    let mut policy = GatePolicy::default();
    if let Some(floor) = cli.strict_kv_floor {
        policy.min_kv_cache_hit_rate_pct = floor;
    } else if scorecard.mode == omp_eval::metrics::EvalMode::ScriptedLocalHarness {
        // In cold 2-turn harness tasks, turn 0 is uncached prefix + turn 1 hits cache (~50-65% single-session),
        // while multi-turn (>4 turns) or warm session prefix exceeds 90%. Allow explicit override via --strict-kv-floor.
        policy.min_kv_cache_hit_rate_pct = 45.0;
    }

    let verdict = evaluate_gate(&baseline, &scorecard, &policy);

    println!("=== omp-eval Scorecard ({}) ===", scorecard.suite_name);
    println!("Mode:                     {:?}", scorecard.mode);
    println!(
        "Pass@1:                   {:.2}% ({}/{})",
        scorecard.pass_at_1_pct, scorecard.passed_count, scorecard.task_count
    );
    println!(
        "Median Local Overhead:    {:.3} ms",
        scorecard.median_local_overhead_ms
    );
    println!(
        "P95 Local Overhead:       {:.3} ms",
        scorecard.p95_local_overhead_ms
    );
    println!("Median Wall Time:         {:.4} s", scorecard.median_wall_s);
    println!(
        "Mean Total Tokens/Task:   {:.1}",
        scorecard.mean_total_tokens
    );
    println!(
        "Avg Turns / Task:         {:.2}",
        scorecard.avg_turns_per_task
    );
    println!(
        "Advisor Interventions:    {} (catches: {}) | Loop Detections: {}",
        scorecard.advisor_interventions, scorecard.advisor_catches, scorecard.loop_detections
    );
    println!(
        "Estimated Cost (USD):     ${:.4}",
        scorecard.total_estimated_cost_usd
    );
    println!(
        "Mean Uncached Tokens:     {:.1}",
        scorecard.mean_uncached_tokens
    );
    println!(
        "Mean KV-Cache Hit Rate:   {:.2}%",
        scorecard.mean_kv_cache_hit_rate_pct
    );
    println!(
        "Stream-Ahead Overlap:     {:.3} ms",
        scorecard.mean_stream_ahead_overlap_ms
    );
    println!(
        "Prefix Invariant Stable:  {}",
        scorecard.prefix_invariants_preserved
    );
    println!(
        "Gate vs '{}': {}",
        verdict.baseline_name,
        if verdict.passed { "PASS" } else { "FAIL" }
    );
    for note in &verdict.notes {
        println!("  [note] {note}");
    }
    for fail in &verdict.failures {
        println!("  [fail] {fail}");
    }

    if !verdict.passed {
        std::process::exit(1);
    }
    Ok(())
}
