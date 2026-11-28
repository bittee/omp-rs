use std::io::IsTerminal;
use std::process::ExitCode;

use clap::Parser;
use omp_cli::modes::{
    Cli, ResolvedAction, build_status_report, execute_daemon_command, execute_init_command,
    execute_run_mode, format_status, render_repo_map,
};

fn main() -> ExitCode {
    // Parse CLI flags synchronously first so `--version` / `--help` finish in < 5ms
    // without initializing Tokio, SQLite, tracing, or HTTP client state.
    let cli = Cli::parse();

    let workspace_root = match &cli.workspace {
        Some(path) => path.clone(),
        None => match std::env::current_dir() {
            Ok(dir) => dir,
            Err(err) => {
                eprintln!("omp: failed to resolve workspace directory: {err}");
                return ExitCode::FAILURE;
            }
        },
    };

    let action = cli.resolve_action(std::io::stdout().is_terminal());
    match action {
        ResolvedAction::Status { json } => {
            let report = build_status_report(&workspace_root, cli.session_db.as_deref());
            match format_status(&report, json) {
                Ok(rendered) => {
                    println!("{rendered}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("omp: failed to serialize status: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        ResolvedAction::RepoMap { budget, path, json } => {
            match render_repo_map(&workspace_root, path.as_deref(), budget, json) {
                Ok(rendered) => {
                    println!("{rendered}");
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("omp: repo-map failed: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        ResolvedAction::Init { force, file } => {
            match execute_init_command(&workspace_root, &file, force) {
                Ok(path) => {
                    println!("Initialized {}", path.display());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("omp: init failed: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        ResolvedAction::Daemon(daemon_action) => {
            match execute_daemon_command(&workspace_root, &daemon_action) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("omp: daemon command failed: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        ResolvedAction::Run { mode, prompt } => {
            if std::env::var_os("OMP_LOG").is_some() {
                let _ = tracing_subscriber::fmt()
                    .with_env_filter(tracing_subscriber::EnvFilter::from_env("OMP_LOG"))
                    .with_writer(std::io::stderr)
                    .try_init();
            }
            match execute_run_mode(&cli, &workspace_root, mode, prompt) {
                Ok(()) => ExitCode::SUCCESS,
                Err(err) => {
                    eprintln!("omp: {err}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}
