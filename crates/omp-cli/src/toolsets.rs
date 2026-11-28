use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use omp_core::error::{OmpError, Result};
use omp_daemon::{McpRegistry, McpServerConfig};
use omp_lsp::{DapLaunchConfig, DapSessionManager, Position, SourceBreakpoint, WriteGatedLsp};
use omp_memory::{MemoryStore, MemoryTier, NewMemory, RecallQuery};
use serde_json::{Value, json};
use uuid::Uuid;

/// Dispatches `load_toolset("dap", op, args)` to [`DapSessionManager`].
pub async fn dispatch_dap_op<F>(
    dap: &DapSessionManager,
    workspace_root: &Path,
    op: &str,
    args: &Value,
    resolve_path: F,
) -> Result<Value>
where
    F: Fn(&str) -> Result<PathBuf>,
{
    match op {
        "launch" => launch_dap(dap, workspace_root, args, &resolve_path).await,
        "set_breakpoint" | "set_breakpoints" => {
            let sid = required_str(args, &["session_id", "sessionId"], "dap")?;
            let path_raw = required_str(args, &["path", "source"], "dap")?;
            let full_path = resolve_path(path_raw)?;
            let bps = parse_source_breakpoints(args)?;
            let verified = dap
                .set_breakpoints(sid, &full_path, &bps)
                .await
                .map_err(|e| map_lsp_err(&e))?;
            Ok(serde_json::to_value(verified)?)
        }
        "continue" | "continue_exec" => {
            let sid = required_str(args, &["session_id", "sessionId"], "dap")?;
            let thread_id = args.get("thread_id").and_then(Value::as_i64).unwrap_or(1);
            let res = dap
                .continue_exec(sid, thread_id)
                .await
                .map_err(|e| map_lsp_err(&e))?;
            Ok(serde_json::to_value(res)?)
        }
        "stack_trace" => {
            let sid = required_str(args, &["session_id", "sessionId"], "dap")?;
            let thread_id = args.get("thread_id").and_then(Value::as_i64).unwrap_or(1);
            let start_frame = args
                .get("start_frame")
                .and_then(Value::as_u64)
                .map(|v| u32::try_from(v).unwrap_or(u32::MAX));
            let levels = args
                .get("levels")
                .and_then(Value::as_u64)
                .map(|v| u32::try_from(v).unwrap_or(u32::MAX));
            let frames = dap
                .stack_trace(sid, thread_id, start_frame, levels)
                .await
                .map_err(|e| map_lsp_err(&e))?;
            Ok(serde_json::to_value(frames)?)
        }
        "eval" | "evaluate" => {
            let sid = required_str(args, &["session_id", "sessionId"], "dap")?;
            let expr = required_str(args, &["expression", "expr"], "dap")?;
            let frame_id = args.get("frame_id").and_then(Value::as_i64);
            let context = opt_str(args, &["context"]);
            let res = dap
                .evaluate(sid, expr, frame_id, context)
                .await
                .map_err(|e| map_lsp_err(&e))?;
            Ok(serde_json::to_value(res)?)
        }
        "disconnect" => {
            let sid = required_str(args, &["session_id", "sessionId"], "dap")?;
            let terminate = args
                .get("terminate")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            dap.disconnect(sid, terminate)
                .await
                .map_err(|e| map_lsp_err(&e))?;
            Ok(json!({ "session_id": sid, "disconnected": true }))
        }
        "list" | "sessions" => Ok(json!({ "sessions": dap.list_sessions() })),
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!("unknown dap operation '{other}'"),
        }),
    }
}

async fn launch_dap<F>(
    dap: &DapSessionManager,
    workspace_root: &Path,
    args: &Value,
    resolve_path: F,
) -> Result<Value>
where
    F: Fn(&str) -> Result<PathBuf>,
{
    let adapter_command = required_str(args, &["adapter_command", "adapter"], "dap")?.to_string();
    let program = required_str(args, &["program"], "dap")?.to_string();
    let adapter_id = opt_str(args, &["adapter_id"]).unwrap_or("lldb").to_string();
    let adapter_args = opt_string_vec(args, "adapter_args");
    let prog_args = opt_string_vec(args, "args");
    let cwd = match opt_str(args, &["cwd"]) {
        Some(raw) => Some(resolve_path(raw)?),
        None => Some(workspace_root.to_path_buf()),
    };
    let env = args
        .get("env")
        .and_then(Value::as_object)
        .map(|obj| {
            obj.iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect::<BTreeMap<String, String>>()
        })
        .unwrap_or_default();
    let stop_on_entry = args
        .get("stop_on_entry")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let session_id = opt_str(args, &["session_id", "sessionId"]).map_or_else(
        || format!("dap_{}", Uuid::new_v4().simple()),
        str::to_string,
    );

    let cfg = DapLaunchConfig {
        adapter_command,
        adapter_args,
        adapter_id,
        program,
        args: prog_args,
        cwd,
        env,
        stop_on_entry,
        extra_launch_args: args.get("extra_launch_args").cloned(),
    };
    let launched = dap
        .launch(session_id, &cfg)
        .await
        .map_err(|e| map_lsp_err(&e))?;
    Ok(json!({ "session_id": launched, "status": "launched" }))
}

/// Dispatches `load_toolset("lsp", op, args)` to [`WriteGatedLsp`].
pub async fn dispatch_lsp_op<F>(
    lsp: &WriteGatedLsp,
    workspace_root: &Path,
    op: &str,
    args: &Value,
    resolve_path: F,
) -> Result<Value>
where
    F: Fn(&str) -> Result<PathBuf>,
{
    match op {
        "diagnostics" => {
            if let Some(path_raw) = opt_str(args, &["path"]) {
                let full_path = resolve_path(path_raw)?;
                if args.get("cached").and_then(Value::as_bool) == Some(true) {
                    let cached = lsp.current_diagnostics(&full_path.to_string_lossy());
                    return Ok(serde_json::to_value(cached)?);
                }
                let report = lsp.check_paths(workspace_root, &[full_path]).await;
                let summary = report.format_for_llm();
                return Ok(json!({
                    "report": report,
                    "summary": summary
                }));
            }
            Ok(serde_json::to_value(lsp.status())?)
        }
        "batch_check" => {
            let raw_paths = opt_string_vec(args, "paths");
            let mut full_paths = Vec::with_capacity(raw_paths.len());
            for p in raw_paths {
                full_paths.push(resolve_path(&p)?);
            }
            let report = lsp.check_paths(workspace_root, &full_paths).await;
            let summary = report.format_for_llm();
            Ok(json!({
                "report": report,
                "summary": summary
            }))
        }
        "rename" => {
            let path_raw = required_str(args, &["path"], "lsp")?;
            let full_path = resolve_path(path_raw)?;
            let line =
                args.get("line")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| OmpError::InvalidArgs {
                        tool: "load_toolset".to_string(),
                        message: "lsp rename requires integer 'line'".to_string(),
                    })?;
            let character = args
                .get("character")
                .or_else(|| args.get("col"))
                .and_then(Value::as_u64)
                .ok_or_else(|| OmpError::InvalidArgs {
                    tool: "load_toolset".to_string(),
                    message: "lsp rename requires integer 'character'".to_string(),
                })?;
            let new_name = required_str(args, &["new_name", "newName"], "lsp")?;
            let pos = Position::new(
                u32::try_from(line).unwrap_or(u32::MAX),
                u32::try_from(character).unwrap_or(u32::MAX),
            );
            let edit = lsp
                .rename(workspace_root, &full_path, pos, new_name)
                .await
                .map_err(|e| map_lsp_err(&e))?;
            Ok(serde_json::to_value(edit)?)
        }
        "status" => Ok(serde_json::to_value(lsp.status())?),
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!(
                "unknown lsp operation '{other}'; expected diagnostics, batch_check, rename, or status"
            ),
        }),
    }
}

/// Dispatches `load_toolset("memory", op, args)` to [`MemoryStore`].
pub fn dispatch_memory_op(
    store: &Arc<MemoryStore>,
    session_id: &str,
    op: &str,
    args: &Value,
) -> Result<Value> {
    match op {
        "retain" => {
            let content = required_str(args, &["content"], "memory")?.to_string();
            let tier = parse_memory_tier(opt_str(args, &["tier"]).unwrap_or("episodic"))?;
            let mut mem = NewMemory::new(tier, content).with_session_id(session_id);
            if let Some(title) = opt_str(args, &["title"]) {
                mem = mem.with_title(title);
            }
            let tags = opt_string_vec(args, "tags");
            if !tags.is_empty() {
                mem = mem.with_tags(tags);
            }
            if let Some(source) = opt_str(args, &["source"]) {
                mem = mem.with_source(source);
            }
            if let Some(imp) = args.get("importance").and_then(Value::as_f64) {
                mem = mem.with_importance(imp as f32);
            }
            let rec = store.retain(mem).map_err(|e| map_mem_err(&e))?;
            Ok(serde_json::to_value(rec)?)
        }
        "learn" => {
            let title = opt_str(args, &["title"]).unwrap_or("lesson");
            let lesson = required_str(args, &["content", "rule", "lesson"], "memory")?;
            let tags = opt_string_vec(args, "tags");
            let rec = store
                .learn(title, lesson, tags, Some(session_id.to_string()))
                .map_err(|e| map_mem_err(&e))?;
            Ok(serde_json::to_value(rec)?)
        }
        "recall" => {
            let query_text = required_str(args, &["query"], "memory")?;
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map_or(10, |v| usize::try_from(v).unwrap_or(10).max(1));
            let mut q = RecallQuery::new(query_text).with_limit(limit);
            let tier_strs = opt_string_vec(args, "tiers");
            if !tier_strs.is_empty() {
                let mut tiers = Vec::with_capacity(tier_strs.len());
                for t in &tier_strs {
                    tiers.push(parse_memory_tier(t)?);
                }
                q = q.with_tiers(tiers);
            }
            let tags = opt_string_vec(args, "tags");
            if !tags.is_empty() {
                q = q.with_tags(tags);
            }
            if let Some(sid) = opt_str(args, &["session_id"]) {
                q = q.with_session_id(sid);
            }
            if let Some(inc) = args.get("include_superseded").and_then(Value::as_bool) {
                q = q.with_include_superseded(inc);
            }
            if let Some(min_s) = args.get("min_score").and_then(Value::as_f64) {
                q = q.with_min_score(min_s);
            }
            let hits = store.recall(q).map_err(|e| map_mem_err(&e))?;
            Ok(serde_json::to_value(hits)?)
        }
        "supersede" => {
            let old_id = required_str(args, &["old_id", "id"], "memory")?;
            let content = required_str(args, &["content", "replacement"], "memory")?;
            let tier = parse_memory_tier(opt_str(args, &["tier"]).unwrap_or("fact"))?;
            let mut mem = NewMemory::new(tier, content).with_session_id(session_id);
            if let Some(title) = opt_str(args, &["title"]) {
                mem = mem.with_title(title);
            }
            let tags = opt_string_vec(args, "tags");
            if !tags.is_empty() {
                mem = mem.with_tags(tags);
            }
            let rec = store.supersede(old_id, mem).map_err(|e| map_mem_err(&e))?;
            Ok(serde_json::to_value(rec)?)
        }
        "stats" => {
            let stats = store.stats().map_err(|e| map_mem_err(&e))?;
            Ok(serde_json::to_value(stats)?)
        }
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!(
                "unknown memory operation '{other}'; expected retain, learn, recall, supersede, or stats"
            ),
        }),
    }
}

/// Dispatches `load_toolset("mcp", op, args)` to [`McpRegistry`].
pub async fn dispatch_mcp_op<F>(
    mcp: &McpRegistry,
    workspace_root: &Path,
    op: &str,
    args: &Value,
    resolve_path: F,
) -> Result<Value>
where
    F: Fn(&str) -> Result<PathBuf>,
{
    match op {
        "connect" => {
            let name = required_str(args, &["name", "server"], "mcp")?;
            let command = required_str(args, &["command"], "mcp")?;
            let cmd_args = opt_string_vec(args, "args");
            let mut cfg = McpServerConfig::new(name, command, cmd_args);
            cfg.cwd = match opt_str(args, &["cwd"]) {
                Some(raw) => Some(resolve_path(raw)?),
                None => Some(workspace_root.to_path_buf()),
            };
            if let Some(timeout_ms) = args.get("timeout_ms").and_then(Value::as_u64) {
                cfg.timeout_ms = timeout_ms;
            }
            if let Some(env_obj) = args.get("env").and_then(Value::as_object) {
                for (k, v) in env_obj {
                    if let Some(s) = v.as_str() {
                        cfg.env.insert(k.clone(), s.to_string());
                    }
                }
            }
            let summary = mcp.connect(cfg).await.map_err(|e| map_mcp_err(&e))?;
            Ok(serde_json::to_value(summary)?)
        }
        "list_tools" => {
            let server = opt_str(args, &["server", "name"]);
            let tools = mcp.list_tools(server).await.map_err(|e| map_mcp_err(&e))?;
            Ok(serde_json::to_value(tools)?)
        }
        "call" => {
            let server = required_str(args, &["server", "name"], "mcp")?;
            let tool = required_str(args, &["tool"], "mcp")?;
            let arguments = args.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let res = mcp
                .call_tool(server, tool, arguments)
                .await
                .map_err(|e| map_mcp_err(&e))?;
            Ok(serde_json::to_value(res)?)
        }
        "disconnect" => {
            let server = required_str(args, &["server", "name"], "mcp")?;
            let removed = mcp.disconnect(server).await;
            Ok(json!({ "server": server, "disconnected": removed }))
        }
        "list_servers" => Ok(serde_json::to_value(mcp.list_servers())?),
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!(
                "unknown mcp operation '{other}'; expected connect, list_tools, call, disconnect, or list_servers"
            ),
        }),
    }
}

fn parse_source_breakpoints(args: &Value) -> Result<Vec<SourceBreakpoint>> {
    if let Some(arr) = args.get("breakpoints").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for entry in arr {
            let bp: SourceBreakpoint = serde_json::from_value(entry.clone())?;
            out.push(bp);
        }
        return Ok(out);
    }
    if let Some(lines) = args.get("lines").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(lines.len());
        for l in lines {
            if let Some(num) = l.as_u64() {
                out.push(SourceBreakpoint::line(u32::try_from(num).unwrap_or(1)));
            }
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }
    if let Some(line) = args.get("line").and_then(Value::as_u64) {
        return Ok(vec![SourceBreakpoint::line(
            u32::try_from(line).unwrap_or(1),
        )]);
    }
    Err(OmpError::InvalidArgs {
        tool: "load_toolset".to_string(),
        message: "dap set_breakpoint requires 'line', 'lines', or 'breakpoints'".to_string(),
    })
}

fn parse_memory_tier(raw: &str) -> Result<MemoryTier> {
    MemoryTier::parse(raw).map_err(|e| OmpError::InvalidArgs {
        tool: "load_toolset".to_string(),
        message: e.to_string(),
    })
}

fn opt_str<'a>(args: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| args.get(*k).and_then(Value::as_str))
}

fn required_str<'a>(args: &'a Value, keys: &[&str], provider: &str) -> Result<&'a str> {
    opt_str(args, keys).ok_or_else(|| OmpError::InvalidArgs {
        tool: "load_toolset".to_string(),
        message: format!("{provider} op missing required string arg (one of {keys:?})"),
    })
}

fn opt_string_vec(args: &Value, key: &str) -> Vec<String> {
    args.get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn map_lsp_err(err: &omp_lsp::LspError) -> OmpError {
    OmpError::Provider {
        provider: "omp-lsp".to_string(),
        message: err.to_string(),
    }
}

fn map_mem_err(err: &omp_memory::MemoryError) -> OmpError {
    OmpError::Session(err.to_string())
}

fn map_mcp_err(err: &omp_daemon::McpError) -> OmpError {
    OmpError::Provider {
        provider: "omp-mcp".to_string(),
        message: err.to_string(),
    }
}
