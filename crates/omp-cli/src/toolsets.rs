use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use omp_core::error::{OmpError, Result};
use omp_core::skills::{SkillRegistry, load_project_context_hierarchy};
use omp_core::vfs::SecretMasker;
use omp_core::workflow::CapabilityMask;
use omp_daemon::{McpRegistry, McpServerConfig};
use omp_lsp::{DapLaunchConfig, DapSessionManager, Position, SourceBreakpoint, WriteGatedLsp};
use omp_memory::{MemoryStore, MemoryTier, NewMemory, RecallQuery};
use omp_plugin::{PluginError, PluginManager, PluginManifest};
use omp_toolsets::{
    BrowserSessionManager, DocsToolset, GitHubToolset, SshControlPool, SshSyncDirection, SshTarget,
    ToolsetError, WebSearchToolset,
};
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

/// Dispatches `load_toolset("browser", op, args)` to [`BrowserSessionManager`].
pub async fn dispatch_browser_op(
    browser: &BrowserSessionManager,
    op: &str,
    args: &Value,
) -> Result<Value> {
    match op {
        "connect" => {
            let endpoint = required_str(args, &["endpoint", "ws_url", "url"], "browser")?;
            let sid = opt_str(args, &["session_id", "sessionId"]);
            let connected = browser
                .connect(sid, endpoint)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(json!({ "session_id": connected, "status": "connected" }))
        }
        "launch" => {
            let sid = opt_str(args, &["session_id", "sessionId"]);
            let headless = args
                .get("headless")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let port = args
                .get("port")
                .and_then(Value::as_u64)
                .and_then(|v| u16::try_from(v).ok());
            let launched = browser
                .launch_and_connect(sid, headless, port)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(json!({ "session_id": launched, "status": "launched", "headless": headless }))
        }
        "close" => {
            let sid = required_str(args, &["session_id", "sessionId"], "browser")?;
            let closed = browser
                .close(sid)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(json!({ "session_id": sid, "closed": closed }))
        }
        "list" | "list_sessions" | "sessions" => {
            Ok(json!({ "sessions": browser.list_sessions().await }))
        }
        _ => dispatch_browser_page_op(browser, op, args).await,
    }
}

async fn dispatch_browser_page_op(
    browser: &BrowserSessionManager,
    op: &str,
    args: &Value,
) -> Result<Value> {
    let sid = required_str(args, &["session_id", "sessionId"], "browser")?;
    match op {
        "navigate" => {
            let url = required_str(args, &["url"], "browser")?;
            let res = browser
                .navigate(sid, url)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "click" => {
            let selector = required_str(args, &["selector"], "browser")?;
            let res = browser
                .click(sid, selector)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "eval_js" | "eval" => {
            let expr = required_str(args, &["expression", "expr", "script"], "browser")?;
            let await_promise = args
                .get("await_promise")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let res = browser
                .eval_js(sid, expr, await_promise)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(json!({ "value": res }))
        }
        "screenshot" => {
            let full_page = args
                .get("full_page")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let res = browser
                .screenshot(sid, full_page)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "dom_snapshot" | "snapshot" => {
            let max_chars = args
                .get("max_chars")
                .and_then(Value::as_u64)
                .map_or(32_768, |v| usize::try_from(v).unwrap_or(32_768).max(1));
            let res = browser
                .dom_snapshot(sid, max_chars)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "console" | "console_messages" => {
            let msgs = browser
                .console_messages(sid)
                .await
                .map_err(|e| map_toolset_err("omp-browser", &e))?;
            Ok(json!({ "messages": msgs }))
        }
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!(
                "unknown browser operation '{other}'; expected connect, launch, navigate, click, eval_js, screenshot, dom_snapshot, console, close, or list"
            ),
        }),
    }
}

/// Dispatches `load_toolset("ssh", op, args)` to [`SshControlPool`].
pub async fn dispatch_ssh_op(
    ssh: &SshControlPool,
    workspace_root: &Path,
    op: &str,
    args: &Value,
) -> Result<Value> {
    let target = parse_ssh_target(args)?;
    match op {
        "exec" => {
            let command = required_str(args, &["command", "cmd"], "ssh")?;
            let timeout_secs = args.get("timeout_secs").and_then(Value::as_u64);
            let res = ssh
                .exec(&target, command, timeout_secs)
                .await
                .map_err(|e| map_toolset_err("omp-ssh", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "read" => {
            let remote_path = required_str(args, &["remote_path", "path"], "ssh")?;
            let start_line = args
                .get("start_line")
                .and_then(Value::as_u64)
                .map_or(1, |v| usize::try_from(v).unwrap_or(1).max(1));
            let max_lines = args
                .get("max_lines")
                .and_then(Value::as_u64)
                .map_or(200, |v| usize::try_from(v).unwrap_or(200).max(1));
            let res = ssh
                .read(&target, remote_path, start_line, max_lines)
                .await
                .map_err(|e| map_toolset_err("omp-ssh", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "sync" => {
            let dir_str = opt_str(args, &["direction"]).unwrap_or("upload");
            let direction = match dir_str {
                "upload" => SshSyncDirection::Upload,
                "download" => SshSyncDirection::Download,
                other => {
                    return Err(OmpError::InvalidArgs {
                        tool: "load_toolset".to_string(),
                        message: format!(
                            "invalid ssh sync direction '{other}'; expected 'upload' or 'download'"
                        ),
                    });
                }
            };
            let local_path = required_str(args, &["local_path", "local"], "ssh")?;
            let remote_path = required_str(args, &["remote_path", "remote"], "ssh")?;
            let timeout_secs = args.get("timeout_secs").and_then(Value::as_u64);
            let res = ssh
                .sync(
                    &target,
                    workspace_root,
                    direction,
                    local_path,
                    remote_path,
                    timeout_secs,
                )
                .await
                .map_err(|e| map_toolset_err("omp-ssh", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "check" | "check_master" => {
            let active = ssh
                .check_master(&target)
                .await
                .map_err(|e| map_toolset_err("omp-ssh", &e))?;
            Ok(json!({ "target": target.destination(), "active": active }))
        }
        "close" | "close_master" => {
            ssh.close_master(&target)
                .await
                .map_err(|e| map_toolset_err("omp-ssh", &e))?;
            Ok(json!({ "target": target.destination(), "closed": true }))
        }
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!(
                "unknown ssh operation '{other}'; expected exec, read, sync, check, or close"
            ),
        }),
    }
}

/// Dispatches `load_toolset("docs", op, args)` to [`DocsToolset`].
pub async fn dispatch_docs_op(workspace_root: &Path, op: &str, args: &Value) -> Result<Value> {
    match op {
        "query_sqlite" => {
            let path = required_str(args, &["path", "db_path"], "docs")?;
            let sql = required_str(args, &["sql", "query"], "docs")?;
            let max_rows = args
                .get("max_rows")
                .and_then(Value::as_u64)
                .map_or(200, |v| usize::try_from(v).unwrap_or(200).max(1));
            let res = DocsToolset::query_sqlite(workspace_root, path, sql, max_rows)
                .map_err(|e| map_toolset_err("omp-docs", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "read_pdf" => {
            let path = required_str(args, &["path", "pdf_path"], "docs")?;
            let max_pages = args
                .get("max_pages")
                .and_then(Value::as_u64)
                .map_or(20, |v| usize::try_from(v).unwrap_or(20).max(1));
            let res = DocsToolset::read_pdf(workspace_root, path, max_pages)
                .map_err(|e| map_toolset_err("omp-docs", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "fetch_markdown" | "fetch" => {
            let url = required_str(args, &["url"], "docs")?;
            let max_bytes = args
                .get("max_bytes")
                .and_then(Value::as_u64)
                .map_or(256 * 1024, |v| {
                    usize::try_from(v).unwrap_or(256 * 1024).max(1)
                });
            let allow_private = args
                .get("allow_private")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let res = DocsToolset::fetch_markdown(url, max_bytes, allow_private)
                .await
                .map_err(|e| map_toolset_err("omp-docs", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!(
                "unknown docs operation '{other}'; expected query_sqlite, read_pdf, or fetch_markdown"
            ),
        }),
    }
}

/// Dispatches `load_toolset("plugin", op, args)` to [`PluginManager`].
pub fn dispatch_plugin_op<F>(
    plugins: &PluginManager,
    op: &str,
    args: &Value,
    resolve_path: F,
) -> Result<Value>
where
    F: Fn(&str) -> Result<PathBuf>,
{
    match op {
        "load" => load_plugin_from_args(plugins, args, resolve_path),
        "invoke" => invoke_plugin_from_args(plugins, args),
        "list" => Ok(json!({ "plugins": plugins.list() })),
        "get" => {
            let name = required_str(args, &["name", "plugin"], "plugin")?;
            Ok(serde_json::to_value(plugins.get(name))?)
        }
        "unload" => {
            let name = required_str(args, &["name", "plugin"], "plugin")?;
            let removed = plugins.unload(name).map_err(|e| map_plugin_err(&e))?;
            Ok(serde_json::to_value(removed)?)
        }
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!(
                "unknown plugin operation '{other}'; expected load, invoke, list, get, or unload"
            ),
        }),
    }
}

fn load_plugin_from_args<F>(plugins: &PluginManager, args: &Value, resolve_path: F) -> Result<Value>
where
    F: Fn(&str) -> Result<PathBuf>,
{
    let name = required_str(args, &["name", "plugin"], "plugin")?;
    let version = opt_str(args, &["version"]).unwrap_or("0.1.0");
    let description = opt_str(args, &["description"]).unwrap_or("");
    let mut manifest = PluginManifest::new(name, version, description);
    if let Some(caps_val) = args.get("capabilities") {
        let caps: CapabilityMask = serde_json::from_value(caps_val.clone())?;
        manifest = manifest.with_capabilities(caps);
    }
    if let Some(fuel) = args.get("fuel_limit").and_then(Value::as_u64) {
        manifest = manifest.with_fuel_limit(fuel);
    }
    if let Some(mem) = args
        .get("memory_limit_bytes")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
    {
        manifest = manifest.with_memory_limit_bytes(mem);
    }

    let info = if let Some(wat) = opt_str(args, &["wat"]) {
        plugins
            .load_wat(manifest, wat)
            .map_err(|e| map_plugin_err(&e))?
    } else if let Some(path_raw) = opt_str(args, &["path"]) {
        let full_path = resolve_path(path_raw)?;
        plugins
            .load_file(manifest, &full_path)
            .map_err(|e| map_plugin_err(&e))?
    } else {
        return Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: "plugin load requires either 'wat' source or workspace 'path'".to_string(),
        });
    };
    Ok(serde_json::to_value(info)?)
}

fn invoke_plugin_from_args(plugins: &PluginManager, args: &Value) -> Result<Value> {
    let name = required_str(args, &["name", "plugin"], "plugin")?;
    let func = required_str(args, &["func", "function"], "plugin")?;
    let abi = opt_str(args, &["abi"]).unwrap_or_else(|| {
        if args.get("arg0").is_some() || args.get("arg1").is_some() {
            "i32_pair"
        } else if args.get("input").is_some() {
            "json"
        } else {
            "i32_unit"
        }
    });
    match abi {
        "i32_pair" => {
            let lhs = args
                .get("arg0")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
                .unwrap_or(0);
            let rhs = args
                .get("arg1")
                .and_then(Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
                .unwrap_or(0);
            let res = plugins
                .invoke_i32_pair(name, func, lhs, rhs)
                .map_err(|e| map_plugin_err(&e))?;
            Ok(serde_json::to_value(res)?)
        }
        "i32_unit" => {
            let res = plugins
                .invoke_i32_unit(name, func)
                .map_err(|e| map_plugin_err(&e))?;
            Ok(serde_json::to_value(res)?)
        }
        "json" => {
            let input = args.get("input").cloned().unwrap_or_else(|| json!({}));
            let res = plugins
                .invoke_json(name, func, &input)
                .map_err(|e| map_plugin_err(&e))?;
            Ok(serde_json::to_value(res)?)
        }
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!("unknown plugin abi '{other}'; expected i32_pair, i32_unit, or json"),
        }),
    }
}

fn parse_ssh_target(args: &Value) -> Result<SshTarget> {
    let raw = required_str(args, &["target", "host"], "ssh")?;
    let mut target = SshTarget::parse(raw).map_err(|e| map_toolset_err("omp-ssh", &e))?;
    if let Some(user) = opt_str(args, &["user"]) {
        target = target
            .with_user(user)
            .map_err(|e| map_toolset_err("omp-ssh", &e))?;
    }
    if let Some(port) = args
        .get("port")
        .and_then(Value::as_u64)
        .and_then(|v| u16::try_from(v).ok())
    {
        target = target
            .with_port(port)
            .map_err(|e| map_toolset_err("omp-ssh", &e))?;
    }
    if let Some(id_file) = opt_str(args, &["identity_file"]) {
        target = target
            .with_identity_file(id_file)
            .map_err(|e| map_toolset_err("omp-ssh", &e))?;
    }
    Ok(target)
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

fn map_toolset_err(provider: &str, err: &ToolsetError) -> OmpError {
    OmpError::Provider {
        provider: provider.to_string(),
        message: err.to_string(),
    }
}

fn map_plugin_err(err: &PluginError) -> OmpError {
    OmpError::Provider {
        provider: "omp-plugin".to_string(),
        message: err.to_string(),
    }
}

/// Dispatches `load_toolset("skills", op, args)` for Agent Skills progressive disclosure.
pub fn dispatch_skills_op(
    skills: &SkillRegistry,
    activated: &parking_lot::RwLock<BTreeMap<String, String>>,
    workspace_root: &Path,
    op: &str,
    args: &Value,
) -> Result<Value> {
    match op {
        "list" => Ok(json!({
            "skills": skills.index()
        })),
        "activate" | "get" => {
            let name = required_str(args, &["name", "skill"], "skills")?;
            let doc = skills.get(name).ok_or_else(|| OmpError::InvalidArgs {
                tool: "load_toolset".to_string(),
                message: format!("unknown skill '{name}'"),
            })?;
            activated
                .write()
                .insert(doc.meta.name.clone(), doc.body.clone());
            Ok(json!({
                "activated": true,
                "name": doc.meta.name,
                "description": doc.meta.description,
                "body": doc.body
            }))
        }
        "match" => {
            let query = required_str(args, &["query", "prompt"], "skills")?;
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(3)
                .clamp(1, 10);
            let hits: Vec<Value> = skills
                .match_relevant(query, &[], limit)
                .into_iter()
                .map(|doc| {
                    json!({
                        "name": doc.meta.name,
                        "description": doc.meta.description,
                        "builtin": doc.meta.builtin
                    })
                })
                .collect();
            Ok(json!({ "matches": hits }))
        }
        "context" => {
            let target = opt_str(args, &["path", "dir"]).map_or_else(
                || workspace_root.to_path_buf(),
                |rel| workspace_root.join(rel),
            );
            let slices = load_project_context_hierarchy(workspace_root, &target);
            Ok(json!({ "project_context": slices }))
        }
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!("unknown skills operation '{other}'"),
        }),
    }
}

/// Dispatches `load_toolset("web_search", op, args)` with SSRF filtering and `SecretMasker`.
pub async fn dispatch_web_search_op(
    masker: &parking_lot::RwLock<SecretMasker>,
    op: &str,
    args: &Value,
) -> Result<Value> {
    let allow_private = args
        .get("allow_private")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let snapshot_masker = masker.read().clone();
    match op {
        "search" => {
            let query = required_str(args, &["query", "q"], "web_search")?;
            let max_results = args
                .get("max_results")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(5);
            let endpoint = opt_str(args, &["endpoint", "base_url"]);
            let res = WebSearchToolset::search(
                query,
                max_results,
                endpoint,
                allow_private,
                &snapshot_masker,
            )
            .await
            .map_err(|e| map_toolset_err("web_search", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        "fetch" => {
            let url = required_str(args, &["url"], "web_search")?;
            let max_bytes = args
                .get("max_bytes")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(128 * 1024);
            let res = WebSearchToolset::fetch(url, max_bytes, allow_private, &snapshot_masker)
                .await
                .map_err(|e| map_toolset_err("web_search", &e))?;
            Ok(serde_json::to_value(res)?)
        }
        other => Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!("unknown web_search operation '{other}'"),
        }),
    }
}

/// Dispatches `load_toolset("github", op, args)` with SSRF filtering and `SecretMasker`.
pub async fn dispatch_github_op(
    masker: &parking_lot::RwLock<SecretMasker>,
    op: &str,
    args: &Value,
) -> Result<Value> {
    let owner = required_str(args, &["owner"], "github")?;
    let repo = required_str(args, &["repo"], "github")?;
    let api_base = opt_str(args, &["api_base", "base_url"]);
    let allow_private = args
        .get("allow_private")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let snapshot_masker = masker.read().clone();

    let res = match op {
        "get_issue" => {
            let number = required_u64(args, "number", "github get_issue")?;
            GitHubToolset::get_issue(
                owner,
                repo,
                number,
                api_base,
                allow_private,
                &snapshot_masker,
            )
            .await
        }
        "list_issues" => {
            let state = opt_str(args, &["state"]).unwrap_or("open");
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(15);
            GitHubToolset::list_issues(
                owner,
                repo,
                state,
                limit,
                api_base,
                allow_private,
                &snapshot_masker,
            )
            .await
        }
        "get_pr" => {
            let number = required_u64(args, "number", "github get_pr")?;
            GitHubToolset::get_pr(
                owner,
                repo,
                number,
                api_base,
                allow_private,
                &snapshot_masker,
            )
            .await
        }
        "get_pr_diff" => {
            let number = required_u64(args, "number", "github get_pr_diff")?;
            GitHubToolset::get_pr_diff(
                owner,
                repo,
                number,
                api_base,
                allow_private,
                &snapshot_masker,
            )
            .await
        }
        "comment" => {
            let number = required_u64(args, "number", "github comment")?;
            let body = required_str(args, &["body"], "github")?;
            GitHubToolset::comment(
                owner,
                repo,
                number,
                body,
                api_base,
                allow_private,
                &snapshot_masker,
            )
            .await
        }
        other => {
            return Err(OmpError::InvalidArgs {
                tool: "load_toolset".to_string(),
                message: format!("unknown github operation '{other}'"),
            });
        }
    }
    .map_err(|e| map_toolset_err("github", &e))?;

    Ok(serde_json::to_value(res)?)
}

fn required_u64(args: &Value, key: &str, provider: &str) -> Result<u64> {
    args.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!("{provider} requires integer '{key}'"),
        })
}
