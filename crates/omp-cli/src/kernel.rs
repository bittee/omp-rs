use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use omp_core::error::{OmpError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

const DEFAULT_KERNEL_TIMEOUT_MS: u64 = 30_000;
const MAX_KERNEL_TIMEOUT_MS: u64 = 300_000;
const MAX_KERNEL_OUTPUT_BYTES: usize = 64 * 1024;

const SCRUBBED_SECRET_ENV_VARS: &[&str] = &[
    "BOAT_API_KEY",
    "OMP_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
];

const PYTHON_KERNEL_HARNESS: &str = r#"
import ast
import contextlib
import io
import json
import sys
import traceback
import types

_REAL_STDIN = sys.stdin
_REAL_STDOUT = sys.stdout
_NEXT_REQ_ID = 0

def _bridge_call(method, args):
    global _NEXT_REQ_ID
    _NEXT_REQ_ID += 1
    req_id = _NEXT_REQ_ID
    msg = {"__omp_bridge__": method, "id": req_id, "args": args}
    _REAL_STDOUT.write(json.dumps(msg) + "\n")
    _REAL_STDOUT.flush()
    while True:
        line = _REAL_STDIN.readline()
        if not line:
            raise RuntimeError("omp loopback bridge closed")
        resp = json.loads(line)
        if resp.get("id") == req_id:
            if resp.get("ok"):
                return resp.get("result")
            raise RuntimeError(resp.get("error", "bridge call failed"))

def read(path, start_line=None, end_line=None):
    args = {"path": path}
    if start_line is not None:
        args["start_line"] = int(start_line)
    if end_line is not None:
        args["end_line"] = int(end_line)
    return _bridge_call("tool.read", args)

def search(pattern, path=None, mode="regex", max_results=50):
    args = {"pattern": pattern, "mode": mode, "max_results": int(max_results)}
    if path is not None:
        args["path"] = path
    return _bridge_call("tool.search", args)

tool = types.SimpleNamespace(read=read, search=search)

def _new_namespace():
    return {
        "__builtins__": __builtins__,
        "read": read,
        "search": search,
        "tool": tool,
    }

_NS = _new_namespace()
_RESERVED = {"__builtins__", "read", "search", "tool"}

def _eval_cell(code):
    tree = ast.parse(code, mode="exec")
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    expr_val = None
    has_expr = False
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()
            if tree.body:
                exec(compile(tree, "<cell>", "exec"), _NS, _NS)
            expr_module = ast.Expression(body=last_expr.value)
            ast.fix_missing_locations(expr_module)
            val = eval(compile(expr_module, "<cell>", "eval"), _NS, _NS)
            if val is not None:
                has_expr = True
                expr_val = repr(val)
        else:
            exec(compile(tree, "<cell>", "exec"), _NS, _NS)
    return out_buf.getvalue(), err_buf.getvalue(), expr_val if has_expr else None

def _inspect_vars():
    summary = {}
    for k, v in sorted(_NS.items()):
        if k.startswith("_") or k in _RESERVED:
            continue
        if isinstance(v, (types.ModuleType, types.FunctionType)):
            continue
        try:
            rendered = repr(v)
        except Exception as exc:
            rendered = f"<repr error: {exc}>"
        if len(rendered) > 200:
            rendered = rendered[:200] + "..."
        summary[k] = {"type": type(v).__name__, "repr": rendered}
    return summary

while True:
    raw = _REAL_STDIN.readline()
    if not raw:
        break
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    cid = req.get("id", 0)
    op = req.get("op", "eval")
    try:
        if op == "eval":
            stdout_txt, stderr_txt, value_txt = _eval_cell(req.get("code", ""))
            reply = {
                "__omp_done__": True,
                "id": cid,
                "ok": True,
                "stdout": stdout_txt,
                "stderr": stderr_txt,
                "value": value_txt,
            }
        elif op == "reset":
            _NS = _new_namespace()
            reply = {"__omp_done__": True, "id": cid, "ok": True, "reset": True}
        elif op == "inspect_vars":
            reply = {"__omp_done__": True, "id": cid, "ok": True, "vars": _inspect_vars()}
        else:
            reply = {"__omp_done__": True, "id": cid, "ok": False, "error": f"unknown kernel op: {op}"}
    except Exception:
        reply = {
            "__omp_done__": True,
            "id": cid,
            "ok": False,
            "error": traceback.format_exc(),
        }
    _REAL_STDOUT.write(json.dumps(reply) + "\n")
    _REAL_STDOUT.flush()
"#;

/// Async callback used by the Python kernel loopback bridge to invoke `read` and `search`.
#[async_trait]
pub trait LoopbackToolBridge: Send + Sync + 'static {
    async fn call_tool(&self, tool_name: &str, args: Value) -> Result<String>;
}

/// Output produced by evaluating one Python cell in [`PythonKernelSession`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelEvalResult {
    pub ok: bool,
    pub stdout: String,
    pub stderr: String,
    pub value: Option<String>,
    pub error: Option<String>,
    pub bridge_calls: usize,
}

/// Summary of a variable retained in the persistent Python namespace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelVarSummary {
    #[serde(rename = "type")]
    pub var_type: String,
    pub repr: String,
}

/// Persistent `python3 -u` subprocess with framed NDJSON loopback bridge for `tool.read` / `tool.search`.
pub struct PythonKernelSession {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_cell_id: u64,
}

impl PythonKernelSession {
    /// Spawns a persistent unbuffered Python kernel confined to `workspace_root` with secret envs stripped.
    pub fn spawn(workspace_root: &Path) -> Result<Self> {
        let candidates = if cfg!(windows) {
            ["python", "python3"]
        } else {
            ["python3", "python"]
        };

        let mut last_err = None;
        for bin in candidates {
            let mut cmd = Command::new(bin);
            cmd.arg("-u")
                .arg("-c")
                .arg(PYTHON_KERNEL_HARNESS)
                .current_dir(workspace_root)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true);
            for var in SCRUBBED_SECRET_ENV_VARS {
                cmd.env_remove(var);
            }

            match cmd.spawn() {
                Ok(mut child) => {
                    let stdin = child.stdin.take().ok_or_else(|| {
                        OmpError::Session("python kernel missing stdin pipe".to_string())
                    })?;
                    let stdout = child.stdout.take().ok_or_else(|| {
                        OmpError::Session("python kernel missing stdout pipe".to_string())
                    })?;
                    return Ok(Self {
                        child,
                        stdin,
                        stdout: BufReader::new(stdout),
                        next_cell_id: 0,
                    });
                }
                Err(err) => last_err = Some(err),
            }
        }

        Err(OmpError::Session(format!(
            "failed to spawn persistent Python kernel (`python3`/`python`): {}",
            last_err.map_or_else(|| "not found".to_string(), |e| e.to_string())
        )))
    }

    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Evaluates a Python code cell, servicing any `tool.read` / `tool.search` loopback callbacks.
    pub async fn eval(
        &mut self,
        code: &str,
        bridge: &dyn LoopbackToolBridge,
        timeout_ms: u64,
    ) -> Result<KernelEvalResult> {
        self.next_cell_id += 1;
        let cell_id = self.next_cell_id;
        let req = json!({
            "id": cell_id,
            "op": "eval",
            "code": code,
        });
        let bounded = Duration::from_millis(timeout_ms.clamp(100, MAX_KERNEL_TIMEOUT_MS));
        let resp = tokio::time::timeout(bounded, self.drive_cell(cell_id, &req, bridge))
            .await
            .map_err(|_| {
                OmpError::Session(format!(
                    "python kernel eval timed out after {}ms",
                    bounded.as_millis()
                ))
            })??;

        Ok(KernelEvalResult {
            ok: resp
                .value
                .get("ok")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            stdout: cap_text(
                resp.value
                    .get("stdout")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            ),
            stderr: cap_text(
                resp.value
                    .get("stderr")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            ),
            value: resp
                .value
                .get("value")
                .and_then(Value::as_str)
                .map(cap_text),
            error: resp
                .value
                .get("error")
                .and_then(Value::as_str)
                .map(cap_text),
            bridge_calls: resp.bridge_calls,
        })
    }

    /// Resets the persistent Python namespace while keeping the kernel subprocess warm.
    pub async fn reset(&mut self, bridge: &dyn LoopbackToolBridge) -> Result<()> {
        self.next_cell_id += 1;
        let cell_id = self.next_cell_id;
        let req = json!({ "id": cell_id, "op": "reset" });
        let resp = self.drive_cell(cell_id, &req, bridge).await?;
        if resp.value.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(OmpError::Session(format!(
                "python kernel reset failed: {}",
                resp.value
            )));
        }
        Ok(())
    }

    /// Inspects non-internal variables currently live in the Python namespace.
    pub async fn inspect_vars(
        &mut self,
        bridge: &dyn LoopbackToolBridge,
    ) -> Result<BTreeMap<String, KernelVarSummary>> {
        self.next_cell_id += 1;
        let cell_id = self.next_cell_id;
        let req = json!({ "id": cell_id, "op": "inspect_vars" });
        let resp = self.drive_cell(cell_id, &req, bridge).await?;
        if resp.value.get("ok").and_then(Value::as_bool) != Some(true) {
            return Err(OmpError::Session(format!(
                "python kernel inspect_vars failed: {}",
                resp.value
            )));
        }
        let vars_val = resp.value.get("vars").cloned().unwrap_or_else(|| json!({}));
        Ok(serde_json::from_value(vars_val)?)
    }

    async fn drive_cell(
        &mut self,
        cell_id: u64,
        req: &Value,
        bridge: &dyn LoopbackToolBridge,
    ) -> Result<DrivenCellResponse> {
        let mut line = serde_json::to_string(req)?;
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;

        let mut bridge_calls = 0usize;
        let mut buf = String::new();
        loop {
            buf.clear();
            let n = self.stdout.read_line(&mut buf).await?;
            if n == 0 {
                return Err(OmpError::Session(
                    "python kernel subprocess terminated unexpectedly".to_string(),
                ));
            }
            let frame: Value = serde_json::from_str(buf.trim()).map_err(|e| {
                OmpError::Session(format!(
                    "invalid JSON frame from python kernel: {e} ({buf})"
                ))
            })?;

            if let Some(method) = frame.get("__omp_bridge__").and_then(Value::as_str) {
                bridge_calls += 1;
                let req_id = frame.get("id").cloned().unwrap_or_else(|| json!(0));
                let args = frame.get("args").cloned().unwrap_or_else(|| json!({}));
                let reply = dispatch_bridge_method(bridge, method, req_id, args).await;
                let mut reply_line = serde_json::to_string(&reply)?;
                reply_line.push('\n');
                self.stdin.write_all(reply_line.as_bytes()).await?;
                self.stdin.flush().await?;
                continue;
            }

            if frame.get("__omp_done__").and_then(Value::as_bool) == Some(true)
                && frame.get("id").and_then(Value::as_u64) == Some(cell_id)
            {
                return Ok(DrivenCellResponse {
                    value: frame,
                    bridge_calls,
                });
            }
        }
    }
}

struct DrivenCellResponse {
    value: Value,
    bridge_calls: usize,
}

async fn dispatch_bridge_method(
    bridge: &dyn LoopbackToolBridge,
    method: &str,
    req_id: Value,
    args: Value,
) -> Value {
    let tool_name = match method {
        "tool.read" | "read" => "read",
        "tool.search" | "search" => "search",
        other => {
            return json!({
                "id": req_id,
                "ok": false,
                "error": format!("unsupported kernel loopback bridge method '{other}'")
            });
        }
    };

    match bridge.call_tool(tool_name, args).await {
        Ok(result) => json!({
            "id": req_id,
            "ok": true,
            "result": result
        }),
        Err(err) => json!({
            "id": req_id,
            "ok": false,
            "error": err.to_string()
        }),
    }
}

/// Lazy, thread-safe manager holding the persistent Python kernel for `load_toolset("kernel")`.
pub struct KernelManager {
    workspace_root: PathBuf,
    session: Mutex<Option<PythonKernelSession>>,
}

impl KernelManager {
    pub fn new(workspace_root: impl AsRef<Path>) -> Self {
        Self {
            workspace_root: workspace_root.as_ref().to_path_buf(),
            session: Mutex::new(None),
        }
    }

    /// Dispatches `eval`, `reset`, or `inspect_vars` against the persistent Python subprocess.
    pub async fn dispatch_op(
        &self,
        op: &str,
        args: &Value,
        bridge: &dyn LoopbackToolBridge,
    ) -> Result<Value> {
        let mut guard = self.session.lock().await;
        if let Some(existing) = guard.as_mut()
            && !existing.is_alive()
        {
            *guard = None;
        }

        match op {
            "eval" => {
                let code = args
                    .get("code")
                    .or_else(|| args.get("source"))
                    .or_else(|| args.get("expr"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| OmpError::InvalidArgs {
                        tool: "load_toolset".to_string(),
                        message: "kernel eval requires 'code' string argument".to_string(),
                    })?;
                let timeout_ms = args
                    .get("timeout_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(DEFAULT_KERNEL_TIMEOUT_MS);

                if guard.is_none() {
                    *guard = Some(PythonKernelSession::spawn(&self.workspace_root)?);
                }
                let session = guard.as_mut().expect("spawned session");
                let res = session.eval(code, bridge, timeout_ms).await;
                if res.is_err() {
                    // Drop timed-out or crashed session so the next eval starts fresh.
                    *guard = None;
                }
                Ok(serde_json::to_value(res?)?)
            }
            "reset" => {
                let hard = args.get("hard").and_then(Value::as_bool).unwrap_or(false);
                if hard {
                    *guard = None;
                    return Ok(json!({ "reset": true, "hard": true }));
                }
                if let Some(session) = guard.as_mut() {
                    session.reset(bridge).await?;
                }
                Ok(json!({ "reset": true, "hard": false }))
            }
            "inspect_vars" => {
                if guard.is_none() {
                    return Ok(json!({ "vars": {} }));
                }
                let session = guard.as_mut().expect("checked");
                let vars = session.inspect_vars(bridge).await?;
                Ok(json!({ "vars": vars }))
            }
            other => Err(OmpError::InvalidArgs {
                tool: "load_toolset".to_string(),
                message: format!(
                    "unknown kernel operation '{other}'; expected eval, reset, or inspect_vars"
                ),
            }),
        }
    }
}

fn cap_text(input: &str) -> String {
    if input.len() <= MAX_KERNEL_OUTPUT_BYTES {
        return input.to_string();
    }
    let mut idx = MAX_KERNEL_OUTPUT_BYTES;
    while !input.is_char_boundary(idx) && idx > 0 {
        idx -= 1;
    }
    format!("{}\n...[truncated]", &input[..idx])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockLoopbackBridge {
        root: PathBuf,
        calls: AtomicUsize,
    }

    #[async_trait]
    impl LoopbackToolBridge for MockLoopbackBridge {
        async fn call_tool(&self, tool_name: &str, args: Value) -> Result<String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            match tool_name {
                "read" => {
                    let rel = args.get("path").and_then(Value::as_str).ok_or_else(|| {
                        OmpError::InvalidArgs {
                            tool: "read".to_string(),
                            message: "missing path".to_string(),
                        }
                    })?;
                    let target = self.root.join(rel);
                    Ok(fs::read_to_string(target)?)
                }
                "search" => {
                    let pat = args
                        .get("pattern")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    Ok(format!("hit:sample.txt:1:abc|{pat}"))
                }
                other => Err(OmpError::UnknownTool(other.to_string())),
            }
        }
    }

    #[tokio::test]
    async fn persistent_python_kernel_evaluates_inspects_resets_and_bridges_tools() {
        let temp = tempfile::tempdir().expect("tempdir");
        fs::write(temp.path().join("sample.txt"), "hello_from_file\n").expect("write");
        let mgr = KernelManager::new(temp.path());
        let bridge = MockLoopbackBridge {
            root: temp.path().to_path_buf(),
            calls: AtomicUsize::new(0),
        };

        let r1 = mgr
            .dispatch_op(
                "eval",
                &json!({
                    "code": "x = 21\ncontent = tool.read('sample.txt').strip()\nhits = search('hello')\nprint('stdout_ok', content)\nx * 2"
                }),
                &bridge,
            )
            .await
            .expect("eval 1");
        assert_eq!(r1["ok"], true);
        assert_eq!(r1["value"], "42");
        assert!(
            r1["stdout"]
                .as_str()
                .unwrap_or("")
                .contains("stdout_ok hello_from_file")
        );
        assert_eq!(r1["bridge_calls"], 2);

        // State persists into second eval and inspect_vars.
        let r2 = mgr
            .dispatch_op("eval", &json!({"code": "x + 8"}), &bridge)
            .await
            .expect("eval 2");
        assert_eq!(r2["ok"], true);
        assert_eq!(r2["value"], "29");

        let vars = mgr
            .dispatch_op("inspect_vars", &json!({}), &bridge)
            .await
            .expect("inspect_vars");
        assert_eq!(vars["vars"]["x"]["type"], "int");
        assert_eq!(vars["vars"]["x"]["repr"], "21");
        assert!(
            vars["vars"]["hits"]["repr"]
                .as_str()
                .unwrap_or("")
                .contains("hello")
        );

        // Reset clears namespace cleanly.
        mgr.dispatch_op("reset", &json!({}), &bridge)
            .await
            .expect("reset");
        let after_reset = mgr
            .dispatch_op("inspect_vars", &json!({}), &bridge)
            .await
            .expect("inspect after reset");
        assert_eq!(after_reset["vars"], json!({}));
    }
}
