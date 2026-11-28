use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use omp_core::config::BoatConfig;
use omp_core::error::{OmpError, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 60;
const MAX_ERROR_BODY_BYTES: usize = 512;

#[derive(Clone)]
struct RedactedToken(String);

impl fmt::Debug for RedactedToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

#[derive(Debug, Clone)]
enum TokenSource {
    EnvVar(String),
    Explicit(RedactedToken),
}

/// Async HTTP client for the `boat.dev` cloud sandbox API (`BOAT_API_KEY`).
#[derive(Debug, Clone)]
pub struct BoatClient {
    http: Client,
    base_url: String,
    token_source: TokenSource,
    default_type: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateSandboxRequest {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub sandbox_type: Option<String>,
    #[serde(rename = "ttlSeconds", skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment: Option<String>,
    #[serde(rename = "noEnv", skip_serializing_if = "Option::is_none")]
    pub no_env: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxInfo {
    #[serde(alias = "sandboxId", alias = "sandbox_id")]
    pub id: String,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(rename = "type", default)]
    pub sandbox_type: Option<String>,
    #[serde(flatten)]
    pub extra: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecCommandRequest {
    pub command: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(rename = "timeoutSeconds", skip_serializing_if = "Option::is_none")]
    pub timeout_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detached: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecCommandResponse {
    #[serde(alias = "exitCode", alias = "code", default)]
    pub exit_code: Option<i64>,
    #[serde(default)]
    pub stdout: Option<String>,
    #[serde(default)]
    pub stderr: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(flatten)]
    pub extra: Value,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ForkSandboxRequest {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub sandbox_type: Option<String>,
    #[serde(rename = "ttlSeconds", skip_serializing_if = "Option::is_none")]
    pub ttl_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScpDirection {
    Upload,
    Download,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScpResult {
    pub direction: ScpDirection,
    pub sandbox_id: String,
    pub local_path: PathBuf,
    pub remote_path: String,
    pub bytes_transferred: usize,
}

impl BoatClient {
    /// Construct a client using `BoatConfig` (reads API key dynamically from `cfg.api_key_env`).
    pub fn from_config(cfg: &BoatConfig) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(DEFAULT_HTTP_TIMEOUT_SECS))
            .build()
            .map_err(|e| OmpError::Provider {
                provider: "boat".to_string(),
                message: format!("failed to build HTTP client: {e}"),
            })?;
        Ok(Self {
            http,
            base_url: normalize_base_url(&cfg.api_url),
            token_source: TokenSource::EnvVar(cfg.api_key_env.clone()),
            default_type: cfg.default_type.clone(),
        })
    }

    /// Construct a client from default `BoatConfig`, honoring optional `BOAT_API_URL` override.
    pub fn from_env() -> Result<Self> {
        let mut cfg = BoatConfig::default();
        if let Ok(url) = std::env::var("BOAT_API_URL") {
            let trimmed = url.trim();
            if !trimmed.is_empty() {
                cfg.api_url = trimmed.to_string();
            }
        }
        Self::from_config(&cfg)
    }

    /// Construct a client with an explicit base URL and bearer token (primarily for testing).
    pub fn with_token(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        default_type: impl Into<String>,
    ) -> Result<Self> {
        let key = api_key.into();
        if key.trim().is_empty() {
            return Err(OmpError::Provider {
                provider: "boat".to_string(),
                message: "boat API key must not be empty".to_string(),
            });
        }
        let http = Client::builder()
            .timeout(Duration::from_secs(DEFAULT_HTTP_TIMEOUT_SECS))
            .build()
            .map_err(|e| OmpError::Provider {
                provider: "boat".to_string(),
                message: format!("failed to build HTTP client: {e}"),
            })?;
        Ok(Self {
            http,
            base_url: normalize_base_url(&base_url.into()),
            token_source: TokenSource::Explicit(RedactedToken(key)),
            default_type: default_type.into(),
        })
    }

    fn resolve_token(&self) -> Result<String> {
        match &self.token_source {
            TokenSource::Explicit(secret) => Ok(secret.0.clone()),
            TokenSource::EnvVar(env_name) => {
                let val = std::env::var(env_name).map_err(|_| OmpError::Provider {
                    provider: "boat".to_string(),
                    message: format!(
                        "missing environment variable '{env_name}' required for boat.dev API"
                    ),
                })?;
                if val.trim().is_empty() {
                    return Err(OmpError::Provider {
                        provider: "boat".to_string(),
                        message: format!(
                            "environment variable '{env_name}' is empty for boat.dev API"
                        ),
                    });
                }
                Ok(val)
            }
        }
    }

    /// Provision a new sandbox (`POST /sandboxes`).
    pub async fn create(&self, mut req: CreateSandboxRequest) -> Result<SandboxInfo> {
        let token = self.resolve_token()?;
        if req.sandbox_type.is_none() {
            req.sandbox_type = Some(self.default_type.clone());
        }
        let url = format!("{}/sandboxes", self.base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(token)
            .json(&req)
            .send()
            .await
            .map_err(|e| provider_err(format!("create sandbox request failed: {e}")))?;
        parse_json_response(resp, "create sandbox").await
    }

    /// Execute a command inside a sandbox (`POST /sandboxes/{sandboxId}/commands`).
    pub async fn exec(
        &self,
        sandbox_id: &str,
        req: ExecCommandRequest,
    ) -> Result<ExecCommandResponse> {
        validate_sandbox_id(sandbox_id)?;
        let token = self.resolve_token()?;
        let url = format!("{}/sandboxes/{sandbox_id}/commands", self.base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(token)
            .json(&req)
            .send()
            .await
            .map_err(|e| provider_err(format!("exec command request failed: {e}")))?;
        parse_json_response(resp, "exec command").await
    }

    /// Fork an existing sandbox (`POST /sandboxes/{sandboxId}/fork`).
    pub async fn fork(&self, sandbox_id: &str, req: ForkSandboxRequest) -> Result<SandboxInfo> {
        validate_sandbox_id(sandbox_id)?;
        let token = self.resolve_token()?;
        let url = format!("{}/sandboxes/{sandbox_id}/fork", self.base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(token)
            .json(&req)
            .send()
            .await
            .map_err(|e| provider_err(format!("fork sandbox request failed: {e}")))?;
        parse_json_response(resp, "fork sandbox").await
    }

    /// Stop a sandbox and snapshot its disk (`POST /sandboxes/{sandboxId}/stop`).
    pub async fn stop(&self, sandbox_id: &str, force: Option<bool>) -> Result<Value> {
        validate_sandbox_id(sandbox_id)?;
        let token = self.resolve_token()?;
        let url = format!("{}/sandboxes/{sandbox_id}/stop", self.base_url);
        let body = force.map_or_else(|| json!({}), |f| json!({ "force": f }));
        let resp = self
            .http
            .post(&url)
            .bearer_auth(token)
            .json(&body)
            .send()
            .await
            .map_err(|e| provider_err(format!("stop sandbox request failed: {e}")))?;
        parse_json_response(resp, "stop sandbox").await
    }

    /// Upload raw bytes to a sandbox file (`PUT /sandboxes/{sandboxId}/files?path=...`).
    pub async fn upload_bytes(
        &self,
        sandbox_id: &str,
        remote_path: &str,
        bytes: Vec<u8>,
    ) -> Result<()> {
        validate_sandbox_id(sandbox_id)?;
        validate_remote_path(remote_path)?;
        let token = self.resolve_token()?;
        let encoded_path = percent_encode_query(remote_path);
        let url = format!(
            "{}/sandboxes/{sandbox_id}/files?path={encoded_path}",
            self.base_url
        );
        let resp = self
            .http
            .put(&url)
            .bearer_auth(token)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .body(bytes)
            .send()
            .await
            .map_err(|e| provider_err(format!("upload file request failed: {e}")))?;
        ensure_success(resp, "upload file").await?;
        Ok(())
    }

    /// Download raw bytes from a sandbox file (`GET /sandboxes/{sandboxId}/files?path=...`).
    pub async fn download_bytes(&self, sandbox_id: &str, remote_path: &str) -> Result<Vec<u8>> {
        validate_sandbox_id(sandbox_id)?;
        validate_remote_path(remote_path)?;
        let token = self.resolve_token()?;
        let encoded_path = percent_encode_query(remote_path);
        let url = format!(
            "{}/sandboxes/{sandbox_id}/files?path={encoded_path}",
            self.base_url
        );
        let resp = self
            .http
            .get(&url)
            .bearer_auth(token)
            .send()
            .await
            .map_err(|e| provider_err(format!("download file request failed: {e}")))?;
        let resp = ensure_success(resp, "download file").await?;
        let data = resp
            .bytes()
            .await
            .map_err(|e| provider_err(format!("failed reading downloaded bytes: {e}")))?;
        Ok(data.to_vec())
    }

    /// Copy a file between local workspace and a sandbox (`upload` or `download`).
    pub async fn scp_workspace(
        &self,
        workspace_root: &Path,
        sandbox_id: &str,
        direction: ScpDirection,
        local_rel_or_abs: &str,
        remote_path: &str,
    ) -> Result<ScpResult> {
        let local_path = resolve_workspace_path(workspace_root, local_rel_or_abs)?;
        match direction {
            ScpDirection::Upload => {
                let bytes = fs::read(&local_path)?;
                let len = bytes.len();
                self.upload_bytes(sandbox_id, remote_path, bytes).await?;
                Ok(ScpResult {
                    direction,
                    sandbox_id: sandbox_id.to_string(),
                    local_path,
                    remote_path: remote_path.to_string(),
                    bytes_transferred: len,
                })
            }
            ScpDirection::Download => {
                let bytes = self.download_bytes(sandbox_id, remote_path).await?;
                let len = bytes.len();
                if let Some(parent) = local_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&local_path, &bytes)?;
                Ok(ScpResult {
                    direction,
                    sandbox_id: sandbox_id.to_string(),
                    local_path,
                    remote_path: remote_path.to_string(),
                    bytes_transferred: len,
                })
            }
        }
    }

    /// Dispatch a `load_toolset("boat", op, args)` invocation uniformly.
    pub async fn dispatch_op(
        &self,
        workspace_root: &Path,
        op: &str,
        args: &Value,
    ) -> Result<Value> {
        match op {
            "create" => {
                let req = CreateSandboxRequest {
                    sandbox_type: arg_str(args, &["type", "sandbox_type"]).map(str::to_string),
                    ttl_seconds: arg_u64(args, &["ttlSeconds", "ttl_seconds"]),
                    environment: arg_str(args, &["environment"]).map(str::to_string),
                    no_env: args
                        .get("noEnv")
                        .or_else(|| args.get("no_env"))
                        .and_then(Value::as_bool),
                };
                let info = self.create(req).await?;
                Ok(serde_json::to_value(info)?)
            }
            "exec" => {
                let sandbox_id = required_arg_str(args, &["sandbox_id", "sandboxId"])?;
                let command = required_arg_str(args, &["command"])?.to_string();
                let req = ExecCommandRequest {
                    command,
                    cwd: arg_str(args, &["cwd"]).map(str::to_string),
                    timeout_seconds: arg_u64(args, &["timeoutSeconds", "timeout_seconds"]),
                    stream: args.get("stream").and_then(Value::as_bool),
                    detached: args.get("detached").and_then(Value::as_bool),
                };
                let res = self.exec(sandbox_id, req).await?;
                Ok(serde_json::to_value(res)?)
            }
            "fork" => {
                let sandbox_id = required_arg_str(args, &["sandbox_id", "sandboxId"])?;
                let req = ForkSandboxRequest {
                    sandbox_type: arg_str(args, &["type", "sandbox_type"]).map(str::to_string),
                    ttl_seconds: arg_u64(args, &["ttlSeconds", "ttl_seconds"]),
                    environment: arg_str(args, &["environment"]).map(str::to_string),
                };
                let info = self.fork(sandbox_id, req).await?;
                Ok(serde_json::to_value(info)?)
            }
            "stop" => {
                let sandbox_id = required_arg_str(args, &["sandbox_id", "sandboxId"])?;
                let force = args.get("force").and_then(Value::as_bool);
                self.stop(sandbox_id, force).await
            }
            "scp" => {
                let (sandbox_id, direction, local_path, remote_path) = parse_scp_args(args)?;
                let res = self
                    .scp_workspace(
                        workspace_root,
                        &sandbox_id,
                        direction,
                        &local_path,
                        &remote_path,
                    )
                    .await?;
                Ok(serde_json::to_value(res)?)
            }
            other => Err(OmpError::InvalidArgs {
                tool: "load_toolset".to_string(),
                message: format!(
                    "unknown boat operation '{other}'; expected one of create, exec, fork, stop, scp"
                ),
            }),
        }
    }
}

fn normalize_base_url(raw: &str) -> String {
    raw.trim().trim_end_matches('/').to_string()
}

fn provider_err(message: String) -> OmpError {
    OmpError::Provider {
        provider: "boat".to_string(),
        message,
    }
}

fn validate_sandbox_id(sandbox_id: &str) -> Result<()> {
    let valid = !sandbox_id.is_empty()
        && sandbox_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    if !valid {
        return Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: format!("invalid boat sandbox_id '{sandbox_id}'"),
        });
    }
    Ok(())
}

fn validate_remote_path(remote_path: &str) -> Result<()> {
    if remote_path.trim().is_empty() || remote_path.contains('\0') {
        return Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: "remote_path must be non-empty and free of NUL bytes".to_string(),
        });
    }
    Ok(())
}

fn resolve_workspace_path(workspace_root: &Path, raw: &str) -> Result<PathBuf> {
    let candidate = Path::new(raw);
    if candidate.is_absolute() {
        let canon_root = fs::canonicalize(workspace_root)?;
        let parent = candidate.parent().unwrap_or(candidate);
        let canon_parent = fs::canonicalize(parent).map_err(|_| {
            OmpError::UnsafePath(format!(
                "parent does not exist for '{}'",
                candidate.display()
            ))
        })?;
        if !canon_parent.starts_with(&canon_root) {
            return Err(OmpError::UnsafePath(raw.to_string()));
        }
        return Ok(candidate.to_path_buf());
    }
    if candidate
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(OmpError::UnsafePath(raw.to_string()));
    }
    Ok(workspace_root.join(candidate))
}

fn parse_scp_args(args: &Value) -> Result<(String, ScpDirection, String, String)> {
    if let (Some(src), Some(dst)) = (arg_str(args, &["src"]), arg_str(args, &["dst"])) {
        if let Some((sb, rem)) = split_remote_spec(dst) {
            return Ok((
                sb.to_string(),
                ScpDirection::Upload,
                src.to_string(),
                rem.to_string(),
            ));
        }
        if let Some((sb, rem)) = split_remote_spec(src) {
            return Ok((
                sb.to_string(),
                ScpDirection::Download,
                dst.to_string(),
                rem.to_string(),
            ));
        }
        return Err(OmpError::InvalidArgs {
            tool: "load_toolset".to_string(),
            message: "scp src/dst must include '<sandbox_id>:<remote_path>' on one side"
                .to_string(),
        });
    }

    let sandbox_id = required_arg_str(args, &["sandbox_id", "sandboxId"])?.to_string();
    let dir_raw = arg_str(args, &["direction"]).unwrap_or("upload");
    let direction = match dir_raw {
        "upload" | "push" => ScpDirection::Upload,
        "download" | "pull" => ScpDirection::Download,
        other => {
            return Err(OmpError::InvalidArgs {
                tool: "load_toolset".to_string(),
                message: format!("invalid scp direction '{other}'; expected upload or download"),
            });
        }
    };
    let local_path = required_arg_str(args, &["local_path", "localPath"])?.to_string();
    let remote_path = required_arg_str(args, &["remote_path", "remotePath"])?.to_string();
    Ok((sandbox_id, direction, local_path, remote_path))
}

fn split_remote_spec(spec: &str) -> Option<(&str, &str)> {
    let (prefix, remote) = spec.split_once(':')?;
    // Avoid misinterpreting Windows drive prefixes like "C:\..." as sandbox IDs.
    if prefix.len() <= 1 || remote.is_empty() {
        return None;
    }
    if prefix
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        Some((prefix, remote))
    } else {
        None
    }
}

fn arg_str<'a>(args: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|k| args.get(*k).and_then(Value::as_str))
}

fn arg_u64(args: &Value, keys: &[&str]) -> Option<u64> {
    keys.iter()
        .find_map(|k| args.get(*k).and_then(Value::as_u64))
}

fn required_arg_str<'a>(args: &'a Value, keys: &[&str]) -> Result<&'a str> {
    arg_str(args, keys).ok_or_else(|| OmpError::InvalidArgs {
        tool: "load_toolset".to_string(),
        message: format!("missing required string argument (expected one of {keys:?})"),
    })
}

async fn ensure_success(resp: reqwest::Response, op_name: &str) -> Result<reqwest::Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    let snippet: String = body.chars().take(MAX_ERROR_BODY_BYTES).collect();
    Err(provider_err(format!(
        "{op_name} failed with HTTP {status}: {snippet}"
    )))
}

async fn parse_json_response<T: for<'de> Deserialize<'de>>(
    resp: reqwest::Response,
    op_name: &str,
) -> Result<T> {
    let resp = ensure_success(resp, op_name).await?;
    let text = resp
        .text()
        .await
        .map_err(|e| provider_err(format!("{op_name} failed reading response body: {e}")))?;
    serde_json::from_str(&text).map_err(|e| {
        let preview: String = text.chars().take(200).collect();
        provider_err(format!(
            "{op_name} returned invalid JSON: {e} (body: {preview})"
        ))
    })
}

fn percent_encode_query(input: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(input.len());
    for byte in input.as_bytes() {
        match *byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                out.push(*byte as char);
            }
            b => {
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn spawn_mock_server(
        responses: Vec<(&'static str, &'static str, Vec<u8>)>,
    ) -> (String, tokio::task::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let mut recorded = Vec::new();
            for (status_line, content_type, body) in responses {
                let (mut stream, _) = listener.accept().await.expect("accept");
                let mut buf = vec![0_u8; 8192];
                let n = stream.read(&mut buf).await.expect("read");
                let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
                recorded.push(req_str);
                let header = format!(
                    "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                stream
                    .write_all(header.as_bytes())
                    .await
                    .expect("write hdr");
                stream.write_all(&body).await.expect("write body");
            }
            recorded
        });
        (format!("http://{addr}"), handle)
    }

    #[test]
    fn debug_redacts_api_key_and_missing_env_fails_cleanly() {
        let client =
            BoatClient::with_token("https://boat.dev/api/v1", "boat_secret_123", "default")
                .expect("client");
        let dbg = format!("{client:?}");
        assert!(!dbg.contains("boat_secret_123"));
        assert!(dbg.contains("[REDACTED]"));

        let cfg = BoatConfig {
            api_url: "https://boat.dev/api/v1".to_string(),
            api_key_env: "OMP_NONEXISTENT_BOAT_KEY_FOR_TEST".to_string(),
            default_type: "default".to_string(),
        };
        let env_client = BoatClient::from_config(&cfg).expect("env client");
        let err = env_client
            .resolve_token()
            .expect_err("missing env must fail");
        assert!(
            err.to_string()
                .contains("OMP_NONEXISTENT_BOAT_KEY_FOR_TEST")
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn boat_client_create_exec_fork_stop_scp_against_mock_server() {
        let (base_url, srv) = spawn_mock_server(vec![
            (
                "200 OK",
                "application/json",
                br#"{"id":"bx_test123","status":"running","type":"default"}"#.to_vec(),
            ),
            (
                "200 OK",
                "application/json",
                br#"{"exitCode":0,"stdout":"hello boat\n","stderr":""}"#.to_vec(),
            ),
            (
                "200 OK",
                "application/json",
                br#"{"id":"bx_fork456","status":"running","type":"large"}"#.to_vec(),
            ),
            ("200 OK", "application/octet-stream", b"ok".to_vec()),
            (
                "200 OK",
                "application/octet-stream",
                b"remote-data".to_vec(),
            ),
            (
                "200 OK",
                "application/json",
                br#"{"status":"stopped"}"#.to_vec(),
            ),
        ])
        .await;

        let client =
            BoatClient::with_token(&base_url, "boat_tok_xyz", "default").expect("mock client");
        let temp = tempfile::tempdir().expect("tempdir");
        let local_up = temp.path().join("upload.txt");
        fs::write(&local_up, b"local-payload").expect("write");

        let created = client
            .dispatch_op(temp.path(), "create", &json!({"ttlSeconds": 600}))
            .await
            .expect("create");
        assert_eq!(created["id"], "bx_test123");

        let execd = client
            .dispatch_op(
                temp.path(),
                "exec",
                &json!({"sandbox_id": "bx_test123", "command": "echo hello boat"}),
            )
            .await
            .expect("exec");
        assert_eq!(execd["exit_code"], 0);
        assert_eq!(execd["stdout"], "hello boat\n");

        let forked = client
            .dispatch_op(
                temp.path(),
                "fork",
                &json!({"sandbox_id": "bx_test123", "type": "large"}),
            )
            .await
            .expect("fork");
        assert_eq!(forked["id"], "bx_fork456");

        let uploaded = client
            .dispatch_op(
                temp.path(),
                "scp",
                &json!({"src": "upload.txt", "dst": "bx_test123:/home/user/upload.txt"}),
            )
            .await
            .expect("scp up");
        assert_eq!(uploaded["bytes_transferred"], 13);

        let downloaded = client
            .dispatch_op(
                temp.path(),
                "scp",
                &json!({"src": "bx_test123:/home/user/out.bin", "dst": "out.bin"}),
            )
            .await
            .expect("scp down");
        assert_eq!(downloaded["bytes_transferred"], 11);
        assert_eq!(
            fs::read(temp.path().join("out.bin")).expect("read out"),
            b"remote-data"
        );

        let stopped = client
            .dispatch_op(
                temp.path(),
                "stop",
                &json!({"sandbox_id": "bx_test123", "force": false}),
            )
            .await
            .expect("stop");
        assert_eq!(stopped["status"], "stopped");

        let requests = srv.await.expect("server");
        assert_eq!(requests.len(), 6);
        assert!(requests[0].starts_with("POST /sandboxes "));
        assert!(
            requests[0].contains("authorization: Bearer boat_tok_xyz")
                || requests[0].contains("Authorization: Bearer boat_tok_xyz")
        );
        assert!(requests[1].starts_with("POST /sandboxes/bx_test123/commands "));
        assert!(requests[2].starts_with("POST /sandboxes/bx_test123/fork "));
        assert!(
            requests[3].starts_with("PUT /sandboxes/bx_test123/files?path=/home/user/upload.txt ")
        );
        assert!(
            requests[4].starts_with("GET /sandboxes/bx_test123/files?path=/home/user/out.bin ")
        );
        assert!(requests[5].starts_with("POST /sandboxes/bx_test123/stop "));
    }

    #[tokio::test]
    async fn boat_client_rejects_path_escape_and_invalid_sandbox_id() {
        let client =
            BoatClient::with_token("http://127.0.0.1:9", "boat_tok_xyz", "default").expect("c");
        let temp = tempfile::tempdir().expect("tempdir");

        let bad_id = client
            .exec(
                "../evil",
                ExecCommandRequest {
                    command: "id".to_string(),
                    cwd: None,
                    timeout_seconds: None,
                    stream: None,
                    detached: None,
                },
            )
            .await;
        assert!(matches!(bad_id, Err(OmpError::InvalidArgs { .. })));

        let bad_scp = client
            .scp_workspace(
                temp.path(),
                "bx_123",
                ScpDirection::Download,
                "../../etc/passwd",
                "/etc/passwd",
            )
            .await;
        assert!(matches!(bad_scp, Err(OmpError::UnsafePath(_))));
    }
}
