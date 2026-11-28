//! Command execution sandbox policy: cwd confinement, environment secret scrubbing,
//! `CapabilityMask` enforcement, bounded output + timeout, and optional Linux `ulimit` wrapper.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use omp_core::vfs::SecretMasker;
use omp_core::workflow::{Capability, CapabilityMask};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

pub const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;
const REDACTED_MARKER: &str = "[REDACTED]";

const DEFAULT_SCRUBBED_ENV_KEYS: &[&str] = &[
    "BOAT_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "XAI_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "GITLAB_TOKEN",
    "NPM_TOKEN",
    "CARGO_REGISTRY_TOKEN",
    "DATABASE_URL",
    "REDIS_URL",
    "SSH_AUTH_SOCK",
];

const SENSITIVE_KEY_SUBSTRINGS: &[&str] = &[
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "PRIVATE_KEY",
    "API_KEY",
    "CREDENTIAL",
    "AUTH_HEADER",
    "BEARER",
    "COOKIE",
    "SESSION_KEY",
    "SIGNING_KEY",
    "ACCESS_KEY",
];

const NETWORK_PROXY_ENV_KEYS: &[&str] = &[
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
];

/// Errors produced by [`CommandSandboxPolicy`] validation and execution.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("missing required capability {missing:?} to execute command")]
    CapabilityDenied { missing: CapabilityMask },

    #[error("workspace or worktree root '{0}' does not exist or is not a directory")]
    InvalidRoot(PathBuf),

    #[error("cwd '{requested}' escapes confined sandbox boundaries")]
    CwdOutsideBoundary { requested: PathBuf },

    #[error("empty command is not allowed")]
    EmptyCommand,

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type SandboxResult<T> = std::result::Result<T, SandboxError>;

/// Optional POSIX/Linux `ulimit` resource ceilings applied when wrapping shell commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ResourceLimits {
    pub max_cpu_secs: Option<u64>,
    pub max_memory_kb: Option<u64>,
    pub max_file_size_blocks: Option<u64>,
    pub max_open_files: Option<u64>,
    pub max_processes: Option<u64>,
}

impl ResourceLimits {
    pub const fn is_empty(&self) -> bool {
        self.max_cpu_secs.is_none()
            && self.max_memory_kb.is_none()
            && self.max_file_size_blocks.is_none()
            && self.max_open_files.is_none()
            && self.max_processes.is_none()
    }
}

/// Captured, bounded, secret-scrubbed output from a sandboxed command execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct SandboxOutput {
    pub exit_code: Option<i32>,
    pub success: bool,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub elapsed_ms: u64,
    pub effective_cwd: PathBuf,
}

/// Zero-trust command sandbox policy enforcing cwd confinement, environment secret scrubbing,
/// `CapabilityMask` checks, bounded output + timeout, and optional Linux `ulimit` wrapping.
#[derive(Debug, Clone)]
pub struct CommandSandboxPolicy {
    workspace_root: PathBuf,
    allowed_roots: Vec<PathBuf>,
    capabilities: CapabilityMask,
    timeout: Duration,
    max_output_bytes: usize,
    resource_limits: ResourceLimits,
    scrub_env_keys: BTreeSet<String>,
    allowlist_env_keys: BTreeSet<String>,
}

impl CommandSandboxPolicy {
    /// Creates a policy confined to `workspace_root` with `CapabilityMask::CODER`.
    pub fn new(workspace_root: impl AsRef<Path>) -> SandboxResult<Self> {
        Self::for_capabilities(workspace_root, CapabilityMask::CODER)
    }

    /// Creates a policy confined to `workspace_root` governed by `capabilities`.
    pub fn for_capabilities(
        workspace_root: impl AsRef<Path>,
        capabilities: CapabilityMask,
    ) -> SandboxResult<Self> {
        let root = canonical_dir(workspace_root.as_ref())?;
        let scrub_env_keys = DEFAULT_SCRUBBED_ENV_KEYS
            .iter()
            .map(|k| (*k).to_string())
            .collect();
        Ok(Self {
            workspace_root: root.clone(),
            allowed_roots: vec![root],
            capabilities,
            timeout: DEFAULT_COMMAND_TIMEOUT,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            resource_limits: ResourceLimits::default(),
            scrub_env_keys,
            allowlist_env_keys: BTreeSet::new(),
        })
    }

    /// Permits execution inside an additional isolated worktree root.
    pub fn with_worktree_root(mut self, worktree_root: impl AsRef<Path>) -> SandboxResult<Self> {
        let root = canonical_dir(worktree_root.as_ref())?;
        if !self.allowed_roots.contains(&root) {
            self.allowed_roots.push(root);
        }
        Ok(self)
    }

    #[must_use]
    pub const fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    #[must_use]
    pub const fn with_max_output_bytes(mut self, max_output_bytes: usize) -> Self {
        self.max_output_bytes = max_output_bytes;
        self
    }

    #[must_use]
    pub const fn with_resource_limits(mut self, resource_limits: ResourceLimits) -> Self {
        self.resource_limits = resource_limits;
        self
    }

    #[must_use]
    pub fn with_scrubbed_env_key(mut self, key: impl Into<String>) -> Self {
        self.scrub_env_keys.insert(key.into());
        self
    }

    #[must_use]
    pub fn with_allowed_env_key(mut self, key: impl Into<String>) -> Self {
        self.allowlist_env_keys.insert(key.into());
        self
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn allowed_roots(&self) -> &[PathBuf] {
        &self.allowed_roots
    }

    pub const fn capabilities(&self) -> CapabilityMask {
        self.capabilities
    }

    pub const fn allows_exec(&self) -> bool {
        self.capabilities.contains(Capability::WorkspaceExec)
    }

    pub const fn allows_write(&self) -> bool {
        self.capabilities.contains(Capability::Write)
    }

    pub const fn allows_network(&self) -> bool {
        self.capabilities.contains(Capability::Network)
    }

    /// Authorizes command execution against `self.capabilities`.
    pub fn authorize_exec(&self) -> SandboxResult<()> {
        if self.allows_exec() {
            Ok(())
        } else {
            Err(SandboxError::CapabilityDenied {
                missing: CapabilityMask::WORKSPACE_EXEC,
            })
        }
    }

    /// Resolves and confines `requested_cwd` within `workspace_root` or an attached worktree root.
    pub fn resolve_cwd(&self, requested_cwd: Option<&Path>) -> SandboxResult<PathBuf> {
        let Some(req) = requested_cwd else {
            return Ok(self.workspace_root.clone());
        };
        if req.as_os_str().is_empty() {
            return Err(SandboxError::CwdOutsideBoundary {
                requested: req.to_path_buf(),
            });
        }

        let candidate = if req.is_absolute() {
            req.to_path_buf()
        } else {
            let mut clean = PathBuf::new();
            for comp in req.components() {
                match comp {
                    Component::CurDir => {}
                    Component::Normal(seg) => clean.push(seg),
                    Component::ParentDir => {
                        if !clean.pop() {
                            return Err(SandboxError::CwdOutsideBoundary {
                                requested: req.to_path_buf(),
                            });
                        }
                    }
                    Component::RootDir | Component::Prefix(_) => {
                        return Err(SandboxError::CwdOutsideBoundary {
                            requested: req.to_path_buf(),
                        });
                    }
                }
            }
            self.workspace_root.join(clean)
        };

        let Ok(canonical) = fs::canonicalize(&candidate) else {
            return Err(SandboxError::CwdOutsideBoundary {
                requested: req.to_path_buf(),
            });
        };
        if !canonical.is_dir() {
            return Err(SandboxError::CwdOutsideBoundary {
                requested: req.to_path_buf(),
            });
        }
        if self
            .allowed_roots
            .iter()
            .any(|root| canonical.starts_with(root))
        {
            Ok(canonical)
        } else {
            Err(SandboxError::CwdOutsideBoundary {
                requested: req.to_path_buf(),
            })
        }
    }

    /// Scrubs sensitive secrets (and network proxies when `Network` capability is absent)
    /// from an environment iterator, returning a clean env map and populated `SecretMasker`.
    pub fn scrub_env<I, K, V>(&self, env: I) -> (BTreeMap<String, String>, SecretMasker)
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let mut clean = BTreeMap::new();
        let mut masker = SecretMasker::new();

        for (raw_k, raw_v) in env {
            let key = raw_k.into();
            let val = raw_v.into();

            if !self.allows_network() && NETWORK_PROXY_ENV_KEYS.contains(&key.as_str()) {
                continue;
            }

            if self.allowlist_env_keys.contains(&key) {
                clean.insert(key, val);
                continue;
            }

            if self.is_secret_env_entry(&key, &val, &masker) {
                if val.len() >= 4 {
                    masker.add_secret(val);
                }
                continue;
            }

            clean.insert(key, val);
        }

        if !self.allows_write() {
            clean.insert("OMP_SANDBOX_READONLY".to_string(), "1".to_string());
        }
        if !self.allows_network() {
            clean.insert("OMP_SANDBOX_NO_NETWORK".to_string(), "1".to_string());
        }

        (clean, masker)
    }

    /// Wraps `command` with Linux `ulimit` guards when `resource_limits` are configured.
    pub fn wrap_command_with_ulimit(&self, command: &str) -> String {
        if self.resource_limits.is_empty() {
            return command.to_string();
        }
        let mut prefix = String::new();
        if let Some(cpu) = self.resource_limits.max_cpu_secs {
            let _ = write!(prefix, "ulimit -t {cpu} 2>/dev/null || true; ");
        }
        if let Some(mem_kb) = self.resource_limits.max_memory_kb {
            let _ = write!(prefix, "ulimit -v {mem_kb} 2>/dev/null || true; ");
        }
        if let Some(blocks) = self.resource_limits.max_file_size_blocks {
            let _ = write!(prefix, "ulimit -f {blocks} 2>/dev/null || true; ");
        }
        if let Some(nofile) = self.resource_limits.max_open_files {
            let _ = write!(prefix, "ulimit -n {nofile} 2>/dev/null || true; ");
        }
        if let Some(nproc) = self.resource_limits.max_processes {
            let _ = write!(prefix, "ulimit -u {nproc} 2>/dev/null || true; ");
        }
        format!("{prefix}{command}")
    }

    /// Executes `command` inside the confined sandbox with scrubbed environment, bounded output,
    /// capability checks, timeout, and optional Linux `ulimit` wrapper.
    pub async fn execute_shell(
        &self,
        command: &str,
        requested_cwd: Option<&Path>,
    ) -> SandboxResult<SandboxOutput> {
        self.authorize_exec()?;
        if command.trim().is_empty() {
            return Err(SandboxError::EmptyCommand);
        }

        let effective_cwd = self.resolve_cwd(requested_cwd)?;
        let (clean_env, masker) = self.scrub_env(std::env::vars());
        let wrapped = if cfg!(target_os = "linux") {
            self.wrap_command_with_ulimit(command)
        } else {
            command.to_string()
        };

        let mut cmd = build_shell_command(&wrapped);
        cmd.current_dir(&effective_cwd)
            .env_clear()
            .envs(&clean_env)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let started = Instant::now();
        let mut child = cmd.spawn()?;
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let cap = self.max_output_bytes;
        let run_future = async {
            let (stdout_res, stderr_res, status_res) = tokio::join!(
                read_bounded(stdout_pipe, cap),
                read_bounded(stderr_pipe, cap),
                child.wait(),
            );
            Ok::<_, std::io::Error>((stdout_res?, stderr_res?, status_res?))
        };

        match tokio::time::timeout(self.timeout, run_future).await {
            Ok(Ok(((out_bytes, out_trunc), (err_bytes, err_trunc), status))) => {
                let elapsed_ms = started.elapsed().as_millis() as u64;
                Ok(SandboxOutput {
                    exit_code: status.code(),
                    success: status.success(),
                    timed_out: false,
                    stdout: mask_and_format(&masker, &out_bytes, out_trunc),
                    stderr: mask_and_format(&masker, &err_bytes, err_trunc),
                    stdout_truncated: out_trunc,
                    stderr_truncated: err_trunc,
                    elapsed_ms,
                    effective_cwd,
                })
            }
            Ok(Err(err)) => Err(SandboxError::Io(err)),
            Err(_) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                let elapsed_ms = started.elapsed().as_millis() as u64;
                Ok(SandboxOutput {
                    exit_code: None,
                    success: false,
                    timed_out: true,
                    stdout: String::new(),
                    stderr: format!("command timed out after {}ms", self.timeout.as_millis()),
                    stdout_truncated: false,
                    stderr_truncated: false,
                    elapsed_ms,
                    effective_cwd,
                })
            }
        }
    }

    fn is_secret_env_entry(&self, key: &str, val: &str, masker: &SecretMasker) -> bool {
        if self.scrub_env_keys.contains(key) {
            return true;
        }
        let upper = key.to_ascii_uppercase();
        if SENSITIVE_KEY_SUBSTRINGS
            .iter()
            .any(|needle| upper.contains(needle))
        {
            return true;
        }
        masker.mask_text(val).contains(REDACTED_MARKER)
    }
}

fn canonical_dir(path: &Path) -> SandboxResult<PathBuf> {
    if !path.is_dir() {
        return Err(SandboxError::InvalidRoot(path.to_path_buf()));
    }
    Ok(fs::canonicalize(path)?)
}

fn build_shell_command(command: &str) -> Command {
    if cfg!(windows) {
        let mut cmd = Command::new("cmd");
        cmd.arg("/C").arg(command);
        cmd
    } else {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(command);
        cmd
    }
}

async fn read_bounded<R>(pipe: Option<R>, max_bytes: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let Some(mut reader) = pipe else {
        return Ok((Vec::new(), false));
    };

    let mut collected = Vec::new();
    let mut truncated = false;
    let mut chunk = [0u8; 4096];

    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        if collected.len() < max_bytes {
            let remaining = max_bytes - collected.len();
            let take = n.min(remaining);
            collected.extend_from_slice(&chunk[..take]);
            if take < n {
                truncated = true;
            }
        } else {
            truncated = true;
        }
    }

    Ok((collected, truncated))
}

fn mask_and_format(masker: &SecretMasker, bytes: &[u8], truncated: bool) -> String {
    let lossy = String::from_utf8_lossy(bytes);
    let redacted = masker.mask_text(&lossy);
    if truncated {
        format!("{redacted}\n...[truncated]")
    } else {
        redacted
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn capability_mask_denies_explorer_and_allows_coder() {
        let ws = TempDir::new().expect("tempdir");

        let explorer = CommandSandboxPolicy::for_capabilities(ws.path(), CapabilityMask::EXPLORER)
            .expect("explorer policy");
        assert!(!explorer.allows_exec());
        assert!(!explorer.allows_write());
        assert!(!explorer.allows_network());
        assert!(matches!(
            explorer.authorize_exec(),
            Err(SandboxError::CapabilityDenied { .. })
        ));

        let coder = CommandSandboxPolicy::for_capabilities(ws.path(), CapabilityMask::CODER)
            .expect("coder policy");
        assert!(coder.allows_exec());
        assert!(coder.allows_write());
        assert!(!coder.allows_network());
        coder.authorize_exec().expect("coder may exec");
    }

    #[test]
    fn confines_cwd_to_workspace_and_attached_worktree() {
        let ws = TempDir::new().expect("ws");
        let sub = ws.path().join("src");
        fs::create_dir_all(&sub).expect("create src");
        let outside = TempDir::new().expect("outside");
        let wt = TempDir::new().expect("wt");

        let policy = CommandSandboxPolicy::new(ws.path())
            .expect("policy")
            .with_worktree_root(wt.path())
            .expect("attach worktree");

        assert_eq!(
            policy.resolve_cwd(None).expect("default cwd"),
            fs::canonicalize(ws.path()).expect("canon")
        );
        assert_eq!(
            policy
                .resolve_cwd(Some(Path::new("src")))
                .expect("relative sub"),
            fs::canonicalize(&sub).expect("canon sub")
        );
        assert_eq!(
            policy.resolve_cwd(Some(wt.path())).expect("worktree cwd"),
            fs::canonicalize(wt.path()).expect("canon wt")
        );

        assert!(matches!(
            policy.resolve_cwd(Some(Path::new(".."))),
            Err(SandboxError::CwdOutsideBoundary { .. })
        ));
        assert!(matches!(
            policy.resolve_cwd(Some(outside.path())),
            Err(SandboxError::CwdOutsideBoundary { .. })
        ));
    }

    #[test]
    fn scrubs_env_secrets_and_network_proxies() {
        let ws = TempDir::new().expect("ws");
        let policy = CommandSandboxPolicy::for_capabilities(ws.path(), CapabilityMask::CODER)
            .expect("policy")
            .with_allowed_env_key("CUSTOM_SAFE_TOKEN");

        let input = vec![
            ("PATH", "/usr/bin"),
            ("BOAT_API_KEY", "boat_supersecret123"),
            ("MY_CUSTOM_SECRET", "s3cr3t_value"),
            ("RANDOM_VAR", "sk-1234567890abcdef"),
            ("HTTP_PROXY", "http://127.0.0.1:8080"),
            ("CUSTOM_SAFE_TOKEN", "allowed-value"),
        ];

        let (scrubbed, masker) = policy.scrub_env(input);
        assert_eq!(scrubbed.get("PATH").map(String::as_str), Some("/usr/bin"));
        assert_eq!(
            scrubbed.get("CUSTOM_SAFE_TOKEN").map(String::as_str),
            Some("allowed-value")
        );
        assert!(!scrubbed.contains_key("BOAT_API_KEY"));
        assert!(!scrubbed.contains_key("MY_CUSTOM_SECRET"));
        assert!(!scrubbed.contains_key("RANDOM_VAR"));
        assert!(!scrubbed.contains_key("HTTP_PROXY"));
        assert_eq!(
            scrubbed.get("OMP_SANDBOX_NO_NETWORK").map(String::as_str),
            Some("1")
        );
        assert!(
            masker
                .mask_text("leaked s3cr3t_value")
                .contains("[REDACTED]")
        );
    }

    #[test]
    fn formats_ulimit_wrapper_deterministically() {
        let ws = TempDir::new().expect("ws");
        let policy = CommandSandboxPolicy::new(ws.path())
            .expect("policy")
            .with_resource_limits(ResourceLimits {
                max_cpu_secs: Some(10),
                max_memory_kb: Some(524_288),
                max_file_size_blocks: None,
                max_open_files: Some(256),
                max_processes: None,
            });
        let wrapped = policy.wrap_command_with_ulimit("cargo test");
        assert!(wrapped.contains("ulimit -t 10"));
        assert!(wrapped.contains("ulimit -v 524288"));
        assert!(wrapped.contains("ulimit -n 256"));
        assert!(wrapped.ends_with("cargo test"));
    }

    #[tokio::test]
    async fn executes_with_bounded_output_and_timeout() {
        let ws = TempDir::new().expect("ws");
        let policy = CommandSandboxPolicy::new(ws.path())
            .expect("policy")
            .with_max_output_bytes(32)
            .with_timeout(Duration::from_millis(250))
            .with_resource_limits(ResourceLimits {
                max_cpu_secs: Some(5),
                ..ResourceLimits::default()
            });

        // Explorer cannot execute commands at all.
        let explorer = CommandSandboxPolicy::for_capabilities(ws.path(), CapabilityMask::EXPLORER)
            .expect("explorer");
        assert!(matches!(
            explorer.execute_shell("echo hi", None).await,
            Err(SandboxError::CapabilityDenied { .. })
        ));

        // Bounded output test.
        let out = policy
            .execute_shell("printf '0123456789abcdef0123456789abcdefEXTRA'", None)
            .await
            .expect("exec");
        assert!(out.success);
        assert!(!out.timed_out);
        assert!(out.stdout_truncated);
        assert!(out.stdout.starts_with("0123456789abcdef0123456789abcdef"));
        assert!(out.stdout.contains("[truncated]"));

        // Timeout test.
        let timed = policy
            .execute_shell("sleep 2", None)
            .await
            .expect("timeout returns output");
        assert!(timed.timed_out);
        assert!(!timed.success);
    }
}
