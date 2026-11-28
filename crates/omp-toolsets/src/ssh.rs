use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use omp_core::vfs::SecretMasker;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::error::{ToolsetError, ToolsetResult};
use crate::path_util::{resolve_existing_path, resolve_workspace_target};

const DEFAULT_CONTROL_PERSIST_SECS: u64 = 300;
const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 15;
const DEFAULT_EXEC_TIMEOUT_SECS: u64 = 60;
const MAX_SSH_READ_LINES: usize = 2_000;
const MAX_OUTPUT_BYTES: usize = 512 * 1024;

/// Validated SSH destination target (`[user@]host[:port]`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SshTarget {
    pub host: String,
    pub user: Option<String>,
    pub port: Option<u16>,
    pub identity_file: Option<PathBuf>,
}

impl SshTarget {
    /// Creates a target after strictly validating `host` against flag and shell injection.
    pub fn new(host: impl Into<String>) -> ToolsetResult<Self> {
        let host = host.into();
        validate_ssh_host(&host)?;
        Ok(Self {
            host,
            user: None,
            port: None,
            identity_file: None,
        })
    }

    /// Parses `[user@]host[:port]` (or IPv6 `[user@][::1]:2222`).
    pub fn parse(spec: &str) -> ToolsetResult<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(ToolsetError::InvalidArg("SSH target is empty".to_string()));
        }

        let (user, host_port) = if let Some((u, rest)) = trimmed.split_once('@') {
            validate_ssh_user(u)?;
            (Some(u.to_string()), rest)
        } else {
            (None, trimmed)
        };

        let (host, port) = if let Some(after_bracket) = host_port.strip_prefix('[') {
            let Some((h, rest)) = after_bracket.split_once(']') else {
                return Err(ToolsetError::InvalidArg(format!(
                    "unclosed bracketed host in SSH target '{spec}'"
                )));
            };
            let port = if rest.is_empty() {
                None
            } else if let Some(p_str) = rest.strip_prefix(':') {
                Some(parse_port(p_str)?)
            } else {
                return Err(ToolsetError::InvalidArg(format!(
                    "unexpected trailing characters '{rest}' in SSH target"
                )));
            };
            (h, port)
        } else if let Some((h, p_str)) = host_port.rsplit_once(':')
            && !h.contains(':')
        {
            (h, Some(parse_port(p_str)?))
        } else {
            (host_port, None)
        };

        validate_ssh_host(host)?;
        Ok(Self {
            host: host.to_string(),
            user,
            port,
            identity_file: None,
        })
    }

    pub fn with_user(mut self, user: impl Into<String>) -> ToolsetResult<Self> {
        let user = user.into();
        validate_ssh_user(&user)?;
        self.user = Some(user);
        Ok(self)
    }

    pub fn with_port(mut self, port: u16) -> ToolsetResult<Self> {
        if port == 0 {
            return Err(ToolsetError::InvalidArg(
                "SSH port must be non-zero".to_string(),
            ));
        }
        self.port = Some(port);
        Ok(self)
    }

    pub fn with_identity_file(mut self, path: impl Into<PathBuf>) -> ToolsetResult<Self> {
        let path = path.into();
        let s = path.to_string_lossy();
        if s.is_empty() || s.starts_with('-') || s.contains('\0') {
            return Err(ToolsetError::InvalidArg(format!(
                "invalid SSH identity file path '{s}'"
            )));
        }
        self.identity_file = Some(path);
        Ok(self)
    }

    /// Formats `user@host` or `host` (guaranteed safe from leading `-`).
    pub fn destination(&self) -> String {
        match &self.user {
            Some(user) => format!("{user}@{}", self.host),
            None => self.host.clone(),
        }
    }
}

/// Direction for [`SshControlPool::sync`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SshSyncDirection {
    Upload,
    Download,
}

/// Configuration for [`SshControlPool`].
#[derive(Debug, Clone)]
pub struct SshPoolConfig {
    pub control_dir: PathBuf,
    pub control_persist_secs: u64,
    pub connect_timeout_secs: u64,
    pub default_exec_timeout_secs: u64,
    pub ssh_binary: String,
    pub scp_binary: String,
}

impl Default for SshPoolConfig {
    fn default() -> Self {
        Self {
            control_dir: std::env::temp_dir().join("omp-ssh-ctl"),
            control_persist_secs: DEFAULT_CONTROL_PERSIST_SECS,
            connect_timeout_secs: DEFAULT_CONNECT_TIMEOUT_SECS,
            default_exec_timeout_secs: DEFAULT_EXEC_TIMEOUT_SECS,
            ssh_binary: "ssh".to_string(),
            scp_binary: "scp".to_string(),
        }
    }
}

/// Output of an SSH command execution with `SecretMasker` scrubbing applied.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SshExecOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
    pub redactions: usize,
    pub control_path: String,
}

/// Output of a bounded remote file read over SSH.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SshReadOutput {
    pub remote_path: String,
    pub start_line: usize,
    pub lines_returned: usize,
    pub content: String,
    pub truncated: bool,
    pub redactions: usize,
}

/// Output of an `scp` sync operation over the multiplexed `ControlMaster` socket.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SshSyncOutput {
    pub direction: SshSyncDirection,
    pub local_path: String,
    pub remote_path: String,
    pub stdout: String,
    pub stderr: String,
    pub redactions: usize,
    pub control_path: String,
}

/// Multiplexed SSH `ControlMaster` runner (`exec`, `read`, `sync`) with strict target/path
/// validation and [`SecretMasker`] scrubbing on stdout and stderr.
#[derive(Debug, Clone)]
pub struct SshControlPool {
    config: SshPoolConfig,
    masker: Arc<RwLock<SecretMasker>>,
}

impl Default for SshControlPool {
    fn default() -> Self {
        Self::new()
    }
}

impl SshControlPool {
    pub fn new() -> Self {
        Self::with_config(SshPoolConfig::default())
    }

    pub fn with_config(config: SshPoolConfig) -> Self {
        Self {
            config,
            masker: Arc::new(RwLock::new(SecretMasker::new())),
        }
    }

    pub fn with_masker(config: SshPoolConfig, masker: Arc<RwLock<SecretMasker>>) -> Self {
        Self { config, masker }
    }

    pub fn masker(&self) -> &Arc<RwLock<SecretMasker>> {
        &self.masker
    }

    pub fn add_secret(&self, secret: impl Into<String>) {
        self.masker.write().add_secret(secret);
    }

    /// Computes a short deterministic `ControlMaster` socket path for `target`.
    pub fn control_path_for(&self, target: &SshTarget) -> PathBuf {
        let key = format!(
            "{}@{}:{}",
            target.user.as_deref().unwrap_or(""),
            target.host,
            target.port.unwrap_or(22)
        );
        let hash = fnv1a_64(key.as_bytes());
        self.config
            .control_dir
            .join(format!("omp-{hash:016x}.sock"))
    }

    /// Builds the `ssh` argument vector (exposed for verification and testing).
    pub fn build_ssh_exec_args(
        &self,
        target: &SshTarget,
        command: &str,
    ) -> ToolsetResult<Vec<String>> {
        validate_target_fields(target)?;
        if command.trim().is_empty() || command.contains('\0') {
            return Err(ToolsetError::InvalidArg(
                "remote SSH command must be non-empty and free of NUL bytes".to_string(),
            ));
        }

        let mut args = self.build_common_control_args(target);
        if let Some(port) = target.port {
            args.push("-p".to_string());
            args.push(port.to_string());
        }
        if let Some(id) = &target.identity_file {
            args.push("-i".to_string());
            args.push(id.to_string_lossy().into_owned());
        }
        args.push("--".to_string());
        args.push(target.destination());
        args.push(command.to_string());
        Ok(args)
    }

    /// Builds the `scp` argument vector (exposed for verification and testing).
    pub fn build_scp_args(
        &self,
        target: &SshTarget,
        direction: SshSyncDirection,
        local_path: &Path,
        remote_path: &str,
        recursive: bool,
    ) -> ToolsetResult<Vec<String>> {
        validate_target_fields(target)?;
        validate_remote_path(remote_path)?;
        let local_str = local_path.to_string_lossy();
        if local_str.starts_with('-') || local_str.contains('\0') {
            return Err(ToolsetError::UnsafePath(local_str.into_owned()));
        }

        let mut args = self.build_common_control_args(target);
        if let Some(port) = target.port {
            args.push("-P".to_string());
            args.push(port.to_string());
        }
        if let Some(id) = &target.identity_file {
            args.push("-i".to_string());
            args.push(id.to_string_lossy().into_owned());
        }
        if recursive {
            args.push("-r".to_string());
        }
        args.push("--".to_string());

        let remote_spec = format!("{}:{remote_path}", target.destination());
        match direction {
            SshSyncDirection::Upload => {
                args.push(local_str.into_owned());
                args.push(remote_spec);
            }
            SshSyncDirection::Download => {
                args.push(remote_spec);
                args.push(local_str.into_owned());
            }
        }
        Ok(args)
    }

    /// Runs a command on `target` over a multiplexed SSH `ControlMaster` socket.
    pub async fn exec(
        &self,
        target: &SshTarget,
        command: &str,
        timeout_secs: Option<u64>,
    ) -> ToolsetResult<SshExecOutput> {
        self.ensure_control_dir()?;
        let args = self.build_ssh_exec_args(target, command)?;
        let control_path = self.control_path_for(target).to_string_lossy().into_owned();
        let timeout = Duration::from_secs(
            timeout_secs
                .unwrap_or(self.config.default_exec_timeout_secs)
                .clamp(1, 600),
        );

        let output = run_bounded_command(&self.config.ssh_binary, &args, timeout).await?;
        let (stdout, r1, trunc1) = self.scrub_and_bound(&output.stdout);
        let (stderr, r2, trunc2) = self.scrub_and_bound(&output.stderr);

        Ok(SshExecOutput {
            exit_code: output.status.code().unwrap_or(-1),
            stdout,
            stderr,
            truncated: trunc1 || trunc2,
            redactions: r1 + r2,
            control_path,
        })
    }

    /// Reads a bounded line slice `[start_line .. start_line + max_lines)` of a remote file.
    pub async fn read(
        &self,
        target: &SshTarget,
        remote_path: &str,
        start_line: usize,
        max_lines: usize,
    ) -> ToolsetResult<SshReadOutput> {
        validate_target_fields(target)?;
        validate_remote_path(remote_path)?;
        if start_line == 0 {
            return Err(ToolsetError::InvalidArg(
                "start_line must be >= 1".to_string(),
            ));
        }
        if max_lines == 0 {
            return Err(ToolsetError::InvalidArg(
                "max_lines must be >= 1".to_string(),
            ));
        }

        let bounded_lines = max_lines.min(MAX_SSH_READ_LINES);
        // Request one extra line so we can tell whether the file was truncated.
        let probe_end = start_line.saturating_add(bounded_lines);
        let quoted_path = shell_single_quote(remote_path);
        let remote_cmd =
            format!("sed -n '{start_line},{probe_end}p;{probe_end}q' -- {quoted_path}");

        let exec_res = self.exec(target, &remote_cmd, None).await?;
        if exec_res.exit_code != 0 {
            return Err(ToolsetError::CommandFailed {
                command: "ssh read".to_string(),
                code: Some(exec_res.exit_code),
                stderr: exec_res.stderr,
            });
        }

        let all_lines: Vec<&str> = exec_res.stdout.lines().collect();
        let truncated = all_lines.len() > bounded_lines || exec_res.truncated;
        let kept: Vec<&str> = all_lines.into_iter().take(bounded_lines).collect();
        let lines_returned = kept.len();
        let content = kept.join("\n");

        Ok(SshReadOutput {
            remote_path: remote_path.to_string(),
            start_line,
            lines_returned,
            content,
            truncated,
            redactions: exec_res.redactions,
        })
    }

    /// Uploads or downloads a file/directory between `workspace_root` and `target` via `scp`
    /// reusing the multiplexed `ControlMaster` socket.
    pub async fn sync(
        &self,
        target: &SshTarget,
        workspace_root: &Path,
        direction: SshSyncDirection,
        local_path: &str,
        remote_path: &str,
        timeout_secs: Option<u64>,
    ) -> ToolsetResult<SshSyncOutput> {
        self.ensure_control_dir()?;
        let (resolved_local, recursive) = match direction {
            SshSyncDirection::Upload => {
                let p = resolve_existing_path(workspace_root, local_path)?;
                let is_dir = p.is_dir();
                (p, is_dir)
            }
            SshSyncDirection::Download => {
                let p = resolve_workspace_target(workspace_root, local_path)?;
                (p, false)
            }
        };

        let args =
            self.build_scp_args(target, direction, &resolved_local, remote_path, recursive)?;
        let control_path = self.control_path_for(target).to_string_lossy().into_owned();
        let timeout = Duration::from_secs(
            timeout_secs
                .unwrap_or(self.config.default_exec_timeout_secs)
                .clamp(1, 600),
        );

        let output = run_bounded_command(&self.config.scp_binary, &args, timeout).await?;
        let (stdout, r1, _) = self.scrub_and_bound(&output.stdout);
        let (stderr, r2, _) = self.scrub_and_bound(&output.stderr);

        if !output.status.success() {
            return Err(ToolsetError::CommandFailed {
                command: "scp".to_string(),
                code: output.status.code(),
                stderr,
            });
        }

        Ok(SshSyncOutput {
            direction,
            local_path: resolved_local.display().to_string(),
            remote_path: remote_path.to_string(),
            stdout,
            stderr,
            redactions: r1 + r2,
            control_path,
        })
    }

    /// Queries whether an active `ControlMaster` socket exists for `target` (`ssh -O check`).
    pub async fn check_master(&self, target: &SshTarget) -> ToolsetResult<bool> {
        validate_target_fields(target)?;
        let ctl = self.control_path_for(target).to_string_lossy().into_owned();
        let args = vec![
            "-O".to_string(),
            "check".to_string(),
            "-o".to_string(),
            format!("ControlPath={ctl}"),
            "--".to_string(),
            target.destination(),
        ];
        let output =
            run_bounded_command(&self.config.ssh_binary, &args, Duration::from_secs(5)).await?;
        Ok(output.status.success())
    }

    /// Gracefully shuts down the `ControlMaster` socket for `target` (`ssh -O exit`).
    pub async fn close_master(&self, target: &SshTarget) -> ToolsetResult<()> {
        validate_target_fields(target)?;
        let ctl = self.control_path_for(target).to_string_lossy().into_owned();
        let args = vec![
            "-O".to_string(),
            "exit".to_string(),
            "-o".to_string(),
            format!("ControlPath={ctl}"),
            "--".to_string(),
            target.destination(),
        ];
        let _ = run_bounded_command(&self.config.ssh_binary, &args, Duration::from_secs(5)).await?;
        Ok(())
    }

    fn build_common_control_args(&self, target: &SshTarget) -> Vec<String> {
        let ctl = self.control_path_for(target).to_string_lossy().into_owned();
        vec![
            "-o".to_string(),
            "ControlMaster=auto".to_string(),
            "-o".to_string(),
            format!("ControlPersist={}", self.config.control_persist_secs),
            "-o".to_string(),
            format!("ControlPath={ctl}"),
            "-o".to_string(),
            "BatchMode=yes".to_string(),
            "-o".to_string(),
            format!("ConnectTimeout={}", self.config.connect_timeout_secs),
        ]
    }

    fn ensure_control_dir(&self) -> ToolsetResult<()> {
        std::fs::create_dir_all(&self.config.control_dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o700);
            std::fs::set_permissions(&self.config.control_dir, perms)?;
        }
        Ok(())
    }

    fn scrub_and_bound(&self, bytes: &[u8]) -> (String, usize, bool) {
        let (slice, truncated) = if bytes.len() > MAX_OUTPUT_BYTES {
            (&bytes[..MAX_OUTPUT_BYTES], true)
        } else {
            (bytes, false)
        };
        let raw = String::from_utf8_lossy(slice);
        let masked = self.masker.read().mask_text_with_stats(&raw);
        (masked.text, masked.redactions, truncated)
    }
}

async fn run_bounded_command(
    binary: &str,
    args: &[String],
    timeout: Duration,
) -> ToolsetResult<std::process::Output> {
    let mut cmd = Command::new(binary);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let child = cmd
        .spawn()
        .map_err(|e| ToolsetError::Other(format!("failed to spawn '{binary}': {e}")))?;

    match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(res) => Ok(res?),
        Err(_) => Err(ToolsetError::CommandFailed {
            command: binary.to_string(),
            code: None,
            stderr: format!("timed out after {}s", timeout.as_secs()),
        }),
    }
}

fn validate_target_fields(target: &SshTarget) -> ToolsetResult<()> {
    validate_ssh_host(&target.host)?;
    if let Some(user) = &target.user {
        validate_ssh_user(user)?;
    }
    if target.port == Some(0) {
        return Err(ToolsetError::InvalidArg(
            "SSH port must be non-zero".to_string(),
        ));
    }
    if let Some(id) = &target.identity_file {
        let s = id.to_string_lossy();
        if s.is_empty() || s.starts_with('-') || s.contains('\0') {
            return Err(ToolsetError::InvalidArg(format!(
                "invalid SSH identity file '{s}'"
            )));
        }
    }
    Ok(())
}

/// Validates an SSH hostname/IP, rejecting `-` flag injection and shell/control characters.
pub fn validate_ssh_host(host: &str) -> ToolsetResult<()> {
    if host.is_empty() || host.len() > 253 {
        return Err(ToolsetError::InvalidArg(
            "SSH host must be 1..=253 characters".to_string(),
        ));
    }
    if host.starts_with('-') || host.starts_with('.') {
        return Err(ToolsetError::InvalidArg(format!(
            "invalid SSH host '{host}': leading '-' or '.' is forbidden"
        )));
    }
    if !host
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b':'))
    {
        return Err(ToolsetError::InvalidArg(format!(
            "invalid characters in SSH host '{host}'"
        )));
    }
    Ok(())
}

/// Validates an SSH username, rejecting `-` flag injection and unsafe characters.
pub fn validate_ssh_user(user: &str) -> ToolsetResult<()> {
    if user.is_empty() || user.len() > 64 {
        return Err(ToolsetError::InvalidArg(
            "SSH user must be 1..=64 characters".to_string(),
        ));
    }
    if user.starts_with('-') {
        return Err(ToolsetError::InvalidArg(format!(
            "invalid SSH user '{user}': leading '-' is forbidden"
        )));
    }
    if !user
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return Err(ToolsetError::InvalidArg(format!(
            "invalid characters in SSH user '{user}'"
        )));
    }
    Ok(())
}

/// Validates a remote file path against `-` flag injection and NUL/newline injection.
pub fn validate_remote_path(path: &str) -> ToolsetResult<()> {
    if path.trim().is_empty() {
        return Err(ToolsetError::InvalidArg(
            "remote path must not be empty".to_string(),
        ));
    }
    if path.starts_with('-') {
        return Err(ToolsetError::InvalidArg(format!(
            "remote path '{path}' must not start with '-'"
        )));
    }
    if path.contains(['\0', '\r', '\n']) {
        return Err(ToolsetError::InvalidArg(
            "remote path contains forbidden control characters".to_string(),
        ));
    }
    Ok(())
}

fn parse_port(raw: &str) -> ToolsetResult<u16> {
    let port = raw
        .parse::<u16>()
        .map_err(|_| ToolsetError::InvalidArg(format!("invalid SSH port '{raw}'")))?;
    if port == 0 {
        return Err(ToolsetError::InvalidArg(
            "SSH port must be non-zero".to_string(),
        ));
    }
    Ok(port)
}

fn shell_single_quote(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('\'');
    for ch in input.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn rejects_flag_injection_in_host_user_and_paths() {
        assert!(SshTarget::new("-oProxyCommand=evil").is_err());
        assert!(SshTarget::parse("-Jattacker@host").is_err());
        assert!(SshTarget::parse("user@host;rm -rf /").is_err());
        assert!(
            SshTarget::new("host")
                .unwrap()
                .with_user("-baduser")
                .is_err()
        );
        assert!(validate_remote_path("-rf").is_err());
        assert!(validate_remote_path("/etc/passwd\nrm").is_err());

        let ok = SshTarget::parse("deploy@prod.example.com:2222").expect("valid target");
        assert_eq!(ok.user.as_deref(), Some("deploy"));
        assert_eq!(ok.host, "prod.example.com");
        assert_eq!(ok.port, Some(2222));
    }

    #[test]
    fn builds_controlmaster_ssh_and_scp_args() {
        let dir = tempdir().expect("tempdir");
        let pool = SshControlPool::with_config(SshPoolConfig {
            control_dir: dir.path().join("ctl"),
            ..SshPoolConfig::default()
        });
        let target = SshTarget::parse("alice@192.0.2.10:2200").expect("target");
        let args = pool
            .build_ssh_exec_args(&target, "uname -a")
            .expect("build args");

        assert!(args.contains(&"ControlMaster=auto".to_string()));
        assert!(args.contains(&"ControlPersist=300".to_string()));
        assert!(args.contains(&"BatchMode=yes".to_string()));
        assert!(args.iter().any(|a| a.starts_with("ControlPath=")));
        assert_eq!(
            args[args.len() - 3..],
            ["--", "alice@192.0.2.10", "uname -a"]
        );

        let local_file = dir.path().join("artifact.txt");
        std::fs::write(&local_file, b"ok").expect("write");
        let scp_args = pool
            .build_scp_args(
                &target,
                SshSyncDirection::Upload,
                &local_file,
                "/tmp/artifact.txt",
                false,
            )
            .expect("scp args");
        assert!(scp_args.contains(&"ControlMaster=auto".to_string()));
        assert!(scp_args.contains(&"-P".to_string()));
        assert!(scp_args.contains(&"2200".to_string()));
        assert!(scp_args.ends_with(&[
            "--".to_string(),
            local_file.to_string_lossy().into_owned(),
            "alice@192.0.2.10:/tmp/artifact.txt".to_string(),
        ]));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mock_ssh_and_scp_scrub_secrets_and_bound_read() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().expect("tempdir");
        let fake_ssh = dir.path().join("fake_ssh.sh");
        let fake_scp = dir.path().join("fake_scp.sh");

        std::fs::write(
            &fake_ssh,
            r#"#!/usr/bin/env bash
set -euo pipefail
cmd="${@: -1}"
if [[ "$cmd" == sed* ]]; then
  printf "line1 sk-secret123456789\nline2\nline3\n"
else
  printf "out=boat_topsecret9999\nargs=%s\n" "$*"
  printf "err=ghp_supersecret123456\n" >&2
fi
"#,
        )
        .expect("write fake_ssh");
        std::fs::set_permissions(&fake_ssh, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake_ssh");

        std::fs::write(
            &fake_scp,
            r#"#!/usr/bin/env bash
set -euo pipefail
printf "scp_ok sk-9876543210abcd\n"
"#,
        )
        .expect("write fake_scp");
        std::fs::set_permissions(&fake_scp, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake_scp");

        let pool = SshControlPool::with_config(SshPoolConfig {
            control_dir: dir.path().join("ctl"),
            ssh_binary: fake_ssh.to_string_lossy().into_owned(),
            scp_binary: fake_scp.to_string_lossy().into_owned(),
            ..SshPoolConfig::default()
        });
        pool.add_secret("custom_token_value_123");

        let target = SshTarget::parse("ops@example.com").expect("target");

        let exec_res = pool.exec(&target, "echo hi", Some(10)).await.expect("exec");
        assert_eq!(exec_res.exit_code, 0);
        assert!(!exec_res.stdout.contains("boat_topsecret9999"));
        assert!(!exec_res.stderr.contains("ghp_supersecret123456"));
        assert!(exec_res.stdout.contains("ControlMaster=auto"));
        assert!(exec_res.stdout.contains("BatchMode=yes"));
        assert!(exec_res.redactions >= 2);

        let read_res = pool
            .read(&target, "/var/log/app.log", 1, 2)
            .await
            .expect("read");
        assert_eq!(read_res.lines_returned, 2);
        assert!(read_res.truncated);
        assert!(!read_res.content.contains("sk-secret123456789"));

        let up_file = dir.path().join("local.txt");
        std::fs::write(&up_file, b"hello").expect("write local");
        let sync_res = pool
            .sync(
                &target,
                dir.path(),
                SshSyncDirection::Upload,
                "local.txt",
                "/tmp/remote.txt",
                Some(10),
            )
            .await
            .expect("sync");
        assert!(!sync_res.stdout.contains("sk-9876543210abcd"));
        assert!(sync_res.redactions >= 1);

        let escape_sync = pool
            .sync(
                &target,
                dir.path(),
                SshSyncDirection::Download,
                "../escape.txt",
                "/tmp/remote.txt",
                None,
            )
            .await;
        assert!(matches!(escape_sync, Err(ToolsetError::UnsafePath(_))));
    }
}
