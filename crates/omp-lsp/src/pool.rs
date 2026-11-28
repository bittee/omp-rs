use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::client::LspClient;
use crate::error::{LspError, LspResult};

/// Default negative-cache duration (`180s`) after an LSP server fails to start or crashes.
pub const CRASH_BACKOFF: Duration = Duration::from_mins(3);

/// Language server launch specification and file-extension routing metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspServerSpec {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub extensions: Vec<String>,
    #[serde(default)]
    pub language_ids: Vec<String>,
    #[serde(default)]
    pub initialization_options: Option<Value>,
}

impl LspServerSpec {
    /// Built-in default specs for `rust-analyzer`, `typescript-language-server`,
    /// `pyright-langserver`, `clangd`, and `gopls`.
    pub fn defaults() -> Vec<Self> {
        vec![
            Self {
                name: "rust-analyzer".to_string(),
                command: "rust-analyzer".to_string(),
                args: Vec::new(),
                extensions: vec!["rs".to_string()],
                language_ids: vec!["rust".to_string()],
                initialization_options: None,
            },
            Self {
                name: "typescript-language-server".to_string(),
                command: "typescript-language-server".to_string(),
                args: vec!["--stdio".to_string()],
                extensions: vec![
                    "ts".to_string(),
                    "tsx".to_string(),
                    "js".to_string(),
                    "jsx".to_string(),
                    "mts".to_string(),
                    "cts".to_string(),
                ],
                language_ids: vec![
                    "typescript".to_string(),
                    "typescriptreact".to_string(),
                    "javascript".to_string(),
                    "javascriptreact".to_string(),
                ],
                initialization_options: None,
            },
            Self {
                name: "pyright-langserver".to_string(),
                command: "pyright-langserver".to_string(),
                args: vec!["--stdio".to_string()],
                extensions: vec!["py".to_string(), "pyi".to_string()],
                language_ids: vec!["python".to_string()],
                initialization_options: None,
            },
            Self {
                name: "clangd".to_string(),
                command: "clangd".to_string(),
                args: Vec::new(),
                extensions: vec![
                    "c".to_string(),
                    "h".to_string(),
                    "cpp".to_string(),
                    "hpp".to_string(),
                    "cc".to_string(),
                    "cxx".to_string(),
                ],
                language_ids: vec!["c".to_string(), "cpp".to_string()],
                initialization_options: None,
            },
            Self {
                name: "gopls".to_string(),
                command: "gopls".to_string(),
                args: Vec::new(),
                extensions: vec!["go".to_string()],
                language_ids: vec!["go".to_string()],
                initialization_options: None,
            },
        ]
    }

    /// Finds a default [`LspServerSpec`] matching a file extension (case-insensitive, without leading dot).
    pub fn for_extension(ext: &str) -> Option<Self> {
        let needle = ext.trim_start_matches('.').to_ascii_lowercase();
        Self::defaults()
            .into_iter()
            .find(|spec| spec.extensions.iter().any(|e| e == &needle))
    }

    /// Finds a default [`LspServerSpec`] matching the extension of `path`.
    pub fn for_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        Self::for_extension(ext)
    }

    /// Resolves the LSP `languageId` for a file path based on this spec.
    pub fn language_id_for_path(&self, path: &Path) -> String {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("tsx") => "typescriptreact".to_string(),
            Some("ts" | "mts" | "cts") => "typescript".to_string(),
            Some("jsx") => "javascriptreact".to_string(),
            Some("js") => "javascript".to_string(),
            Some("c" | "h") => "c".to_string(),
            Some("cpp" | "hpp" | "cc" | "cxx") => "cpp".to_string(),
            _ => self
                .language_ids
                .first()
                .cloned()
                .unwrap_or_else(|| "plaintext".to_string()),
        }
    }

    /// Computes a deterministic Blake3 configuration hash over command, args, and init options.
    pub fn config_hash(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(self.command.as_bytes());
        hasher.update(&[0]);
        for arg in &self.args {
            hasher.update(arg.as_bytes());
            hasher.update(&[0]);
        }
        if let Some(opts) = &self.initialization_options
            && let Ok(bytes) = serde_json::to_vec(opts)
        {
            hasher.update(&bytes);
        }
        hasher.finalize().to_hex().as_str()[..16].to_string()
    }
}

/// Cache key `(server, workspace, config_hash)` for [`LspPool`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LspPoolKey {
    pub server: String,
    pub workspace: PathBuf,
    pub config_hash: String,
}

impl LspPoolKey {
    pub fn new(
        server: impl Into<String>,
        workspace: &Path,
        config_hash: impl Into<String>,
    ) -> Self {
        let normalized =
            std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
        Self {
            server: server.into(),
            workspace: normalized,
            config_hash: config_hash.into(),
        }
    }
}

/// Snapshot of a server currently in crash backoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackoffStatus {
    pub key: LspPoolKey,
    pub reason: String,
    pub remaining_secs: u64,
    pub consecutive_failures: u32,
}

/// Diagnostic snapshot of [`LspPool`] active clients and crash-backoff entries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolStatus {
    pub active_servers: Vec<LspPoolKey>,
    pub backoff_servers: Vec<BackoffStatus>,
}

#[derive(Debug, Clone)]
struct FailureRecord {
    failed_at: Instant,
    reason: String,
    consecutive_failures: u32,
}

/// Warm pool of LSP clients keyed by `(server, workspace, config_hash)` with `180s` crash backoff.
pub struct LspPool {
    specs: RwLock<Vec<LspServerSpec>>,
    clients: RwLock<HashMap<LspPoolKey, Arc<LspClient>>>,
    failures: RwLock<HashMap<LspPoolKey, FailureRecord>>,
    crash_backoff: Duration,
    spawn_lock: tokio::sync::Mutex<()>,
}

impl Default for LspPool {
    fn default() -> Self {
        Self::new()
    }
}

impl LspPool {
    /// Creates a new pool with the default language server specs and [`CRASH_BACKOFF`] (`180s`).
    pub fn new() -> Self {
        Self::with_backoff(CRASH_BACKOFF)
    }

    /// Creates a new pool with a custom crash-backoff duration.
    pub fn with_backoff(crash_backoff: Duration) -> Self {
        Self {
            specs: RwLock::new(LspServerSpec::defaults()),
            clients: RwLock::new(HashMap::new()),
            failures: RwLock::new(HashMap::new()),
            crash_backoff,
            spawn_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Returns the configured crash-backoff duration.
    pub const fn crash_backoff(&self) -> Duration {
        self.crash_backoff
    }

    /// Registers or replaces a language server specification by `spec.name`.
    pub fn register_spec(&self, spec: LspServerSpec) {
        let mut specs = self.specs.write();
        if let Some(existing) = specs.iter_mut().find(|s| s.name == spec.name) {
            *existing = spec;
        } else {
            specs.push(spec);
        }
    }

    /// Returns the registered [`LspServerSpec`] matching `path`'s extension, if any.
    pub fn spec_for_path(&self, path: &Path) -> Option<LspServerSpec> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        self.specs
            .read()
            .iter()
            .find(|spec| spec.extensions.iter().any(|e| e == &ext))
            .cloned()
    }

    /// Returns the registered [`LspServerSpec`] by server name.
    pub fn spec_by_name(&self, name: &str) -> Option<LspServerSpec> {
        self.specs
            .read()
            .iter()
            .find(|spec| spec.name == name)
            .cloned()
    }

    /// Builds the `(server, workspace, config_hash)` cache key for `spec` and `workspace`.
    pub fn make_key(&self, spec: &LspServerSpec, workspace: &Path) -> LspPoolKey {
        LspPoolKey::new(spec.name.clone(), workspace, spec.config_hash())
    }

    /// Returns a warm, live client for `key`, evicting it if the transport has closed.
    pub fn get(&self, key: &LspPoolKey) -> Option<Arc<LspClient>> {
        let client = self.clients.read().get(key).cloned();
        if let Some(c) = client {
            if c.is_alive() {
                return Some(c);
            }
            self.clients.write().remove(key);
        }
        None
    }

    /// Inserts an already-connected [`LspClient`] into the pool and clears any crash backoff.
    pub fn insert(&self, key: LspPoolKey, client: Arc<LspClient>) {
        self.failures.write().remove(&key);
        self.clients.write().insert(key, client);
    }

    /// Removes a client from the pool.
    pub fn remove(&self, key: &LspPoolKey) -> Option<Arc<LspClient>> {
        self.clients.write().remove(key)
    }

    /// Returns the remaining backoff duration if `key` is currently negative-cached.
    pub fn is_in_backoff(&self, key: &LspPoolKey) -> Option<Duration> {
        let now = Instant::now();
        let mut failures = self.failures.write();
        if let Some(record) = failures.get(key) {
            let elapsed = now.saturating_duration_since(record.failed_at);
            if let Some(remaining) = self.crash_backoff.checked_sub(elapsed)
                && !remaining.is_zero()
            {
                return Some(remaining);
            }
            failures.remove(key);
        }
        None
    }

    /// Records a spawn failure or crash for `key`, activating negative caching.
    pub fn record_failure(&self, key: LspPoolKey, reason: impl Into<String>) {
        self.clients.write().remove(&key);
        let mut failures = self.failures.write();
        let count = failures
            .get(&key)
            .map_or(1, |prev| prev.consecutive_failures.saturating_add(1));
        failures.insert(
            key,
            FailureRecord {
                failed_at: Instant::now(),
                reason: reason.into(),
                consecutive_failures: count,
            },
        );
    }

    /// Clears any crash-backoff entry for `key`.
    pub fn clear_failure(&self, key: &LspPoolKey) {
        self.failures.write().remove(key);
    }

    /// Returns an existing warm client or spawns a new one if not in crash backoff.
    pub async fn get_or_start(
        &self,
        spec: &LspServerSpec,
        workspace: &Path,
    ) -> LspResult<Arc<LspClient>> {
        let key = self.make_key(spec, workspace);
        if let Some(client) = self.get(&key) {
            return Ok(client);
        }
        if let Some(remaining) = self.is_in_backoff(&key) {
            return Err(LspError::CrashBackoff {
                server: spec.name.clone(),
                retry_after_secs: remaining.as_secs().max(1),
            });
        }

        let _guard = self.spawn_lock.lock().await;
        if let Some(client) = self.get(&key) {
            return Ok(client);
        }
        if let Some(remaining) = self.is_in_backoff(&key) {
            return Err(LspError::CrashBackoff {
                server: spec.name.clone(),
                retry_after_secs: remaining.as_secs().max(1),
            });
        }

        match LspClient::spawn(spec, workspace).await {
            Ok(client) => {
                let arc = Arc::new(client);
                self.insert(key, Arc::clone(&arc));
                Ok(arc)
            }
            Err(err) => {
                self.record_failure(key, err.to_string());
                Err(err)
            }
        }
    }

    /// Returns a snapshot of active and backoff-cached servers.
    pub fn status(&self) -> PoolStatus {
        let now = Instant::now();
        let active_servers: Vec<LspPoolKey> = self
            .clients
            .read()
            .iter()
            .filter_map(|(k, c)| c.is_alive().then_some(k.clone()))
            .collect();

        let backoff_servers = {
            let mut failures = self.failures.write();
            failures
                .retain(|_, rec| now.saturating_duration_since(rec.failed_at) < self.crash_backoff);
            failures
                .iter()
                .map(|(key, rec)| {
                    let elapsed = now.saturating_duration_since(rec.failed_at);
                    let remaining = self.crash_backoff.saturating_sub(elapsed);
                    BackoffStatus {
                        key: key.clone(),
                        reason: rec.reason.clone(),
                        remaining_secs: remaining.as_secs(),
                        consecutive_failures: rec.consecutive_failures,
                    }
                })
                .collect()
        };

        PoolStatus {
            active_servers,
            backoff_servers,
        }
    }

    /// Shuts down all active pooled LSP clients and clears the pool.
    pub async fn shutdown_all(&self) {
        let clients: Vec<Arc<LspClient>> = {
            let mut map = self.clients.write();
            map.drain().map(|(_, c)| c).collect()
        };
        for client in clients {
            let _ = client.shutdown().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn default_specs_cover_five_languages() {
        let defaults = LspServerSpec::defaults();
        let names: Vec<&str> = defaults.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "rust-analyzer",
                "typescript-language-server",
                "pyright-langserver",
                "clangd",
                "gopls"
            ]
        );
        assert_eq!(
            LspServerSpec::for_path(Path::new("src/lib.rs"))
                .unwrap()
                .name,
            "rust-analyzer"
        );
        assert_eq!(
            LspServerSpec::for_path(Path::new("app.tsx")).unwrap().name,
            "typescript-language-server"
        );
        assert_eq!(
            LspServerSpec::for_path(Path::new("main.py")).unwrap().name,
            "pyright-langserver"
        );
        assert_eq!(
            LspServerSpec::for_path(Path::new("engine.cpp"))
                .unwrap()
                .name,
            "clangd"
        );
        assert_eq!(
            LspServerSpec::for_path(Path::new("cmd/main.go"))
                .unwrap()
                .name,
            "gopls"
        );
    }

    #[test]
    fn pool_key_reflects_server_workspace_and_config_hash() {
        let mut s1 = LspServerSpec::for_extension("rs").unwrap();
        let mut s2 = s1.clone();
        s2.initialization_options = Some(serde_json::json!({"checkOnSave": false}));

        let dir = TempDir::new().unwrap();
        let k1 = LspPoolKey::new(&s1.name, dir.path(), s1.config_hash());
        let k2 = LspPoolKey::new(&s2.name, dir.path(), s2.config_hash());
        assert_ne!(k1, k2);

        s1.args.push("--verbose".to_string());
        let k3 = LspPoolKey::new(&s1.name, dir.path(), s1.config_hash());
        assert_ne!(k1, k3);
    }

    #[tokio::test]
    async fn missing_binary_triggers_crash_backoff_negative_cache() {
        assert_eq!(CRASH_BACKOFF, Duration::from_mins(3));

        let pool = LspPool::with_backoff(Duration::from_mins(1));
        let spec = LspServerSpec {
            name: "nonexistent-lsp".to_string(),
            command: "definitely-not-a-real-lsp-binary-omp-xyz".to_string(),
            args: Vec::new(),
            extensions: vec!["xyz".to_string()],
            language_ids: vec!["xyz".to_string()],
            initialization_options: None,
        };
        let dir = TempDir::new().unwrap();

        let first = pool.get_or_start(&spec, dir.path()).await;
        assert!(matches!(first, Err(LspError::ServerUnavailable { .. })));

        // Second call hits 180s-style negative cache immediately without re-spawning.
        let second = pool.get_or_start(&spec, dir.path()).await;
        assert!(matches!(second, Err(LspError::CrashBackoff { .. })));
        assert_eq!(pool.status().backoff_servers.len(), 1);
    }
}
