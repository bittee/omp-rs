use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use omp_core::workflow::{Capability, CapabilityMask};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use tracing::{debug, error, info, trace, warn};
use wasmtime::{
    Caller, Config, Engine, Extern, Linker, Module, Store, StoreLimits, StoreLimitsBuilder, Trap,
    Val, ValType,
};

/// Default per-invocation WASM instruction fuel budget.
pub const DEFAULT_FUEL_LIMIT: u64 = 1_000_000;
/// Default per-invocation WASM linear memory cap (16 MiB).
pub const DEFAULT_MEMORY_LIMIT_BYTES: usize = 16 * 1024 * 1024;
const MAX_LOG_BYTES: usize = 8 * 1024;
const MAX_LOG_ENTRIES: usize = 256;
const MAX_PATH_BYTES: usize = 4 * 1024;
const MAX_PROBE_READ_BYTES: usize = 64 * 1024;
const MAX_JSON_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum PluginError {
    #[error("plugin '{0}' not found")]
    NotFound(String),

    #[error("plugin '{0}' is already loaded")]
    AlreadyLoaded(String),

    #[error("invalid plugin manifest: {0}")]
    InvalidManifest(String),

    #[error("invalid plugin module '{name}': {reason}")]
    InvalidModule { name: String, reason: String },

    #[error("exported function '{func}' not found in plugin '{plugin}'")]
    MissingExport { plugin: String, func: String },

    #[error("plugin '{plugin}' exhausted fuel limit ({fuel_limit})")]
    OutOfFuel { plugin: String, fuel_limit: u64 },

    #[error("plugin '{plugin}' exceeded memory limit ({memory_limit_bytes} bytes): {reason}")]
    MemoryLimitExceeded {
        plugin: String,
        memory_limit_bytes: usize,
        reason: String,
    },

    #[error("plugin '{plugin}' capability denied: missing {missing:?} for '{action}'")]
    CapabilityDenied {
        plugin: String,
        missing: CapabilityMask,
        action: String,
    },

    #[error("plugin '{plugin}' trapped during '{func}': {message}")]
    Trap {
        plugin: String,
        func: String,
        message: String,
    },

    #[error("plugin '{plugin}' ABI error in '{func}': {message}")]
    Abi {
        plugin: String,
        func: String,
        message: String,
    },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type PluginResult<T> = std::result::Result<T, PluginError>;

fn default_version() -> String {
    "0.1.0".to_string()
}

const fn default_fuel_limit() -> u64 {
    DEFAULT_FUEL_LIMIT
}

const fn default_memory_limit_bytes() -> usize {
    DEFAULT_MEMORY_LIMIT_BYTES
}

/// Declarative sandbox manifest governing a loaded WASM plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifest {
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub capabilities: CapabilityMask,
    #[serde(default = "default_fuel_limit")]
    pub fuel_limit: u64,
    #[serde(default = "default_memory_limit_bytes")]
    pub memory_limit_bytes: usize,
}

impl PluginManifest {
    /// Creates a zero-trust manifest (`CapabilityMask::EMPTY`) with default fuel and memory limits.
    pub fn new(
        name: impl Into<String>,
        version: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            description: description.into(),
            capabilities: CapabilityMask::EMPTY,
            fuel_limit: DEFAULT_FUEL_LIMIT,
            memory_limit_bytes: DEFAULT_MEMORY_LIMIT_BYTES,
        }
    }

    #[must_use]
    pub const fn with_capabilities(mut self, capabilities: CapabilityMask) -> Self {
        self.capabilities = capabilities;
        self
    }

    #[must_use]
    pub const fn with_fuel_limit(mut self, fuel_limit: u64) -> Self {
        self.fuel_limit = fuel_limit;
        self
    }

    #[must_use]
    pub const fn with_memory_limit_bytes(mut self, memory_limit_bytes: usize) -> Self {
        self.memory_limit_bytes = memory_limit_bytes;
        self
    }
}

/// Metadata and cumulative telemetry for a loaded plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginInfo {
    pub manifest: PluginManifest,
    pub module_blake3: String,
    pub exports: Vec<String>,
    pub invocation_count: u64,
    pub total_fuel_consumed: u64,
}

/// Log line emitted by a WASM plugin through the `omp::log` host import.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginLogEntry {
    pub level: String,
    pub message: String,
}

/// Per-invocation fuel and log telemetry returned alongside plugin output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionTelemetry {
    pub fuel_limit: u64,
    pub fuel_consumed: u64,
    pub fuel_remaining: u64,
    pub logs: Vec<PluginLogEntry>,
}

/// Result wrapper combining a plugin return value with sandbox telemetry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InvokeResult<T> {
    pub value: T,
    pub telemetry: ExecutionTelemetry,
}

#[derive(Debug, Clone)]
struct CapabilityViolation {
    required: CapabilityMask,
    action: String,
}

struct HostState {
    plugin_name: String,
    capabilities: CapabilityMask,
    workspace_root: Option<PathBuf>,
    limits: StoreLimits,
    logs: Vec<PluginLogEntry>,
    capability_violation: Option<CapabilityViolation>,
}

struct LoadedPlugin {
    manifest: PluginManifest,
    module: Module,
    module_blake3: String,
    exports: Vec<String>,
    invocation_count: u64,
    total_fuel_consumed: u64,
}

impl LoadedPlugin {
    fn info(&self) -> PluginInfo {
        PluginInfo {
            manifest: self.manifest.clone(),
            module_blake3: self.module_blake3.clone(),
            exports: self.exports.clone(),
            invocation_count: self.invocation_count,
            total_fuel_consumed: self.total_fuel_consumed,
        }
    }
}

/// Sandboxed `wasmtime` plugin manager enforcing fuel bounds, `StoreLimits`, and `CapabilityMask`.
pub struct PluginManager {
    engine: Engine,
    linker: Linker<HostState>,
    workspace_root: Option<PathBuf>,
    plugins: RwLock<BTreeMap<String, LoadedPlugin>>,
}

impl PluginManager {
    /// Creates a zero-trust plugin manager with fuel metering enabled and no ambient filesystem access.
    pub fn new() -> PluginResult<Self> {
        Self::build(None)
    }

    /// Creates a plugin manager whose capability-gated read probes are strictly confined to `workspace_root`.
    pub fn with_workspace_root(workspace_root: impl AsRef<Path>) -> PluginResult<Self> {
        let root = workspace_root.as_ref();
        let canonical = if root.exists() {
            fs::canonicalize(root)?
        } else {
            root.to_path_buf()
        };
        Self::build(Some(canonical))
    }

    fn build(workspace_root: Option<PathBuf>) -> PluginResult<Self> {
        let mut config = Config::new();
        config.consume_fuel(true);
        let engine = Engine::new(&config).map_err(|err| PluginError::InvalidModule {
            name: "<engine>".to_string(),
            reason: err.to_string(),
        })?;

        let mut linker = Linker::new(&engine);
        register_host_imports(&mut linker).map_err(|err| PluginError::InvalidModule {
            name: "<linker>".to_string(),
            reason: err.to_string(),
        })?;

        Ok(Self {
            engine,
            linker,
            workspace_root,
            plugins: RwLock::new(BTreeMap::new()),
        })
    }

    /// Compiles and loads a plugin from WebAssembly text format (`.wat`).
    pub fn load_wat(&self, manifest: PluginManifest, wat_source: &str) -> PluginResult<PluginInfo> {
        validate_manifest(&manifest)?;
        let module = Module::new(&self.engine, wat_source.as_bytes()).map_err(|err| {
            PluginError::InvalidModule {
                name: manifest.name.clone(),
                reason: err.to_string(),
            }
        })?;
        self.insert_module(manifest, module, wat_source.as_bytes())
    }

    /// Validates and loads a plugin from raw `.wasm` binary bytes using safe `Module::new`.
    pub fn load_wasm_bytes(
        &self,
        manifest: PluginManifest,
        wasm_bytes: &[u8],
    ) -> PluginResult<PluginInfo> {
        validate_manifest(&manifest)?;
        Module::validate(&self.engine, wasm_bytes).map_err(|err| PluginError::InvalidModule {
            name: manifest.name.clone(),
            reason: err.to_string(),
        })?;
        let module =
            Module::new(&self.engine, wasm_bytes).map_err(|err| PluginError::InvalidModule {
                name: manifest.name.clone(),
                reason: err.to_string(),
            })?;
        self.insert_module(manifest, module, wasm_bytes)
    }

    /// Loads a `.wat` or `.wasm` plugin from disk.
    pub fn load_file(
        &self,
        manifest: PluginManifest,
        path: impl AsRef<Path>,
    ) -> PluginResult<PluginInfo> {
        let path = path.as_ref();
        let bytes = fs::read(path)?;
        let is_wat = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("wat"));

        if is_wat {
            let text = std::str::from_utf8(&bytes).map_err(|err| PluginError::InvalidModule {
                name: manifest.name.clone(),
                reason: format!("invalid UTF-8 in WAT file: {err}"),
            })?;
            self.load_wat(manifest, text)
        } else {
            self.load_wasm_bytes(manifest, &bytes)
        }
    }

    fn insert_module(
        &self,
        manifest: PluginManifest,
        module: Module,
        source_bytes: &[u8],
    ) -> PluginResult<PluginInfo> {
        let exports = module
            .exports()
            .map(|exp| exp.name().to_string())
            .collect::<Vec<_>>();
        let module_blake3 = blake3::hash(source_bytes).to_hex().to_string();

        let mut plugins = self.plugins.write();
        if plugins.contains_key(&manifest.name) {
            return Err(PluginError::AlreadyLoaded(manifest.name));
        }
        let loaded = LoadedPlugin {
            manifest: manifest.clone(),
            module,
            module_blake3,
            exports,
            invocation_count: 0,
            total_fuel_consumed: 0,
        };
        let info = loaded.info();
        plugins.insert(manifest.name, loaded);
        Ok(info)
    }

    /// Lists all currently loaded plugins and their cumulative telemetry.
    pub fn list(&self) -> Vec<PluginInfo> {
        self.plugins
            .read()
            .values()
            .map(LoadedPlugin::info)
            .collect()
    }

    /// Returns metadata for a single loaded plugin if present.
    pub fn get(&self, name: &str) -> Option<PluginInfo> {
        self.plugins.read().get(name).map(LoadedPlugin::info)
    }

    /// Unloads a plugin by name and returns its final metadata snapshot.
    pub fn unload(&self, name: &str) -> PluginResult<PluginInfo> {
        self.plugins
            .write()
            .remove(name)
            .map(|p| p.info())
            .ok_or_else(|| PluginError::NotFound(name.to_string()))
    }

    /// Invokes an exported `(i32, i32) -> i32` function inside a fresh fuel- and memory-bounded store.
    pub fn invoke_i32_pair(
        &self,
        plugin_name: &str,
        func_name: &str,
        arg0: i32,
        arg1: i32,
    ) -> PluginResult<InvokeResult<i32>> {
        let (manifest, module) = self.snapshot_plugin(plugin_name)?;
        let (mut store, instance) = self.instantiate_sandbox(&manifest, &module)?;

        let func = instance
            .get_typed_func::<(i32, i32), i32>(&mut store, func_name)
            .map_err(|_| PluginError::MissingExport {
                plugin: manifest.name.clone(),
                func: func_name.to_string(),
            })?;

        let value = func
            .call(&mut store, (arg0, arg1))
            .map_err(|err| classify_runtime_error(&manifest, func_name, &store, &err))?;

        let telemetry = self.finish_telemetry(&manifest, &store)?;
        Ok(InvokeResult { value, telemetry })
    }

    /// Invokes an exported `() -> i32` function inside a fresh fuel- and memory-bounded store.
    pub fn invoke_i32_unit(
        &self,
        plugin_name: &str,
        func_name: &str,
    ) -> PluginResult<InvokeResult<i32>> {
        let (manifest, module) = self.snapshot_plugin(plugin_name)?;
        let (mut store, instance) = self.instantiate_sandbox(&manifest, &module)?;

        let func = instance
            .get_typed_func::<(), i32>(&mut store, func_name)
            .map_err(|_| PluginError::MissingExport {
                plugin: manifest.name.clone(),
                func: func_name.to_string(),
            })?;

        let value = func
            .call(&mut store, ())
            .map_err(|err| classify_runtime_error(&manifest, func_name, &store, &err))?;

        let telemetry = self.finish_telemetry(&manifest, &store)?;
        Ok(InvokeResult { value, telemetry })
    }

    /// Invokes a JSON-over-linear-memory exported function.
    ///
    /// Supported guest signatures:
    /// - `(i32, i32) -> i64`: receives `(in_ptr, in_len)` and returns packed `(out_ptr << 32) | out_len`.
    /// - `(i32, i32) -> (i32, i32)`: receives `(in_ptr, in_len)` and returns `(out_ptr, out_len)`.
    /// - `() -> i64` or `() -> (i32, i32)`: no input buffer, returns `(out_ptr, out_len)`.
    ///
    /// If the guest exports `alloc(i32) -> i32` (or `omp_alloc`), input bytes are placed in a guest-allocated
    /// buffer; otherwise they are written at linear memory offset `0`.
    pub fn invoke_json(
        &self,
        plugin_name: &str,
        func_name: &str,
        input: &Value,
    ) -> PluginResult<InvokeResult<Value>> {
        let (manifest, module) = self.snapshot_plugin(plugin_name)?;
        let (mut store, instance) = self.instantiate_sandbox(&manifest, &module)?;

        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or_else(|| PluginError::Abi {
                plugin: manifest.name.clone(),
                func: func_name.to_string(),
                message: "plugin must export 'memory' for invoke_json".to_string(),
            })?;

        let func =
            instance
                .get_func(&mut store, func_name)
                .ok_or_else(|| PluginError::MissingExport {
                    plugin: manifest.name.clone(),
                    func: func_name.to_string(),
                })?;

        let func_ty = func.ty(&store);
        let param_types: Vec<ValType> = func_ty.params().collect();
        let result_types: Vec<ValType> = func_ty.results().collect();

        let call_params = prepare_json_params(
            &manifest,
            func_name,
            &param_types,
            input,
            &mut store,
            &instance,
            &memory,
        )?;
        let mut results = alloc_json_results(&manifest, func_name, &result_types)?;

        func.call(&mut store, &call_params, &mut results)
            .map_err(|err| classify_runtime_error(&manifest, func_name, &store, &err))?;

        let value = read_json_output(&manifest, func_name, &store, &memory, &results)?;
        let telemetry = self.finish_telemetry(&manifest, &store)?;
        Ok(InvokeResult { value, telemetry })
    }

    fn snapshot_plugin(&self, plugin_name: &str) -> PluginResult<(PluginManifest, Module)> {
        let guard = self.plugins.read();
        let loaded = guard
            .get(plugin_name)
            .ok_or_else(|| PluginError::NotFound(plugin_name.to_string()))?;
        Ok((loaded.manifest.clone(), loaded.module.clone()))
    }

    fn instantiate_sandbox(
        &self,
        manifest: &PluginManifest,
        module: &Module,
    ) -> PluginResult<(Store<HostState>, wasmtime::Instance)> {
        let limits = StoreLimitsBuilder::new()
            .memory_size(manifest.memory_limit_bytes)
            .build();
        let state = HostState {
            plugin_name: manifest.name.clone(),
            capabilities: manifest.capabilities,
            workspace_root: self.workspace_root.clone(),
            limits,
            logs: Vec::new(),
            capability_violation: None,
        };

        let mut store = Store::new(&self.engine, state);
        store.limiter(|host_state| &mut host_state.limits);
        store
            .set_fuel(manifest.fuel_limit)
            .map_err(|err| PluginError::InvalidManifest(err.to_string()))?;

        let instance = self
            .linker
            .instantiate(&mut store, module)
            .map_err(|err| classify_instantiation_error(manifest, &store, &err))?;

        Ok((store, instance))
    }

    fn finish_telemetry(
        &self,
        manifest: &PluginManifest,
        store: &Store<HostState>,
    ) -> PluginResult<ExecutionTelemetry> {
        let fuel_remaining = store
            .get_fuel()
            .map_err(|err| PluginError::InvalidManifest(err.to_string()))?;
        let fuel_consumed = manifest.fuel_limit.saturating_sub(fuel_remaining);

        if let Some(loaded) = self.plugins.write().get_mut(&manifest.name) {
            loaded.invocation_count += 1;
            loaded.total_fuel_consumed = loaded.total_fuel_consumed.saturating_add(fuel_consumed);
        }

        Ok(ExecutionTelemetry {
            fuel_limit: manifest.fuel_limit,
            fuel_consumed,
            fuel_remaining,
            logs: store.data().logs.clone(),
        })
    }
}

fn validate_manifest(manifest: &PluginManifest) -> PluginResult<()> {
    let trimmed = manifest.name.trim();
    if trimmed.is_empty() {
        return Err(PluginError::InvalidManifest(
            "plugin name must not be empty".to_string(),
        ));
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains("..") {
        return Err(PluginError::InvalidManifest(format!(
            "plugin name '{}' must not contain path separators or '..'",
            manifest.name
        )));
    }
    Ok(())
}

fn prepare_json_params(
    manifest: &PluginManifest,
    func_name: &str,
    param_types: &[ValType],
    input: &Value,
    store: &mut Store<HostState>,
    instance: &wasmtime::Instance,
    memory: &wasmtime::Memory,
) -> PluginResult<Vec<Val>> {
    match param_types {
        [] => Ok(Vec::new()),
        [ValType::I32, ValType::I32] => {
            let req_bytes = serde_json::to_vec(input)?;
            if req_bytes.len() > MAX_JSON_PAYLOAD_BYTES {
                return Err(PluginError::Abi {
                    plugin: manifest.name.clone(),
                    func: func_name.to_string(),
                    message: format!(
                        "JSON input ({} bytes) exceeds limit ({MAX_JSON_PAYLOAD_BYTES})",
                        req_bytes.len()
                    ),
                });
            }
            let in_len = i32::try_from(req_bytes.len()).map_err(|_| PluginError::Abi {
                plugin: manifest.name.clone(),
                func: func_name.to_string(),
                message: "JSON input length overflows i32".to_string(),
            })?;

            let in_ptr =
                allocate_guest_buffer(manifest, func_name, store, instance, memory, in_len)?;
            let in_ptr_usize = usize::try_from(in_ptr).map_err(|_| PluginError::Abi {
                plugin: manifest.name.clone(),
                func: func_name.to_string(),
                message: format!("negative guest allocation pointer {in_ptr}"),
            })?;
            memory
                .write(&mut *store, in_ptr_usize, &req_bytes)
                .map_err(|err| PluginError::Abi {
                    plugin: manifest.name.clone(),
                    func: func_name.to_string(),
                    message: format!("failed writing JSON input to guest memory: {err}"),
                })?;
            Ok(vec![Val::I32(in_ptr), Val::I32(in_len)])
        }
        _ => Err(PluginError::Abi {
            plugin: manifest.name.clone(),
            func: func_name.to_string(),
            message: format!(
                "unsupported parameter signature {param_types:?}; expected () or (i32, i32)"
            ),
        }),
    }
}

fn alloc_json_results(
    manifest: &PluginManifest,
    func_name: &str,
    result_types: &[ValType],
) -> PluginResult<Vec<Val>> {
    match result_types {
        [ValType::I64] => Ok(vec![Val::I64(0)]),
        [ValType::I32, ValType::I32] => Ok(vec![Val::I32(0), Val::I32(0)]),
        _ => Err(PluginError::Abi {
            plugin: manifest.name.clone(),
            func: func_name.to_string(),
            message: format!(
                "unsupported result signature {result_types:?}; expected (i64) or (i32, i32)"
            ),
        }),
    }
}

fn read_json_output(
    manifest: &PluginManifest,
    func_name: &str,
    store: &Store<HostState>,
    memory: &wasmtime::Memory,
    results: &[Val],
) -> PluginResult<Value> {
    let (out_ptr, out_len) = decode_ptr_len(manifest, func_name, results)?;
    if out_len > MAX_JSON_PAYLOAD_BYTES {
        return Err(PluginError::Abi {
            plugin: manifest.name.clone(),
            func: func_name.to_string(),
            message: format!(
                "JSON output ({out_len} bytes) exceeds limit ({MAX_JSON_PAYLOAD_BYTES})"
            ),
        });
    }

    let mut out_buf = vec![0u8; out_len];
    if out_len > 0 {
        memory
            .read(store, out_ptr, &mut out_buf)
            .map_err(|err| PluginError::Abi {
                plugin: manifest.name.clone(),
                func: func_name.to_string(),
                message: format!("failed reading JSON output from guest memory: {err}"),
            })?;
    }
    Ok(serde_json::from_slice(&out_buf)?)
}

fn allocate_guest_buffer(
    manifest: &PluginManifest,
    func_name: &str,
    store: &mut Store<HostState>,
    instance: &wasmtime::Instance,
    memory: &wasmtime::Memory,
    len: i32,
) -> PluginResult<i32> {
    if let Ok(alloc) = instance
        .get_typed_func::<i32, i32>(&mut *store, "alloc")
        .or_else(|_| instance.get_typed_func::<i32, i32>(&mut *store, "omp_alloc"))
    {
        return alloc
            .call(&mut *store, len)
            .map_err(|err| classify_runtime_error(manifest, "alloc", store, &err));
    }

    let needed = usize::try_from(len).unwrap_or(usize::MAX);
    if memory.data_size(&*store) < needed {
        return Err(PluginError::Abi {
            plugin: manifest.name.clone(),
            func: func_name.to_string(),
            message: format!(
                "guest linear memory ({} bytes) is smaller than input ({needed} bytes) and no 'alloc' export exists",
                memory.data_size(&*store)
            ),
        });
    }
    Ok(0)
}

fn decode_ptr_len(
    manifest: &PluginManifest,
    func_name: &str,
    results: &[Val],
) -> PluginResult<(usize, usize)> {
    match results {
        [Val::I64(packed)] => {
            let bits = *packed as u64;
            let ptr = (bits >> 32) as u32 as usize;
            let len = (bits & 0xFFFF_FFFF) as u32 as usize;
            Ok((ptr, len))
        }
        [Val::I32(ptr), Val::I32(len)] => {
            let ptr_usize = usize::try_from(*ptr).map_err(|_| PluginError::Abi {
                plugin: manifest.name.clone(),
                func: func_name.to_string(),
                message: format!("negative output pointer {ptr}"),
            })?;
            let len_usize = usize::try_from(*len).map_err(|_| PluginError::Abi {
                plugin: manifest.name.clone(),
                func: func_name.to_string(),
                message: format!("negative output length {len}"),
            })?;
            Ok((ptr_usize, len_usize))
        }
        _ => Err(PluginError::Abi {
            plugin: manifest.name.clone(),
            func: func_name.to_string(),
            message: "unexpected return values from JSON plugin function".to_string(),
        }),
    }
}

fn classify_instantiation_error(
    manifest: &PluginManifest,
    store: &Store<HostState>,
    err: &wasmtime::Error,
) -> PluginError {
    if let Some(violation) = store.data().capability_violation.as_ref() {
        return PluginError::CapabilityDenied {
            plugin: manifest.name.clone(),
            missing: violation.required.difference(manifest.capabilities),
            action: violation.action.clone(),
        };
    }
    if let Some(trap) = err.downcast_ref::<Trap>()
        && *trap == Trap::OutOfFuel
    {
        return PluginError::OutOfFuel {
            plugin: manifest.name.clone(),
            fuel_limit: manifest.fuel_limit,
        };
    }
    let msg = err.to_string();
    if msg.contains("memory") || msg.contains("resource") || msg.contains("limit") {
        return PluginError::MemoryLimitExceeded {
            plugin: manifest.name.clone(),
            memory_limit_bytes: manifest.memory_limit_bytes,
            reason: msg,
        };
    }
    PluginError::InvalidModule {
        name: manifest.name.clone(),
        reason: msg,
    }
}

fn classify_runtime_error(
    manifest: &PluginManifest,
    func_name: &str,
    store: &Store<HostState>,
    err: &wasmtime::Error,
) -> PluginError {
    if let Some(violation) = store.data().capability_violation.as_ref() {
        return PluginError::CapabilityDenied {
            plugin: manifest.name.clone(),
            missing: violation.required.difference(manifest.capabilities),
            action: violation.action.clone(),
        };
    }
    if let Some(trap) = err.downcast_ref::<Trap>() {
        if *trap == Trap::OutOfFuel {
            return PluginError::OutOfFuel {
                plugin: manifest.name.clone(),
                fuel_limit: manifest.fuel_limit,
            };
        }
        return PluginError::Trap {
            plugin: manifest.name.clone(),
            func: func_name.to_string(),
            message: trap.to_string(),
        };
    }
    PluginError::Trap {
        plugin: manifest.name.clone(),
        func: func_name.to_string(),
        message: err.to_string(),
    }
}

fn register_host_imports(linker: &mut Linker<HostState>) -> wasmtime::Result<()> {
    register_log_import(linker)?;
    register_capability_import(linker)?;
    register_workspace_imports(linker)?;
    Ok(())
}

fn register_log_import(linker: &mut Linker<HostState>) -> wasmtime::Result<()> {
    linker.func_wrap(
        "omp",
        "log",
        |mut caller: Caller<'_, HostState>,
         level: i32,
         ptr: i32,
         len: i32|
         -> wasmtime::Result<()> {
            let text = read_guest_utf8(&mut caller, ptr, len, MAX_LOG_BYTES, "omp::log")?;
            let level_label = match level {
                0 => {
                    trace!(plugin = %caller.data().plugin_name, "{text}");
                    "trace"
                }
                1 => {
                    debug!(plugin = %caller.data().plugin_name, "{text}");
                    "debug"
                }
                3 => {
                    warn!(plugin = %caller.data().plugin_name, "{text}");
                    "warn"
                }
                4 => {
                    error!(plugin = %caller.data().plugin_name, "{text}");
                    "error"
                }
                _ => {
                    info!(plugin = %caller.data().plugin_name, "{text}");
                    "info"
                }
            };

            let logs = &mut caller.data_mut().logs;
            if logs.len() < MAX_LOG_ENTRIES {
                logs.push(PluginLogEntry {
                    level: level_label.to_string(),
                    message: text,
                });
            }
            Ok(())
        },
    )?;
    Ok(())
}

fn register_capability_import(linker: &mut Linker<HostState>) -> wasmtime::Result<()> {
    linker.func_wrap(
        "omp",
        "has_capability",
        |caller: Caller<'_, HostState>, bit_index: i32| -> i32 {
            let Ok(idx) = usize::try_from(bit_index) else {
                return 0;
            };
            i32::from(
                Capability::ALL
                    .get(idx)
                    .is_some_and(|cap| caller.data().capabilities.contains(*cap)),
            )
        },
    )?;
    Ok(())
}

fn register_workspace_imports(linker: &mut Linker<HostState>) -> wasmtime::Result<()> {
    linker.func_wrap(
        "omp",
        "workspace_probe",
        |mut caller: Caller<'_, HostState>, ptr: i32, len: i32| -> wasmtime::Result<i32> {
            require_capability(&mut caller, CapabilityMask::READ, "omp::workspace_probe")?;
            let rel_path = read_guest_utf8(
                &mut caller,
                ptr,
                len,
                MAX_PATH_BYTES,
                "omp::workspace_probe",
            )?;
            let Some(root) = caller.data().workspace_root.clone() else {
                return Ok(-3);
            };
            let Some(resolved) = resolve_confined_path(&root, &rel_path) else {
                return Ok(-2);
            };
            let Ok(meta) = fs::metadata(&resolved) else {
                return Ok(-1);
            };
            if !meta.is_file() {
                return Ok(-1);
            }
            Ok(i32::try_from(meta.len()).unwrap_or(i32::MAX))
        },
    )?;

    linker.func_wrap(
        "omp",
        "workspace_read",
        |mut caller: Caller<'_, HostState>,
         path_ptr: i32,
         path_len: i32,
         out_ptr: i32,
         out_cap: i32|
         -> wasmtime::Result<i32> {
            require_capability(&mut caller, CapabilityMask::READ, "omp::workspace_read")?;
            let rel_path = read_guest_utf8(
                &mut caller,
                path_ptr,
                path_len,
                MAX_PATH_BYTES,
                "omp::workspace_read",
            )?;
            let Some(root) = caller.data().workspace_root.clone() else {
                return Ok(-3);
            };
            let Some(resolved) = resolve_confined_path(&root, &rel_path) else {
                return Ok(-2);
            };
            let Ok(bytes) = fs::read(&resolved) else {
                return Ok(-1);
            };
            let cap = usize::try_from(out_cap)
                .unwrap_or(0)
                .min(MAX_PROBE_READ_BYTES);
            let out_offset = usize::try_from(out_ptr)
                .map_err(|_| wasmtime::Error::msg("omp::workspace_read negative out_ptr"))?;
            let slice = &bytes[..bytes.len().min(cap)];
            let mem = caller
                .get_export("memory")
                .and_then(Extern::into_memory)
                .ok_or_else(|| wasmtime::Error::msg("omp::workspace_read requires 'memory'"))?;
            mem.write(&mut caller, out_offset, slice).map_err(|err| {
                wasmtime::Error::msg(format!("omp::workspace_read write failed: {err}"))
            })?;
            Ok(i32::try_from(slice.len()).unwrap_or(i32::MAX))
        },
    )?;

    Ok(())
}

fn require_capability(
    caller: &mut Caller<'_, HostState>,
    required: CapabilityMask,
    action: &str,
) -> wasmtime::Result<()> {
    if caller.data().capabilities.contains_all(required) {
        return Ok(());
    }
    caller.data_mut().capability_violation = Some(CapabilityViolation {
        required,
        action: action.to_string(),
    });
    Err(wasmtime::Error::msg(format!(
        "capability denied for '{action}'"
    )))
}

fn read_guest_utf8(
    caller: &mut Caller<'_, HostState>,
    ptr: i32,
    len: i32,
    max_len: usize,
    action: &str,
) -> wasmtime::Result<String> {
    let offset = usize::try_from(ptr)
        .map_err(|_| wasmtime::Error::msg(format!("{action}: negative memory pointer")))?;
    let byte_len = usize::try_from(len)
        .map_err(|_| wasmtime::Error::msg(format!("{action}: negative byte length")))?;
    if byte_len > max_len {
        return Err(wasmtime::Error::msg(format!(
            "{action}: payload ({byte_len} bytes) exceeds max ({max_len})"
        )));
    }
    let mem = caller
        .get_export("memory")
        .and_then(Extern::into_memory)
        .ok_or_else(|| wasmtime::Error::msg(format!("{action} requires exported 'memory'")))?;
    let mut buf = vec![0u8; byte_len];
    mem.read(&*caller, offset, &mut buf)
        .map_err(|err| wasmtime::Error::msg(format!("{action} memory read failed: {err}")))?;
    String::from_utf8(buf)
        .map_err(|err| wasmtime::Error::msg(format!("{action} invalid UTF-8: {err}")))
}

fn resolve_confined_path(workspace_root: &Path, raw_rel: &str) -> Option<PathBuf> {
    let candidate = Path::new(raw_rel);
    if candidate.is_absolute() {
        return None;
    }
    let mut clean = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(part) => clean.push(part),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    if clean.as_os_str().is_empty() {
        return None;
    }
    let full = workspace_root.join(&clean);
    if full.exists() {
        let canon_root = fs::canonicalize(workspace_root).ok()?;
        let canon_target = fs::canonicalize(&full).ok()?;
        if !canon_target.starts_with(&canon_root) {
            return None;
        }
    }
    Some(full)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    #[test]
    fn valid_wat_plugin_executes_with_fuel_and_log_telemetry() {
        let mgr = PluginManager::new().expect("engine init");
        let wat = r#"
            (module
                (import "omp" "log" (func $log (param i32 i32 i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "adding pair")
                (func (export "add") (param $a i32) (param $b i32) (result i32)
                    (call $log (i32.const 2) (i32.const 0) (i32.const 11))
                    (i32.add (local.get $a) (local.get $b))
                )
            )
        "#;
        let manifest =
            PluginManifest::new("adder", "0.1.0", "Adds two i32 values").with_fuel_limit(50_000);
        let info = mgr.load_wat(manifest, wat).expect("load wat");
        assert_eq!(info.manifest.name, "adder");
        assert!(info.exports.contains(&"add".to_string()));
        assert_eq!(info.module_blake3.len(), 64);

        let res = mgr
            .invoke_i32_pair("adder", "add", 19, 23)
            .expect("invoke add");
        assert_eq!(res.value, 42);
        assert!(res.telemetry.fuel_consumed > 0);
        assert_eq!(
            res.telemetry.fuel_consumed + res.telemetry.fuel_remaining,
            50_000
        );
        assert_eq!(
            res.telemetry.logs,
            vec![PluginLogEntry {
                level: "info".to_string(),
                message: "adding pair".to_string(),
            }]
        );

        let list = mgr.list();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].invocation_count, 1);
        assert_eq!(list[0].total_fuel_consumed, res.telemetry.fuel_consumed);

        let unloaded = mgr.unload("adder").expect("unload");
        assert_eq!(unloaded.invocation_count, 1);
        assert!(mgr.list().is_empty());
    }

    #[test]
    fn infinite_loop_wat_traps_cleanly_on_out_of_fuel() {
        let mgr = PluginManager::new().expect("engine init");
        let wat = r#"
            (module
                (func (export "spin") (param i32 i32) (result i32)
                    (loop $forever
                        (br $forever)
                    )
                    (i32.const 0)
                )
            )
        "#;
        let manifest =
            PluginManifest::new("spinner", "0.1.0", "Infinite loop test").with_fuel_limit(1_000);
        mgr.load_wat(manifest, wat).expect("load spinner");

        let err = mgr
            .invoke_i32_pair("spinner", "spin", 0, 0)
            .expect_err("infinite loop must exhaust fuel");
        assert!(
            matches!(
                err,
                PluginError::OutOfFuel {
                    ref plugin,
                    fuel_limit: 1_000
                } if plugin == "spinner"
            ),
            "expected OutOfFuel, got {err:?}"
        );
    }

    #[test]
    fn oversized_memory_grow_fails_and_traps_under_store_limits() {
        let mgr = PluginManager::new().expect("engine init");
        // 2 pages = 128 KiB limit; initial memory = 1 page (64 KiB), attempt to grow by 10 pages (640 KiB).
        let wat_grow = r#"
            (module
                (memory (export "memory") 1)
                (func (export "try_grow") (param $pages i32) (param i32) (result i32)
                    (memory.grow (local.get $pages))
                )
                (func (export "grow_or_trap") (param $pages i32) (param i32) (result i32)
                    (local $prev i32)
                    (local.set $prev (memory.grow (local.get $pages)))
                    (if (i32.lt_s (local.get $prev) (i32.const 0))
                        (then (unreachable))
                    )
                    (local.get $prev)
                )
            )
        "#;
        let manifest = PluginManifest::new("memhog", "0.1.0", "Memory growth limit test")
            .with_memory_limit_bytes(2 * 65_536);
        mgr.load_wat(manifest, wat_grow).expect("load memhog");

        // Growing by 1 page fits within 2-page limit (returns old page count = 1).
        let ok_grow = mgr
            .invoke_i32_pair("memhog", "try_grow", 1, 0)
            .expect("1 page fits");
        assert_eq!(ok_grow.value, 1);

        // Growing by 10 pages exceeds 2-page StoreLimits, so memory.grow returns -1.
        let denied_grow = mgr
            .invoke_i32_pair("memhog", "try_grow", 10, 0)
            .expect("memory.grow returns -1 on limit");
        assert_eq!(denied_grow.value, -1);

        // Guest checking OOM traps cleanly.
        let trap_err = mgr
            .invoke_i32_pair("memhog", "grow_or_trap", 10, 0)
            .expect_err("oom must trap");
        assert!(
            matches!(trap_err, PluginError::Trap { .. }),
            "expected Trap on unreachable, got {trap_err:?}"
        );

        // Initial memory exceeding StoreLimits fails instantiation cleanly.
        let wat_huge_init = r#"
            (module
                (memory (export "memory") 8)
                (func (export "ping") (result i32) (i32.const 1))
            )
        "#;
        let huge_manifest = PluginManifest::new("huge_init", "0.1.0", "Initial memory too large")
            .with_memory_limit_bytes(65_536);
        mgr.load_wat(huge_manifest, wat_huge_init)
            .expect("load huge_init");
        let init_err = mgr
            .invoke_i32_unit("huge_init", "ping")
            .expect_err("instantiation must fail under StoreLimits");
        assert!(
            matches!(init_err, PluginError::MemoryLimitExceeded { .. }),
            "expected MemoryLimitExceeded, got {init_err:?}"
        );
    }

    #[test]
    fn capability_gated_workspace_probe_rejects_without_read_and_allows_with_read() {
        let dir = tempdir().expect("tempdir");
        let file_path = dir.path().join("notes.txt");
        fs::write(&file_path, b"sandbox-ok").expect("write notes");

        let mgr = PluginManager::with_workspace_root(dir.path()).expect("manager");
        let wat = r#"
            (module
                (import "omp" "workspace_probe" (func $probe (param i32 i32) (result i32)))
                (import "omp" "workspace_read" (func $read (param i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "notes.txt")
                (data (i32.const 32) "../escape.txt")
                (func (export "probe_notes") (param i32 i32) (result i32)
                    (call $probe (i32.const 0) (i32.const 9))
                )
                (func (export "probe_escape") (param i32 i32) (result i32)
                    (call $probe (i32.const 32) (i32.const 13))
                )
                (func (export "read_notes") (result i64)
                    (local $n i32)
                    (local.set $n (call $read (i32.const 0) (i32.const 9) (i32.const 128) (i32.const 64)))
                    ;; Return JSON-like check? No, just return read length via probe, or return JSON literal!
                    (i64.or
                        (i64.shl (i64.const 128) (i64.const 32))
                        (i64.extend_i32_u (local.get $n))
                    )
                )
            )
        "#;

        // Without Capability::Read, execution must be rejected with CapabilityDenied.
        let unprivileged = PluginManifest::new("probe_denied", "0.1.0", "No read capability")
            .with_capabilities(CapabilityMask::EMPTY);
        mgr.load_wat(unprivileged, wat).expect("load denied");
        let err = mgr
            .invoke_i32_pair("probe_denied", "probe_notes", 0, 0)
            .expect_err("must reject missing Read capability");
        assert!(
            matches!(
                err,
                PluginError::CapabilityDenied {
                    ref plugin,
                    missing,
                    ref action
                } if plugin == "probe_denied"
                    && missing == CapabilityMask::READ
                    && action == "omp::workspace_probe"
            ),
            "expected CapabilityDenied, got {err:?}"
        );

        // With Capability::Read, confined probe succeeds while path traversal returns -2.
        let privileged = PluginManifest::new("probe_allowed", "0.1.0", "Read capability granted")
            .with_capabilities(CapabilityMask::READ);
        mgr.load_wat(privileged, wat).expect("load allowed");
        let ok = mgr
            .invoke_i32_pair("probe_allowed", "probe_notes", 0, 0)
            .expect("probe succeeds");
        assert_eq!(ok.value, 10);

        let escaped = mgr
            .invoke_i32_pair("probe_allowed", "probe_escape", 0, 0)
            .expect("escape returns negative code");
        assert_eq!(escaped.value, -2);

        // Capability::Read also allows reading confined workspace bytes via workspace_read.
        let read_wat = r#"
            (module
                (import "omp" "workspace_read" (func $read (param i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "notes.txt")
                (func (export "read_first_byte") (param i32 i32) (result i32)
                    (local $n i32)
                    (local.set $n (call $read (i32.const 0) (i32.const 9) (i32.const 128) (i32.const 64)))
                    (if (i32.le_s (local.get $n) (i32.const 0))
                        (then (return (local.get $n)))
                    )
                    (i32.load8_u (i32.const 128))
                )
            )
        "#;
        mgr.load_wat(
            PluginManifest::new("reader_ok", "0.1.0", "Reads first byte")
                .with_capabilities(CapabilityMask::READ),
            read_wat,
        )
        .expect("load reader_ok");
        let byte_res = mgr
            .invoke_i32_pair("reader_ok", "read_first_byte", 0, 0)
            .expect("read_first_byte");
        assert_eq!(byte_res.value, i32::from(b's'));
    }

    #[test]
    fn invoke_json_roundtrips_packed_i64_and_multivalue_abi() {
        let mgr = PluginManager::new().expect("engine init");
        let wat = r#"
            (module
                (memory (export "memory") 1)
                (global $bump (mut i32) (i32.const 1024))
                (data (i32.const 0) "{\"ok\":true,\"echo\":")
                (data (i32.const 64) "}")
                (func (export "alloc") (param $len i32) (result i32)
                    (local $ptr i32)
                    (local.set $ptr (global.get $bump))
                    (global.set $bump (i32.add (local.get $ptr) (local.get $len)))
                    (local.get $ptr)
                )
                ;; Echoes input JSON inside {"ok":true,"echo":<input>} returning packed (ptr<<32)|len
                (func (export "wrap_packed") (param $in_ptr i32) (param $in_len i32) (result i64)
                    (local $out i32)
                    (local $total i32)
                    (local.set $out (i32.const 2048))
                    ;; prefix: 18 bytes at 0
                    (memory.copy (local.get $out) (i32.const 0) (i32.const 18))
                    ;; input JSON
                    (memory.copy
                        (i32.add (local.get $out) (i32.const 18))
                        (local.get $in_ptr)
                        (local.get $in_len)
                    )
                    ;; suffix '}'
                    (memory.copy
                        (i32.add (i32.add (local.get $out) (i32.const 18)) (local.get $in_len))
                        (i32.const 64)
                        (i32.const 1)
                    )
                    (local.set $total (i32.add (i32.const 19) (local.get $in_len)))
                    (i64.or
                        (i64.shl (i64.extend_i32_u (local.get $out)) (i64.const 32))
                        (i64.extend_i32_u (local.get $total))
                    )
                )
                ;; Multi-value return (out_ptr, out_len)
                (func (export "wrap_pair") (param $in_ptr i32) (param $in_len i32) (result i32 i32)
                    (drop (local.get $in_ptr))
                    (drop (local.get $in_len))
                    (i32.const 4096)
                    (i32.const 11)
                )
                (data (i32.const 4096) "{\"v\":\"two\"}")
            )
        "#;

        let manifest = PluginManifest::new("json_echo", "0.1.0", "JSON ABI plugin");
        mgr.load_wat(manifest, wat).expect("load json_echo");

        let packed = mgr
            .invoke_json("json_echo", "wrap_packed", &json!({ "msg": "hi" }))
            .expect("invoke wrap_packed");
        assert_eq!(packed.value, json!({ "ok": true, "echo": { "msg": "hi" } }));

        let pair = mgr
            .invoke_json("json_echo", "wrap_pair", &json!({ "ignored": 1 }))
            .expect("invoke wrap_pair");
        assert_eq!(pair.value, json!({ "v": "two" }));
    }

    #[test]
    fn load_wasm_bytes_and_load_file_work_safely() {
        let mgr = PluginManager::new().expect("engine init");
        // Valid 41-byte WASM binary exporting add(i32, i32) -> i32.
        let wasm_bytes: &[u8] = &[
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + version
            0x01, 0x07, 0x01, 0x60, 0x02, 0x7f, 0x7f, 0x01, 0x7f, // type (i32, i32) -> i32
            0x03, 0x02, 0x01, 0x00, // func 0 -> type 0
            0x07, 0x07, 0x01, 0x03, b'a', b'd', b'd', 0x00, 0x00, // export "add"
            0x0a, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6a, 0x0b, // code
        ];

        let m1 = PluginManifest::new("bin_add", "1.0.0", "Binary WASM adder");
        mgr.load_wasm_bytes(m1, wasm_bytes).expect("load binary");
        let res1 = mgr
            .invoke_i32_pair("bin_add", "add", 7, 8)
            .expect("invoke binary");
        assert_eq!(res1.value, 15);

        let dir = tempdir().expect("tempdir");
        let wat_path = dir.path().join("sub.wat");
        fs::write(
            &wat_path,
            r#"(module (func (export "sub") (param i32 i32) (result i32) (i32.sub (local.get 0) (local.get 1))))"#,
        )
        .expect("write wat");
        let wasm_path = dir.path().join("add.wasm");
        fs::write(&wasm_path, wasm_bytes).expect("write wasm");

        mgr.load_file(
            PluginManifest::new("file_wat", "0.1.0", "WAT file"),
            &wat_path,
        )
        .expect("load wat file");
        mgr.load_file(
            PluginManifest::new("file_wasm", "0.1.0", "WASM file"),
            &wasm_path,
        )
        .expect("load wasm file");

        assert_eq!(
            mgr.invoke_i32_pair("file_wat", "sub", 10, 3)
                .expect("sub")
                .value,
            7
        );
        assert_eq!(
            mgr.invoke_i32_pair("file_wasm", "add", 10, 3)
                .expect("add")
                .value,
            13
        );
    }
}
