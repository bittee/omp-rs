//! Stage 4 sandboxed WASM (`wasmtime`) plugin runtime with fuel metering,
//! `StoreLimits` memory bounds, and zero-trust `CapabilityMask` host gates.

pub mod host;

pub use host::{
    DEFAULT_FUEL_LIMIT, DEFAULT_MEMORY_LIMIT_BYTES, ExecutionTelemetry, InvokeResult, PluginError,
    PluginInfo, PluginLogEntry, PluginManager, PluginManifest, PluginResult,
};
