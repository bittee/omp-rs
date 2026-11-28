# `omp-rs`

Ground-up pure Rust rewrite of **Oh My Pi (`omp`)**, engineered for sub-10ms local runtime overhead and minimal LLM wall-clock latency via a frozen 6-tool base surface, byte-immutable KV-cache prefix locking, stream-ahead parallel tool dispatch, Blake3 Hashline + `ast-grep` editing, warm `ompd` daemon intelligence, write-gated batch LSP diagnostics, git worktree subagent isolation, hybrid SQLite FTS5 + vector memory, lazy toolsets, and zero-trust WASM (`wasmtime`) plugins.

## Workspace Crates (13 Crates)

### Benchmark Harness
- `crates/omp-eval`: 36-task scripted & live HTTP (`openai`, `anthropic`, `gemini`, `deepseek`, `openrouter`) benchmark suite, scorecard metrics (`Pass@1`, median/P95 overhead, token breakdown, KV-cache hit rate, stream-ahead overlap), and CI regression gate.

### Core Engine & Native Tools
- `crates/omp-core`: 6 frozen core tools (`read`, `hash_edit`, `search`, `exec`, `load_toolset`, `subagent`), 13 lazy toolset catalog specs, `SpeculativeVfs` CoW overlay, `TimeTravelStore`, `SecretMasker`, Open Agent Skills (`SKILL.md` progressive disclosure + built-in `omp-configure` + `AGENTS.md`/`OMP.md` hierarchy), AST-based shell `PermissionsPolicy`, configurable `CommitAttribution`, deterministic `WorkflowMachine` + `CapabilityMask`, and branchable SQLite `SessionStore`.
- `crates/omp-edit`: Blake3 Hashline v4 anchor patches with 3-way stale-anchor relocation, delimiter balance validator, `tree-sitter` syntax gate, and `ast-grep-core` structural rewrites.
- `crates/omp-search`: Zero-FFI `memmap2` + `grep-searcher` + `ignore` search (with `.ompignore` precedence), PageRank repository map (`repo_map`), AST signature folding, and transitive impact analysis.
- `crates/omp-llm`: Streaming SSE/HTTP client (`OpenAiChat`, `AnthropicMessages`, `GeminiGenerate`, `gzip`/`brotli` compression) with partial-JSON `ToolCallReady` stream-ahead detection, `PrefixLockedRequestBuilder` (`TailDelta`-only mutation + oldest-turn compaction), 4-tier `TieredRouter` (`Explorer` / `Fast` / `Coder` / `Advisor`), and `TtsrWatcher` mid-stream rule interruption.
- `crates/omp-tui`: Decoupled 60fps `ratatui` differential renderer on a dedicated OS thread with `CSI ? 2026 h` synchronized frames, OSC 9 + BEL desktop notifications, and cross-channel live telemetry.

### Daemon, Code Intelligence & Memory
- `crates/omp-lsp`: Content-Length JSON-RPC `LspPool` (with 180s crash backoff negative cache), `DiagnosticsLedger`, `WriteGatedLsp` pre/post diff-only batch diagnostics, semantic `workspace/willRenameFiles`, and `DapClient`/`DapSessionManager` debugger support.
- `crates/omp-worktree`: `WorktreeManager` (`git worktree add --detach` + 3-way `git merge-file`), Myers 3-way `DocumentRebaser`, and `CommandSandboxPolicy` (`env` secret/proxy scrubbing + `ulimit` + workspace/worktree `cwd` confinement).
- `crates/omp-memory`: Hybrid SQLite WAL + `FTS5` (BM25) + 64-dim signed feature-hash cosine vector memory (`retain`, `learn`, `supersede`, `recall`, Blake3 deduplication).
- `crates/omp-daemon`: Persistent `ompd` background daemon (`0o600` UDS/discovery permissions + random per-daemon session token handshake) with live `notify` FS watcher, warm `DocumentLedger` (CAS + rebase), `McpRegistry` stdio client, and `OmpdClient`.

### Lazy Toolsets, Sandboxed Plugins & CLI
- `crates/omp-toolsets`: Lazy power toolsets behind `load_toolset` — Chromium CDP browser automation (`browser`), multiplexed OpenSSH `ControlMaster` (`ssh`), SSRF-guarded `web_search`, native `github` REST API, and read-only SQLite / PDF / web Markdown extraction (`docs`).
- `crates/omp-plugin`: Sandboxed WASM (`wasmtime` v29) plugin host with strict fuel metering, `StoreLimits`, zero `unsafe` code, and `CapabilityMask`-gated host imports (`omp::log`, `workspace_probe`, `workspace_read`).
- `crates/omp-cli`: `omp` binary providing stream-ahead `AgentRuntime` (with mandatory `Advisor` pre-finish diff audit, `LoopStallGuard`, `Fast` auto-compaction, and `ExecutionTrace`), loopback Python/JS kernel (`kernel`), `boat.dev` remote sandbox client (`boat`), `omp init`, `--non-interactive`, and `TUI` / `text` / `json` / `rpc` / `acp` / `daemon` modes.

## Quick Usage

```bash
# Build & test the workspace
cargo test --workspace

# Cold-start check, project init, repo inspection & daemon/agent modes
omp --version
omp init
omp status --json
omp repo-map --budget 2000
omp -p "Inspect the repo map and fix failing tests"
omp --non-interactive --mode json -p "Verify tests and report issues"
omp daemon start
omp --daemon auto -p "Run a warm check"

# Scripted & Live LLM evaluation harness
omp-eval --suite full-36 --compare-baseline pi-132s
omp-eval --suite core-30 --provider openai --model gpt-5.2-codex --compare-baseline pi-132s
```

## Verified Metrics (Release Build on Linux x86_64)

- **Workspace checks**: `cargo fmt --all -- --check` + `cargo clippy --workspace --all-targets -- -D warnings` (`unsafe_code = "deny"`, `clippy::pedantic`) passing across all 13 crates.
- **Release binary (`omp`)**: ~21 MB (`lto = "fat"`, `codegen-units = 1`, `panic = "abort"`).
- **Cold startup (`hyperfine --warmup 5 "omp --version"`)**: **1.4 ms ± 0.7 ms**.
- **Scripted Eval Harness (`omp-eval --suite full-36 --compare-baseline pi-132s`)**: **100.00% (36/36)** Pass@1, **0.444 ms** median local overhead, **50.87%** 2-turn KV-cache hit rate (`Prefix Invariant Stable: true`).
