# `omp-rs`

Pure Rust rewrite of **Oh My Pi (`omp`)** designed to minimize both **local runtime overhead (< 10ms)** and **LLM loop latency** (6 core tools upfront, byte-immutable KV-cache prefix locking, stream-ahead parallel tool dispatch, Blake3 Hashline + AST editing, warm `ompd` daemon with PageRank symbol graph, write-gated batch LSP diagnostics, worktree-isolated subagents, lazy toolsets, hybrid BM25+vector memory, and WASM/PyO3 plugin sandboxing).

## Workspace Crates

### Stage 1 — Benchmark Harness
- `crates/omp-eval`: 36-task coding benchmark suite, scorecard metrics (`Pass@1`, median/P95 wall time, token breakdown, KV-cache hit rate, stream-ahead overlap), and CI regression gate.

### Stage 2 — Core Loop & Native Engine
- `crates/omp-edit`: Blake3 Hashline anchor edits + `tree-sitter` AST structural edits (`ast_edit`).
- `crates/omp-search`: Zero-FFI `memmap2` + `grep-searcher` + `ignore` + `tree-sitter` structural `ast_grep` search.
- `crates/omp-llm`: Zero-copy SSE parser with incremental partial-JSON tool-call stream-ahead dispatch, `CacheLockedRequest` prefix locking, and 3-tier latency router.
- `crates/omp-core`: 6-tool core surface (`read`, `hash_edit`, `search`, `exec`, `load_toolset`, `subagent`), branchable SQLite session tree, and async agent loop.
- `crates/omp-tui`: Decoupled 60fps retained-mode differential terminal renderer (`CSI ? 2026 h`).

### Stage 3 — Persistent `ompd` Daemon & Code Intelligence
- `crates/omp-lsp`: Persistent LSP server pool, `workspace/willRenameFiles`, and write-gated batch diagnostics (diff-new errors only).
- `crates/omp-worktree`: Git worktree isolator and deterministic 3-way conflict-aware merger.
- `crates/ompd`: Background daemon over Windows Named Pipes / Unix Domain Sockets with `notify` watcher, incremental PageRank symbol graph, warm git cache, and SSH ControlMaster pool.

### Stage 4 — Lazy Power Tools, Memory, Plugins & Multi-Protocol
- `crates/omp-memory`: Hybrid dense vector + SQLite `FTS5` (BM25) curated memory (`retain`, `learn`, `recall`).
- `crates/omp-toolsets`: Lazy-mounted toolsets (`dap`, `kernel`, `browser`, `ssh`, `docs`, `media`) behind `load_toolset`.
- `crates/omp-plugin`: Sandboxed WASM (`wasmtime`) plugin runtime + optional Python (`PyO3`) ABI.
- `crates/omp-protocol`: CLI, RPC, ACP, and MCP client/server protocol handlers.
- `crates/omp-cli`: `omp` and `ompd` binaries.
