use serde::{Deserialize, Serialize};

use crate::metrics::TaskCategory;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixtureFile {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ScriptedAction {
    Search {
        pattern: String,
    },
    Read {
        path: String,
    },
    HashEditLine {
        path: String,
        target_substring: String,
        replacement_line: String,
    },
    WriteNewFile {
        path: String,
        content: String,
    },
    LoadToolset {
        toolset: String,
        op: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScriptedTurn {
    pub read_only_parallel: Vec<ScriptedAction>,
    pub mutations: Vec<ScriptedAction>,
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum VerificationCheck {
    FileExists { path: String },
    FileContains { path: String, needle: String },
    FileNotContains { path: String, needle: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalTask {
    pub id: String,
    pub category: TaskCategory,
    pub language: String,
    pub is_core_30: bool,
    pub prompt: String,
    pub initial_files: Vec<FixtureFile>,
    pub scripted_turns: Vec<ScriptedTurn>,
    pub checks: Vec<VerificationCheck>,
}

#[allow(clippy::too_many_arguments)]
fn bugfix_task(
    id: &str,
    lang: &str,
    core: bool,
    prompt: &str,
    file: &str,
    before: &str,
    needle: &str,
    fixed_line: &str,
    forbidden: &str,
) -> EvalTask {
    EvalTask {
        id: id.to_string(),
        category: TaskCategory::SingleFileBugFix,
        language: lang.to_string(),
        is_core_30: core,
        prompt: prompt.to_string(),
        initial_files: vec![FixtureFile {
            path: file.to_string(),
            content: before.to_string(),
        }],
        scripted_turns: vec![
            ScriptedTurn {
                read_only_parallel: vec![
                    ScriptedAction::Search {
                        pattern: needle.to_string(),
                    },
                    ScriptedAction::Read {
                        path: file.to_string(),
                    },
                ],
                mutations: Vec::new(),
                output_tokens: 180,
            },
            ScriptedTurn {
                read_only_parallel: Vec::new(),
                mutations: vec![ScriptedAction::HashEditLine {
                    path: file.to_string(),
                    target_substring: needle.to_string(),
                    replacement_line: fixed_line.to_string(),
                }],
                output_tokens: 140,
            },
        ],
        checks: vec![
            VerificationCheck::FileContains {
                path: file.to_string(),
                needle: fixed_line.trim().to_string(),
            },
            VerificationCheck::FileNotContains {
                path: file.to_string(),
                needle: forbidden.to_string(),
            },
        ],
    }
}

fn refactor_task(
    id: &str,
    lang: &str,
    core: bool,
    prompt: &str,
    files: Vec<(&str, &str)>,
    edits: Vec<(&str, &str, &str)>,
    checks: Vec<VerificationCheck>,
) -> EvalTask {
    let read_ops = files
        .iter()
        .map(|(p, _)| ScriptedAction::Read {
            path: (*p).to_string(),
        })
        .collect();
    let mutation_ops = edits
        .into_iter()
        .map(|(path, target, repl)| ScriptedAction::HashEditLine {
            path: path.to_string(),
            target_substring: target.to_string(),
            replacement_line: repl.to_string(),
        })
        .collect();
    EvalTask {
        id: id.to_string(),
        category: TaskCategory::MultiFileRefactor,
        language: lang.to_string(),
        is_core_30: core,
        prompt: prompt.to_string(),
        initial_files: files
            .into_iter()
            .map(|(p, c)| FixtureFile {
                path: p.to_string(),
                content: c.to_string(),
            })
            .collect(),
        scripted_turns: vec![
            ScriptedTurn {
                read_only_parallel: read_ops,
                mutations: Vec::new(),
                output_tokens: 220,
            },
            ScriptedTurn {
                read_only_parallel: Vec::new(),
                mutations: mutation_ops,
                output_tokens: 260,
            },
        ],
        checks,
    }
}

#[allow(clippy::too_many_arguments)]
fn feature_task(
    id: &str,
    lang: &str,
    core: bool,
    prompt: &str,
    initial_files: Vec<(&str, &str)>,
    new_file: (&str, &str),
    hook_edit: (&str, &str, &str),
    checks: Vec<VerificationCheck>,
) -> EvalTask {
    let reads = initial_files
        .iter()
        .map(|(p, _)| ScriptedAction::Read {
            path: (*p).to_string(),
        })
        .collect();
    EvalTask {
        id: id.to_string(),
        category: TaskCategory::NewFeature,
        language: lang.to_string(),
        is_core_30: core,
        prompt: prompt.to_string(),
        initial_files: initial_files
            .into_iter()
            .map(|(p, c)| FixtureFile {
                path: p.to_string(),
                content: c.to_string(),
            })
            .collect(),
        scripted_turns: vec![
            ScriptedTurn {
                read_only_parallel: reads,
                mutations: Vec::new(),
                output_tokens: 240,
            },
            ScriptedTurn {
                read_only_parallel: Vec::new(),
                mutations: vec![
                    ScriptedAction::WriteNewFile {
                        path: new_file.0.to_string(),
                        content: new_file.1.to_string(),
                    },
                    ScriptedAction::HashEditLine {
                        path: hook_edit.0.to_string(),
                        target_substring: hook_edit.1.to_string(),
                        replacement_line: hook_edit.2.to_string(),
                    },
                ],
                output_tokens: 310,
            },
        ],
        checks,
    }
}

#[allow(clippy::too_many_arguments)]
fn debug_task(
    id: &str,
    lang: &str,
    core: bool,
    prompt: &str,
    file: &str,
    before: &str,
    toolset: &str,
    op: &str,
    needle: &str,
    fixed_line: &str,
    forbidden: &str,
) -> EvalTask {
    EvalTask {
        id: id.to_string(),
        category: TaskCategory::RuntimeDebugging,
        language: lang.to_string(),
        is_core_30: core,
        prompt: prompt.to_string(),
        initial_files: vec![FixtureFile {
            path: file.to_string(),
            content: before.to_string(),
        }],
        scripted_turns: vec![
            ScriptedTurn {
                read_only_parallel: vec![ScriptedAction::Read {
                    path: file.to_string(),
                }],
                mutations: vec![ScriptedAction::LoadToolset {
                    toolset: toolset.to_string(),
                    op: op.to_string(),
                }],
                output_tokens: 210,
            },
            ScriptedTurn {
                read_only_parallel: Vec::new(),
                mutations: vec![ScriptedAction::HashEditLine {
                    path: file.to_string(),
                    target_substring: needle.to_string(),
                    replacement_line: fixed_line.to_string(),
                }],
                output_tokens: 175,
            },
        ],
        checks: vec![
            VerificationCheck::FileContains {
                path: file.to_string(),
                needle: fixed_line.trim().to_string(),
            },
            VerificationCheck::FileNotContains {
                path: file.to_string(),
                needle: forbidden.to_string(),
            },
        ],
    }
}

#[allow(clippy::too_many_lines)]
pub fn build_suite(suite_name: &str) -> Vec<EvalTask> {
    let all = vec![
        // === Single-File Bug Fixes (9 tasks: 8 core-30, 1 extended) ===
        bugfix_task(
            "bugfix-01-off-by-one-slice",
            "rust",
            true,
            "Fix off-by-one upper bound in paginate_slice so the final element is included.",
            "src/paginate.rs",
            "pub fn paginate_slice(items: &[i32], start: usize, len: usize) -> &[i32] {\n    let end = (start + len).min(items.len().saturating_sub(1));\n    &items[start.min(end)..end]\n}\n",
            "saturating_sub(1)",
            "    let end = start.saturating_add(len).min(items.len());",
            "saturating_sub(1)",
        ),
        bugfix_task(
            "bugfix-02-ttl-expiry-boundary",
            "rust",
            true,
            "Treat elapsed == ttl as expired in CacheEntry::is_expired.",
            "src/cache.rs",
            "pub struct CacheEntry { pub age_ms: u64, pub ttl_ms: u64 }\nimpl CacheEntry {\n    pub fn is_expired(&self) -> bool {\n        self.age_ms > self.ttl_ms\n    }\n}\n",
            "self.age_ms > self.ttl_ms",
            "        self.age_ms >= self.ttl_ms",
            "self.age_ms > self.ttl_ms",
        ),
        bugfix_task(
            "bugfix-03-url-query-encoding",
            "python",
            true,
            "Escape '&' as '%26' in build_param without corrupting spaces.",
            "url_helper.py",
            "def build_param(k: str, v: str) -> str:\n    safe = v.replace(' ', '%20')\n    return f'{k}={safe}'\n",
            "v.replace(' ', '%20')",
            "    safe = v.replace('&', '%26').replace(' ', '%20')",
            "safe = v.replace(' ', '%20')\n",
        ),
        bugfix_task(
            "bugfix-04-case-insensitive-header",
            "typescript",
            true,
            "Normalize HTTP header keys to lowercase in getHeader.",
            "src/headers.ts",
            "export function getHeader(headers: Record<string, string>, name: string): string | undefined {\n  return headers[name];\n}\n",
            "return headers[name];",
            "  return headers[name.toLowerCase()];",
            "return headers[name];",
        ),
        bugfix_task(
            "bugfix-05-div-zero-rate",
            "rust",
            true,
            "Guard hit_rate_pct against zero total requests.",
            "src/stats.rs",
            "pub fn hit_rate_pct(hits: u64, total: u64) -> f64 {\n    (hits as f64 / total as f64) * 100.0\n}\n",
            "(hits as f64 / total as f64)",
            "    if total == 0 { 0.0 } else { (hits as f64 / total as f64) * 100.0 }",
            "if total == 0 { 0.0 } else { }\n",
        ),
        bugfix_task(
            "bugfix-06-utf8-char-truncate",
            "rust",
            true,
            "Avoid panicking on multi-byte UTF-8 boundaries in truncate_preview.",
            "src/text.rs",
            "pub fn truncate_preview(s: &str, max_bytes: usize) -> &str {\n    if s.len() <= max_bytes { s } else { &s[..max_bytes] }\n}\n",
            "&s[..max_bytes]",
            "    if s.len() <= max_bytes { s } else { &s[..s.floor_char_boundary(max_bytes)] }",
            "&s[..max_bytes]",
        ),
        bugfix_task(
            "bugfix-07-sql-null-filter",
            "sql",
            true,
            "Replace invalid '= NULL' comparison with 'IS NULL' in active users query.",
            "queries/active.sql",
            "SELECT id, email FROM users WHERE deleted_at = NULL;\n",
            "deleted_at = NULL",
            "SELECT id, email FROM users WHERE deleted_at IS NULL;",
            "= NULL",
        ),
        bugfix_task(
            "bugfix-08-retry-backoff-cap",
            "python",
            true,
            "Cap exponential backoff at max_delay_s in compute_backoff.",
            "retry.py",
            "def compute_backoff(attempt: int, base_s: float, max_delay_s: float) -> float:\n    return base_s * (2 ** attempt)\n",
            "base_s * (2 ** attempt)",
            "    return min(max_delay_s, base_s * (2 ** attempt))",
            "    return base_s * (2 ** attempt)",
        ),
        bugfix_task(
            "bugfix-09-env-bool-trim",
            "rust",
            false,
            "Trim whitespace and lowercase before parsing boolean env flags.",
            "src/env.rs",
            "pub fn parse_flag(raw: &str) -> bool {\n    raw == \"true\"\n}\n",
            "raw == \"true\"",
            "    matches!(raw.trim().to_ascii_lowercase().as_str(), \"true\" | \"1\" | \"yes\")",
            "raw == \"true\"",
        ),
        // === Multi-File Refactors (9 tasks: 7 core-30, 2 extended) ===
        refactor_task(
            "refactor-01-rename-token-counter",
            "rust",
            true,
            "Rename TokenMetrics::uncached to uncached_input across types and reporter.",
            vec![
                (
                    "src/types.rs",
                    "pub struct TokenMetrics {\n    pub uncached: u64,\n}\n",
                ),
                (
                    "src/report.rs",
                    "use crate::types::TokenMetrics;\npub fn format(m: &TokenMetrics) -> u64 { m.uncached }\n",
                ),
            ],
            vec![
                (
                    "src/types.rs",
                    "pub uncached: u64",
                    "    pub uncached_input: u64,",
                ),
                (
                    "src/report.rs",
                    "m.uncached",
                    "pub fn format(m: &TokenMetrics) -> u64 { m.uncached_input }",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "src/types.rs".to_string(),
                    needle: "uncached_input".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/report.rs".to_string(),
                    needle: "uncached_input".to_string(),
                },
                VerificationCheck::FileNotContains {
                    path: "src/report.rs".to_string(),
                    needle: "m.uncached }".to_string(),
                },
            ],
        ),
        refactor_task(
            "refactor-02-extract-config-default",
            "rust",
            true,
            "Standardize DEFAULT_TIMEOUT_MS constant between client and config.",
            vec![
                ("src/config.rs", "pub const TIMEOUT_MS: u64 = 5_000;\n"),
                (
                    "src/client.rs",
                    "use crate::config::TIMEOUT_MS;\npub fn timeout() -> u64 { TIMEOUT_MS }\n",
                ),
            ],
            vec![
                (
                    "src/config.rs",
                    "TIMEOUT_MS",
                    "pub const DEFAULT_TIMEOUT_MS: u64 = 5_000;",
                ),
                (
                    "src/client.rs",
                    "TIMEOUT_MS",
                    "use crate::config::DEFAULT_TIMEOUT_MS;\npub fn timeout() -> u64 { DEFAULT_TIMEOUT_MS }",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "src/config.rs".to_string(),
                    needle: "DEFAULT_TIMEOUT_MS".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/client.rs".to_string(),
                    needle: "DEFAULT_TIMEOUT_MS".to_string(),
                },
            ],
        ),
        refactor_task(
            "refactor-03-python-async-client",
            "python",
            true,
            "Rename fetch_sync to fetch_async in transport and service.",
            vec![
                (
                    "transport.py",
                    "def fetch_sync(url: str) -> str:\n    return url\n",
                ),
                (
                    "service.py",
                    "from transport import fetch_sync\ndef load(u: str) -> str: return fetch_sync(u)\n",
                ),
            ],
            vec![
                (
                    "transport.py",
                    "def fetch_sync",
                    "async def fetch_async(url: str) -> str:",
                ),
                (
                    "service.py",
                    "fetch_sync",
                    "from transport import fetch_async\nasync def load(u: str) -> str: return await fetch_async(u)",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "transport.py".to_string(),
                    needle: "fetch_async".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "service.py".to_string(),
                    needle: "await fetch_async".to_string(),
                },
            ],
        ),
        refactor_task(
            "refactor-04-ts-error-envelope",
            "typescript",
            true,
            "Rename ApiErr code field to errorCode in schema and handler.",
            vec![
                (
                    "src/schema.ts",
                    "export interface ApiErr { code: string; msg: string; }\n",
                ),
                (
                    "src/handler.ts",
                    "import { ApiErr } from './schema';\nexport const mkErr = (c: string): ApiErr => ({ code: c, msg: 'fail' });\n",
                ),
            ],
            vec![
                (
                    "src/schema.ts",
                    "code: string",
                    "export interface ApiErr { errorCode: string; msg: string; }",
                ),
                (
                    "src/handler.ts",
                    "code: c",
                    "export const mkErr = (c: string): ApiErr => ({ errorCode: c, msg: 'fail' });",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "src/schema.ts".to_string(),
                    needle: "errorCode".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/handler.ts".to_string(),
                    needle: "errorCode".to_string(),
                },
            ],
        ),
        refactor_task(
            "refactor-05-split-hashline-error",
            "rust",
            true,
            "Update EditError::StaleHash variant to include line_number in error and caller.",
            vec![
                ("src/error.rs", "pub enum EditError { StaleHash }\n"),
                (
                    "src/apply.rs",
                    "use crate::error::EditError;\npub fn fail() -> EditError { EditError::StaleHash }\n",
                ),
            ],
            vec![
                (
                    "src/error.rs",
                    "StaleHash",
                    "pub enum EditError { StaleHash { line: usize } }",
                ),
                (
                    "src/apply.rs",
                    "EditError::StaleHash",
                    "pub fn fail() -> EditError { EditError::StaleHash { line: 1 } }",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "src/error.rs".to_string(),
                    needle: "line: usize".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/apply.rs".to_string(),
                    needle: "line: 1".to_string(),
                },
            ],
        ),
        refactor_task(
            "refactor-06-unify-cache-prefix",
            "rust",
            true,
            "Align prefix_hash field type from String to [u8; 32] across prefix and request.",
            vec![
                ("src/prefix.rs", "pub struct Prefix { pub hash: String }\n"),
                (
                    "src/req.rs",
                    "use crate::prefix::Prefix;\npub fn hash_of(p: &Prefix) -> &str { &p.hash }\n",
                ),
            ],
            vec![
                (
                    "src/prefix.rs",
                    "pub hash: String",
                    "pub struct Prefix { pub hash: [u8; 32] }",
                ),
                (
                    "src/req.rs",
                    "&str { &p.hash }",
                    "pub fn hash_of(p: &Prefix) -> &[u8; 32] { &p.hash }",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "src/prefix.rs".to_string(),
                    needle: "[u8; 32]".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/req.rs".to_string(),
                    needle: "[u8; 32]".to_string(),
                },
            ],
        ),
        refactor_task(
            "refactor-07-router-tier-enum",
            "rust",
            true,
            "Rename ModelTier::Fast to ModelTier::Explorer in router and policy.",
            vec![
                (
                    "src/router.rs",
                    "pub enum ModelTier { Fast, Coder, Advisor }\n",
                ),
                (
                    "src/policy.rs",
                    "use crate::router::ModelTier;\npub fn grep_tier() -> ModelTier { ModelTier::Fast }\n",
                ),
            ],
            vec![
                (
                    "src/router.rs",
                    "Fast,",
                    "pub enum ModelTier { Explorer, Coder, Advisor }",
                ),
                (
                    "src/policy.rs",
                    "ModelTier::Fast",
                    "pub fn grep_tier() -> ModelTier { ModelTier::Explorer }",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "src/router.rs".to_string(),
                    needle: "Explorer".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/policy.rs".to_string(),
                    needle: "Explorer".to_string(),
                },
            ],
        ),
        refactor_task(
            "refactor-08-worktree-path-type",
            "rust",
            false,
            "Switch WorktreeSpec::dir from String to PathBuf in spec and spawn.",
            vec![
                (
                    "src/spec.rs",
                    "pub struct WorktreeSpec { pub dir: String }\n",
                ),
                (
                    "src/spawn.rs",
                    "use crate::spec::WorktreeSpec;\npub fn root(s: &WorktreeSpec) -> &str { &s.dir }\n",
                ),
            ],
            vec![
                (
                    "src/spec.rs",
                    "pub dir: String",
                    "use std::path::PathBuf;\npub struct WorktreeSpec { pub dir: PathBuf }",
                ),
                (
                    "src/spawn.rs",
                    "-> &str",
                    "use std::path::Path;\npub fn root(s: &WorktreeSpec) -> &Path { &s.dir }",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "src/spec.rs".to_string(),
                    needle: "PathBuf".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/spawn.rs".to_string(),
                    needle: "&Path".to_string(),
                },
            ],
        ),
        refactor_task(
            "refactor-09-mcp-tool-namespace",
            "typescript",
            false,
            "Prefix MCP exported tools with 'omp_' in manifest and server.",
            vec![
                (
                    "src/manifest.ts",
                    "export const TOOLS = ['read', 'search'];\n",
                ),
                ("src/server.ts", "export const PRIMARY = 'read';\n"),
            ],
            vec![
                (
                    "src/manifest.ts",
                    "['read', 'search']",
                    "export const TOOLS = ['omp_read', 'omp_search'];",
                ),
                (
                    "src/server.ts",
                    "'read'",
                    "export const PRIMARY = 'omp_read';",
                ),
            ],
            vec![
                VerificationCheck::FileContains {
                    path: "src/manifest.ts".to_string(),
                    needle: "omp_read".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/server.ts".to_string(),
                    needle: "omp_read".to_string(),
                },
            ],
        ),
        // === New Feature Builds (9 tasks: 8 core-30, 1 extended) ===
        feature_task(
            "feature-01-ring-buffer-metrics",
            "rust",
            true,
            "Add src/ring.rs bounded ring buffer and export it in src/lib.rs.",
            vec![("src/lib.rs", "// modules\n")],
            (
                "src/ring.rs",
                "pub struct Ring<T> { pub cap: usize, pub items: Vec<T> }\n",
            ),
            ("src/lib.rs", "// modules", "pub mod ring;"),
            vec![
                VerificationCheck::FileExists {
                    path: "src/ring.rs".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/lib.rs".to_string(),
                    needle: "pub mod ring;".to_string(),
                },
            ],
        ),
        feature_task(
            "feature-02-bloom-dedup-filter",
            "rust",
            true,
            "Create src/dedup.rs diagnostic deduplicator and expose from src/lib.rs.",
            vec![("src/lib.rs", "// diagnostics\n")],
            (
                "src/dedup.rs",
                "pub fn dedup_key(file: &str, line: u32, code: &str) -> String { format!(\"{file}:{line}:{code}\") }\n",
            ),
            ("src/lib.rs", "// diagnostics", "pub mod dedup;"),
            vec![
                VerificationCheck::FileExists {
                    path: "src/dedup.rs".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/dedup.rs".to_string(),
                    needle: "dedup_key".to_string(),
                },
            ],
        ),
        feature_task(
            "feature-03-token-estimator",
            "python",
            true,
            "Add estimator.py and register estimate_tokens in __init__.py.",
            vec![("__init__.py", "# exports\n")],
            (
                "estimator.py",
                "def estimate_tokens(text: str) -> int:\n    return max(1, (len(text) + 3) // 4)\n",
            ),
            (
                "__init__.py",
                "# exports",
                "from .estimator import estimate_tokens",
            ),
            vec![
                VerificationCheck::FileExists {
                    path: "estimator.py".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "__init__.py".to_string(),
                    needle: "estimate_tokens".to_string(),
                },
            ],
        ),
        feature_task(
            "feature-04-git-ignore-matcher",
            "rust",
            true,
            "Add src/ignore_rules.rs default ignore patterns and wire into src/lib.rs.",
            vec![("src/lib.rs", "// search crate\n")],
            (
                "src/ignore_rules.rs",
                "pub const DEFAULT_IGNORES: &[&str] = &[\"target\", \"node_modules\", \".git\"];\n",
            ),
            ("src/lib.rs", "// search crate", "pub mod ignore_rules;"),
            vec![
                VerificationCheck::FileExists {
                    path: "src/ignore_rules.rs".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/ignore_rules.rs".to_string(),
                    needle: "DEFAULT_IGNORES".to_string(),
                },
            ],
        ),
        feature_task(
            "feature-05-pagerank-ranker",
            "rust",
            true,
            "Add src/pagerank.rs damping constant and export in src/lib.rs.",
            vec![("src/lib.rs", "// symbol graph\n")],
            ("src/pagerank.rs", "pub const DAMPING_FACTOR: f64 = 0.85;\n"),
            ("src/lib.rs", "// symbol graph", "pub mod pagerank;"),
            vec![
                VerificationCheck::FileExists {
                    path: "src/pagerank.rs".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/pagerank.rs".to_string(),
                    needle: "0.85".to_string(),
                },
            ],
        ),
        feature_task(
            "feature-06-acp-capabilities",
            "typescript",
            true,
            "Add src/acp.ts capabilities descriptor and export from src/index.ts.",
            vec![("src/index.ts", "// protocol\n")],
            (
                "src/acp.ts",
                "export const ACP_CAPS = { streaming: true, tools: 6 };\n",
            ),
            (
                "src/index.ts",
                "// protocol",
                "export { ACP_CAPS } from './acp';",
            ),
            vec![
                VerificationCheck::FileExists {
                    path: "src/acp.ts".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/index.ts".to_string(),
                    needle: "ACP_CAPS".to_string(),
                },
            ],
        ),
        feature_task(
            "feature-07-memory-retention-tag",
            "rust",
            true,
            "Add src/tags.rs memory retention tags and wire into src/lib.rs.",
            vec![("src/lib.rs", "// memory\n")],
            (
                "src/tags.rs",
                "pub enum MemoryKind { Retain, Learn, Recall }\n",
            ),
            ("src/lib.rs", "// memory", "pub mod tags;"),
            vec![
                VerificationCheck::FileExists {
                    path: "src/tags.rs".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/tags.rs".to_string(),
                    needle: "MemoryKind".to_string(),
                },
            ],
        ),
        feature_task(
            "feature-08-wasm-fuel-budget",
            "rust",
            true,
            "Add src/fuel.rs default WASM fuel limits and export in src/lib.rs.",
            vec![("src/lib.rs", "// plugin\n")],
            (
                "src/fuel.rs",
                "pub const DEFAULT_WASM_FUEL: u64 = 1_000_000;\n",
            ),
            ("src/lib.rs", "// plugin", "pub mod fuel;"),
            vec![
                VerificationCheck::FileExists {
                    path: "src/fuel.rs".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/fuel.rs".to_string(),
                    needle: "DEFAULT_WASM_FUEL".to_string(),
                },
            ],
        ),
        feature_task(
            "feature-09-ssh-control-opts",
            "rust",
            false,
            "Add src/ssh_opts.rs ControlPersist builder and wire into src/lib.rs.",
            vec![("src/lib.rs", "// remote\n")],
            (
                "src/ssh_opts.rs",
                "pub const CONTROL_PERSIST: &str = \"10m\";\n",
            ),
            ("src/lib.rs", "// remote", "pub mod ssh_opts;"),
            vec![
                VerificationCheck::FileExists {
                    path: "src/ssh_opts.rs".to_string(),
                },
                VerificationCheck::FileContains {
                    path: "src/ssh_opts.rs".to_string(),
                    needle: "CONTROL_PERSIST".to_string(),
                },
            ],
        ),
        // === Runtime Debugging (9 tasks: 7 core-30, 2 extended) ===
        debug_task(
            "debug-01-dap-null-frame",
            "rust",
            true,
            "Inspect stack frames via lazy DAP toolset and handle empty frame vector safely.",
            "src/stack.rs",
            "pub fn top_frame(frames: &[&str]) -> &str {\n    frames[0]\n}\n",
            "dap",
            "stackTrace",
            "frames[0]",
            "    frames.first().copied().unwrap_or(\"<empty>\")",
            "frames[0]",
        ),
        debug_task(
            "debug-02-deadlock-lock-order",
            "rust",
            true,
            "Fix lock inversion between mutex_a and mutex_b so locks always acquire A before B.",
            "src/locks.rs",
            "pub fn order() -> [&'static str; 2] {\n    [\"B\", \"A\"]\n}\n",
            "dap",
            "threads",
            "[\"B\", \"A\"]",
            "    [\"A\", \"B\"]",
            "[\"B\", \"A\"]",
        ),
        debug_task(
            "debug-03-sqlite-wal-busy-timeout",
            "rust",
            true,
            "Configure SQLite busy_timeout via docs/sqlite toolset inspection so concurrent writes do not fail.",
            "src/db.rs",
            "pub fn init_pragmas() -> &'static str {\n    \"PRAGMA journal_mode=DELETE;\"\n}\n",
            "docs",
            "sqlite_inspect",
            "journal_mode=DELETE",
            "    \"PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;\"",
            "journal_mode=DELETE",
        ),
        debug_task(
            "debug-04-sse-crlf-split",
            "rust",
            true,
            "Fix SSE event delimiter parsing to handle both \\r\\n\\r\\n and \\n\\n.",
            "src/sse.rs",
            "pub fn split_event(buf: &str) -> Option<(&str, &str)> {\n    buf.split_once(\"\\n\\n\")\n}\n",
            "kernel",
            "exec_cell",
            "buf.split_once(\"\\n\\n\")",
            "    buf.split_once(\"\\r\\n\\r\\n\").or_else(|| buf.split_once(\"\\n\\n\"))",
            "    buf.split_once(\"\\n\\n\")\n",
        ),
        debug_task(
            "debug-05-lsp-uri-windows-drive",
            "rust",
            true,
            "Normalize Windows drive letter backslash paths in file:// URI builder.",
            "src/uri.rs",
            "pub fn path_to_uri(p: &str) -> String {\n    format!(\"file://{p}\")\n}\n",
            "kernel",
            "exec_cell",
            "format!(\"file://{p}\")",
            "    format!(\"file:///{}\", p.replace('\\\\', \"/\").trim_start_matches('/'))",
            "format!(\"file://{p}\")",
        ),
        debug_task(
            "debug-06-browser-cdp-timeout",
            "typescript",
            true,
            "Increase CDP navigation waitUntil to networkidle2 to stop flaky DOM reads.",
            "src/scrape.ts",
            "export const NAV_OPTS = { waitUntil: 'domcontentloaded' };\n",
            "browser",
            "cdp_eval",
            "domcontentloaded",
            "export const NAV_OPTS = { waitUntil: 'networkidle2' };",
            "domcontentloaded",
        ),
        debug_task(
            "debug-07-worktree-detached-head",
            "rust",
            true,
            "Create named branch in git worktree add args instead of detaching HEAD.",
            "src/wt.rs",
            "pub fn add_args(path: &str) -> Vec<String> {\n    vec![\"worktree\".into(), \"add\".into(), \"--detach\".into(), path.into()]\n}\n",
            "kernel",
            "exec_cell",
            "\"--detach\"",
            "    vec![\"worktree\".into(), \"add\".into(), \"-b\".into(), \"omp-subagent\".into(), path.into()]",
            "--detach",
        ),
        debug_task(
            "debug-08-python-zero-div-eval",
            "python",
            false,
            "Inspect failing traceback with debugpy/dap and guard empty sample variance.",
            "stats.py",
            "def mean(xs: list[float]) -> float:\n    return sum(xs) / len(xs)\n",
            "dap",
            "evaluate",
            "sum(xs) / len(xs)",
            "    return 0.0 if not xs else sum(xs) / len(xs)",
            "    return sum(xs) / len(xs)",
        ),
        debug_task(
            "debug-09-ssh-batch-mode",
            "rust",
            false,
            "Enable BatchMode=yes on SSH ControlMaster commands so prompts never hang.",
            "src/ssh.rs",
            "pub fn ssh_flags() -> &'static [&'static str] {\n    &[\"-o\", \"ConnectTimeout=5\"]\n}\n",
            "ssh",
            "exec",
            "ConnectTimeout=5",
            "    &[\"-o\", \"BatchMode=yes\", \"-o\", \"ConnectTimeout=5\"]",
            "    &[\"-o\", \"ConnectTimeout=5\"]",
        ),
    ];

    match suite_name {
        "core-30" => all.into_iter().filter(|t| t.is_core_30).collect(),
        _ => all,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suite_counts_and_uniqueness() {
        let full = build_suite("full-36");
        let core = build_suite("core-30");
        assert_eq!(full.len(), 36);
        assert_eq!(core.len(), 30);

        let mut ids = std::collections::HashSet::new();
        for task in &full {
            assert!(ids.insert(task.id.clone()), "duplicate task id {}", task.id);
            assert!(!task.initial_files.is_empty());
            assert!(!task.checks.is_empty());
        }
    }
}
