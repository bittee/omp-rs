use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use tree_sitter::Node;

use crate::language::{SourceLanguage, normalize_rel_path, walk_workspace_files};

const MAX_COLLAPSED_ITEM_LEN: usize = 110;

/// Kind of extracted symbol definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Function,
    Method,
    Struct,
    Enum,
    Trait,
    Interface,
    Class,
    Impl,
    TypeAlias,
    Const,
    Module,
    Macro,
}

/// Extracted signature/declaration without its body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolDef {
    pub name: String,
    pub qualified_name: String,
    pub kind: SymbolKind,
    pub signature: String,
    pub start_line: usize,
    pub end_line: usize,
    pub depth: usize,
    pub is_exported: bool,
}

/// Raw AST extraction result for a single source file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractedFile {
    pub path: PathBuf,
    pub language: SourceLanguage,
    pub symbols: Vec<SymbolDef>,
    pub imports: Vec<String>,
    pub references: Vec<String>,
    pub has_tests: bool,
}

/// Ranked symbol entry included inside a `RankedFile`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankedSymbol {
    pub def: SymbolDef,
    pub score: f64,
}

/// File entry in the PageRank-sorted repository map.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RankedFile {
    pub path: PathBuf,
    pub language: SourceLanguage,
    pub rank: f64,
    pub symbols: Vec<RankedSymbol>,
    pub imports: Vec<String>,
    pub dependencies: Vec<PathBuf>,
    pub dependents: Vec<PathBuf>,
    pub has_tests: bool,
}

/// Directed weighted dependency edge between two workspace files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DependencyEdge {
    pub from: PathBuf,
    pub to: PathBuf,
    pub weight: f64,
    pub import_linked: bool,
    pub shared_symbols: usize,
}

/// Configuration for building a PageRank-scored `RepoMap`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoMapConfig {
    pub root: PathBuf,
    pub token_budget: usize,
    pub damping: f64,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub mentioned_files: Vec<PathBuf>,
    pub mentioned_symbols: Vec<String>,
    pub respect_gitignore: bool,
    pub globs: Vec<String>,
}

impl RepoMapConfig {
    /// Create a default configuration for `root` constrained to `token_budget` tokens.
    pub fn new(root: impl Into<PathBuf>, token_budget: usize) -> Self {
        Self {
            root: root.into(),
            token_budget,
            damping: 0.85,
            max_iterations: 50,
            tolerance: 1e-6,
            mentioned_files: Vec::new(),
            mentioned_symbols: Vec::new(),
            respect_gitignore: true,
            globs: Vec::new(),
        }
    }
}

/// Full dependency graph, `PageRank` scores, and budget-fitted skeleton text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoMap {
    pub files: Vec<RankedFile>,
    pub edges: Vec<DependencyEdge>,
    pub rendered: String,
    pub total_tokens_estimated: usize,
}

/// Heuristic token estimator (`~4` bytes per token, matching `omp-eval`).
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.len().div_ceil(4)
    }
}

impl RepoMap {
    /// Re-render the already-ranked repository map to fit any new `token_budget`.
    pub fn render_for_budget(&self, token_budget: usize) -> String {
        render_ranked_files(&self.files, token_budget)
    }
}

/// Parse a single source string and extract symbols, imports, and references.
pub fn extract_source_symbols(path: &Path, source: &str, lang: SourceLanguage) -> ExtractedFile {
    let mut symbols = Vec::new();
    let mut imports = Vec::new();
    let mut def_names = HashSet::new();
    let mut all_idents = BTreeSet::new();

    if let Some(tree) = lang.parse(source) {
        let root = tree.root_node();
        let bytes = source.as_bytes();
        match lang {
            SourceLanguage::Rust => {
                extract_rust_items(root, bytes, None, 0, &mut symbols, &mut imports);
            }
            SourceLanguage::Python => {
                extract_python_items(root, bytes, None, 0, &mut symbols, &mut imports);
            }
            SourceLanguage::TypeScript | SourceLanguage::Tsx => {
                extract_ts_items(root, bytes, None, 0, false, &mut symbols, &mut imports);
            }
        }
        for sym in &symbols {
            if sym.kind != SymbolKind::Impl {
                def_names.insert(sym.name.clone());
            }
        }
        collect_identifier_refs(root, bytes, &mut all_idents);
    }

    let references = all_idents
        .into_iter()
        .filter(|id| !is_noise_identifier(id) && !def_names.contains(id))
        .collect();

    let has_tests = SourceLanguage::is_test_path(path)
        || (lang == SourceLanguage::Rust
            && (source.contains("#[test]") || source.contains("#[cfg(test)]")));

    ExtractedFile {
        path: path.to_path_buf(),
        language: lang,
        symbols,
        imports,
        references,
        has_tests,
    }
}

/// Build the symbol/dependency graph, compute iterative `PageRank`, and render a compact skeleton.
pub fn build_repo_map(config: &RepoMapConfig) -> Result<RepoMap> {
    let discovered = walk_workspace_files(
        &config.root,
        &config.globs,
        config.respect_gitignore,
        false,
        Some(4 * 1024 * 1024),
    )?;

    let mut extracted = Vec::new();
    for (full_path, display_path) in discovered {
        let Some(lang) = SourceLanguage::from_path(&full_path) else {
            continue;
        };
        let Ok(content) = fs::read_to_string(&full_path) else {
            continue;
        };
        extracted.push(extract_source_symbols(&display_path, &content, lang));
    }

    Ok(rank_and_render(&extracted, config))
}

/// Build and rank a `RepoMap` directly from in-memory `(path, source)` pairs (ideal for tests/VFS).
pub fn build_repo_map_from_sources<'a, I>(sources: I, config: &RepoMapConfig) -> RepoMap
where
    I: IntoIterator<Item = (&'a Path, &'a str)>,
{
    let mut extracted = Vec::new();
    for (path, content) in sources {
        let Some(lang) = SourceLanguage::from_path(path) else {
            continue;
        };
        extracted.push(extract_source_symbols(path, content, lang));
    }
    extracted.sort_by_key(|a| normalize_rel_path(&a.path));
    rank_and_render(&extracted, config)
}

fn rank_and_render(extracted: &[ExtractedFile], config: &RepoMapConfig) -> RepoMap {
    let n = extracted.len();
    if n == 0 {
        return RepoMap {
            files: Vec::new(),
            edges: Vec::new(),
            rendered: String::new(),
            total_tokens_estimated: 0,
        };
    }

    let path_to_idx: HashMap<String, usize> = extracted
        .iter()
        .enumerate()
        .map(|(idx, f)| (normalize_rel_path(&f.path), idx))
        .collect();

    let mut definer_index: HashMap<String, Vec<usize>> = HashMap::new();
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    for (idx, file) in extracted.iter().enumerate() {
        let mut seen_in_file = HashSet::new();
        for sym in &file.symbols {
            if sym.kind != SymbolKind::Impl && seen_in_file.insert(sym.name.clone()) {
                definer_index.entry(sym.name.clone()).or_default().push(idx);
            }
        }
        for r in &file.references {
            *ref_counts.entry(r.clone()).or_insert(0) += 1;
        }
    }

    let (edges, incoming_map, outgoing_map) =
        build_dependency_graph(extracted, &path_to_idx, &definer_index);
    let personalization = build_personalization_vector(extracted, config);
    let ranks = compute_pagerank(
        n,
        &outgoing_map,
        &personalization,
        config.damping,
        config.max_iterations,
        config.tolerance,
    );

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        ranks[b].total_cmp(&ranks[a]).then_with(|| {
            normalize_rel_path(&extracted[a].path).cmp(&normalize_rel_path(&extracted[b].path))
        })
    });

    let files: Vec<RankedFile> = order
        .into_iter()
        .map(|idx| {
            build_ranked_file(
                &extracted[idx],
                extracted,
                ranks[idx],
                &ref_counts,
                &outgoing_map[idx],
                &incoming_map[idx],
            )
        })
        .collect();

    let rendered = render_ranked_files(&files, config.token_budget);
    let total_tokens_estimated = estimate_tokens(&rendered);

    RepoMap {
        files,
        edges,
        rendered,
        total_tokens_estimated,
    }
}

fn build_ranked_file(
    file: &ExtractedFile,
    extracted: &[ExtractedFile],
    file_rank: f64,
    ref_counts: &HashMap<String, usize>,
    outgoing: &BTreeMap<usize, f64>,
    incoming: &BTreeSet<usize>,
) -> RankedFile {
    let mut ranked_syms: Vec<RankedSymbol> = file
        .symbols
        .iter()
        .map(|sym| {
            let export_mult = if sym.is_exported { 1.5 } else { 1.0 };
            let refs = ref_counts.get(&sym.name).copied().unwrap_or(0).min(8);
            let score = file_rank * export_mult * (1.0 + 0.25 * (refs as f64));
            RankedSymbol {
                def: sym.clone(),
                score,
            }
        })
        .collect();

    // Keep hierarchical ordering when nested children exist, otherwise sort by score.
    let has_nested = ranked_syms.iter().any(|s| s.def.depth > 0);
    if !has_nested {
        ranked_syms.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.def.start_line.cmp(&b.def.start_line))
        });
    }

    let mut deps: Vec<PathBuf> = outgoing
        .keys()
        .map(|&dst| extracted[dst].path.clone())
        .collect();
    deps.sort_by_key(|a| normalize_rel_path(a));

    let mut dependents: Vec<PathBuf> = incoming
        .iter()
        .map(|&src| extracted[src].path.clone())
        .collect();
    dependents.sort_by_key(|a| normalize_rel_path(a));

    RankedFile {
        path: file.path.clone(),
        language: file.language,
        rank: file_rank,
        symbols: ranked_syms,
        imports: file.imports.clone(),
        dependencies: deps,
        dependents,
        has_tests: file.has_tests,
    }
}

type AdjacencyMaps = (
    Vec<DependencyEdge>,
    Vec<BTreeSet<usize>>,
    Vec<BTreeMap<usize, f64>>,
);

fn build_dependency_graph(
    extracted: &[ExtractedFile],
    path_to_idx: &HashMap<String, usize>,
    definer_index: &HashMap<String, Vec<usize>>,
) -> AdjacencyMaps {
    let n = extracted.len();
    let mut pair_weights: BTreeMap<(usize, usize), (f64, bool, usize)> = BTreeMap::new();

    for (src_idx, file) in extracted.iter().enumerate() {
        for imp in &file.imports {
            if let Some(dst_idx) = resolve_import(&file.path, file.language, imp, path_to_idx)
                && dst_idx != src_idx
            {
                let entry = pair_weights
                    .entry((src_idx, dst_idx))
                    .or_insert((0.0, false, 0));
                entry.0 += 3.0;
                entry.1 = true;
            }
        }

        for sym_ref in &file.references {
            let Some(definers) = definer_index.get(sym_ref) else {
                continue;
            };
            if definers.is_empty() || definers.len() > 8 {
                continue;
            }
            let weight_per_def = 1.0 / (definers.len() as f64);
            for &dst_idx in definers {
                if dst_idx != src_idx {
                    let entry = pair_weights
                        .entry((src_idx, dst_idx))
                        .or_insert((0.0, false, 0));
                    entry.0 += weight_per_def;
                    entry.2 += 1;
                }
            }
        }
    }

    let mut edges = Vec::with_capacity(pair_weights.len());
    let mut incoming = vec![BTreeSet::new(); n];
    let mut outgoing = vec![BTreeMap::new(); n];

    for ((src, dst), (weight, import_linked, shared_symbols)) in pair_weights {
        outgoing[src].insert(dst, weight);
        incoming[dst].insert(src);
        edges.push(DependencyEdge {
            from: extracted[src].path.clone(),
            to: extracted[dst].path.clone(),
            weight,
            import_linked,
            shared_symbols,
        });
    }

    (edges, incoming, outgoing)
}

fn build_personalization_vector(extracted: &[ExtractedFile], config: &RepoMapConfig) -> Vec<f64> {
    let mentioned_paths: HashSet<String> = config
        .mentioned_files
        .iter()
        .map(|p| normalize_rel_path(p))
        .collect();
    let mentioned_syms: HashSet<&str> = config
        .mentioned_symbols
        .iter()
        .map(String::as_str)
        .collect();

    let mut weights: Vec<f64> = extracted
        .iter()
        .map(|file| {
            let norm = normalize_rel_path(&file.path);
            let mut w = 1.0;
            if mentioned_paths.contains(&norm) {
                w += 8.0;
            }
            if !mentioned_syms.is_empty()
                && file
                    .symbols
                    .iter()
                    .any(|s| mentioned_syms.contains(s.name.as_str()))
            {
                w += 4.0;
            }
            w
        })
        .collect();

    let sum: f64 = weights.iter().sum();
    if sum > 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    }
    weights
}

fn compute_pagerank(
    n: usize,
    outgoing: &[BTreeMap<usize, f64>],
    personalization: &[f64],
    damping: f64,
    max_iterations: usize,
    tolerance: f64,
) -> Vec<f64> {
    let d = damping.clamp(0.01, 0.99);
    let out_totals: Vec<f64> = outgoing.iter().map(|m| m.values().sum()).collect();
    let mut ranks = personalization.to_vec();

    for _ in 0..max_iterations.max(1) {
        let mut next = vec![0.0_f64; n];
        let mut dangling_mass = 0.0_f64;

        for (u, &r_u) in ranks.iter().enumerate() {
            let total = out_totals[u];
            if total <= 0.0 {
                dangling_mass += r_u;
            } else {
                for (&v, &w) in &outgoing[u] {
                    next[v] += d * r_u * (w / total);
                }
            }
        }

        let mut l1_diff = 0.0_f64;
        for i in 0..n {
            next[i] += d * dangling_mass * personalization[i] + (1.0 - d) * personalization[i];
            l1_diff += (next[i] - ranks[i]).abs();
        }
        ranks = next;
        if l1_diff < tolerance {
            break;
        }
    }

    ranks
}

fn render_ranked_files(files: &[RankedFile], token_budget: usize) -> String {
    if token_budget == 0 || files.is_empty() {
        return String::new();
    }

    let mut out = String::new();

    for file in files {
        let header = format!("{}:", normalize_rel_path(&file.path));
        let sep_len = usize::from(!out.is_empty());
        let header_tokens =
            estimate_tokens(&out) + estimate_tokens_delta(out.len(), sep_len + header.len());

        if file.symbols.is_empty() {
            if header_tokens <= token_budget {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&header);
            }
            continue;
        }

        let mut section = String::new();
        section.push_str(&header);
        let mut added_any = false;

        for sym in &file.symbols {
            let indent = if sym.def.depth == 0 { "  " } else { "    " };
            let line = format!("\n{indent}{}", sym.def.signature);
            let candidate_len = out.len() + sep_len + section.len() + line.len();
            if candidate_len.div_ceil(4) <= token_budget {
                section.push_str(&line);
                added_any = true;
            } else {
                break;
            }
        }

        if added_any {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&section);
        } else if out.is_empty() && header.len().div_ceil(4) <= token_budget {
            out.push_str(&header);
        }
    }

    out
}

const fn estimate_tokens_delta(current_len: usize, delta: usize) -> usize {
    let total = current_len + delta;
    if total == 0 { 0 } else { total.div_ceil(4) }
}

// === Language-specific AST extractors ===

fn slice_collapsed(bytes: &[u8], start: usize, end: usize) -> String {
    let raw = String::from_utf8_lossy(&bytes[start..end]);
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compact_brace_item(bytes: &[u8], node: Node<'_>, body: Option<Node<'_>>) -> String {
    let full = slice_collapsed(bytes, node.start_byte(), node.end_byte());
    if full.len() <= MAX_COLLAPSED_ITEM_LEN {
        return full;
    }
    if let Some(b) = body {
        let header = slice_collapsed(bytes, node.start_byte(), b.start_byte());
        format!("{header} {{ ... }}")
    } else {
        full
    }
}

fn extract_rust_items(
    parent: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    symbols: &mut Vec<SymbolDef>,
    imports: &mut Vec<String>,
) {
    let mut cursor = parent.walk();
    for node in parent.named_children(&mut cursor) {
        match node.kind() {
            "function_item" | "function_signature_item" => {
                extract_rust_fn_item(node, bytes, parent_name, depth, symbols);
            }
            "struct_item" | "enum_item" | "type_item" | "const_item" | "static_item"
            | "macro_definition" => {
                extract_rust_simple_item(node, bytes, parent_name, depth, symbols);
            }
            "trait_item" | "impl_item" | "mod_item" => {
                extract_rust_container_item(node, bytes, parent_name, depth, symbols, imports);
            }
            "use_declaration" => {
                if let Some(arg) = node.child_by_field_name("argument") {
                    expand_rust_use_tree(arg, bytes, "", imports);
                }
            }
            _ => {}
        }
    }
}

fn extract_rust_fn_item(
    node: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    symbols: &mut Vec<SymbolDef>,
) {
    let Some(name_node) = node.child_by_field_name("name") else {
        return;
    };
    let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
    let body = node.child_by_field_name("body");
    let sig_end = body.map_or_else(|| node.end_byte(), |b| b.start_byte());
    let signature = slice_collapsed(bytes, node.start_byte(), sig_end)
        .trim_end_matches(';')
        .trim()
        .to_string();
    let is_exported = has_pub_visibility(node, bytes);
    symbols.push(SymbolDef {
        qualified_name: qualify(parent_name, &name),
        name,
        kind: if depth > 0 {
            SymbolKind::Method
        } else {
            SymbolKind::Function
        },
        signature,
        start_line: node.start_position().row + 1,
        end_line: node.end_position().row + 1,
        depth,
        is_exported,
    });
}

fn extract_rust_simple_item(
    node: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    symbols: &mut Vec<SymbolDef>,
) {
    let Some(name_node) = node.child_by_field_name("name") else {
        return;
    };
    let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
    let (kind, signature, is_exported) = match node.kind() {
        "struct_item" => (
            SymbolKind::Struct,
            compact_brace_item(bytes, node, node.child_by_field_name("body")),
            has_pub_visibility(node, bytes),
        ),
        "enum_item" => (
            SymbolKind::Enum,
            compact_brace_item(bytes, node, node.child_by_field_name("body")),
            has_pub_visibility(node, bytes),
        ),
        "macro_definition" => (SymbolKind::Macro, format!("macro_rules! {name}"), true),
        other => {
            let full = slice_collapsed(bytes, node.start_byte(), node.end_byte());
            if full.len() > MAX_COLLAPSED_ITEM_LEN {
                return;
            }
            let kind = if other == "type_item" {
                SymbolKind::TypeAlias
            } else {
                SymbolKind::Const
            };
            (kind, full, has_pub_visibility(node, bytes))
        }
    };
    symbols.push(SymbolDef {
        qualified_name: qualify(parent_name, &name),
        name,
        kind,
        signature,
        start_line: node.start_position().row + 1,
        end_line: node.end_position().row + 1,
        depth,
        is_exported,
    });
}

fn extract_rust_container_item(
    node: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    symbols: &mut Vec<SymbolDef>,
    imports: &mut Vec<String>,
) {
    match node.kind() {
        "trait_item" => {
            let Some(name_node) = node.child_by_field_name("name") else {
                return;
            };
            let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
            let body = node.child_by_field_name("body");
            let sig_end = body.map_or_else(|| node.end_byte(), |b| b.start_byte());
            let signature = slice_collapsed(bytes, node.start_byte(), sig_end);
            let qualified_name = qualify(parent_name, &name);
            symbols.push(SymbolDef {
                name,
                qualified_name: qualified_name.clone(),
                kind: SymbolKind::Trait,
                signature,
                start_line: node.start_position().row + 1,
                end_line: node.end_position().row + 1,
                depth,
                is_exported: has_pub_visibility(node, bytes),
            });
            if let Some(decl_list) = body {
                extract_rust_items(
                    decl_list,
                    bytes,
                    Some(&qualified_name),
                    depth + 1,
                    symbols,
                    imports,
                );
            }
        }
        "impl_item" => {
            let Some(type_node) = node.child_by_field_name("type") else {
                return;
            };
            let type_name = slice_collapsed(bytes, type_node.start_byte(), type_node.end_byte());
            let body = node.child_by_field_name("body");
            let sig_end = body.map_or_else(|| node.end_byte(), |b| b.start_byte());
            let signature = slice_collapsed(bytes, node.start_byte(), sig_end);
            symbols.push(SymbolDef {
                name: type_name.clone(),
                qualified_name: type_name.clone(),
                kind: SymbolKind::Impl,
                signature,
                start_line: node.start_position().row + 1,
                end_line: node.end_position().row + 1,
                depth,
                is_exported: false,
            });
            if let Some(decl_list) = body {
                extract_rust_items(
                    decl_list,
                    bytes,
                    Some(&type_name),
                    depth + 1,
                    symbols,
                    imports,
                );
            }
        }
        "mod_item" => {
            extract_rust_mod_item(node, bytes, parent_name, depth, symbols, imports);
        }
        _ => {}
    }
}

fn extract_rust_mod_item(
    node: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    symbols: &mut Vec<SymbolDef>,
    imports: &mut Vec<String>,
) {
    let Some(name_node) = node.child_by_field_name("name") else {
        return;
    };
    let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
    let is_exported = has_pub_visibility(node, bytes);
    if let Some(decl_list) = node.child_by_field_name("body") {
        let sig = slice_collapsed(bytes, node.start_byte(), decl_list.start_byte());
        let qualified_name = qualify(parent_name, &name);
        symbols.push(SymbolDef {
            name,
            qualified_name: qualified_name.clone(),
            kind: SymbolKind::Module,
            signature: sig,
            start_line: node.start_position().row + 1,
            end_line: node.end_position().row + 1,
            depth,
            is_exported,
        });
        extract_rust_items(
            decl_list,
            bytes,
            Some(&qualified_name),
            depth + 1,
            symbols,
            imports,
        );
    } else {
        imports.push(format!("mod::{name}"));
        if is_exported {
            symbols.push(SymbolDef {
                qualified_name: qualify(parent_name, &name),
                name: name.clone(),
                kind: SymbolKind::Module,
                signature: format!("pub mod {name}"),
                start_line: node.start_position().row + 1,
                end_line: node.end_position().row + 1,
                depth,
                is_exported: true,
            });
        }
    }
}

fn expand_rust_use_tree(node: Node<'_>, bytes: &[u8], prefix: &str, imports: &mut Vec<String>) {
    match node.kind() {
        "scoped_use_list" => {
            let sub_prefix = node
                .child_by_field_name("path")
                .map_or_else(String::new, |p| {
                    slice_collapsed(bytes, p.start_byte(), p.end_byte())
                });
            let full_prefix = join_rust_path(prefix, &sub_prefix);
            if let Some(list) = node.child_by_field_name("list") {
                let mut cursor = list.walk();
                for child in list.named_children(&mut cursor) {
                    expand_rust_use_tree(child, bytes, &full_prefix, imports);
                }
            }
        }
        "use_list" => {
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                expand_rust_use_tree(child, bytes, prefix, imports);
            }
        }
        "use_as_clause" => {
            if let Some(path_node) = node.child_by_field_name("path") {
                let item = slice_collapsed(bytes, path_node.start_byte(), path_node.end_byte());
                imports.push(join_rust_path(prefix, &item));
            }
        }
        _ => {
            let item = slice_collapsed(bytes, node.start_byte(), node.end_byte());
            if !item.is_empty() {
                imports.push(join_rust_path(prefix, &item));
            }
        }
    }
}

fn join_rust_path(prefix: &str, item: &str) -> String {
    if prefix.is_empty() {
        item.to_string()
    } else if item == "self" {
        prefix.to_string()
    } else {
        format!("{prefix}::{item}")
    }
}

fn has_pub_visibility(node: Node<'_>, bytes: &[u8]) -> bool {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "visibility_modifier" {
            let vis = slice_collapsed(bytes, child.start_byte(), child.end_byte());
            return vis.starts_with("pub");
        }
    }
    false
}

fn extract_python_items(
    parent: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    symbols: &mut Vec<SymbolDef>,
    imports: &mut Vec<String>,
) {
    let mut cursor = parent.walk();
    for node in parent.named_children(&mut cursor) {
        let actual = if node.kind() == "decorated_definition" {
            let Some(inner) = node.child_by_field_name("definition") else {
                continue;
            };
            inner
        } else {
            node
        };

        match actual.kind() {
            "function_definition" => {
                let Some(name_node) = actual.child_by_field_name("name") else {
                    continue;
                };
                let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
                let body = actual.child_by_field_name("body");
                let sig_end = body.map_or_else(|| actual.end_byte(), |b| b.start_byte());
                let signature = slice_collapsed(bytes, actual.start_byte(), sig_end)
                    .trim_end_matches(':')
                    .trim()
                    .to_string();
                symbols.push(SymbolDef {
                    qualified_name: qualify(parent_name, &name),
                    is_exported: !name.starts_with('_'),
                    name,
                    kind: if depth > 0 {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    },
                    signature,
                    start_line: actual.start_position().row + 1,
                    end_line: actual.end_position().row + 1,
                    depth,
                });
            }
            "class_definition" => {
                let Some(name_node) = actual.child_by_field_name("name") else {
                    continue;
                };
                let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
                let body = actual.child_by_field_name("body");
                let sig_end = body.map_or_else(|| actual.end_byte(), |b| b.start_byte());
                let signature = slice_collapsed(bytes, actual.start_byte(), sig_end)
                    .trim_end_matches(':')
                    .trim()
                    .to_string();
                let qualified_name = qualify(parent_name, &name);
                symbols.push(SymbolDef {
                    name: name.clone(),
                    qualified_name: qualified_name.clone(),
                    kind: SymbolKind::Class,
                    signature,
                    start_line: actual.start_position().row + 1,
                    end_line: actual.end_position().row + 1,
                    depth,
                    is_exported: !name.starts_with('_'),
                });
                if let Some(block) = body {
                    extract_python_items(
                        block,
                        bytes,
                        Some(&qualified_name),
                        depth + 1,
                        symbols,
                        imports,
                    );
                }
            }
            "import_statement" => {
                let mut c = actual.walk();
                for child in actual.children_by_field_name("name", &mut c) {
                    let mod_name = if child.kind() == "aliased_import" {
                        child
                            .child_by_field_name("name")
                            .map_or_else(String::new, |n| {
                                slice_collapsed(bytes, n.start_byte(), n.end_byte())
                            })
                    } else {
                        slice_collapsed(bytes, child.start_byte(), child.end_byte())
                    };
                    if !mod_name.is_empty() {
                        imports.push(mod_name);
                    }
                }
            }
            "import_from_statement" => {
                if let Some(mod_node) = actual.child_by_field_name("module_name") {
                    let mod_name =
                        slice_collapsed(bytes, mod_node.start_byte(), mod_node.end_byte())
                            .replace(' ', "");
                    if !mod_name.is_empty() {
                        imports.push(mod_name);
                    }
                }
            }
            _ => {}
        }
    }
}

fn extract_ts_items(
    parent: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    exported_ctx: bool,
    symbols: &mut Vec<SymbolDef>,
    imports: &mut Vec<String>,
) {
    let mut cursor = parent.walk();
    for node in parent.named_children(&mut cursor) {
        match node.kind() {
            "export_statement" => {
                if let Some(src) = node.child_by_field_name("source") {
                    let raw = slice_collapsed(bytes, src.start_byte(), src.end_byte());
                    imports.push(raw.trim_matches(&['\'', '"'][..]).to_string());
                }
                if let Some(decl) = node.child_by_field_name("declaration") {
                    extract_ts_single_node(decl, bytes, parent_name, depth, true, symbols, imports);
                }
            }
            "import_statement" => {
                if let Some(src) = node.child_by_field_name("source") {
                    let raw = slice_collapsed(bytes, src.start_byte(), src.end_byte());
                    imports.push(raw.trim_matches(&['\'', '"'][..]).to_string());
                }
            }
            _ => {
                extract_ts_single_node(
                    node,
                    bytes,
                    parent_name,
                    depth,
                    exported_ctx,
                    symbols,
                    imports,
                );
            }
        }
    }
}

fn extract_ts_single_node(
    node: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    is_exported: bool,
    symbols: &mut Vec<SymbolDef>,
    imports: &mut Vec<String>,
) {
    let prefix = if is_exported { "export " } else { "" };
    match node.kind() {
        "function_declaration" | "generator_function_declaration" | "function_signature" => {
            extract_ts_callable(
                node,
                bytes,
                parent_name,
                depth,
                SymbolKind::Function,
                is_exported,
                symbols,
            );
        }
        "method_definition" | "abstract_method_signature" | "method_signature" => {
            extract_ts_callable(
                node,
                bytes,
                parent_name,
                depth,
                SymbolKind::Method,
                false,
                symbols,
            );
        }
        "class_declaration" | "abstract_class_declaration" => {
            let Some(name_node) = node.child_by_field_name("name") else {
                return;
            };
            let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
            let body = node.child_by_field_name("body");
            let sig_end = body.map_or_else(|| node.end_byte(), |b| b.start_byte());
            let sig = slice_collapsed(bytes, node.start_byte(), sig_end);
            let qualified_name = qualify(parent_name, &name);
            symbols.push(SymbolDef {
                name: name.clone(),
                qualified_name: qualified_name.clone(),
                kind: SymbolKind::Class,
                signature: format!("{prefix}{sig}"),
                start_line: node.start_position().row + 1,
                end_line: node.end_position().row + 1,
                depth,
                is_exported,
            });
            if let Some(class_body) = body {
                extract_ts_items(
                    class_body,
                    bytes,
                    Some(&qualified_name),
                    depth + 1,
                    false,
                    symbols,
                    imports,
                );
            }
        }
        "interface_declaration" | "type_alias_declaration" | "enum_declaration" => {
            let Some(name_node) = node.child_by_field_name("name") else {
                return;
            };
            let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
            let body = node.child_by_field_name("body");
            let compact = compact_brace_item(bytes, node, body);
            let kind = match node.kind() {
                "interface_declaration" => SymbolKind::Interface,
                "type_alias_declaration" => SymbolKind::TypeAlias,
                _ => SymbolKind::Enum,
            };
            symbols.push(SymbolDef {
                qualified_name: qualify(parent_name, &name),
                name,
                kind,
                signature: format!("{prefix}{compact}"),
                start_line: node.start_position().row + 1,
                end_line: node.end_position().row + 1,
                depth,
                is_exported,
            });
        }
        "lexical_declaration" => {
            extract_ts_lexical_decl(node, bytes, parent_name, depth, is_exported, symbols);
        }
        _ => {}
    }
}

fn extract_ts_callable(
    node: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    kind: SymbolKind,
    is_exported: bool,
    symbols: &mut Vec<SymbolDef>,
) {
    let Some(name_node) = node.child_by_field_name("name") else {
        return;
    };
    let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
    let body = node.child_by_field_name("body");
    let sig_end = body.map_or_else(|| node.end_byte(), |b| b.start_byte());
    let sig = slice_collapsed(bytes, node.start_byte(), sig_end)
        .trim_end_matches(';')
        .trim()
        .to_string();
    let signature = if is_exported {
        format!("export {sig}")
    } else {
        sig
    };
    symbols.push(SymbolDef {
        qualified_name: qualify(parent_name, &name),
        name,
        kind,
        signature,
        start_line: node.start_position().row + 1,
        end_line: node.end_position().row + 1,
        depth,
        is_exported,
    });
}

fn extract_ts_lexical_decl(
    node: Node<'_>,
    bytes: &[u8],
    parent_name: Option<&str>,
    depth: usize,
    is_exported: bool,
    symbols: &mut Vec<SymbolDef>,
) {
    let prefix = if is_exported { "export " } else { "" };
    let mut c = node.walk();
    for decl in node.named_children(&mut c) {
        if decl.kind() != "variable_declarator" {
            continue;
        }
        let Some(name_node) = decl.child_by_field_name("name") else {
            continue;
        };
        let Some(value_node) = decl.child_by_field_name("value") else {
            continue;
        };
        if !matches!(value_node.kind(), "arrow_function" | "function_expression") {
            continue;
        }
        let name = slice_collapsed(bytes, name_node.start_byte(), name_node.end_byte());
        let body = value_node.child_by_field_name("body");
        let sig_end = match body {
            Some(b) if b.kind() == "statement_block" => b.start_byte(),
            _ => node.end_byte(),
        };
        let sig = slice_collapsed(bytes, node.start_byte(), sig_end)
            .trim_end_matches(';')
            .trim()
            .to_string();
        symbols.push(SymbolDef {
            qualified_name: qualify(parent_name, &name),
            name,
            kind: SymbolKind::Function,
            signature: format!("{prefix}{sig}"),
            start_line: node.start_position().row + 1,
            end_line: node.end_position().row + 1,
            depth,
            is_exported,
        });
    }
}

fn collect_identifier_refs(root: Node<'_>, bytes: &[u8], out: &mut BTreeSet<String>) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if matches!(
            node.kind(),
            "identifier" | "type_identifier" | "field_identifier" | "property_identifier"
        ) && let Ok(text) = node.utf8_text(bytes)
            && text.len() >= 2
        {
            out.insert(text.to_string());
        }
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            stack.push(child);
        }
    }
}

fn qualify(parent: Option<&str>, name: &str) -> String {
    match parent {
        Some(p) => format!("{p}::{name}"),
        None => name.to_string(),
    }
}

fn is_noise_identifier(id: &str) -> bool {
    matches!(
        id,
        "self"
            | "Self"
            | "crate"
            | "super"
            | "Some"
            | "None"
            | "Ok"
            | "Err"
            | "Option"
            | "Result"
            | "String"
            | "Vec"
            | "Box"
            | "Arc"
            | "Rc"
            | "Path"
            | "PathBuf"
            | "HashMap"
            | "HashSet"
            | "BTreeMap"
            | "BTreeSet"
            | "bool"
            | "str"
            | "usize"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "f32"
            | "f64"
            | "new"
            | "default"
            | "clone"
            | "from"
            | "into"
            | "len"
            | "is_empty"
            | "to_string"
            | "unwrap"
            | "expect"
            | "int"
            | "float"
            | "dict"
            | "list"
            | "set"
            | "tuple"
            | "any"
            | "number"
            | "string"
            | "boolean"
            | "void"
            | "never"
            | "unknown"
            | "Promise"
            | "Record"
            | "Array"
            | "Error"
            | "__init__"
            | "constructor"
            | "undefined"
            | "null"
            | "true"
            | "false"
    )
}

fn resolve_import(
    from_path: &Path,
    lang: SourceLanguage,
    imp: &str,
    path_to_idx: &HashMap<String, usize>,
) -> Option<usize> {
    match lang {
        SourceLanguage::Rust => resolve_rust_import(from_path, imp, path_to_idx),
        SourceLanguage::Python => resolve_python_import(from_path, imp, path_to_idx),
        SourceLanguage::TypeScript | SourceLanguage::Tsx => {
            resolve_ts_import(from_path, imp, path_to_idx)
        }
    }
}

fn resolve_rust_import(
    from_path: &Path,
    imp: &str,
    path_to_idx: &HashMap<String, usize>,
) -> Option<usize> {
    if let Some(mod_name) = imp.strip_prefix("mod::") {
        let parent = from_path.parent().unwrap_or_else(|| Path::new(""));
        let stem = from_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let mut bases = vec![parent.to_path_buf()];
        if stem != "lib" && stem != "main" && stem != "mod" && !stem.is_empty() {
            bases.push(parent.join(stem));
        }
        for base in bases {
            for cand in [
                base.join(format!("{mod_name}.rs")),
                base.join(mod_name).join("mod.rs"),
            ] {
                if let Some(&idx) = path_to_idx.get(&normalize_rel_path(&cand)) {
                    return Some(idx);
                }
            }
        }
        return None;
    }

    let segments: Vec<&str> = imp.split("::").filter(|s| !s.is_empty()).collect();
    if segments.is_empty() {
        return None;
    }

    let (base_dir, rel_segs): (PathBuf, &[&str]) = match segments[0] {
        "crate" => (find_rust_src_root(from_path), &segments[1..]),
        "self" => (
            from_path
                .parent()
                .unwrap_or_else(|| Path::new(""))
                .to_path_buf(),
            &segments[1..],
        ),
        "super" => {
            let mut dir = from_path
                .parent()
                .unwrap_or_else(|| Path::new(""))
                .to_path_buf();
            let mut idx = 0;
            while idx < segments.len() && segments[idx] == "super" {
                dir = dir.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
                idx += 1;
            }
            (dir, &segments[idx..])
        }
        first => {
            let kebab = first.replace('_', "-");
            let ws_root = PathBuf::from("crates").join(&kebab).join("src");
            if path_to_idx
                .keys()
                .any(|k| k.starts_with(&format!("crates/{kebab}/src/")))
            {
                (ws_root, &segments[1..])
            } else {
                (find_rust_src_root(from_path), &segments[..])
            }
        }
    };

    for prefix_len in (1..=rel_segs.len()).rev() {
        let mut dir = base_dir.clone();
        for seg in &rel_segs[..prefix_len - 1] {
            dir.push(seg);
        }
        let last = rel_segs[prefix_len - 1];
        for cand in [
            dir.join(format!("{last}.rs")),
            dir.join(last).join("mod.rs"),
        ] {
            if let Some(&idx) = path_to_idx.get(&normalize_rel_path(&cand)) {
                return Some(idx);
            }
        }
    }

    None
}

fn find_rust_src_root(from_path: &Path) -> PathBuf {
    for ancestor in from_path.ancestors() {
        if ancestor.file_name().and_then(|n| n.to_str()) == Some("src") {
            return ancestor.to_path_buf();
        }
    }
    PathBuf::new()
}

fn resolve_python_import(
    from_path: &Path,
    imp: &str,
    path_to_idx: &HashMap<String, usize>,
) -> Option<usize> {
    let leading_dots = imp.chars().take_while(|&c| c == '.').count();
    let rest = &imp[leading_dots..];
    let parts: Vec<&str> = rest.split('.').filter(|s| !s.is_empty()).collect();

    let mut base = if leading_dots > 0 {
        let mut dir = from_path
            .parent()
            .unwrap_or_else(|| Path::new(""))
            .to_path_buf();
        for _ in 1..leading_dots {
            dir = dir.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
        }
        dir
    } else {
        PathBuf::new()
    };

    if parts.is_empty() {
        let cand = base.join("__init__.py");
        return path_to_idx.get(&normalize_rel_path(&cand)).copied();
    }

    for p in &parts[..parts.len() - 1] {
        base.push(p);
    }
    let last = parts[parts.len() - 1];
    let candidates = [
        base.join(format!("{last}.py")),
        base.join(last).join("__init__.py"),
        PathBuf::from("src").join(&base).join(format!("{last}.py")),
    ];
    for cand in candidates {
        if let Some(&idx) = path_to_idx.get(&normalize_rel_path(&cand)) {
            return Some(idx);
        }
    }
    None
}

fn resolve_ts_import(
    from_path: &Path,
    imp: &str,
    path_to_idx: &HashMap<String, usize>,
) -> Option<usize> {
    let rel_target = if imp.starts_with("./") || imp.starts_with("../") {
        let parent = from_path.parent().unwrap_or_else(|| Path::new(""));
        normalize_join(parent, imp)
    } else if let Some(stripped) = imp.strip_prefix("@/") {
        PathBuf::from("src").join(stripped)
    } else {
        PathBuf::from(imp)
    };

    let base_str = normalize_rel_path(&rel_target);
    let extensions = [
        ".ts",
        ".tsx",
        ".mts",
        ".js",
        ".jsx",
        "/index.ts",
        "/index.tsx",
    ];
    if let Some(&idx) = path_to_idx.get(&base_str) {
        return Some(idx);
    }
    for ext in extensions {
        let cand = format!("{base_str}{ext}");
        if let Some(&idx) = path_to_idx.get(&cand) {
            return Some(idx);
        }
    }
    None
}

fn normalize_join(base: &Path, rel: &str) -> PathBuf {
    let mut stack: Vec<String> = normalize_rel_path(base)
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .map(str::to_string)
        .collect();
    for seg in rel.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                stack.pop();
            }
            other => stack.push(other.to_string()),
        }
    }
    stack.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pagerank_ranks_central_imported_core_highest_and_fits_budget() {
        let sources = vec![
            (
                Path::new("src/core.rs"),
                "pub struct Engine {\n    pub id: u64,\n}\npub fn boot_engine() -> Engine {\n    let x = 1;\n    let y = x + 2;\n    Engine { id: y }\n}\n",
            ),
            (
                Path::new("src/api.rs"),
                "use crate::core::{Engine, boot_engine};\npub fn handle() -> Engine {\n    boot_engine()\n}\n",
            ),
            (
                Path::new("src/cli.rs"),
                "use crate::core::Engine;\nuse crate::api::handle;\npub fn main_entry() {\n    let _ = handle();\n}\n",
            ),
            (
                Path::new("src/worker.rs"),
                "use crate::core::Engine;\npub fn tick(_e: &Engine) {}\n",
            ),
            (
                Path::new("src/unused.rs"),
                "pub fn orphan_helper() -> i32 {\n    42\n}\n",
            ),
        ];

        let cfg = RepoMapConfig::new(".", 80);
        let map = build_repo_map_from_sources(sources, &cfg);

        assert_eq!(map.files.len(), 5);
        assert_eq!(normalize_rel_path(&map.files[0].path), "src/core.rs");
        assert_eq!(normalize_rel_path(&map.files[1].path), "src/api.rs");
        let unused_rank = map
            .files
            .iter()
            .find(|f| normalize_rel_path(&f.path) == "src/unused.rs")
            .unwrap()
            .rank;
        assert!(map.files[0].rank > map.files[1].rank);
        assert!(map.files[1].rank > unused_rank);

        // Skeleton strips function bodies and fits strictly inside budget.
        assert!(map.rendered.contains("pub fn boot_engine() -> Engine"));
        assert!(!map.rendered.contains("let y = x + 2"));
        assert!(estimate_tokens(&map.rendered) <= 80);
        assert!(map.render_for_budget(0).is_empty());
        assert!(estimate_tokens(&map.render_for_budget(25)) <= 25);

        // Personalized PageRank boosts mentioned leaf file to top when focused.
        let mut focused_cfg = RepoMapConfig::new(".", 200);
        focused_cfg.mentioned_files = vec![PathBuf::from("src/unused.rs")];
        let focused_map = build_repo_map_from_sources(
            vec![
                (Path::new("src/core.rs"), "pub fn core_fn() {}\n"),
                (Path::new("src/unused.rs"), "pub fn orphan_helper() {}\n"),
            ],
            &focused_cfg,
        );
        assert_eq!(
            normalize_rel_path(&focused_map.files[0].path),
            "src/unused.rs"
        );
    }

    #[test]
    fn extracts_python_and_typescript_signatures_and_imports() {
        let sources = vec![
            (
                Path::new("pkg/models.py"),
                "class User:\n    def __init__(self, name: str) -> None:\n        self.name = name\n\nasync def load_user(uid: int) -> User:\n    return User(str(uid))\n",
            ),
            (
                Path::new("pkg/service.py"),
                "from .models import User, load_user\n\ndef greet(u: User) -> str:\n    return u.name\n",
            ),
            (
                Path::new("web/types.ts"),
                "export interface ApiResponse { ok: boolean; }\nexport type Handler = (req: string) => ApiResponse;\n",
            ),
            (
                Path::new("web/client.ts"),
                "import { ApiResponse } from './types';\nexport const callApi = async (url: string): Promise<ApiResponse> => {\n  return { ok: true };\n};\n",
            ),
        ];

        let cfg = RepoMapConfig::new(".", 500);
        let map = build_repo_map_from_sources(sources, &cfg);

        assert!(map.rendered.contains("class User"));
        assert!(
            map.rendered
                .contains("async def load_user(uid: int) -> User")
        );
        assert!(!map.rendered.contains("return User(str(uid))"));
        assert!(map.rendered.contains("export interface ApiResponse"));
        assert!(
            map.rendered
                .contains("export const callApi = async (url: string): Promise<ApiResponse> =>")
        );
        assert!(!map.rendered.contains("return { ok: true }"));

        assert!(
            map.edges
                .iter()
                .any(|e| normalize_rel_path(&e.from) == "pkg/service.py"
                    && normalize_rel_path(&e.to) == "pkg/models.py"
                    && e.import_linked)
        );
        assert!(
            map.edges
                .iter()
                .any(|e| normalize_rel_path(&e.from) == "web/client.ts"
                    && normalize_rel_path(&e.to) == "web/types.ts"
                    && e.import_linked)
        );
    }
}
