pub mod folding;
pub mod grep;
mod language;
pub mod repo_map;

use std::path::Path;

use anyhow::Result;
use grep_matcher::Matcher;
use grep_regex::RegexMatcherBuilder;
use rayon::prelude::*;

pub use folding::{
    FoldedFile, ImpactAnalysis, LineRange, fold_file_to_signatures, fold_path_to_signatures,
    impacted_files, impacted_files_in_dir,
};
pub use grep::{
    CaseSensitivity, GrepHit, GrepReport, PatternKind, SearchOptions, glob_files, grep_compact,
    grep_search, search_file_mmap,
};
pub use language::SourceLanguage;
pub use repo_map::{
    DependencyEdge, ExtractedFile, RankedFile, RankedSymbol, RepoMap, RepoMapConfig, SymbolDef,
    SymbolKind, build_repo_map, build_repo_map_from_sources, estimate_tokens,
    extract_source_symbols,
};

/// Search AST symbol definitions and signatures across Rust, Python, and TypeScript files
/// matching `pattern` (regex) and return compact `path:line:hash3|signature` hits.
pub fn search_ast_symbols(
    root: &Path,
    pattern: &str,
    max_results: Option<usize>,
) -> Result<Vec<GrepHit>> {
    if max_results == Some(0) {
        return Ok(Vec::new());
    }

    let matcher = RegexMatcherBuilder::new().case_smart(true).build(pattern)?;
    let files = language::walk_workspace_files(root, &[], true, false, Some(4 * 1024 * 1024))?;

    let per_file: Vec<Vec<GrepHit>> = files
        .par_iter()
        .filter_map(|(full, disp)| {
            let lang = SourceLanguage::from_path(full)?;
            let src = std::fs::read_to_string(full).ok()?;
            let extracted = extract_source_symbols(disp, &src, lang);
            let lines: Vec<&str> = src.lines().collect();
            let mut hits = Vec::new();
            for sym in extracted.symbols {
                if matcher.is_match(sym.signature.as_bytes()).unwrap_or(false)
                    || matcher.is_match(sym.name.as_bytes()).unwrap_or(false)
                {
                    let line_text = lines
                        .get(sym.start_line.saturating_sub(1))
                        .copied()
                        .unwrap_or(&sym.signature)
                        .trim_end_matches('\r')
                        .to_string();
                    let hash3 = omp_core::tool::line_hash3(&line_text);
                    hits.push(GrepHit {
                        path: disp.clone(),
                        line_number: sym.start_line,
                        hash3,
                        text: line_text,
                        used_mmap: false,
                    });
                }
            }
            Some(hits)
        })
        .collect();

    let mut out: Vec<GrepHit> = per_file.into_iter().flatten().collect();
    if let Some(limit) = max_results {
        out.truncate(limit);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use tempfile::TempDir;

    use super::*;

    #[test]
    fn end_to_end_ast_search_repo_map_fold_and_impact_on_disk() {
        let dir = TempDir::new().unwrap();
        let root = dir.path();
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("tests")).unwrap();
        fs::write(
            root.join("src/engine.rs"),
            "pub struct Engine;\npub fn boot_engine() -> Engine {\n    let step1 = 1;\n    let step2 = step1 + 1;\n    let _ = step2;\n    Engine\n}\n",
        )
        .unwrap();
        fs::write(
            root.join("tests/engine_test.rs"),
            "use crate::engine::boot_engine;\n#[test]\nfn it_boots() { let _ = boot_engine(); }\n",
        )
        .unwrap();

        let hits = search_ast_symbols(root, "boot_engine", Some(10)).unwrap();
        assert!(!hits.is_empty());
        assert!(hits[0].format_compact().contains("boot_engine"));

        let map = build_repo_map(&RepoMapConfig::new(root, 400)).unwrap();
        assert_eq!(map.files.len(), 2);
        assert!(map.rendered.contains("pub fn boot_engine() -> Engine"));

        let folded =
            fold_path_to_signatures(&root.join("src/engine.rs"), &[LineRange::new(1, 1)]).unwrap();
        assert_eq!(folded.elided_bodies, 1);

        let impact = impacted_files_in_dir(root, &[PathBuf::from("src/engine.rs")]).unwrap();
        assert_eq!(impact.impacted_tests.len(), 1);
    }
}
