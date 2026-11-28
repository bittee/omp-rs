use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use ast_grep_core::matcher::PatternBuilder;
use ast_grep_core::tree_sitter::{LanguageExt, StrDoc, TSLanguage};
use ast_grep_core::{Language, Pattern, PatternError};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tree_sitter::{Node, Parser, Tree};

use crate::hashline::{atomic_write_file, format_hashline_range};

/// Supported languages for pre-disk `tree-sitter` syntax gating and `ast-grep-core` rewrites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AstLanguage {
    Rust,
    Python,
    TypeScript,
    Tsx,
}

impl AstLanguage {
    /// Detect supported AST language from file extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "py" | "pyi" => Some(Self::Python),
            "ts" | "mts" | "cts" => Some(Self::TypeScript),
            "tsx" | "jsx" | "js" | "mjs" | "cjs" => Some(Self::Tsx),
            _ => None,
        }
    }

    /// Parse a language identifier string (`rust`, `python`, `typescript`, `tsx`).
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "rs" | "rust" => Some(Self::Rust),
            "py" | "python" => Some(Self::Python),
            "ts" | "typescript" => Some(Self::TypeScript),
            "tsx" | "jsx" | "js" | "javascript" => Some(Self::Tsx),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::TypeScript => "typescript",
            Self::Tsx => "tsx",
        }
    }

    pub fn ts_language(self) -> TSLanguage {
        match self {
            Self::Rust => tree_sitter_rust::LANGUAGE.into(),
            Self::Python => tree_sitter_python::LANGUAGE.into(),
            Self::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Self::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
        }
    }
}

/// Replace `$VAR`, `$$$VAR`, `$$$`, and `$_` metavariable markers with `expando` (`µ`)
/// for languages like Rust and Python where `$` is not a valid identifier character.
fn preprocess_dollar_metavars(query: &str, expando: char) -> String {
    let mut out = String::with_capacity(query.len() + 8);
    let mut rest = query;
    while let Some(dollar_idx) = rest.find('$') {
        out.push_str(&rest[..dollar_idx]);
        let after_first = &rest[dollar_idx + 1..];
        if let Some(after_triple) = after_first.strip_prefix("$$") {
            let is_ellipsis_var = after_triple.is_empty()
                || after_triple.starts_with(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                || after_triple.starts_with(|c: char| c.is_ascii_uppercase() || c == '_');
            if is_ellipsis_var {
                out.push(expando);
                out.push(expando);
                out.push(expando);
                rest = after_triple;
                continue;
            }
        } else if after_first.starts_with(|c: char| c.is_ascii_uppercase() || c == '_') {
            out.push(expando);
            rest = after_first;
            continue;
        }
        out.push('$');
        rest = after_first;
    }
    out.push_str(rest);
    out
}

fn try_build_contextual_rust_pattern(
    lang: AstLanguage,
    src: &str,
) -> Result<Pattern, PatternError> {
    let wrapped = format!("fn __omp_pattern_ctx__() {{ {src} }}");
    let doc = StrDoc::try_new(&wrapped, lang).map_err(PatternError::Parse)?;
    let (target_range, target_kind) = {
        let root = doc.tree.root_node();
        if root.has_error() {
            return Err(PatternError::Parse(src.to_string()));
        }
        let fn_item = root
            .named_child(0)
            .ok_or_else(|| PatternError::NoContent(src.to_string()))?;
        let body = fn_item
            .child_by_field_name("body")
            .ok_or_else(|| PatternError::NoContent(src.to_string()))?;
        if body.named_child_count() != 1 {
            return Err(PatternError::MultipleNode(src.to_string()));
        }
        let inner = body
            .named_child(0)
            .ok_or_else(|| PatternError::NoContent(src.to_string()))?;
        (inner.byte_range(), inner.kind_id())
    };
    let sg_root = ast_grep_core::AstGrep::doc(doc);
    let sg_node = sg_root
        .root()
        .dfs()
        .find(|n| n.range() == target_range && n.kind_id() == target_kind)
        .ok_or_else(|| PatternError::NoContent(src.to_string()))?;
    Ok(Pattern::from(sg_node))
}

fn try_build_paren_ts_pattern(lang: AstLanguage, src: &str) -> Result<Pattern, PatternError> {
    let wrapped = format!("({src})");
    let doc = StrDoc::try_new(&wrapped, lang).map_err(PatternError::Parse)?;
    let (target_range, target_kind) = {
        let root = doc.tree.root_node();
        if root.has_error() {
            return Err(PatternError::Parse(src.to_string()));
        }
        let expr_stmt = root
            .named_child(0)
            .ok_or_else(|| PatternError::NoContent(src.to_string()))?;
        let paren = expr_stmt
            .named_child(0)
            .ok_or_else(|| PatternError::NoContent(src.to_string()))?;
        let inner = paren
            .named_child(0)
            .ok_or_else(|| PatternError::NoContent(src.to_string()))?;
        (inner.byte_range(), inner.kind_id())
    };
    let sg_root = ast_grep_core::AstGrep::doc(doc);
    let sg_node = sg_root
        .root()
        .dfs()
        .find(|n| n.range() == target_range && n.kind_id() == target_kind)
        .ok_or_else(|| PatternError::NoContent(src.to_string()))?;
    Ok(Pattern::from(sg_node))
}

impl Language for AstLanguage {
    fn pre_process_pattern<'q>(&self, query: &'q str) -> Cow<'q, str> {
        match self {
            Self::Rust | Self::Python => Cow::Owned(preprocess_dollar_metavars(query, 'µ')),
            Self::TypeScript | Self::Tsx => Cow::Borrowed(query),
        }
    }

    fn expando_char(&self) -> char {
        match self {
            Self::Rust | Self::Python => 'µ',
            Self::TypeScript | Self::Tsx => '$',
        }
    }

    fn from_path<P: AsRef<Path>>(path: P) -> Option<Self> {
        Self::from_path(path.as_ref())
    }

    fn kind_to_id(&self, kind: &str) -> u16 {
        self.ts_language().id_for_node_kind(kind, true)
    }

    fn field_to_id(&self, field: &str) -> Option<u16> {
        self.ts_language()
            .field_id_for_name(field)
            .map(std::num::NonZero::get)
    }

    fn build_pattern(&self, builder: &PatternBuilder) -> Result<Pattern, PatternError> {
        let primary = builder.build(|src| StrDoc::try_new(src, *self));
        if let Ok(ref pat) = primary
            && !pat.has_error()
        {
            return primary;
        }
        // Fallback for bare expressions in Rust (e.g. `$X.unwrap()`) or object literals in TS (`{ $K: $V }`).
        match self {
            Self::Rust => {
                let mut extracted = None;
                let _ = builder.build(|src| {
                    extracted = Some(src.to_string());
                    Err::<StrDoc<Self>, String>("probe".to_string())
                });
                if let Some(src) = extracted
                    && let Ok(pat) = try_build_contextual_rust_pattern(*self, &src)
                {
                    return Ok(pat);
                }
            }
            Self::TypeScript | Self::Tsx => {
                let mut extracted = None;
                let _ = builder.build(|src| {
                    extracted = Some(src.to_string());
                    Err::<StrDoc<Self>, String>("probe".to_string())
                });
                if let Some(src) = extracted
                    && let Ok(pat) = try_build_paren_ts_pattern(*self, &src)
                {
                    return Ok(pat);
                }
            }
            Self::Python => {}
        }
        primary
    }
}

impl LanguageExt for AstLanguage {
    fn get_ts_language(&self) -> TSLanguage {
        self.ts_language()
    }
}

/// Detailed syntax error span extracted from a `tree-sitter` parse tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyntaxErrorNode {
    pub kind: String,
    pub start_line: usize,
    pub start_col: usize,
    pub end_line: usize,
    pub end_col: usize,
    pub snippet: String,
    pub context: String,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum AstEditError {
    #[error("unsupported AST language for path: {0}")]
    UnsupportedLanguage(String),

    #[error("tree-sitter failed to parse {language}: {reason}")]
    ParseFailed { language: String, reason: String },

    #[error(
        "AST syntax gate rejected {language} edit introducing {} new syntax error(s):\n{formatted}",
        new_errors.len()
    )]
    SyntaxErrorsIntroduced {
        language: String,
        new_errors: Vec<SyntaxErrorNode>,
        formatted: String,
    },

    #[error("invalid AST pattern `{pattern}`: {reason}")]
    InvalidPattern { pattern: String, reason: String },

    #[error("I/O error: {0}")]
    Io(String),
}

/// Parse source text with `tree-sitter` for `lang`.
pub fn parse_tree(lang: AstLanguage, content: &str) -> Result<Tree, AstEditError> {
    let mut parser = Parser::new();
    parser
        .set_language(&lang.ts_language())
        .map_err(|e| AstEditError::ParseFailed {
            language: lang.as_str().to_string(),
            reason: e.to_string(),
        })?;
    parser
        .parse(content.as_bytes(), None)
        .ok_or_else(|| AstEditError::ParseFailed {
            language: lang.as_str().to_string(),
            reason: "parser returned no syntax tree".to_string(),
        })
}

fn collect_syntax_errors(tree: &Tree, source: &str) -> Vec<SyntaxErrorNode> {
    let root = tree.root_node();
    if !root.has_error() {
        return Vec::new();
    }

    let source_lines: Vec<&str> = source.lines().collect();
    let mut cursor = tree.walk();
    let mut errors = Vec::new();
    let mut did_visit_children = false;

    loop {
        let node = cursor.node();
        let is_err = node.is_error() || node.is_missing();
        if !did_visit_children && is_err {
            errors.push(build_error_node(&node, source, &source_lines));
            // Do not descend into children of an ERROR node to avoid noisy duplicate sub-errors.
            did_visit_children = true;
            continue;
        }

        if !did_visit_children && cursor.goto_first_child() {
            did_visit_children = false;
            continue;
        }
        if cursor.goto_next_sibling() {
            did_visit_children = false;
            continue;
        }
        if !cursor.goto_parent() {
            break;
        }
        did_visit_children = true;
    }

    errors
}

fn build_error_node(node: &Node<'_>, source: &str, source_lines: &[&str]) -> SyntaxErrorNode {
    let start = node.start_position();
    let end = node.end_position();
    let start_line = start.row + 1;
    let end_line = (end.row + 1).max(start_line);
    let kind = if node.is_missing() {
        format!("MISSING {}", node.kind())
    } else {
        "ERROR".to_string()
    };

    let raw_slice = node
        .utf8_text(source.as_bytes())
        .unwrap_or_else(|_| source_lines.get(start.row).copied().unwrap_or(""));
    let snippet = truncate_chars(raw_slice.trim(), 120);
    let ctx_start = start_line.saturating_sub(2).max(1);
    let ctx_end = end_line + 2;
    let context = format_hashline_range(source, ctx_start, ctx_end);

    SyntaxErrorNode {
        kind,
        start_line,
        start_col: start.column + 1,
        end_line,
        end_col: end.column + 1,
        snippet,
        context,
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

fn error_signature(err: &SyntaxErrorNode, source_lines: &[&str]) -> (String, String) {
    let line_text = source_lines
        .get(err.start_line.saturating_sub(1))
        .copied()
        .unwrap_or("")
        .trim()
        .to_string();
    (err.kind.clone(), line_text)
}

/// Reject `content` if it contains any `ERROR` or `MISSING` AST nodes.
pub fn validate_syntax(lang: AstLanguage, content: &str) -> Result<(), AstEditError> {
    validate_no_new_syntax_errors(lang, None, content)
}

/// Pre-disk `tree-sitter` syntax gate comparing staged `after` against optional `before`.
/// Rejects patches that introduce any new `ERROR` or `MISSING` AST nodes, preserving pre-existing
/// errors outside the modified lines.
pub fn validate_no_new_syntax_errors(
    lang: AstLanguage,
    before: Option<&str>,
    after: &str,
) -> Result<(), AstEditError> {
    let after_tree = parse_tree(lang, after)?;
    let after_errors = collect_syntax_errors(&after_tree, after);
    if after_errors.is_empty() {
        return Ok(());
    }

    let new_errors = if let Some(before_src) = before {
        let before_tree = parse_tree(lang, before_src)?;
        let before_errors = collect_syntax_errors(&before_tree, before_src);
        let before_lines: Vec<&str> = before_src.lines().collect();
        let after_lines: Vec<&str> = after.lines().collect();

        let mut available: HashMap<(String, String), usize> = HashMap::new();
        for err in &before_errors {
            *available
                .entry(error_signature(err, &before_lines))
                .or_insert(0) += 1;
        }

        let mut introduced = Vec::new();
        for err in after_errors {
            let sig = error_signature(&err, &after_lines);
            match available.get_mut(&sig) {
                Some(count) if *count > 0 => {
                    *count -= 1;
                }
                _ => introduced.push(err),
            }
        }
        introduced
    } else {
        after_errors
    };

    if new_errors.is_empty() {
        return Ok(());
    }

    let formatted = new_errors
        .iter()
        .map(|err| {
            format!(
                "{} at {}:{}-{} ({}):\n{}",
                err.kind, err.start_line, err.start_col, err.end_line, err.snippet, err.context
            )
        })
        .collect::<Vec<_>>()
        .join("\n---\n");

    Err(AstEditError::SyntaxErrorsIntroduced {
        language: lang.as_str().to_string(),
        new_errors,
        formatted,
    })
}

/// Single structural AST pattern match returned by `search_ast_pattern`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstMatch {
    pub start_line: usize,
    pub start_col: usize,
    pub end_line: usize,
    pub end_col: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub text: String,
    pub captures: BTreeMap<String, String>,
}

/// Declarative structural AST rewrite specification powered by `ast-grep-core`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstRewrite {
    pub pattern: String,
    pub replacement: String,
    pub replace_all: bool,
}

impl AstRewrite {
    pub fn new(pattern: impl Into<String>, replacement: impl Into<String>) -> Self {
        Self {
            pattern: pattern.into(),
            replacement: replacement.into(),
            replace_all: true,
        }
    }

    #[must_use]
    pub fn first_only(mut self) -> Self {
        self.replace_all = false;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstRewriteResult {
    pub matches_found: usize,
    pub rewrites_applied: usize,
    pub matches: Vec<AstMatch>,
    pub updated_content: String,
}

fn compile_pattern(lang: AstLanguage, pattern: &str) -> Result<Pattern, AstEditError> {
    let compiled = Pattern::try_new(pattern, lang).map_err(|e| AstEditError::InvalidPattern {
        pattern: pattern.to_string(),
        reason: e.to_string(),
    })?;
    if compiled.has_error() {
        return Err(AstEditError::InvalidPattern {
            pattern: pattern.to_string(),
            reason: "pattern contains syntax ERROR node".to_string(),
        });
    }
    Ok(compiled)
}

/// Search `source` structurally using an `ast-grep-core` pattern with `$VAR` / `$$$ARGS` metavars.
pub fn search_ast_pattern(
    lang: AstLanguage,
    source: &str,
    pattern: &str,
) -> Result<Vec<AstMatch>, AstEditError> {
    let compiled = compile_pattern(lang, pattern)?;
    let doc = StrDoc::try_new(source, lang).map_err(|reason| AstEditError::ParseFailed {
        language: lang.as_str().to_string(),
        reason,
    })?;
    let root = ast_grep_core::AstGrep::doc(doc);
    let mut results = Vec::new();
    let mut last_end = 0usize;

    for matched in root.root().find_all(&compiled) {
        let range = matched.range();
        if range.start < last_end {
            continue;
        }
        last_end = range.end;
        let start_pos = matched.start_pos();
        let end_pos = matched.end_pos();
        let mut captures = BTreeMap::new();
        let env = matched.get_env();
        for var in compiled.defined_vars() {
            if let Some(node) = env.get_match(var) {
                captures.insert(var.to_string(), node.text().to_string());
            } else {
                let multi = env.get_multiple_matches(var);
                if !multi.is_empty() {
                    let first = multi[0].range().start;
                    let last = multi[multi.len() - 1].range().end;
                    captures.insert(var.to_string(), source[first..last].to_string());
                }
            }
        }
        results.push(AstMatch {
            start_line: start_pos.line() + 1,
            start_col: start_pos.column(&matched) + 1,
            end_line: end_pos.line() + 1,
            end_col: end_pos.column(&matched) + 1,
            start_byte: range.start,
            end_byte: range.end,
            text: matched.text().to_string(),
            captures,
        });
    }

    Ok(results)
}

/// Rewrite `source` structurally using `ast-grep-core` and validate the staged output through
/// the pre-disk `tree-sitter` syntax gate before returning.
pub fn rewrite_ast_str(
    lang: AstLanguage,
    source: &str,
    spec: &AstRewrite,
) -> Result<AstRewriteResult, AstEditError> {
    let compiled = compile_pattern(lang, &spec.pattern)?;
    let doc = StrDoc::try_new(source, lang).map_err(|reason| AstEditError::ParseFailed {
        language: lang.as_str().to_string(),
        reason,
    })?;
    let root = ast_grep_core::AstGrep::doc(doc);

    let mut matches = Vec::new();
    let mut edits = Vec::new();
    let mut last_end = 0usize;

    for matched in root.root().find_all(&compiled) {
        let range = matched.range();
        if range.start < last_end {
            continue;
        }
        last_end = range.end;
        let start_pos = matched.start_pos();
        let end_pos = matched.end_pos();
        let mut captures = BTreeMap::new();
        let env = matched.get_env();
        for var in compiled.defined_vars() {
            if let Some(node) = env.get_match(var) {
                captures.insert(var.to_string(), node.text().to_string());
            } else {
                let multi = env.get_multiple_matches(var);
                if !multi.is_empty() {
                    let first = multi[0].range().start;
                    let last = multi[multi.len() - 1].range().end;
                    captures.insert(var.to_string(), source[first..last].to_string());
                }
            }
        }
        matches.push(AstMatch {
            start_line: start_pos.line() + 1,
            start_col: start_pos.column(&matched) + 1,
            end_line: end_pos.line() + 1,
            end_col: end_pos.column(&matched) + 1,
            start_byte: range.start,
            end_byte: range.end,
            text: matched.text().to_string(),
            captures,
        });
        edits.push(matched.make_edit(&compiled, &spec.replacement.as_str()));
        if !spec.replace_all {
            break;
        }
    }

    if edits.is_empty() {
        return Ok(AstRewriteResult {
            matches_found: 0,
            rewrites_applied: 0,
            matches,
            updated_content: source.to_string(),
        });
    }

    let mut out_bytes = source.as_bytes().to_vec();
    edits.sort_by_key(|b| std::cmp::Reverse(b.position));
    let rewrites_applied = edits.len();
    for edit in edits {
        let end = edit.position + edit.deleted_length;
        out_bytes.splice(edit.position..end, edit.inserted_text);
    }
    let updated_content = String::from_utf8(out_bytes).map_err(|e| AstEditError::ParseFailed {
        language: lang.as_str().to_string(),
        reason: e.to_string(),
    })?;

    validate_no_new_syntax_errors(lang, Some(source), &updated_content)?;

    Ok(AstRewriteResult {
        matches_found: matches.len(),
        rewrites_applied,
        matches,
        updated_content,
    })
}

/// Apply a structural `AstRewrite` to a file on disk after passing the `tree-sitter` syntax gate.
pub fn rewrite_ast_file(path: &Path, spec: &AstRewrite) -> Result<AstRewriteResult, AstEditError> {
    let lang = AstLanguage::from_path(path)
        .ok_or_else(|| AstEditError::UnsupportedLanguage(path.display().to_string()))?;
    let source = fs::read_to_string(path).map_err(|e| AstEditError::Io(e.to_string()))?;
    let res = rewrite_ast_str(lang, &source, spec)?;
    if res.rewrites_applied > 0 && res.updated_content != source {
        atomic_write_file(path, &res.updated_content)
            .map_err(|e| AstEditError::Io(e.to_string()))?;
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ast_syntax_gate_rejects_new_rust_python_ts_errors_with_context() {
        let rust_before = "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n";
        let rust_bad = "pub fn add(a: i32, b: i32) -> i32 {\n    a + \n}\n";
        let err = validate_no_new_syntax_errors(AstLanguage::Rust, Some(rust_before), rust_bad)
            .expect_err("broken rust must be rejected");
        match &err {
            AstEditError::SyntaxErrorsIntroduced {
                language,
                new_errors,
                formatted,
            } => {
                assert_eq!(language, "rust");
                assert!(!new_errors.is_empty());
                assert!(formatted.contains("2:"));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let py_before = "def greet(name: str) -> str:\n    return name\n";
        let py_bad = "def greet(name: str) -> str:\n    return (\n";
        assert!(matches!(
            validate_no_new_syntax_errors(AstLanguage::Python, Some(py_before), py_bad),
            Err(AstEditError::SyntaxErrorsIntroduced { .. })
        ));

        let ts_valid = "export function ok(x: number): number { return x; }\n";
        let ts_broken = "export function ok(x: number): number { return ; ; x : }\n";
        assert!(matches!(
            validate_no_new_syntax_errors(AstLanguage::TypeScript, Some(ts_valid), ts_broken),
            Err(AstEditError::SyntaxErrorsIntroduced { .. })
        ));

        let jsx_valid = "export const View = () => <div className='a'>hi</div>;\n";
        let jsx_broken = "export const View = () => <div className={>hi</div>;\n";
        assert!(matches!(
            validate_no_new_syntax_errors(AstLanguage::Tsx, Some(jsx_valid), jsx_broken),
            Err(AstEditError::SyntaxErrorsIntroduced { .. })
        ));
    }

    #[test]
    fn ast_syntax_gate_allows_edits_leaving_unrelated_preexisting_error() {
        let before = "fn good() -> i32 {\n    1\n}\nfn broken( {\n}\n";
        let after = "fn good() -> i32 {\n    2\n}\nfn broken( {\n}\n";
        validate_no_new_syntax_errors(AstLanguage::Rust, Some(before), after)
            .expect("no new error introduced");
    }

    #[test]
    fn ast_grep_rewrites_typescript_and_tsx_patterns() {
        let src = "const x = legacyFetch(url, opts);\nconst y = legacyFetch(other, {});\n";
        let res = rewrite_ast_str(
            AstLanguage::TypeScript,
            src,
            &AstRewrite::new("legacyFetch($URL, $OPTS)", "modernFetch($URL, $OPTS)"),
        )
        .expect("ts rewrite succeeds");
        assert_eq!(res.rewrites_applied, 2);
        assert_eq!(
            res.updated_content,
            "const x = modernFetch(url, opts);\nconst y = modernFetch(other, {});\n"
        );
        assert_eq!(
            res.matches[0].captures.get("URL").map(String::as_str),
            Some("url")
        );
    }

    #[test]
    fn ast_grep_rewrites_rust_and_python_patterns() {
        let rust_src = "fn run() {\n    let a = foo.unwrap();\n    let b = bar.unwrap();\n}\n";
        let rust_res = rewrite_ast_str(
            AstLanguage::Rust,
            rust_src,
            &AstRewrite::new("$EXPR.unwrap()", "$EXPR.expect(\"checked\")"),
        )
        .expect("rust rewrite succeeds");
        assert_eq!(rust_res.rewrites_applied, 2);
        assert!(rust_res.updated_content.contains("foo.expect(\"checked\")"));
        assert!(rust_res.updated_content.contains("bar.expect(\"checked\")"));

        let py_src = "def main():\n    print(alpha)\n    print(beta)\n";
        let py_res = rewrite_ast_str(
            AstLanguage::Python,
            py_src,
            &AstRewrite::new("print($MSG)", "logger.info($MSG)"),
        )
        .expect("python rewrite succeeds");
        assert_eq!(py_res.rewrites_applied, 2);
        assert_eq!(
            py_res.updated_content,
            "def main():\n    logger.info(alpha)\n    logger.info(beta)\n"
        );
    }

    #[test]
    fn ast_grep_rejects_rewrite_producing_invalid_syntax() {
        let src = "const x = call(1);\n";
        let err = rewrite_ast_str(
            AstLanguage::TypeScript,
            src,
            &AstRewrite::new("call($A)", "call( ($A"),
        )
        .expect_err("broken replacement must fail AST syntax gate");
        assert!(matches!(err, AstEditError::SyntaxErrorsIntroduced { .. }));
    }
}
