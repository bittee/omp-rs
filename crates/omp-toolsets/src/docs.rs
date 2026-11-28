use std::fmt::Write as _;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use reqwest::Url;
use rusqlite::{Connection, OpenFlags, types::ValueRef};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ToolsetError, ToolsetResult};
use crate::path_util::resolve_existing_file;

const MAX_SQLITE_ROWS_CAP: usize = 10_000;
const MAX_REDIRECT_HOPS: usize = 5;
const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 20;

/// Result of a read-only `SQLite` query.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SqliteQueryResult {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<Value>>,
    pub row_count: usize,
    pub truncated: bool,
    pub markdown_table: String,
}

/// Result of extracting text from a PDF file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PdfReadResult {
    pub text: String,
    pub pages_extracted: usize,
    pub extractor: String,
    pub truncated: bool,
}

/// Result of fetching a web page or text document and converting HTML to Markdown.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FetchMarkdownResult {
    pub url: String,
    pub final_url: String,
    pub status: u16,
    pub content_type: Option<String>,
    pub markdown: String,
    pub raw_bytes: usize,
    pub truncated: bool,
}

/// Stateless documentation extraction toolset (`query_sqlite`, `read_pdf`, `fetch_markdown`).
#[derive(Debug, Default, Clone, Copy)]
pub struct DocsToolset;

impl DocsToolset {
    /// Executes a strictly read-only `SQLite` query against a workspace file.
    pub fn query_sqlite(
        workspace_root: &Path,
        path: &str,
        sql: &str,
        max_rows: usize,
    ) -> ToolsetResult<SqliteQueryResult> {
        if max_rows == 0 {
            return Err(ToolsetError::InvalidArg(
                "max_rows must be greater than 0".to_string(),
            ));
        }
        let row_limit = max_rows.min(MAX_SQLITE_ROWS_CAP);
        let db_path = resolve_existing_file(workspace_root, path)?;
        let clean_sql = validate_readonly_sql(sql)?;

        let conn = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.execute_batch("PRAGMA query_only = ON;")?;

        let mut stmt = conn.prepare(&clean_sql)?;
        if !stmt.readonly() {
            return Err(ToolsetError::ReadOnlyViolation(
                "SQL statement is not read-only".to_string(),
            ));
        }

        let columns: Vec<String> = stmt
            .column_names()
            .into_iter()
            .map(str::to_string)
            .collect();
        let col_count = columns.len();

        let mut rows_iter = stmt.query([])?;
        let mut rows = Vec::new();
        let mut truncated = false;

        while let Some(row) = rows_iter.next()? {
            if rows.len() >= row_limit {
                truncated = true;
                break;
            }
            let mut vals = Vec::with_capacity(col_count);
            for idx in 0..col_count {
                let v = sqlite_value_to_json(row.get_ref(idx)?);
                vals.push(v);
            }
            rows.push(vals);
        }

        let row_count = rows.len();
        let markdown_table = render_markdown_table(&columns, &rows);

        Ok(SqliteQueryResult {
            columns,
            rows,
            row_count,
            truncated,
            markdown_table,
        })
    }

    /// Extracts text from a workspace PDF using `pdftotext` when available or the built-in
    /// pure-Rust uncompressed PDF text literal extractor fallback.
    pub fn read_pdf(
        workspace_root: &Path,
        path: &str,
        max_pages: usize,
    ) -> ToolsetResult<PdfReadResult> {
        if max_pages == 0 {
            return Err(ToolsetError::InvalidArg(
                "max_pages must be greater than 0".to_string(),
            ));
        }
        let pdf_path = resolve_existing_file(workspace_root, path)?;
        let raw_bytes = std::fs::read(&pdf_path)?;
        if !raw_bytes.starts_with(b"%PDF-") && !raw_bytes.windows(5).any(|w| w == b"%PDF-") {
            return Err(ToolsetError::InvalidArg(format!(
                "file '{path}' does not appear to be a PDF"
            )));
        }

        if let Some(pdftotext_res) = try_pdftotext(&pdf_path, max_pages) {
            return Ok(pdftotext_res);
        }

        Ok(extract_pdf_text_literals(&raw_bytes, max_pages))
    }

    /// Fetches a remote `http`/`https` URL with SSRF protection, bounds response size to
    /// `max_bytes`, and converts HTML payloads to clean Markdown.
    pub async fn fetch_markdown(
        url: &str,
        max_bytes: usize,
        allow_private: bool,
    ) -> ToolsetResult<FetchMarkdownResult> {
        if max_bytes == 0 {
            return Err(ToolsetError::InvalidArg(
                "max_bytes must be greater than 0".to_string(),
            ));
        }

        let initial_url = parse_http_url(url)?;
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(DEFAULT_HTTP_TIMEOUT_SECS))
            .user_agent("omp-rs-docs/0.1")
            .build()?;

        let mut current = initial_url;
        let mut hops = 0usize;
        let mut response = loop {
            validate_url_ssrf(&current, allow_private).await?;
            let resp = client.get(current.clone()).send().await?;
            if resp.status().is_redirection() {
                if hops >= MAX_REDIRECT_HOPS {
                    return Err(ToolsetError::InvalidArg(
                        "too many HTTP redirects".to_string(),
                    ));
                }
                let Some(loc) = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                else {
                    break resp;
                };
                current = current.join(loc).map_err(|e| {
                    ToolsetError::InvalidArg(format!("invalid redirect URL '{loc}': {e}"))
                })?;
                if !matches!(current.scheme(), "http" | "https") {
                    return Err(ToolsetError::SsrfBlocked(current.to_string()));
                }
                hops += 1;
                continue;
            }
            break resp;
        };

        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);

        let mut buf = Vec::with_capacity(max_bytes.min(64 * 1024));
        let mut truncated = false;
        while let Some(chunk) = response.chunk().await? {
            if buf.len() >= max_bytes {
                truncated = true;
                break;
            }
            let remaining = max_bytes - buf.len();
            if chunk.len() > remaining {
                buf.extend_from_slice(&chunk[..remaining]);
                truncated = true;
                break;
            }
            buf.extend_from_slice(&chunk);
        }

        let raw_bytes = buf.len();
        let body_text = String::from_utf8_lossy(&buf).into_owned();
        let is_html = content_type
            .as_deref()
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("html"))
            || looks_like_html(&body_text);

        let markdown = if is_html {
            html_to_markdown(&body_text)
        } else {
            body_text
        };

        Ok(FetchMarkdownResult {
            url: url.to_string(),
            final_url: current.to_string(),
            status,
            content_type,
            markdown,
            raw_bytes,
            truncated,
        })
    }
}

fn validate_readonly_sql(sql: &str) -> ToolsetResult<String> {
    let trimmed = sql.trim();
    if trimmed.is_empty() {
        return Err(ToolsetError::InvalidArg(
            "SQL query must not be empty".to_string(),
        ));
    }

    if has_multiple_statements(trimmed) {
        return Err(ToolsetError::ReadOnlyViolation(
            "multiple SQL statements are not permitted".to_string(),
        ));
    }

    let first_kw = first_sql_keyword(trimmed).ok_or_else(|| {
        ToolsetError::ReadOnlyViolation("unable to determine leading SQL keyword".to_string())
    })?;
    let upper_kw = first_kw.to_ascii_uppercase();

    match upper_kw.as_str() {
        "SELECT" | "WITH" | "EXPLAIN" => {}
        "PRAGMA" => {
            let lower = trimmed.to_ascii_lowercase();
            if lower.contains('=') || lower.contains("writable_schema") {
                return Err(ToolsetError::ReadOnlyViolation(
                    "mutating PRAGMA statements are not permitted".to_string(),
                ));
            }
        }
        other => {
            return Err(ToolsetError::ReadOnlyViolation(format!(
                "only SELECT, WITH, EXPLAIN, or read-only PRAGMA queries are allowed (got '{other}')"
            )));
        }
    }

    Ok(trimmed.to_string())
}

fn has_multiple_statements(sql: &str) -> bool {
    let bytes = sql.as_bytes();
    let mut i = 0usize;
    let mut saw_semi = false;
    let mut content_after_semi = false;

    while i < bytes.len() {
        let b = bytes[i];
        // Line comment
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // Quoted strings / identifiers
        if matches!(b, b'\'' | b'"' | b'`') {
            if saw_semi {
                content_after_semi = true;
            }
            let quote = b;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == quote {
                    if bytes.get(i + 1) == Some(&quote) {
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b == b'[' {
            if saw_semi {
                content_after_semi = true;
            }
            i += 1;
            while i < bytes.len() && bytes[i] != b']' {
                i += 1;
            }
            i = (i + 1).min(bytes.len());
            continue;
        }
        if b == b';' {
            if saw_semi {
                return true;
            }
            saw_semi = true;
            i += 1;
            continue;
        }
        if !b.is_ascii_whitespace() && saw_semi {
            content_after_semi = true;
        }
        i += 1;
    }

    content_after_semi
}

fn first_sql_keyword(sql: &str) -> Option<String> {
    let bytes = sql.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i > start {
            return std::str::from_utf8(&bytes[start..i])
                .ok()
                .map(str::to_string);
        }
        return None;
    }
    None
}

fn sqlite_value_to_json(val: ValueRef<'_>) -> Value {
    match val {
        ValueRef::Null => Value::Null,
        ValueRef::Integer(n) => Value::from(n),
        ValueRef::Real(f) => serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number),
        ValueRef::Text(bytes) => Value::String(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => {
            let mut hex = String::with_capacity(2 + bytes.len() * 2);
            hex.push_str("0x");
            for b in bytes {
                let _ = write!(hex, "{b:02x}");
            }
            Value::String(hex)
        }
    }
}

fn render_markdown_table(columns: &[String], rows: &[Vec<Value>]) -> String {
    if columns.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    out.push('|');
    for col in columns {
        let _ = write!(out, " {} |", escape_md_cell(col));
    }
    out.push('\n');
    out.push('|');
    for _ in columns {
        out.push_str(" --- |");
    }
    for row in rows {
        out.push('\n');
        out.push('|');
        for idx in 0..columns.len() {
            let cell = row.get(idx).map_or_else(String::new, format_json_cell);
            let _ = write!(out, " {} |", escape_md_cell(&cell));
        }
    }
    out
}

fn format_json_cell(val: &Value) -> String {
    match val {
        Value::Null => "NULL".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn escape_md_cell(cell: &str) -> String {
    cell.replace('|', "\\|")
        .replace("\r\n", " ")
        .replace(['\n', '\r'], " ")
}

fn try_pdftotext(pdf_path: &Path, max_pages: usize) -> Option<PdfReadResult> {
    let path_str = pdf_path.to_str()?;
    if path_str.starts_with('-') {
        return None;
    }
    let output = Command::new("pdftotext")
        .args(["-f", "1", "-l", &max_pages.to_string(), path_str, "-"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw_text = String::from_utf8_lossy(&output.stdout).into_owned();
    let trimmed = raw_text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let pages_extracted = raw_text
        .split('\x0c')
        .filter(|s| !s.trim().is_empty())
        .count()
        .max(1);
    Some(PdfReadResult {
        text: trimmed.to_string(),
        pages_extracted: pages_extracted.min(max_pages),
        extractor: "pdftotext".to_string(),
        truncated: false,
    })
}

/// Pure-Rust fallback extractor for uncompressed PDF content streams containing
/// `( ... ) Tj` / `'`, `"`, and `[ ... ] TJ` text operators.
pub fn extract_pdf_text_literals(bytes: &[u8], max_pages: usize) -> PdfReadResult {
    let streams = collect_pdf_streams(bytes);
    let mut page_texts: Vec<String> = Vec::new();
    let mut truncated = false;

    if streams.is_empty() {
        let extracted = extract_operators_from_slice(bytes);
        if !extracted.is_empty() {
            page_texts.push(extracted);
        }
    } else {
        for stream in streams {
            let extracted = extract_operators_from_slice(stream);
            if extracted.is_empty() {
                continue;
            }
            if page_texts.len() >= max_pages {
                truncated = true;
                break;
            }
            page_texts.push(extracted);
        }
        if page_texts.is_empty() {
            let fallback = extract_operators_from_slice(bytes);
            if !fallback.is_empty() {
                page_texts.push(fallback);
            }
        }
    }

    let pages_extracted = page_texts.len();
    let text = page_texts.join("\n\n");

    PdfReadResult {
        text,
        pages_extracted,
        extractor: "builtin-pdf-literal".to_string(),
        truncated,
    }
}

fn collect_pdf_streams(bytes: &[u8]) -> Vec<&[u8]> {
    let mut streams = Vec::new();
    let mut pos = 0usize;
    while let Some(rel_start) = find_subslice(&bytes[pos..], b"stream") {
        let kw_pos = pos + rel_start;
        // Ensure `stream` is not part of `endstream` or another identifier.
        if kw_pos > 0 && bytes[kw_pos - 1].is_ascii_alphabetic() {
            pos = kw_pos + 6;
            continue;
        }
        let mut content_start = kw_pos + 6;
        if bytes.get(content_start..content_start + 2) == Some(b"\r\n") {
            content_start += 2;
        } else if matches!(bytes.get(content_start), Some(b'\n' | b'\r')) {
            content_start += 1;
        } else {
            pos = kw_pos + 6;
            continue;
        }
        let Some(rel_end) = find_subslice(&bytes[content_start..], b"endstream") else {
            break;
        };
        streams.push(&bytes[content_start..content_start + rel_end]);
        pos = content_start + rel_end + 9;
    }
    streams
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_operators_from_slice(slice: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    let mut last_literal: Option<String> = None;

    while i < slice.len() {
        let b = slice[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // PDF comment
        if b == b'%' {
            while i < slice.len() && slice[i] != b'\n' && slice[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        // Literal string (...)
        if b == b'(' {
            let (decoded, next_i) = parse_pdf_literal_string(slice, i);
            last_literal = Some(decoded);
            i = next_i;
            continue;
        }
        // Array [...] for TJ
        if b == b'[' {
            let (items, next_i) = parse_pdf_array(slice, i);
            i = next_i;
            // Peek next non-whitespace token to see if it is `TJ`
            let mut j = i;
            while j < slice.len() && slice[j].is_ascii_whitespace() {
                j += 1;
            }
            if slice.get(j..j + 2) == Some(b"TJ")
                && !slice.get(j + 2).is_some_and(u8::is_ascii_alphanumeric)
            {
                append_tj_items(&mut out, &items);
                i = j + 2;
            }
            last_literal = None;
            continue;
        }
        // Check `'` or `"` text-showing operators after a literal string
        if b == b'\'' || b == b'"' {
            if let Some(text) = last_literal.take() {
                push_pdf_line_break(&mut out);
                out.push_str(&text);
            }
            i += 1;
            continue;
        }
        // Identifier / operator
        if b.is_ascii_alphabetic() || b == b'*' {
            let start = i;
            while i < slice.len()
                && (slice[i].is_ascii_alphanumeric() || matches!(slice[i], b'*' | b'\'' | b'"'))
            {
                i += 1;
            }
            let op = &slice[start..i];
            if op == b"Tj" {
                if let Some(text) = last_literal.take() {
                    out.push_str(&text);
                }
            } else if matches!(op, b"T*" | b"Td" | b"TD" | b"ET") {
                push_pdf_line_break(&mut out);
                last_literal = None;
            } else {
                last_literal = None;
            }
            continue;
        }
        i += 1;
    }

    out.trim().to_string()
}

fn push_pdf_line_break(out: &mut String) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

enum TjItem {
    Text(String),
    Kern(f64),
}

fn parse_pdf_array(slice: &[u8], start: usize) -> (Vec<TjItem>, usize) {
    let mut items = Vec::new();
    let mut i = start + 1;
    while i < slice.len() {
        let b = slice[i];
        if b == b']' {
            return (items, i + 1);
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'(' {
            let (decoded, next_i) = parse_pdf_literal_string(slice, i);
            items.push(TjItem::Text(decoded));
            i = next_i;
            continue;
        }
        if b == b'-' || b == b'+' || b == b'.' || b.is_ascii_digit() {
            let num_start = i;
            i += 1;
            while i < slice.len() && (slice[i].is_ascii_digit() || slice[i] == b'.') {
                i += 1;
            }
            if let Ok(s) = std::str::from_utf8(&slice[num_start..i])
                && let Ok(val) = s.parse::<f64>()
            {
                items.push(TjItem::Kern(val));
            }
            continue;
        }
        i += 1;
    }
    (items, i)
}

fn append_tj_items(out: &mut String, items: &[TjItem]) {
    let mut pending_space = false;
    for item in items {
        match item {
            TjItem::Kern(k) => {
                if *k <= -120.0 {
                    pending_space = true;
                }
            }
            TjItem::Text(s) => {
                if pending_space
                    && !out.ends_with(char::is_whitespace)
                    && !s.starts_with(char::is_whitespace)
                {
                    out.push(' ');
                }
                pending_space = false;
                out.push_str(s);
            }
        }
    }
}

fn parse_pdf_literal_string(slice: &[u8], start: usize) -> (String, usize) {
    let mut raw = Vec::new();
    let mut i = start + 1;
    let mut depth = 1usize;

    while i < slice.len() && depth > 0 {
        let b = slice[i];
        if b == b'\\' {
            i += 1;
            if i >= slice.len() {
                break;
            }
            let esc = slice[i];
            match esc {
                b'n' => raw.push(b'\n'),
                b'r' => raw.push(b'\r'),
                b't' => raw.push(b'\t'),
                b'b' => raw.push(0x08),
                b'f' => raw.push(0x0c),
                b'(' => raw.push(b'('),
                b')' => raw.push(b')'),
                b'\\' => raw.push(b'\\'),
                b'\r' => {
                    if slice.get(i + 1) == Some(&b'\n') {
                        i += 1;
                    }
                }
                b'\n' => {}
                b'0'..=b'7' => {
                    let mut val = u16::from(esc - b'0');
                    for _ in 0..2 {
                        if let Some(&next) = slice.get(i + 1)
                            && (b'0'..=b'7').contains(&next)
                        {
                            val = val * 8 + u16::from(next - b'0');
                            i += 1;
                        } else {
                            break;
                        }
                    }
                    raw.push((val & 0xff) as u8);
                }
                other => raw.push(other),
            }
            i += 1;
            continue;
        }
        if b == b'(' {
            depth += 1;
            raw.push(b);
            i += 1;
            continue;
        }
        if b == b')' {
            depth -= 1;
            if depth > 0 {
                raw.push(b);
            }
            i += 1;
            continue;
        }
        raw.push(b);
        i += 1;
    }

    (decode_pdf_bytes(&raw), i)
}

fn decode_pdf_bytes(raw: &[u8]) -> String {
    if raw.starts_with(&[0xfe, 0xff]) && raw.len() >= 4 {
        let units: Vec<u16> = raw[2..]
            .chunks(2)
            .filter(|c| c.len() == 2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    match std::str::from_utf8(raw) {
        Ok(s) => s.to_string(),
        Err(_) => raw.iter().map(|&b| char::from(b)).collect(),
    }
}

pub(crate) fn parse_http_url(raw: &str) -> ToolsetResult<Url> {
    let parsed = Url::parse(raw.trim())
        .map_err(|e| ToolsetError::InvalidArg(format!("invalid URL '{raw}': {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(ToolsetError::SsrfBlocked(format!(
            "{} (only http and https schemes are allowed)",
            parsed.scheme()
        )));
    }
    if parsed.host_str().is_none() {
        return Err(ToolsetError::InvalidArg(format!(
            "URL '{raw}' is missing a host"
        )));
    }
    Ok(parsed)
}

pub(crate) async fn validate_url_ssrf(url: &Url, allow_private: bool) -> ToolsetResult<()> {
    if allow_private {
        return Ok(());
    }
    let Some(host) = url.host_str() else {
        return Err(ToolsetError::SsrfBlocked(url.to_string()));
    };
    let lower = host.trim_end_matches('.').to_ascii_lowercase();
    if lower == "localhost"
        || lower.ends_with(".localhost")
        || std::path::Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("local"))
        || lower.ends_with(".internal")
    {
        return Err(ToolsetError::SsrfBlocked(url.to_string()));
    }

    let stripped = lower
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&lower);
    if let Ok(ip) = stripped.parse::<IpAddr>() {
        if is_blocked_ip(ip) {
            return Err(ToolsetError::SsrfBlocked(url.to_string()));
        }
        return Ok(());
    }

    let port = url.port_or_known_default().unwrap_or(80);
    let addrs = tokio::net::lookup_host((stripped, port))
        .await
        .map_err(|e| ToolsetError::Other(format!("DNS resolution failed for '{host}': {e}")))?;

    let mut resolved_any = false;
    for addr in addrs {
        resolved_any = true;
        if is_blocked_ip(addr.ip()) {
            return Err(ToolsetError::SsrfBlocked(url.to_string()));
        }
    }
    if !resolved_any {
        return Err(ToolsetError::SsrfBlocked(url.to_string()));
    }
    Ok(())
}

/// Returns `true` for loopback, RFC1918, link-local, unspecified, CGNAT, multicast, or ULA IPs.
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => is_blocked_ipv6(v6),
    }
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
        || ip.is_documentation()
        // 100.64.0.0/10 (CGNAT)
        || (o[0] == 100 && (64..=127).contains(&o[1]))
        // 0.0.0.0/8 ("this network")
        || o[0] == 0
        // 240.0.0.0/4 (reserved)
        || o[0] >= 240
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_blocked_ipv4(mapped);
    }
    let segs = ip.segments();
    ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        // fc00::/7 (unique local address)
        || (segs[0] & 0xfe00) == 0xfc00
        // fe80::/10 (link-local)
        || (segs[0] & 0xffc0) == 0xfe80
}

fn looks_like_html(body: &str) -> bool {
    let trimmed = body.trim_start();
    let prefix: String = trimmed.chars().take(64).collect();
    let lower = prefix.to_ascii_lowercase();
    lower.starts_with("<!doctype html")
        || lower.starts_with("<html")
        || lower.starts_with("<head")
        || lower.starts_with("<body")
}

/// Converts HTML into clean Markdown (headings, paragraphs, links, code blocks, lists)
/// while stripping `<script>`, `<style>`, `<noscript>`, `<svg>`, and HTML comments.
pub fn html_to_markdown(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut i = 0usize;
    let bytes = html.as_bytes();
    let mut in_pre = false;
    let mut in_code = false;
    let mut pending_link_url: Option<String> = None;
    let mut link_text_buf = String::new();
    let mut list_stack: Vec<ListKind> = Vec::new();

    while i < bytes.len() {
        if bytes[i] == b'<' {
            // HTML comment
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                } else {
                    break;
                }
                continue;
            }
            if let Some(close_rel) = html[i..].find('>') {
                let raw_tag = &html[i + 1..i + close_rel];
                i += close_rel + 1;

                let (tag_name, is_closing) = parse_tag_name(raw_tag);

                if !is_closing
                    && matches!(
                        tag_name.as_str(),
                        "script" | "style" | "noscript" | "svg" | "template"
                    )
                {
                    let end_marker = format!("</{tag_name}");
                    if let Some(end_idx) = find_ascii_case_insensitive(&html[i..], &end_marker) {
                        let after_start = i + end_idx + end_marker.len();
                        if let Some(gt) = html[after_start..].find('>') {
                            i = after_start + gt + 1;
                            continue;
                        }
                    }
                    break;
                }

                handle_html_tag(
                    raw_tag,
                    &tag_name,
                    is_closing,
                    &mut out,
                    &mut in_pre,
                    &mut in_code,
                    &mut pending_link_url,
                    &mut link_text_buf,
                    &mut list_stack,
                );
                continue;
            }
        }

        // Text node up to next '<'
        let next_lt = html[i..].find('<').map_or(bytes.len(), |rel| i + rel);
        let raw_text = &html[i..next_lt];
        i = next_lt;

        let decoded = decode_html_entities(raw_text);
        if let Some(_url) = pending_link_url.as_ref() {
            push_collapsed_text(&mut link_text_buf, &decoded, in_pre || in_code);
        } else {
            push_collapsed_text(&mut out, &decoded, in_pre || in_code);
        }
    }

    if let Some(url) = pending_link_url.take() {
        let label = link_text_buf.trim();
        if !label.is_empty() {
            let _ = write!(out, "[{label}]({url})");
        }
    }

    normalize_markdown_whitespace(&out)
}

#[derive(Debug, Clone, Copy)]
enum ListKind {
    Unordered,
    Ordered(usize),
}

#[allow(clippy::too_many_arguments)]
fn handle_html_tag(
    raw_tag: &str,
    tag_name: &str,
    is_closing: bool,
    out: &mut String,
    in_pre: &mut bool,
    in_code: &mut bool,
    pending_link_url: &mut Option<String>,
    link_text_buf: &mut String,
    list_stack: &mut Vec<ListKind>,
) {
    match tag_name {
        "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
            if is_closing {
                ensure_blank_line(out);
            } else {
                ensure_blank_line(out);
                let level = tag_name[1..].parse::<usize>().unwrap_or(1).clamp(1, 6);
                for _ in 0..level {
                    out.push('#');
                }
                out.push(' ');
            }
        }
        "p" | "div" | "section" | "article" | "header" | "footer" | "main" | "aside" | "tr" => {
            if is_closing {
                ensure_blank_line(out);
            } else {
                ensure_newline(out);
            }
        }
        "br" => out.push('\n'),
        "hr" => {
            ensure_blank_line(out);
            out.push_str("---\n\n");
        }
        "blockquote" => {
            ensure_blank_line(out);
            if !is_closing {
                out.push_str("> ");
            }
        }
        "ul" | "ol" | "li" => handle_list_tag(tag_name, is_closing, out, list_stack),
        "pre" | "code" => handle_code_tag(tag_name, is_closing, out, in_pre, in_code),
        "strong" | "b" => {
            let target = if pending_link_url.is_some() {
                link_text_buf
            } else {
                out
            };
            target.push_str("**");
        }
        "em" | "i" => {
            let target = if pending_link_url.is_some() {
                link_text_buf
            } else {
                out
            };
            target.push('*');
        }
        "a" => handle_anchor_tag(raw_tag, is_closing, out, pending_link_url, link_text_buf),
        "td" | "th" if is_closing => out.push_str(" | "),
        _ => {}
    }
}

fn handle_list_tag(
    tag_name: &str,
    is_closing: bool,
    out: &mut String,
    list_stack: &mut Vec<ListKind>,
) {
    match tag_name {
        "ul" | "ol" => {
            if is_closing {
                list_stack.pop();
                ensure_blank_line(out);
            } else {
                ensure_newline(out);
                let kind = if tag_name == "ol" {
                    ListKind::Ordered(1)
                } else {
                    ListKind::Unordered
                };
                list_stack.push(kind);
            }
        }
        "li" => {
            ensure_newline(out);
            if !is_closing {
                let indent = "  ".repeat(list_stack.len().saturating_sub(1));
                out.push_str(&indent);
                match list_stack.last_mut() {
                    Some(ListKind::Ordered(n)) => {
                        let _ = write!(out, "{n}. ");
                        *n += 1;
                    }
                    _ => out.push_str("- "),
                }
            }
        }
        _ => {}
    }
}

fn handle_code_tag(
    tag_name: &str,
    is_closing: bool,
    out: &mut String,
    in_pre: &mut bool,
    in_code: &mut bool,
) {
    if tag_name == "pre" {
        if is_closing {
            if *in_pre {
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("```\n\n");
                *in_pre = false;
            }
        } else {
            ensure_blank_line(out);
            out.push_str("```\n");
            *in_pre = true;
        }
    } else if !*in_pre {
        if is_closing {
            if *in_code {
                out.push('`');
                *in_code = false;
            }
        } else if !*in_code {
            out.push('`');
            *in_code = true;
        }
    }
}

fn handle_anchor_tag(
    raw_tag: &str,
    is_closing: bool,
    out: &mut String,
    pending_link_url: &mut Option<String>,
    link_text_buf: &mut String,
) {
    if is_closing {
        if let Some(url) = pending_link_url.take() {
            let label = link_text_buf.trim().to_string();
            link_text_buf.clear();
            if label.is_empty() {
                let _ = write!(out, "<{url}>");
            } else {
                let _ = write!(out, "[{label}]({url})");
            }
        }
    } else if let Some(href) = extract_attr(raw_tag, "href")
        && !href
            .trim_start()
            .to_ascii_lowercase()
            .starts_with("javascript:")
    {
        *pending_link_url = Some(decode_html_entities(href.trim()));
        link_text_buf.clear();
    }
}

fn parse_tag_name(raw_tag: &str) -> (String, bool) {
    let trimmed = raw_tag.trim();
    let (is_closing, rest) = if let Some(after) = trimmed.strip_prefix('/') {
        (true, after.trim_start())
    } else {
        (false, trimmed)
    };
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    (name.to_ascii_lowercase(), is_closing)
}

fn extract_attr(raw_tag: &str, attr_name: &str) -> Option<String> {
    let lower = raw_tag.to_ascii_lowercase();
    let mut idx = 0usize;
    while let Some(rel) = lower[idx..].find(attr_name) {
        let pos = idx + rel;
        let before_ok = pos == 0 || lower.as_bytes()[pos - 1].is_ascii_whitespace();
        let after_pos = pos + attr_name.len();
        if !before_ok {
            idx = after_pos;
            continue;
        }
        let rest = raw_tag[after_pos..].trim_start();
        let Some(after_eq) = rest.strip_prefix('=') else {
            idx = after_pos;
            continue;
        };
        let val_start = after_eq.trim_start();
        if let Some(quoted) = val_start.strip_prefix('"') {
            return quoted.split('"').next().map(str::to_string);
        }
        if let Some(quoted) = val_start.strip_prefix('\'') {
            return quoted.split('\'').next().map(str::to_string);
        }
        return val_start
            .split(|c: char| c.is_ascii_whitespace() || c == '>')
            .next()
            .map(str::to_string);
    }
    None
}

fn find_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> Option<usize> {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    h.windows(n.len()).position(|w| w.eq_ignore_ascii_case(n))
}

fn ensure_newline(out: &mut String) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
}

fn ensure_blank_line(out: &mut String) {
    if out.is_empty() {
        return;
    }
    if out.ends_with("\n\n") {
        return;
    }
    if out.ends_with('\n') {
        out.push('\n');
    } else {
        out.push_str("\n\n");
    }
}

fn push_collapsed_text(out: &mut String, text: &str, preserve_whitespace: bool) {
    if preserve_whitespace {
        out.push_str(text);
        return;
    }
    let mut prev_space = out.is_empty() || out.ends_with(char::is_whitespace);
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
}

fn decode_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < input.len() {
        let rest = &input[i..];
        if rest.starts_with('&')
            && let Some(semi) = rest.find(';')
            && semi <= 12
        {
            let entity = &rest[1..semi];
            if let Some(ch) = decode_single_entity(entity) {
                out.push(ch);
                i += semi + 1;
                continue;
            }
        }
        if let Some(ch) = rest.chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn decode_single_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" | "#39" => Some('\''),
        "nbsp" => Some(' '),
        _ if entity.starts_with("#x") || entity.starts_with("#X") => {
            u32::from_str_radix(&entity[2..], 16)
                .ok()
                .and_then(char::from_u32)
        }
        _ if entity.starts_with('#') => entity[1..].parse::<u32>().ok().and_then(char::from_u32),
        _ => None,
    }
}

fn normalize_markdown_whitespace(raw: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut in_fence = false;
    let mut consecutive_blank = 0usize;

    for line in raw.lines() {
        let trimmed_start = line.trim_start();
        if trimmed_start.starts_with("```") {
            in_fence = !in_fence;
            consecutive_blank = 0;
            lines.push(line.to_string());
            continue;
        }
        if in_fence {
            lines.push(line.to_string());
            continue;
        }
        let cleaned = line.trim_end().to_string();
        if cleaned.trim().is_empty() {
            consecutive_blank += 1;
            if consecutive_blank <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            consecutive_blank = 0;
            lines.push(cleaned);
        }
    }

    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::tempdir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn sqlite_readonly_queries_and_rejects_writes_and_escapes() {
        let dir = tempdir().expect("tempdir");
        let db_file = dir.path().join("sample.db");
        let conn = Connection::open(&db_file).expect("open db");
        conn.execute_batch(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, score INTEGER);
             INSERT INTO items (name, score) VALUES ('alpha', 10), ('beta', 20), ('gamma', 30);",
        )
        .expect("seed db");
        drop(conn);

        let res = DocsToolset::query_sqlite(
            dir.path(),
            "sample.db",
            "SELECT id, name, score FROM items ORDER BY id;",
            2,
        )
        .expect("query_sqlite");

        assert_eq!(res.columns, vec!["id", "name", "score"]);
        assert_eq!(res.row_count, 2);
        assert!(res.truncated);
        assert!(res.markdown_table.contains("| id | name | score |"));
        assert!(res.markdown_table.contains("| 1 | alpha | 10 |"));
        assert!(res.markdown_table.contains("| 2 | beta | 20 |"));

        let write_err = DocsToolset::query_sqlite(
            dir.path(),
            "sample.db",
            "DELETE FROM items WHERE id = 1",
            10,
        );
        assert!(matches!(write_err, Err(ToolsetError::ReadOnlyViolation(_))));

        let multi_err = DocsToolset::query_sqlite(
            dir.path(),
            "sample.db",
            "SELECT * FROM items; DROP TABLE items;",
            10,
        );
        assert!(matches!(multi_err, Err(ToolsetError::ReadOnlyViolation(_))));

        let escape_err = DocsToolset::query_sqlite(dir.path(), "../outside.db", "SELECT 1", 10);
        assert!(matches!(escape_err, Err(ToolsetError::UnsafePath(_))));
    }

    #[test]
    fn pdf_builtin_literal_extractor_handles_tj_and_escapes_and_page_bounds() {
        let dir = tempdir().expect("tempdir");
        let pdf_path = dir.path().join("doc.pdf");
        let synthetic_pdf = concat!(
            "%PDF-1.4\n",
            "1 0 obj << /Type /Catalog >> endobj\n",
            "2 0 obj << /Length 64 >>\nstream\n",
            "BT /F1 12 Tf 72 720 Td (Hello \\(PDF\\) World) Tj T* [(Alpha) -250 (Beta)] TJ ET\n",
            "endstream\nendobj\n",
            "3 0 obj << /Length 40 >>\nstream\n",
            "BT /F1 12 Tf 72 720 Td (Second Page) Tj ET\n",
            "endstream\nendobj\n",
            "%%EOF\n"
        );
        let mut f = std::fs::File::create(&pdf_path).expect("create pdf");
        f.write_all(synthetic_pdf.as_bytes()).expect("write pdf");

        let extracted = extract_pdf_text_literals(synthetic_pdf.as_bytes(), 1);
        assert_eq!(extracted.pages_extracted, 1);
        assert!(extracted.truncated);
        assert!(extracted.text.contains("Hello (PDF) World"));
        assert!(extracted.text.contains("Alpha Beta"));
        assert!(!extracted.text.contains("Second Page"));

        let res = DocsToolset::read_pdf(dir.path(), "doc.pdf", 2).expect("read_pdf");
        assert!(res.text.contains("Hello (PDF) World"));
        assert!(res.text.contains("Second Page"));

        let escape = DocsToolset::read_pdf(dir.path(), "../../etc/passwd", 1);
        assert!(matches!(escape, Err(ToolsetError::UnsafePath(_))));
    }

    #[test]
    fn html_to_markdown_strips_scripts_and_renders_structure() {
        let html = r#"
        <!doctype html>
        <html>
          <head><title>Ignored</title><style>body { color: red; }</style></head>
          <body>
            <script>alert("xss");</script>
            <h1>Main Title</h1>
            <p>Read the <a href="https://example.com/docs">API docs</a> and run <code>cargo test</code>.</p>
            <ul>
              <li>First item</li>
              <li>Second item</li>
            </ul>
            <pre><code>fn main() {
    println!("hi &amp; bye");
}</code></pre>
          </body>
        </html>
        "#;
        let md = html_to_markdown(html);
        assert!(!md.contains("alert"));
        assert!(!md.contains("color: red"));
        assert!(md.contains("# Main Title"));
        assert!(md.contains("[API docs](https://example.com/docs)"));
        assert!(md.contains("`cargo test`"));
        assert!(md.contains("- First item"));
        assert!(md.contains("- Second item"));
        assert!(md.contains("println!(\"hi & bye\");"));
    }

    #[tokio::test]
    async fn fetch_markdown_blocks_ssrf_and_fetches_when_allowed() {
        let blocked_v4 =
            DocsToolset::fetch_markdown("http://127.0.0.1:8080/secret", 4096, false).await;
        assert!(matches!(blocked_v4, Err(ToolsetError::SsrfBlocked(_))));

        let blocked_local =
            DocsToolset::fetch_markdown("http://localhost:9000/", 4096, false).await;
        assert!(matches!(blocked_local, Err(ToolsetError::SsrfBlocked(_))));

        let blocked_v6 = DocsToolset::fetch_markdown("http://[::1]:8080/", 4096, false).await;
        assert!(matches!(blocked_v6, Err(ToolsetError::SsrfBlocked(_))));

        let blocked_rfc1918 =
            DocsToolset::fetch_markdown("http://10.0.0.1/admin", 4096, false).await;
        assert!(matches!(blocked_rfc1918, Err(ToolsetError::SsrfBlocked(_))));

        let blocked_meta =
            DocsToolset::fetch_markdown("http://169.254.169.254/latest/meta-data", 4096, false)
                .await;
        assert!(matches!(blocked_meta, Err(ToolsetError::SsrfBlocked(_))));

        // Spin up local mock HTTP server and test allow_private = true
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = sock.read(&mut buf).await;
                let body = "<html><body><h2>Docs</h2><p>Hello <a href=\"https://rust-lang.org\">Rust</a></p></body></html>";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let url = format!("http://{addr}/guide");
        let fetched = DocsToolset::fetch_markdown(&url, 16_384, true)
            .await
            .expect("fetch_markdown");
        assert_eq!(fetched.status, 200);
        assert!(fetched.markdown.contains("## Docs"));
        assert!(fetched.markdown.contains("[Rust](https://rust-lang.org)"));
    }
}
