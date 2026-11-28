use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Zero-based LSP line and UTF-16 character position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Position {
    pub line: u32,
    pub character: u32,
}

impl Position {
    pub const fn new(line: u32, character: u32) -> Self {
        Self { line, character }
    }
}

/// Zero-based LSP range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Range {
    pub start: Position,
    pub end: Position,
}

impl Range {
    pub const fn new(start: Position, end: Position) -> Self {
        Self { start, end }
    }
}

/// LSP diagnostic severity (`1 = Error`, `2 = Warning`, `3 = Information`, `4 = Hint`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiagnosticSeverity {
    Error = 1,
    Warning = 2,
    Information = 3,
    Hint = 4,
}

impl DiagnosticSeverity {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Information => "info",
            Self::Hint => "hint",
        }
    }

    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Error),
            2 => Some(Self::Warning),
            3 => Some(Self::Information),
            4 => Some(Self::Hint),
            _ => None,
        }
    }
}

impl Serialize for DiagnosticSeverity {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.as_u8())
    }
}

impl<'de> Deserialize<'de> for DiagnosticSeverity {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u8::deserialize(deserializer)?;
        Self::from_u8(raw).ok_or_else(|| {
            serde::de::Error::custom(format!("invalid LSP DiagnosticSeverity: {raw}"))
        })
    }
}

/// LSP diagnostic code (either a string like `"E0308"` or an integer).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DiagnosticCode {
    String(String),
    Int(i64),
}

impl DiagnosticCode {
    pub fn as_key(&self) -> String {
        match self {
            Self::String(s) => s.clone(),
            Self::Int(n) => n.to_string(),
        }
    }
}

/// Canonical LSP diagnostic payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub range: Range,
    #[serde(default)]
    pub severity: Option<DiagnosticSeverity>,
    #[serde(default)]
    pub code: Option<DiagnosticCode>,
    #[serde(default)]
    pub source: Option<String>,
    pub message: String,
}

/// Stable identity key `(range, code, source)` for a diagnostic within a URI.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DiagnosticKey {
    pub range: Range,
    pub code: Option<String>,
    pub source: Option<String>,
}

impl DiagnosticKey {
    pub fn from_diagnostic(diag: &Diagnostic) -> Self {
        Self {
            range: diag.range,
            code: diag.code.as_ref().map(DiagnosticCode::as_key),
            source: diag.source.clone(),
        }
    }
}

/// A diagnostic emitted in [`DiagnosticDelta::changed`] along with its Blake3 fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticRecord {
    pub uri: String,
    pub diagnostic: Diagnostic,
    pub fingerprint: String,
}

/// Summary of a previously active diagnostic that is no longer reported for a URI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClearedDiagnostic {
    pub uri: String,
    pub key: DiagnosticKey,
    pub previous_message: String,
}

/// Delta computed by [`DiagnosticsLedger::update`] so only new or changed diagnostics reach the LLM.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticDelta {
    pub uri: String,
    pub changed: Vec<DiagnosticRecord>,
    pub cleared: Vec<ClearedDiagnostic>,
}

impl DiagnosticDelta {
    pub fn is_empty(&self) -> bool {
        self.changed.is_empty() && self.cleared.is_empty()
    }

    /// Counts newly introduced or changed diagnostics treated as errors.
    pub fn new_error_count(&self) -> usize {
        self.changed
            .iter()
            .filter(|rec| {
                matches!(
                    rec.diagnostic.severity,
                    None | Some(DiagnosticSeverity::Error)
                )
            })
            .count()
    }

    /// Counts previously reported diagnostics resolved by the latest edit.
    pub fn resolved_count(&self) -> usize {
        self.cleared.len()
    }

    /// Formats the delta concisely for LLM consumption, returning an empty string when unchanged.
    pub fn format_for_llm(&self) -> String {
        if self.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        let _ = writeln!(out, "Diagnostics delta for {}:", self.uri);
        for rec in &self.changed {
            let sev = rec
                .diagnostic
                .severity
                .map_or("diag", DiagnosticSeverity::label);
            let line = rec.diagnostic.range.start.line + 1;
            let col = rec.diagnostic.range.start.character + 1;
            let code = rec
                .diagnostic
                .code
                .as_ref()
                .map_or_else(String::new, |c| format!(" [{}]", c.as_key()));
            let source = rec
                .diagnostic
                .source
                .as_deref()
                .map_or_else(String::new, |s| format!(" ({s})"));
            let _ = writeln!(
                out,
                "  + {sev}{code}{source} {line}:{col}: {}",
                rec.diagnostic.message
            );
        }
        for cleared in &self.cleared {
            let line = cleared.key.range.start.line + 1;
            let col = cleared.key.range.start.character + 1;
            let _ = writeln!(
                out,
                "  - cleared {line}:{col}: {}",
                cleared.previous_message
            );
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TrackedEntry {
    diagnostic: Diagnostic,
    fingerprint: String,
}

#[derive(Debug, Clone, Default)]
struct UriState {
    uri_fingerprint: String,
    entries: BTreeMap<(DiagnosticKey, usize), TrackedEntry>,
}

/// Converts a filesystem path into a normalized `file://` URI, including Windows drive letters.
pub fn path_to_uri(path: &Path) -> String {
    let raw = path.to_string_lossy();
    normalize_path_str_to_uri(&raw)
}

/// Normalizes either an existing `file://` URI or a raw filesystem path into a canonical `file://` URI.
pub fn normalize_uri(uri_or_path: &str) -> String {
    if let Some(rest) = uri_or_path.strip_prefix("file://") {
        normalize_path_str_to_uri(rest)
    } else if uri_or_path.contains("://") {
        uri_or_path.to_string()
    } else {
        normalize_path_str_to_uri(uri_or_path)
    }
}

fn normalize_path_str_to_uri(raw: &str) -> String {
    let forward = raw.replace('\\', "/");
    let trimmed = forward.trim_start_matches('/');
    let mut chars = trimmed.chars();
    if let (Some(drive), Some(':')) = (chars.next(), chars.next())
        && drive.is_ascii_alphabetic()
    {
        let upper_drive = drive.to_ascii_uppercase();
        return format!("file:///{upper_drive}:{}", chars.as_str());
    }
    format!("file:///{trimmed}")
}

/// Computes the Blake3 fingerprint for a single [`Diagnostic`].
pub fn diagnostic_fingerprint(diag: &Diagnostic) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&diag.range.start.line.to_le_bytes());
    hasher.update(&diag.range.start.character.to_le_bytes());
    hasher.update(&diag.range.end.line.to_le_bytes());
    hasher.update(&diag.range.end.character.to_le_bytes());
    hasher.update(&[diag.severity.map_or(0, DiagnosticSeverity::as_u8)]);
    if let Some(code) = &diag.code {
        hasher.update(b"code:");
        hasher.update(code.as_key().as_bytes());
    }
    hasher.update(&[0]);
    if let Some(source) = &diag.source {
        hasher.update(b"src:");
        hasher.update(source.as_bytes());
    }
    hasher.update(&[0]);
    hasher.update(diag.message.as_bytes());
    hasher.finalize().to_hex().to_string()
}

/// Stateful per-URI diagnostics ledger that computes Blake3-fingerprinted deltas.
///
/// Repeated `publishDiagnostics` notifications with unchanged diagnostics produce an empty
/// [`DiagnosticDelta`], preventing redundant error tokens from reaching the LLM.
#[derive(Debug, Clone, Default)]
pub struct DiagnosticsLedger {
    uris: HashMap<String, UriState>,
}

impl DiagnosticsLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the stored diagnostics for `uri` and returns only newly introduced,
    /// mutated, or cleared diagnostics.
    pub fn update(&mut self, uri: &str, diagnostics: Vec<Diagnostic>) -> DiagnosticDelta {
        let norm_uri = normalize_uri(uri);

        let mut counts: HashMap<DiagnosticKey, usize> = HashMap::new();
        let mut next_entries: BTreeMap<(DiagnosticKey, usize), TrackedEntry> = BTreeMap::new();

        for diag in diagnostics {
            let key = DiagnosticKey::from_diagnostic(&diag);
            let occ = counts.entry(key.clone()).or_insert(0);
            let idx = *occ;
            *occ += 1;
            let fingerprint = diagnostic_fingerprint(&diag);
            next_entries.insert(
                (key, idx),
                TrackedEntry {
                    diagnostic: diag,
                    fingerprint,
                },
            );
        }

        let next_uri_fp = compute_uri_fingerprint(&next_entries);
        let prev_state = self.uris.get(&norm_uri);

        if let Some(prev) = prev_state
            && prev.uri_fingerprint == next_uri_fp
        {
            return DiagnosticDelta {
                uri: norm_uri,
                changed: Vec::new(),
                cleared: Vec::new(),
            };
        }

        let mut changed = Vec::new();
        let mut cleared = Vec::new();

        for (slot, next_entry) in &next_entries {
            let unchanged = prev_state
                .and_then(|prev| prev.entries.get(slot))
                .is_some_and(|prev_entry| prev_entry.fingerprint == next_entry.fingerprint);

            if !unchanged {
                changed.push(DiagnosticRecord {
                    uri: norm_uri.clone(),
                    diagnostic: next_entry.diagnostic.clone(),
                    fingerprint: next_entry.fingerprint.clone(),
                });
            }
        }

        if let Some(prev) = prev_state {
            for ((key, occ), prev_entry) in &prev.entries {
                if !next_entries.contains_key(&(key.clone(), *occ)) {
                    cleared.push(ClearedDiagnostic {
                        uri: norm_uri.clone(),
                        key: key.clone(),
                        previous_message: prev_entry.diagnostic.message.clone(),
                    });
                }
            }
        }

        if next_entries.is_empty() {
            self.uris.remove(&norm_uri);
        } else {
            self.uris.insert(
                norm_uri.clone(),
                UriState {
                    uri_fingerprint: next_uri_fp,
                    entries: next_entries,
                },
            );
        }

        DiagnosticDelta {
            uri: norm_uri,
            changed,
            cleared,
        }
    }

    /// Clears all stored diagnostics for `uri` and returns them as `cleared`.
    pub fn clear_uri(&mut self, uri: &str) -> DiagnosticDelta {
        self.update(uri, Vec::new())
    }

    /// Clears all tracked URIs from the ledger.
    pub fn clear_all(&mut self) {
        self.uris.clear();
    }

    /// Returns the currently tracked diagnostics for `uri`.
    pub fn current_diagnostics(&self, uri: &str) -> Vec<Diagnostic> {
        let norm_uri = normalize_uri(uri);
        self.uris.get(&norm_uri).map_or_else(Vec::new, |state| {
            state
                .entries
                .values()
                .map(|entry| entry.diagnostic.clone())
                .collect()
        })
    }

    /// Returns the Blake3 digest of the full diagnostic set currently tracked for `uri`.
    pub fn uri_fingerprint(&self, uri: &str) -> Option<&str> {
        let norm_uri = normalize_uri(uri);
        self.uris.get(&norm_uri).map(|s| s.uri_fingerprint.as_str())
    }

    /// Returns all URIs currently holding at least one tracked diagnostic.
    pub fn tracked_uris(&self) -> Vec<String> {
        let mut uris: Vec<String> = self.uris.keys().cloned().collect();
        uris.sort();
        uris
    }

    /// Returns the number of error-severity diagnostics currently tracked for `uri`.
    pub fn error_count(&self, uri: &str) -> usize {
        let norm_uri = normalize_uri(uri);
        self.uris.get(&norm_uri).map_or(0, |state| {
            state
                .entries
                .values()
                .filter(|entry| entry.diagnostic.severity == Some(DiagnosticSeverity::Error))
                .count()
        })
    }
}

fn compute_uri_fingerprint(entries: &BTreeMap<(DiagnosticKey, usize), TrackedEntry>) -> String {
    let mut hasher = blake3::Hasher::new();
    for ((_, occ), entry) in entries {
        hasher.update(&occ.to_le_bytes());
        hasher.update(entry.fingerprint.as_bytes());
        hasher.update(&[0xff]);
    }
    hasher.finalize().to_hex().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diag(line: u32, code: &str, source: &str, msg: &str) -> Diagnostic {
        Diagnostic {
            range: Range::new(Position::new(line, 0), Position::new(line, 10)),
            severity: Some(DiagnosticSeverity::Error),
            code: Some(DiagnosticCode::String(code.to_string())),
            source: Some(source.to_string()),
            message: msg.to_string(),
        }
    }

    #[test]
    fn suppresses_unchanged_and_tracks_changed_and_cleared() {
        let mut ledger = DiagnosticsLedger::new();
        let uri = "file:///workspace/src/main.rs";

        let d1 = diag(10, "E0308", "rustc", "mismatched types: expected u32");
        let d2 = diag(20, "E0425", "rustc", "cannot find value `x`");

        let delta1 = ledger.update(uri, vec![d1.clone(), d2.clone()]);
        assert_eq!(delta1.changed.len(), 2);
        assert!(delta1.cleared.is_empty());

        // Identical second notification yields empty delta.
        let delta2 = ledger.update(uri, vec![d1.clone(), d2]);
        assert!(delta2.is_empty());

        // Mutate d1 message and clear d2, add d3.
        let d1_mut = diag(10, "E0308", "rustc", "mismatched types: expected i64");
        let d3 = diag(30, "E0277", "rustc", "trait bound not satisfied");

        let delta3 = ledger.update(uri, vec![d1_mut, d3]);
        assert_eq!(delta3.changed.len(), 2);
        assert_eq!(delta3.cleared.len(), 1);
        assert_eq!(delta3.cleared[0].key.code.as_deref(), Some("E0425"));

        let rendered = delta3.format_for_llm();
        assert!(rendered.contains("E0308"));
        assert!(rendered.contains("cleared 21:1"));
    }

    #[test]
    fn normalizes_windows_drive_paths_and_uris() {
        assert_eq!(
            path_to_uri(Path::new(r"C:\repo\src\lib.rs")),
            "file:///C:/repo/src/lib.rs"
        );
        assert_eq!(
            normalize_uri(r"file://c:\repo\src\lib.rs"),
            "file:///C:/repo/src/lib.rs"
        );
        assert_eq!(
            normalize_uri("/home/user/repo/src/lib.rs"),
            "file:///home/user/repo/src/lib.rs"
        );
    }

    #[test]
    fn clearing_uri_empties_state_and_reports_cleared() {
        let mut ledger = DiagnosticsLedger::new();
        let uri = "/tmp/test.rs";
        ledger.update(uri, vec![diag(1, "E0001", "rustc", "boom")]);
        assert_eq!(ledger.error_count(uri), 1);

        let cleared = ledger.clear_uri(uri);
        assert!(cleared.changed.is_empty());
        assert_eq!(cleared.cleared.len(), 1);
        assert_eq!(ledger.error_count(uri), 0);
        assert!(ledger.tracked_uris().is_empty());
    }
}
