use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use chrono::Utc;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

use crate::error::OmpError;

const REDACTED_MARKER: &str = "[REDACTED]";

#[derive(Debug, Error)]
pub enum VfsError {
    #[error("path escapes workspace boundary: {0}")]
    UnsafePath(String),

    #[error("invalid workspace path: {0}")]
    InvalidPath(String),

    #[error("file not found in VFS or workspace: {0}")]
    NotFound(String),

    #[error("path conflict between file and directory: {0}")]
    PathConflict(String),

    #[error("file is not valid UTF-8: {0}")]
    InvalidUtf8(String),

    #[error("snapshot not found: {0}")]
    SnapshotNotFound(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
}

impl From<VfsError> for OmpError {
    fn from(err: VfsError) -> Self {
        match err {
            VfsError::UnsafePath(path) => Self::UnsafePath(path),
            VfsError::Io(io_err) => Self::Io(io_err),
            VfsError::Sqlite(sql_err) => Self::Sqlite(sql_err),
            other => Self::Session(other.to_string()),
        }
    }
}

pub type VfsResult<T> = std::result::Result<T, VfsError>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum OverlayEntry {
    File(Vec<u8>),
    Deleted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeltaKind {
    Created,
    Modified,
    Deleted,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfsDelta {
    pub path: PathBuf,
    pub kind: DeltaKind,
    pub before_hash: Option<String>,
    pub after_hash: Option<String>,
    pub before_bytes: usize,
    pub after_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommitReport {
    pub written: Vec<PathBuf>,
    pub deleted: Vec<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfsDirEntry {
    pub name: String,
    pub path: PathBuf,
    pub is_dir: bool,
}

/// In-memory Copy-on-Write (`SpeculativeVfs`) overlay over a workspace directory.
///
/// Reads fall back to disk without mutating the overlay; writes, renames, and
/// deletes remain strictly in memory until [`SpeculativeVfs::commit`] or
/// [`SpeculativeVfs::materialize_to`] is invoked.
#[derive(Debug, Clone)]
pub struct SpeculativeVfs {
    workspace_root: PathBuf,
    overlay: BTreeMap<PathBuf, OverlayEntry>,
}

impl SpeculativeVfs {
    /// Creates a new `CoW` overlay anchored at `workspace_root`.
    pub fn new(workspace_root: impl AsRef<Path>) -> VfsResult<Self> {
        let root = canonical_or_abs_root(workspace_root.as_ref())?;
        Ok(Self {
            workspace_root: root,
            overlay: BTreeMap::new(),
        })
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Forks an independent in-memory Copy-on-Write branch sharing no future mutations.
    #[must_use]
    pub fn fork(&self) -> Self {
        Self {
            workspace_root: self.workspace_root.clone(),
            overlay: self.overlay.clone(),
        }
    }

    pub fn is_dirty(&self) -> bool {
        !self.overlay.is_empty()
    }

    pub fn dirty_paths(&self) -> Vec<PathBuf> {
        self.overlay.keys().cloned().collect()
    }

    /// Discards all speculative overlay mutations without touching disk.
    pub fn discard(&mut self) {
        self.overlay.clear();
    }

    pub fn exists(&self, path: impl AsRef<Path>) -> VfsResult<bool> {
        let rel = normalize_file_rel_path(&self.workspace_root, path.as_ref())?;
        match self.overlay.get(&rel) {
            Some(OverlayEntry::File(_)) => Ok(true),
            Some(OverlayEntry::Deleted) => Ok(false),
            None => Ok(self.workspace_root.join(&rel).is_file()),
        }
    }

    pub fn read_bytes(&self, path: impl AsRef<Path>) -> VfsResult<Vec<u8>> {
        let rel = normalize_file_rel_path(&self.workspace_root, path.as_ref())?;
        match self.overlay.get(&rel) {
            Some(OverlayEntry::File(bytes)) => Ok(bytes.clone()),
            Some(OverlayEntry::Deleted) => Err(VfsError::NotFound(slash_path(&rel))),
            None => {
                let full = self.workspace_root.join(&rel);
                if !full.is_file() {
                    return Err(VfsError::NotFound(slash_path(&rel)));
                }
                Ok(fs::read(&full)?)
            }
        }
    }

    pub fn read_to_string(&self, path: impl AsRef<Path>) -> VfsResult<String> {
        let rel = normalize_file_rel_path(&self.workspace_root, path.as_ref())?;
        let bytes = self.read_bytes(&rel)?;
        String::from_utf8(bytes).map_err(|_| VfsError::InvalidUtf8(slash_path(&rel)))
    }

    /// Reads a file through the overlay and masks `.env` secrets and API keys before LLM exposure.
    pub fn read_to_string_masked(
        &self,
        path: impl AsRef<Path>,
        masker: &SecretMasker,
    ) -> VfsResult<String> {
        let rel = normalize_file_rel_path(&self.workspace_root, path.as_ref())?;
        let raw = self.read_to_string(&rel)?;
        Ok(masker.mask_file_content(&rel, &raw))
    }

    pub fn write_bytes(
        &mut self,
        path: impl AsRef<Path>,
        content: impl Into<Vec<u8>>,
    ) -> VfsResult<()> {
        let rel = normalize_file_rel_path(&self.workspace_root, path.as_ref())?;
        self.ensure_no_path_conflict(&rel)?;
        self.overlay.insert(rel, OverlayEntry::File(content.into()));
        Ok(())
    }

    pub fn write_str(&mut self, path: impl AsRef<Path>, content: impl AsRef<str>) -> VfsResult<()> {
        self.write_bytes(path, content.as_ref().as_bytes().to_vec())
    }

    pub fn delete(&mut self, path: impl AsRef<Path>) -> VfsResult<()> {
        let rel = normalize_file_rel_path(&self.workspace_root, path.as_ref())?;
        if !self.exists(&rel)? {
            return Err(VfsError::NotFound(slash_path(&rel)));
        }
        if self.workspace_root.join(&rel).is_file() {
            self.overlay.insert(rel, OverlayEntry::Deleted);
        } else {
            // File only existed in the speculative overlay.
            self.overlay.remove(&rel);
        }
        Ok(())
    }

    pub fn rename(&mut self, from: impl AsRef<Path>, to: impl AsRef<Path>) -> VfsResult<()> {
        let from_rel = normalize_file_rel_path(&self.workspace_root, from.as_ref())?;
        let to_rel = normalize_file_rel_path(&self.workspace_root, to.as_ref())?;
        let bytes = self.read_bytes(&from_rel)?;
        if from_rel == to_rel {
            return Ok(());
        }
        self.ensure_no_path_conflict(&to_rel)?;
        self.delete(&from_rel)?;
        self.overlay.insert(to_rel, OverlayEntry::File(bytes));
        Ok(())
    }

    /// Returns all visible workspace-relative file paths across disk + `CoW` overlay.
    pub fn list_files(&self) -> VfsResult<Vec<PathBuf>> {
        let mut files = BTreeSet::new();
        walk_workspace_files(&self.workspace_root, &self.workspace_root, &[], &mut files)?;
        for (rel, entry) in &self.overlay {
            match entry {
                OverlayEntry::File(_) => {
                    files.insert(rel.clone());
                }
                OverlayEntry::Deleted => {
                    files.remove(rel);
                }
            }
        }
        Ok(files.into_iter().collect())
    }

    /// Lists direct children (files and virtual/disk directories) under `dir`.
    pub fn list_dir(&self, dir: impl AsRef<Path>) -> VfsResult<Vec<VfsDirEntry>> {
        let rel_dir = normalize_dir_rel_path(&self.workspace_root, dir.as_ref())?;
        let all_files = self.list_files()?;
        let mut dirs = BTreeSet::new();
        let mut files = BTreeSet::new();

        for file_rel in all_files {
            let Ok(tail) = file_rel.strip_prefix(&rel_dir) else {
                continue;
            };
            let mut comps = tail.components();
            if let Some(Component::Normal(first)) = comps.next() {
                let name = first.to_string_lossy().to_string();
                if comps.next().is_some() {
                    dirs.insert(name);
                } else {
                    files.insert(name);
                }
            }
        }

        let mut entries = Vec::with_capacity(dirs.len() + files.len());
        for d in dirs {
            entries.push(VfsDirEntry {
                path: rel_dir.join(&d),
                name: d,
                is_dir: true,
            });
        }
        for f in files {
            entries.push(VfsDirEntry {
                path: rel_dir.join(&f),
                name: f,
                is_dir: false,
            });
        }
        Ok(entries)
    }

    /// Computes exact per-file deltas between disk baseline and current `CoW` overlay.
    pub fn diff(&self) -> VfsResult<Vec<VfsDelta>> {
        let mut deltas = Vec::with_capacity(self.overlay.len());
        for (rel, entry) in &self.overlay {
            let disk_path = self.workspace_root.join(rel);
            let disk_bytes = if disk_path.is_file() {
                Some(fs::read(&disk_path)?)
            } else {
                None
            };
            match entry {
                OverlayEntry::File(new_bytes) => {
                    let kind = if disk_bytes.is_some() {
                        DeltaKind::Modified
                    } else {
                        DeltaKind::Created
                    };
                    deltas.push(VfsDelta {
                        path: rel.clone(),
                        kind,
                        before_hash: disk_bytes.as_deref().map(blake3_hex),
                        after_hash: Some(blake3_hex(new_bytes)),
                        before_bytes: disk_bytes.as_ref().map_or(0, Vec::len),
                        after_bytes: new_bytes.len(),
                    });
                }
                OverlayEntry::Deleted => {
                    deltas.push(VfsDelta {
                        path: rel.clone(),
                        kind: DeltaKind::Deleted,
                        before_hash: disk_bytes.as_deref().map(blake3_hex),
                        after_hash: None,
                        before_bytes: disk_bytes.as_ref().map_or(0, Vec::len),
                        after_bytes: 0,
                    });
                }
            }
        }
        Ok(deltas)
    }

    /// Materializes the complete merged `CoW` view into `dest_root` for speculative test runs
    /// without mutating the underlying workspace on disk.
    pub fn materialize_to(&self, dest_root: impl AsRef<Path>) -> VfsResult<()> {
        let dest = dest_root.as_ref();
        fs::create_dir_all(dest)?;
        for rel in self.list_files()? {
            let bytes = self.read_bytes(&rel)?;
            let target = dest.join(&rel);
            write_bytes_atomic(&target, &bytes)?;
        }
        Ok(())
    }

    /// Atomically commits overlay creations, updates, and deletions to the workspace on disk.
    pub fn commit(&mut self) -> VfsResult<CommitReport> {
        let mut written = Vec::new();
        let mut deleted = Vec::new();

        for (rel, entry) in &self.overlay {
            let full = self.workspace_root.join(rel);
            match entry {
                OverlayEntry::File(bytes) => {
                    write_bytes_atomic(&full, bytes)?;
                    written.push(rel.clone());
                }
                OverlayEntry::Deleted => {
                    if full.is_file() {
                        fs::remove_file(&full)?;
                        prune_empty_parents(&full, &self.workspace_root);
                    }
                    deleted.push(rel.clone());
                }
            }
        }

        self.overlay.clear();
        Ok(CommitReport { written, deleted })
    }

    fn ensure_no_path_conflict(&self, rel: &Path) -> VfsResult<()> {
        // Check that no ancestor path is an existing file.
        let mut ancestor = PathBuf::new();
        if let Some(parent) = rel.parent() {
            for comp in parent.components() {
                ancestor.push(comp);
                if self.exists(&ancestor)? {
                    return Err(VfsError::PathConflict(slash_path(&ancestor)));
                }
            }
        }
        // Check that `rel` is not a prefix of any active overlay file.
        for (existing, entry) in &self.overlay {
            if matches!(entry, OverlayEntry::File(_))
                && existing != rel
                && existing.starts_with(rel)
            {
                return Err(VfsError::PathConflict(slash_path(rel)));
            }
        }
        // Check disk directory conflict only under `rel` itself (avoiding full workspace walk).
        let disk_target = self.workspace_root.join(rel);
        if disk_target.is_dir() {
            let mut sub_files = BTreeSet::new();
            walk_workspace_files(&self.workspace_root, &disk_target, &[], &mut sub_files)?;
            let any_surviving = sub_files
                .iter()
                .any(|f| !matches!(self.overlay.get(f), Some(OverlayEntry::Deleted)));
            if any_surviving {
                return Err(VfsError::PathConflict(slash_path(rel)));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSnapshotEntry {
    pub path: PathBuf,
    pub blake3_hash: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnSnapshot {
    pub id: String,
    pub turn_index: usize,
    pub parent_id: Option<String>,
    pub label: String,
    pub session_node_id: Option<String>,
    pub created_at: String,
    pub files: BTreeMap<PathBuf, FileSnapshotEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewindReport {
    pub target_snapshot_id: String,
    pub target_turn_index: usize,
    pub session_node_id: Option<String>,
    pub restored: Vec<PathBuf>,
    pub deleted: Vec<PathBuf>,
    pub unchanged: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotDiffEntry {
    pub path: PathBuf,
    pub kind: DeltaKind,
}

/// Git-independent `SQLite` content-addressed snapshot store for turn-level snapshots and rewind.
///
/// Captures all workspace files (including untracked files) via Blake3-deduplicated blobs
/// and can rewind disk state or project snapshots into a [`SpeculativeVfs`].
pub struct TimeTravelStore {
    workspace_root: PathBuf,
    conn: Connection,
    ignored_rel_paths: Vec<PathBuf>,
}

impl TimeTravelStore {
    /// Opens a persistent snapshot store backed by `db_path` for `workspace_root`.
    pub fn open(workspace_root: impl AsRef<Path>, db_path: impl AsRef<Path>) -> VfsResult<Self> {
        let root = canonical_or_abs_root(workspace_root.as_ref())?;
        let db = db_path.as_ref();
        if let Some(parent) = db.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;

        let mut ignored = Vec::new();
        if let Ok(rel_db) = normalize_file_rel_path(&root, db) {
            let base = slash_path(&rel_db);
            ignored.push(rel_db);
            ignored.push(PathBuf::from(format!("{base}-wal")));
            ignored.push(PathBuf::from(format!("{base}-shm")));
            ignored.push(PathBuf::from(format!("{base}-journal")));
        }

        let store = Self {
            workspace_root: root,
            conn,
            ignored_rel_paths: ignored,
        };
        store.init_schema()?;
        Ok(store)
    }

    /// Opens an in-memory snapshot store for `workspace_root`.
    pub fn open_in_memory(workspace_root: impl AsRef<Path>) -> VfsResult<Self> {
        let root = canonical_or_abs_root(workspace_root.as_ref())?;
        let conn = Connection::open_in_memory()?;
        let store = Self {
            workspace_root: root,
            conn,
            ignored_rel_paths: Vec::new(),
        };
        store.init_schema()?;
        Ok(store)
    }

    /// Adds a workspace-relative path or directory prefix to exclude from snapshots.
    pub fn ignore_path(&mut self, rel_path: impl AsRef<Path>) -> VfsResult<()> {
        let rel = normalize_file_rel_path(&self.workspace_root, rel_path.as_ref())?;
        if !self.ignored_rel_paths.contains(&rel) {
            self.ignored_rel_paths.push(rel);
        }
        Ok(())
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    fn init_schema(&self) -> VfsResult<()> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS blobs (
                hash TEXT PRIMARY KEY,
                content BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS snapshots (
                id TEXT PRIMARY KEY,
                turn_index INTEGER NOT NULL,
                parent_id TEXT,
                label TEXT NOT NULL,
                session_node_id TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS snapshot_files (
                snapshot_id TEXT NOT NULL,
                rel_path TEXT NOT NULL,
                blob_hash TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                PRIMARY KEY (snapshot_id, rel_path)
            );
            CREATE TABLE IF NOT EXISTS store_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );",
        )?;
        Ok(())
    }

    /// Captures a full workspace snapshot directly from disk (including untracked files).
    pub fn capture_disk(
        &self,
        label: impl Into<String>,
        session_node_id: Option<&str>,
    ) -> VfsResult<TurnSnapshot> {
        let mut files = BTreeSet::new();
        walk_workspace_files(
            &self.workspace_root,
            &self.workspace_root,
            &self.ignored_rel_paths,
            &mut files,
        )?;

        let mut entries = Vec::with_capacity(files.len());
        for rel in files {
            let bytes = fs::read(self.workspace_root.join(&rel))?;
            entries.push((rel, bytes));
        }
        self.record_snapshot_entries(label.into(), session_node_id, entries)
    }

    /// Captures a snapshot from an uncommitted [`SpeculativeVfs`] state.
    pub fn capture_vfs(
        &self,
        vfs: &SpeculativeVfs,
        label: impl Into<String>,
        session_node_id: Option<&str>,
    ) -> VfsResult<TurnSnapshot> {
        let mut entries = Vec::new();
        for rel in vfs.list_files()? {
            if is_ignored_rel(&rel, &self.ignored_rel_paths) {
                continue;
            }
            let bytes = vfs.read_bytes(&rel)?;
            entries.push((rel, bytes));
        }
        self.record_snapshot_entries(label.into(), session_node_id, entries)
    }

    fn record_snapshot_entries(
        &self,
        label: String,
        session_node_id: Option<&str>,
        entries: Vec<(PathBuf, Vec<u8>)>,
    ) -> VfsResult<TurnSnapshot> {
        let parent_id = self.head_snapshot_id()?;
        let turn_index = self.next_turn_index()?;
        let id = Uuid::new_v4().to_string();
        let created_at = Utc::now().to_rfc3339();
        let mut files = BTreeMap::new();

        self.conn.execute(
            "INSERT INTO snapshots (id, turn_index, parent_id, label, session_node_id, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                id,
                i64::try_from(turn_index).unwrap_or(i64::MAX),
                parent_id,
                label,
                session_node_id,
                created_at
            ],
        )?;

        for (rel, bytes) in entries {
            let hash = blake3_hex(&bytes);
            let size_bytes = bytes.len() as u64;
            let rel_str = slash_path(&rel);

            self.conn.execute(
                "INSERT OR IGNORE INTO blobs (hash, content) VALUES (?1, ?2)",
                params![hash, bytes],
            )?;
            self.conn.execute(
                "INSERT INTO snapshot_files (snapshot_id, rel_path, blob_hash, size_bytes)
                 VALUES (?1, ?2, ?3, ?4)",
                params![
                    id,
                    rel_str,
                    hash,
                    i64::try_from(size_bytes).unwrap_or(i64::MAX)
                ],
            )?;

            files.insert(
                rel.clone(),
                FileSnapshotEntry {
                    path: rel,
                    blake3_hash: hash,
                    size_bytes,
                },
            );
        }

        self.set_meta("head_snapshot_id", &id)?;
        self.set_meta("next_turn_index", &(turn_index + 1).to_string())?;

        Ok(TurnSnapshot {
            id,
            turn_index,
            parent_id,
            label,
            session_node_id: session_node_id.map(str::to_string),
            created_at,
            files,
        })
    }

    pub fn head_snapshot_id(&self) -> VfsResult<Option<String>> {
        self.get_meta("head_snapshot_id")
    }

    pub fn head_snapshot(&self) -> VfsResult<Option<TurnSnapshot>> {
        let Some(id) = self.head_snapshot_id()? else {
            return Ok(None);
        };
        self.get_snapshot(&id).map(Some)
    }

    pub fn get_snapshot(&self, snapshot_id: &str) -> VfsResult<TurnSnapshot> {
        type SnapshotHeader = (i64, Option<String>, String, Option<String>, String);
        let row: Option<SnapshotHeader> = self
            .conn
            .query_row(
                "SELECT turn_index, parent_id, label, session_node_id, created_at
                 FROM snapshots WHERE id = ?1",
                params![snapshot_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;

        let Some((turn_raw, parent_id, label, session_node_id, created_at)) = row else {
            return Err(VfsError::SnapshotNotFound(snapshot_id.to_string()));
        };

        let mut stmt = self.conn.prepare(
            "SELECT rel_path, blob_hash, size_bytes FROM snapshot_files WHERE snapshot_id = ?1",
        )?;
        let file_rows = stmt.query_map(params![snapshot_id], |r| {
            let rel: String = r.get(0)?;
            let hash: String = r.get(1)?;
            let size: i64 = r.get(2)?;
            Ok((rel, hash, size))
        })?;

        let mut files = BTreeMap::new();
        for item in file_rows {
            let (rel_str, blake3_hash, size) = item?;
            let path = path_from_slash(&rel_str);
            files.insert(
                path.clone(),
                FileSnapshotEntry {
                    path,
                    blake3_hash,
                    size_bytes: size.max(0) as u64,
                },
            );
        }

        Ok(TurnSnapshot {
            id: snapshot_id.to_string(),
            turn_index: turn_raw.max(0) as usize,
            parent_id,
            label,
            session_node_id,
            created_at,
            files,
        })
    }

    pub fn list_snapshots(&self) -> VfsResult<Vec<TurnSnapshot>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id FROM snapshots ORDER BY turn_index ASC")?;
        let ids: Vec<String> = stmt
            .query_map([], |r| r.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        ids.into_iter().map(|id| self.get_snapshot(&id)).collect()
    }

    /// Rewinds the disk workspace to `snapshot_id`, restoring modified/deleted files
    /// and deleting untracked files introduced after that snapshot.
    pub fn rewind_to(&self, snapshot_id: &str) -> VfsResult<RewindReport> {
        let target = self.get_snapshot(snapshot_id)?;
        let mut current_files = BTreeSet::new();
        walk_workspace_files(
            &self.workspace_root,
            &self.workspace_root,
            &self.ignored_rel_paths,
            &mut current_files,
        )?;

        let mut deleted = Vec::new();
        for rel in &current_files {
            if !target.files.contains_key(rel) {
                let full = self.workspace_root.join(rel);
                if full.is_file() {
                    fs::remove_file(&full)?;
                    prune_empty_parents(&full, &self.workspace_root);
                    deleted.push(rel.clone());
                }
            }
        }

        let mut restored = Vec::new();
        let mut unchanged = 0usize;

        for (rel, entry) in &target.files {
            let full = self.workspace_root.join(rel);
            let same_on_disk = if full.is_file() {
                let current_bytes = fs::read(&full)?;
                blake3_hex(&current_bytes) == entry.blake3_hash
            } else {
                false
            };

            if same_on_disk {
                unchanged += 1;
            } else {
                let blob = self.load_blob(&entry.blake3_hash)?;
                write_bytes_atomic(&full, &blob)?;
                restored.push(rel.clone());
            }
        }

        self.set_meta("head_snapshot_id", snapshot_id)?;

        Ok(RewindReport {
            target_snapshot_id: target.id,
            target_turn_index: target.turn_index,
            session_node_id: target.session_node_id,
            restored,
            deleted,
            unchanged,
        })
    }

    /// Rewinds to the latest snapshot matching `turn_index`.
    pub fn rewind_to_turn(&self, turn_index: usize) -> VfsResult<RewindReport> {
        let id: Option<String> = self
            .conn
            .query_row(
                "SELECT id FROM snapshots WHERE turn_index = ?1 ORDER BY rowid DESC LIMIT 1",
                params![i64::try_from(turn_index).unwrap_or(i64::MAX)],
                |r| r.get(0),
            )
            .optional()?;
        let Some(snapshot_id) = id else {
            return Err(VfsError::SnapshotNotFound(format!("turn {turn_index}")));
        };
        self.rewind_to(&snapshot_id)
    }

    /// Rewinds to the snapshot paired with `session_node_id`.
    pub fn rewind_to_session_node(&self, session_node_id: &str) -> VfsResult<RewindReport> {
        let id: Option<String> = self
            .conn
            .query_row(
                "SELECT id FROM snapshots WHERE session_node_id = ?1 ORDER BY turn_index DESC LIMIT 1",
                params![session_node_id],
                |r| r.get(0),
            )
            .optional()?;
        let Some(snapshot_id) = id else {
            return Err(VfsError::SnapshotNotFound(format!(
                "session_node_id={session_node_id}"
            )));
        };
        self.rewind_to(&snapshot_id)
    }

    /// Projects `snapshot_id` into a [`SpeculativeVfs`] overlay without modifying disk.
    pub fn restore_to_vfs(&self, snapshot_id: &str) -> VfsResult<SpeculativeVfs> {
        let target = self.get_snapshot(snapshot_id)?;
        let mut vfs = SpeculativeVfs::new(&self.workspace_root)?;
        let disk_files = vfs.list_files()?;

        for rel in disk_files {
            if is_ignored_rel(&rel, &self.ignored_rel_paths) {
                continue;
            }
            if !target.files.contains_key(&rel) {
                vfs.delete(&rel)?;
            }
        }

        for (rel, entry) in &target.files {
            let full = self.workspace_root.join(rel);
            let same_on_disk = if full.is_file() {
                let bytes = fs::read(&full)?;
                blake3_hex(&bytes) == entry.blake3_hash
            } else {
                false
            };
            if !same_on_disk {
                let blob = self.load_blob(&entry.blake3_hash)?;
                vfs.write_bytes(rel, blob)?;
            }
        }

        Ok(vfs)
    }

    /// Computes file-level diffs between two stored snapshots.
    pub fn diff_snapshots(&self, from_id: &str, to_id: &str) -> VfsResult<Vec<SnapshotDiffEntry>> {
        let from = self.get_snapshot(from_id)?;
        let to = self.get_snapshot(to_id)?;
        let mut diffs = Vec::new();

        for (path, from_entry) in &from.files {
            match to.files.get(path) {
                None => diffs.push(SnapshotDiffEntry {
                    path: path.clone(),
                    kind: DeltaKind::Deleted,
                }),
                Some(to_entry) if to_entry.blake3_hash != from_entry.blake3_hash => {
                    diffs.push(SnapshotDiffEntry {
                        path: path.clone(),
                        kind: DeltaKind::Modified,
                    });
                }
                Some(_) => {}
            }
        }
        for path in to.files.keys() {
            if !from.files.contains_key(path) {
                diffs.push(SnapshotDiffEntry {
                    path: path.clone(),
                    kind: DeltaKind::Created,
                });
            }
        }

        diffs.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(diffs)
    }

    fn load_blob(&self, hash: &str) -> VfsResult<Vec<u8>> {
        let bytes: Option<Vec<u8>> = self
            .conn
            .query_row(
                "SELECT content FROM blobs WHERE hash = ?1",
                params![hash],
                |r| r.get(0),
            )
            .optional()?;
        bytes.ok_or_else(|| VfsError::SnapshotNotFound(format!("blob {hash}")))
    }

    fn next_turn_index(&self) -> VfsResult<usize> {
        let raw = self.get_meta("next_turn_index")?;
        Ok(raw.and_then(|s| s.parse::<usize>().ok()).unwrap_or(0))
    }

    fn get_meta(&self, key: &str) -> VfsResult<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT value FROM store_meta WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?)
    }

    fn set_meta(&self, key: &str, value: &str) -> VfsResult<()> {
        self.conn.execute(
            "INSERT INTO store_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixRule {
    prefix: String,
    min_body_len: usize,
    require_entropy_or_long_boat: bool,
    require_digit_or_long_sk: bool,
    uppercase_alnum_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionResult {
    pub text: String,
    pub redactions: usize,
}

/// Automatic redactor for `.env` secret values and API key tokens before LLM prompt assembly.
#[derive(Debug, Clone)]
pub struct SecretMasker {
    literal_secrets: Vec<String>,
    prefix_rules: Vec<PrefixRule>,
}

impl Default for SecretMasker {
    fn default() -> Self {
        Self::new()
    }
}

impl SecretMasker {
    pub fn new() -> Self {
        Self {
            literal_secrets: Vec::new(),
            prefix_rules: vec![
                PrefixRule {
                    prefix: "boat_".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: true,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "sk-".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: true,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "ghp_".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "gho_".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "ghu_".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "ghs_".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "ghr_".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "github_pat_".to_string(),
                    min_body_len: 8,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "AIza".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "xai-".to_string(),
                    min_body_len: 6,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: false,
                },
                PrefixRule {
                    prefix: "AKIA".to_string(),
                    min_body_len: 12,
                    require_entropy_or_long_boat: false,
                    require_digit_or_long_sk: false,
                    uppercase_alnum_only: true,
                },
            ],
        }
    }

    pub fn secret_count(&self) -> usize {
        self.literal_secrets.len()
    }

    /// Registers an exact literal secret string to be redacted across arbitrary prompt text.
    pub fn add_secret(&mut self, secret: impl Into<String>) {
        let s = secret.into();
        if s.is_empty() || s == REDACTED_MARKER {
            return;
        }
        if !self.literal_secrets.contains(&s) {
            self.literal_secrets.push(s);
            // Longest-first order ensures prefix substrings never eclipse full secrets.
            self.literal_secrets
                .sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        }
    }

    /// Registers an additional API key prefix pattern (e.g., `"glpat-"`).
    pub fn add_prefix_pattern(&mut self, prefix: impl Into<String>, min_body_len: usize) {
        let prefix = prefix.into();
        if prefix.is_empty() {
            return;
        }
        self.prefix_rules.push(PrefixRule {
            prefix,
            min_body_len: min_body_len.max(1),
            require_entropy_or_long_boat: false,
            require_digit_or_long_sk: false,
            uppercase_alnum_only: false,
        });
    }

    /// Extracts secret values from `.env` contents and registers them for prompt-wide masking.
    pub fn ingest_dotenv(&mut self, dotenv_content: &str) -> usize {
        let before = self.literal_secrets.len();
        for line in dotenv_content.lines() {
            if let Some((key, value)) = parse_dotenv_assignment(line)
                && should_register_dotenv_secret(key, &value)
            {
                self.add_secret(value);
            }
        }
        self.literal_secrets.len().saturating_sub(before)
    }

    pub fn ingest_dotenv_file(&mut self, path: &Path) -> VfsResult<usize> {
        let content = fs::read_to_string(path)?;
        Ok(self.ingest_dotenv(&content))
    }

    /// Scans `workspace_root` for `.env*` files and registers their secret values.
    pub fn ingest_workspace_dotenvs(&mut self, workspace_root: &Path) -> VfsResult<usize> {
        let root = canonical_or_abs_root(workspace_root)?;
        let mut files = BTreeSet::new();
        walk_workspace_files(&root, &root, &[], &mut files)?;
        let mut added = 0usize;
        for rel in files {
            if Self::is_dotenv_path(&rel) {
                let raw = fs::read(root.join(&rel))?;
                if let Ok(text) = String::from_utf8(raw) {
                    added += self.ingest_dotenv(&text);
                }
            }
        }
        Ok(added)
    }

    /// Scans a [`SpeculativeVfs`] overlay + disk for `.env*` files and registers their values.
    pub fn ingest_vfs_dotenvs(&mut self, vfs: &SpeculativeVfs) -> VfsResult<usize> {
        let mut added = 0usize;
        for rel in vfs.list_files()? {
            if Self::is_dotenv_path(&rel)
                && let Ok(text) = vfs.read_to_string(&rel)
            {
                added += self.ingest_dotenv(&text);
            }
        }
        Ok(added)
    }

    pub fn is_dotenv_path(path: &Path) -> bool {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            return false;
        };
        if name == ".env" {
            return true;
        }
        name.starts_with(".env.")
            && !matches!(name, ".env.example" | ".env.sample" | ".env.template")
    }

    /// Redacts all registered `.env` secrets and API key patterns in arbitrary text.
    pub fn mask_text(&self, input: &str) -> String {
        self.mask_text_with_stats(input).text
    }

    /// Redacts all registered `.env` secrets and API key patterns, returning redaction count.
    pub fn mask_text_with_stats(&self, input: &str) -> RedactionResult {
        if input.is_empty() {
            return RedactionResult {
                text: String::new(),
                redactions: 0,
            };
        }

        let mut spans: Vec<(usize, usize)> = Vec::new();
        self.collect_literal_spans(input, &mut spans);
        self.collect_prefix_spans(input, &mut spans);

        if spans.is_empty() {
            return RedactionResult {
                text: input.to_string(),
                redactions: 0,
            };
        }

        spans.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        for (start, end) in spans {
            if let Some(last) = merged.last_mut()
                && start <= last.1
            {
                if end > last.1 {
                    last.1 = end;
                }
                continue;
            }
            merged.push((start, end));
        }

        let mut out = String::with_capacity(input.len());
        let mut cursor = 0usize;
        for &(start, end) in &merged {
            out.push_str(&input[cursor..start]);
            out.push_str(REDACTED_MARKER);
            cursor = end;
        }
        out.push_str(&input[cursor..]);

        RedactionResult {
            text: out,
            redactions: merged.len(),
        }
    }

    /// Redacts all non-empty values in `.env` format while preserving keys and comments.
    pub fn mask_dotenv(&self, dotenv_content: &str) -> String {
        let mut lines = Vec::new();
        for raw_line in dotenv_content.split('\n') {
            let had_cr = raw_line.ends_with('\r');
            let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            let mut masked = mask_single_dotenv_line(line, self);
            if had_cr {
                masked.push('\r');
            }
            lines.push(masked);
        }
        lines.join("\n")
    }

    /// Applies `.env`-aware masking if `path` is a dotenv file, plus prompt-wide pattern masking.
    pub fn mask_file_content(&self, path: &Path, content: &str) -> String {
        if Self::is_dotenv_path(path) {
            self.mask_dotenv(content)
        } else {
            self.mask_text(content)
        }
    }

    fn collect_literal_spans(&self, input: &str, spans: &mut Vec<(usize, usize)>) {
        for secret in &self.literal_secrets {
            let mut offset = 0usize;
            while let Some(pos) = input[offset..].find(secret) {
                let start = offset + pos;
                let end = start + secret.len();
                spans.push((start, end));
                offset = end;
            }
        }
    }

    fn collect_prefix_spans(&self, input: &str, spans: &mut Vec<(usize, usize)>) {
        let bytes = input.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let prev_ok = i == 0 || !is_token_boundary_blocked(bytes[i - 1]);
            if !prev_ok {
                i = next_char_boundary(input, i + 1);
                continue;
            }

            let mut matched_end = None;
            for rule in &self.prefix_rules {
                if input[i..].starts_with(&rule.prefix)
                    && let Some(end) = match_prefix_rule(bytes, i, rule)
                {
                    matched_end = Some(end);
                    break;
                }
            }

            if let Some(end) = matched_end {
                spans.push((i, end));
                i = end;
            } else {
                i = next_char_boundary(input, i + 1);
            }
        }
    }
}

fn is_token_boundary_blocked(prev: u8) -> bool {
    prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'-'
}

fn next_char_boundary(s: &str, mut idx: usize) -> usize {
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn match_prefix_rule(bytes: &[u8], start: usize, rule: &PrefixRule) -> Option<usize> {
    let body_start = start + rule.prefix.len();
    let mut end = body_start;
    while end < bytes.len() && is_secret_body_byte(bytes[end], rule.uppercase_alnum_only) {
        end += 1;
    }
    let body = &bytes[body_start..end];
    if body.len() < rule.min_body_len {
        return None;
    }

    if rule.require_entropy_or_long_boat {
        let has_signal = body
            .iter()
            .any(|b| b.is_ascii_digit() || b.is_ascii_uppercase() || *b == b'-');
        if !has_signal && body.len() < 16 {
            return None;
        }
    }

    if rule.require_digit_or_long_sk {
        let has_digit = body.iter().any(u8::is_ascii_digit);
        let has_hyphen = body.contains(&b'-');
        if !has_digit && !has_hyphen && body.len() < 8 {
            return None;
        }
    }

    Some(end)
}

fn is_secret_body_byte(b: u8, uppercase_alnum_only: bool) -> bool {
    if uppercase_alnum_only {
        b.is_ascii_uppercase() || b.is_ascii_digit()
    } else {
        b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
    }
}

fn parse_dotenv_assignment(line: &str) -> Option<(&str, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let without_export = trimmed
        .strip_prefix("export")
        .filter(|rest| rest.starts_with(char::is_whitespace))
        .map_or(trimmed, str::trim_start);

    let (raw_key, raw_val) = without_export.split_once('=')?;
    let key = raw_key.trim();
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }

    let val = extract_dotenv_value(raw_val.trim());
    if val.is_empty() {
        return None;
    }
    Some((key, val))
}

fn extract_dotenv_value(raw_val: &str) -> String {
    if let Some(rest) = raw_val.strip_prefix('"') {
        return rest
            .split_once('"')
            .map_or_else(|| rest.to_string(), |(inner, _)| inner.to_string());
    }
    if let Some(rest) = raw_val.strip_prefix('\'') {
        return rest
            .split_once('\'')
            .map_or_else(|| rest.to_string(), |(inner, _)| inner.to_string());
    }
    let without_comment = raw_val.find(" #").map_or(raw_val, |idx| &raw_val[..idx]);
    without_comment.trim().to_string()
}

fn should_register_dotenv_secret(key: &str, value: &str) -> bool {
    let upper_key = key.to_ascii_uppercase();
    let sensitive_key = [
        "SECRET",
        "TOKEN",
        "KEY",
        "PASS",
        "PWD",
        "AUTH",
        "CREDENTIAL",
        "PRIVATE",
        "DSN",
        "SALT",
        "JWT",
        "API",
        "WEBHOOK",
        "DATABASE_URL",
    ]
    .iter()
    .any(|kw| upper_key.contains(kw));

    if sensitive_key {
        return value.len() >= 4;
    }

    let lower_val = value.to_ascii_lowercase();
    let trivial = matches!(
        lower_val.as_str(),
        "true"
            | "false"
            | "localhost"
            | "127.0.0.1"
            | "0.0.0.0"
            | "development"
            | "production"
            | "staging"
            | "testing"
            | "test"
            | "debug"
            | "info"
            | "warn"
            | "error"
    );
    !trivial && value.len() >= 8
}

fn mask_single_dotenv_line(line: &str, masker: &SecretMasker) -> String {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return masker.mask_text(line);
    }

    let indent_len = line.len() - line.trim_start().len();
    let indent = &line[..indent_len];
    let body = &line[indent_len..];

    let (export_prefix, assign_part) = if let Some(rest) = body
        .strip_prefix("export")
        .filter(|r| r.starts_with(char::is_whitespace))
    {
        ("export ", rest.trim_start())
    } else {
        ("", body)
    };

    let Some((raw_key, raw_val)) = assign_part.split_once('=') else {
        return masker.mask_text(line);
    };
    let key = raw_key.trim();
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return masker.mask_text(line);
    }

    let val_trimmed = raw_val.trim();
    let val_extracted = extract_dotenv_value(val_trimmed);
    if val_extracted.is_empty() {
        return line.to_string();
    }

    let trailing_comment = find_dotenv_trailing_comment(val_trimmed);
    match trailing_comment {
        Some(comment) => format!(
            "{indent}{export_prefix}{key}={REDACTED_MARKER} {}",
            masker.mask_text(comment)
        ),
        None => format!("{indent}{export_prefix}{key}={REDACTED_MARKER}"),
    }
}

fn find_dotenv_trailing_comment(val_trimmed: &str) -> Option<&str> {
    if let Some(rest) = val_trimmed.strip_prefix('"')
        && let Some((_, after_quote)) = rest.split_once('"')
    {
        let after = after_quote.trim_start();
        if after.starts_with('#') {
            return Some(after);
        }
        return None;
    }
    if let Some(rest) = val_trimmed.strip_prefix('\'')
        && let Some((_, after_quote)) = rest.split_once('\'')
    {
        let after = after_quote.trim_start();
        if after.starts_with('#') {
            return Some(after);
        }
        return None;
    }
    val_trimmed
        .find(" #")
        .map(|idx| val_trimmed[idx + 1..].trim_start())
}

fn canonical_or_abs_root(root: &Path) -> VfsResult<PathBuf> {
    if root.as_os_str().is_empty() {
        return Err(VfsError::InvalidPath("workspace root is empty".to_string()));
    }
    if root.exists() {
        Ok(fs::canonicalize(root)?)
    } else if root.is_absolute() {
        Ok(lexical_clean_abs(root))
    } else {
        Ok(lexical_clean_abs(&std::env::current_dir()?.join(root)))
    }
}

fn lexical_clean_abs(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn normalize_file_rel_path(workspace_root: &Path, input: &Path) -> VfsResult<PathBuf> {
    let rel = normalize_rel_inner(workspace_root, input)?;
    if rel.as_os_str().is_empty() {
        return Err(VfsError::InvalidPath(
            "path refers to workspace root".to_string(),
        ));
    }
    Ok(rel)
}

fn normalize_dir_rel_path(workspace_root: &Path, input: &Path) -> VfsResult<PathBuf> {
    if input.as_os_str().is_empty() || input == Path::new(".") {
        return Ok(PathBuf::new());
    }
    normalize_rel_inner(workspace_root, input)
}

fn normalize_rel_inner(workspace_root: &Path, input: &Path) -> VfsResult<PathBuf> {
    let stripped: PathBuf = if input.is_absolute() {
        if let Ok(rel) = input.strip_prefix(workspace_root) {
            rel.to_path_buf()
        } else if let Ok(canon_input) = fs::canonicalize(input)
            && let Ok(rel) = canon_input.strip_prefix(workspace_root)
        {
            rel.to_path_buf()
        } else {
            return Err(VfsError::UnsafePath(input.display().to_string()));
        }
    } else {
        input.to_path_buf()
    };

    let mut stack: Vec<std::ffi::OsString> = Vec::new();
    for comp in stripped.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if stack.pop().is_none() {
                    return Err(VfsError::UnsafePath(input.display().to_string()));
                }
            }
            Component::Normal(seg) => stack.push(seg.to_os_string()),
            Component::RootDir | Component::Prefix(_) => {
                return Err(VfsError::UnsafePath(input.display().to_string()));
            }
        }
    }

    let mut rel = PathBuf::new();
    for seg in stack {
        rel.push(&seg);
        let probe = workspace_root.join(&rel);
        if let Ok(meta) = fs::symlink_metadata(&probe)
            && meta.file_type().is_symlink()
        {
            let target = fs::canonicalize(&probe)
                .map_err(|_| VfsError::UnsafePath(input.display().to_string()))?;
            if !target.starts_with(workspace_root) {
                return Err(VfsError::UnsafePath(input.display().to_string()));
            }
        }
    }
    Ok(rel)
}

fn walk_workspace_files(
    workspace_root: &Path,
    current_dir: &Path,
    ignored_rel_paths: &[PathBuf],
    out: &mut BTreeSet<PathBuf>,
) -> VfsResult<()> {
    if !current_dir.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(current_dir)? {
        let entry = entry?;
        let path = entry.path();
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            let Ok(canon) = fs::canonicalize(&path) else {
                continue;
            };
            if !canon.starts_with(workspace_root) {
                continue;
            }
        }

        let rel = path
            .strip_prefix(workspace_root)
            .map(Path::to_path_buf)
            .map_err(|_| VfsError::UnsafePath(path.display().to_string()))?;

        if is_ignored_rel(&rel, ignored_rel_paths) {
            continue;
        }

        if path.is_dir() {
            walk_workspace_files(workspace_root, &path, ignored_rel_paths, out)?;
        } else if path.is_file() {
            out.insert(rel);
        }
    }
    Ok(())
}

fn is_ignored_rel(rel: &Path, extra_ignored: &[PathBuf]) -> bool {
    if let Some(Component::Normal(first)) = rel.components().next() {
        let s = first.to_string_lossy();
        if s == ".git" || s == ".omp" {
            return true;
        }
    }
    extra_ignored
        .iter()
        .any(|ign| rel == ign || rel.starts_with(ign))
}

fn write_bytes_atomic(target: &Path, bytes: &[u8]) -> VfsResult<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(".omp-tmp-{}", Uuid::new_v4());
    let tmp_path = parent.join(tmp_name);
    let write_result = (|| -> std::io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(VfsError::Io(err));
    }
    if let Err(err) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(VfsError::Io(err));
    }
    Ok(())
}

fn prune_empty_parents(file_path: &Path, workspace_root: &Path) {
    let mut cur = file_path.parent();
    while let Some(dir) = cur {
        if dir == workspace_root || !dir.starts_with(workspace_root) {
            break;
        }
        let is_empty = fs::read_dir(dir).is_ok_and(|mut rd| rd.next().is_none());
        if !is_empty || fs::remove_dir(dir).is_err() {
            break;
        }
        cur = dir.parent();
    }
}

fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn slash_path(path: &Path) -> String {
    path.components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn path_from_slash(raw: &str) -> PathBuf {
    let mut out = PathBuf::new();
    for seg in raw.split('/') {
        if !seg.is_empty() {
            out.push(seg);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn speculative_vfs_isolates_mutations_until_commit() {
        let dir = tempdir().expect("tempdir");
        fs::write(dir.path().join("lib.rs"), "pub fn v() -> u32 { 1 }\n").expect("seed");

        let mut vfs = SpeculativeVfs::new(dir.path()).expect("vfs");
        vfs.write_str("lib.rs", "pub fn v() -> u32 { 2 }\n")
            .expect("overwrite");
        vfs.write_str("sub/new.rs", "pub fn added() {}\n")
            .expect("create");

        // Disk remains untouched while overlay is uncommitted.
        assert_eq!(
            fs::read_to_string(dir.path().join("lib.rs")).expect("disk"),
            "pub fn v() -> u32 { 1 }\n"
        );
        assert!(!dir.path().join("sub/new.rs").exists());
        assert_eq!(
            vfs.read_to_string("lib.rs").expect("overlay read"),
            "pub fn v() -> u32 { 2 }\n"
        );

        let deltas = vfs.diff().expect("diff");
        assert_eq!(deltas.len(), 2);

        // Speculative materialization into separate directory for isolated test execution.
        let stage_dir = tempdir().expect("stage");
        vfs.materialize_to(stage_dir.path()).expect("materialize");
        assert_eq!(
            fs::read_to_string(stage_dir.path().join("sub/new.rs")).expect("staged"),
            "pub fn added() {}\n"
        );
        assert!(!dir.path().join("sub/new.rs").exists());

        // Fork isolates parallel speculative branch.
        let mut branch = vfs.fork();
        branch.delete("lib.rs").expect("delete on fork");
        assert!(!branch.exists("lib.rs").expect("deleted on fork"));
        assert!(vfs.exists("lib.rs").expect("intact on parent"));

        // Commit writes changes to real workspace.
        let report = vfs.commit().expect("commit");
        assert_eq!(report.written.len(), 2);
        assert!(!vfs.is_dirty());
        assert_eq!(
            fs::read_to_string(dir.path().join("lib.rs")).expect("committed"),
            "pub fn v() -> u32 { 2 }\n"
        );
        assert!(dir.path().join("sub/new.rs").is_file());
    }

    #[test]
    fn speculative_vfs_rejects_traversal_and_supports_discard() {
        let dir = tempdir().expect("tempdir");
        let mut vfs = SpeculativeVfs::new(dir.path()).expect("vfs");
        assert!(matches!(
            vfs.write_str("../escape.txt", "nope"),
            Err(VfsError::UnsafePath(_))
        ));
        assert!(matches!(
            vfs.read_bytes("/etc/passwd"),
            Err(VfsError::UnsafePath(_))
        ));

        vfs.write_str("temp.txt", "draft").expect("write");
        vfs.discard();
        assert!(!vfs.is_dirty());
        assert!(!vfs.exists("temp.txt").expect("discarded"));
    }

    #[test]
    fn time_travel_store_snapshots_and_rewinds_untracked_files() {
        let dir = tempdir().expect("tempdir");
        let db_path = dir.path().join(".omp/snapshots.db");
        fs::write(dir.path().join("tracked.rs"), "fn a() {}\n").expect("seed");

        let store = TimeTravelStore::open(dir.path(), &db_path).expect("open store");
        let snap0 = store.capture_disk("turn-0", Some("node-0")).expect("snap0");

        // Turn 1: modify tracked file AND create brand new untracked nested file.
        fs::write(dir.path().join("tracked.rs"), "fn b() {}\n").expect("modify");
        fs::create_dir_all(dir.path().join("untracked/nested")).expect("mkdir");
        fs::write(
            dir.path().join("untracked/nested/extra.txt"),
            "untracked payload",
        )
        .expect("untracked");
        let snap1 = store.capture_disk("turn-1", Some("node-1")).expect("snap1");
        assert_eq!(snap1.files.len(), 2);

        // Turn 2: delete tracked.rs and add another stray file.
        fs::remove_file(dir.path().join("tracked.rs")).expect("rm");
        fs::write(dir.path().join("stray.tmp"), "oops").expect("stray");

        // Rewind to turn 0: restores tracked.rs and deletes both untracked files.
        let report0 = store.rewind_to(&snap0.id).expect("rewind0");
        assert_eq!(report0.restored, vec![PathBuf::from("tracked.rs")]);
        assert!(
            report0
                .deleted
                .contains(&PathBuf::from("untracked/nested/extra.txt"))
        );
        assert!(report0.deleted.contains(&PathBuf::from("stray.tmp")));
        assert_eq!(
            fs::read_to_string(dir.path().join("tracked.rs")).expect("restored"),
            "fn a() {}\n"
        );
        assert!(!dir.path().join("untracked/nested/extra.txt").exists());
        assert!(!dir.path().join("stray.tmp").exists());

        // Non-destructive history allows jumping forward to turn 1 again!
        let report1 = store
            .rewind_to_session_node("node-1")
            .expect("rewind to node-1");
        assert_eq!(report1.target_turn_index, 1);
        assert_eq!(
            fs::read_to_string(dir.path().join("tracked.rs")).expect("turn1"),
            "fn b() {}\n"
        );
        assert_eq!(
            fs::read_to_string(dir.path().join("untracked/nested/extra.txt")).expect("untracked1"),
            "untracked payload"
        );
    }

    #[test]
    fn secret_masker_redacts_dotenv_and_api_key_patterns_without_false_positives() {
        let dotenv = "\
# Local secrets
BOAT_API_KEY=boat_live_9876543210
OPENAI_API_KEY=\"sk-proj-abcdef123456\"
GITHUB_TOKEN='ghp_SecretToken999'
GOOGLE_KEY=AIzaSyDummyKey123456
XAI_KEY=xai-secretkey98765
DB_PASS=hunter2_secret # database password
EMPTY_VAR=
PORT=8080
";
        let mut masker = SecretMasker::new();
        let added = masker.ingest_dotenv(dotenv);
        assert!(added >= 6);

        let masked_env = masker.mask_dotenv(dotenv);
        assert!(masked_env.contains("BOAT_API_KEY=[REDACTED]"));
        assert!(masked_env.contains("OPENAI_API_KEY=[REDACTED]"));
        assert!(masked_env.contains("DB_PASS=[REDACTED] # database password"));
        assert!(masked_env.contains("EMPTY_VAR="));
        assert!(!masked_env.contains("boat_live_9876543210"));
        assert!(!masked_env.contains("hunter2_secret"));

        // Prompt text containing inline secrets and normal code identifiers.
        let prompt = concat!(
            "let boat_config = BoatConfig::default(); ",
            "let task_name = \"task-123456\"; ",
            "let db = \"hunter2_secret\"; ",
            "curl -H 'Authorization: Bearer sk-ant-api03-xyz987654' ",
            "boat=boat_test_001122 ",
            "gh=ghp_AbCdEf123456 ",
            "goog=AIzaSyTestKey123 ",
            "xai=xai-AbCdEf123456"
        );
        let res = masker.mask_text_with_stats(prompt);
        assert_eq!(res.redactions, 6);
        assert!(res.text.contains("boat_config"));
        assert!(res.text.contains("task-123456"));
        assert!(!res.text.contains("hunter2_secret"));
        assert!(!res.text.contains("sk-ant-api03"));
        assert!(!res.text.contains("boat_test_001122"));
        assert!(!res.text.contains("ghp_AbCdEf"));
        assert!(!res.text.contains("AIzaSyTestKey"));
        assert!(!res.text.contains("xai-AbCdEf"));
    }

    #[test]
    fn time_travel_store_captures_vfs_and_diffs_snapshots() {
        let dir = tempdir().expect("tempdir");
        fs::write(dir.path().join("main.rs"), "fn main() {}\n").expect("seed");

        let store = TimeTravelStore::open_in_memory(dir.path()).expect("mem store");
        let s0 = store.capture_disk("base", None).expect("s0");

        let mut vfs = SpeculativeVfs::new(dir.path()).expect("vfs");
        vfs.write_str("main.rs", "fn main() { println!(\"hi\"); }\n")
            .expect("edit");
        vfs.write_str("extra.rs", "pub const N: usize = 1;\n")
            .expect("add");
        let s1 = store.capture_vfs(&vfs, "speculative", None).expect("s1");

        let diffs = store.diff_snapshots(&s0.id, &s1.id).expect("diff");
        assert_eq!(diffs.len(), 2);

        let projected = store.restore_to_vfs(&s1.id).expect("project");
        assert_eq!(
            projected
                .read_to_string("extra.rs")
                .expect("projected extra"),
            "pub const N: usize = 1;\n"
        );
        // Disk still reflects s0 until rewind_to/commit.
        assert!(!dir.path().join("extra.rs").exists());

        store.rewind_to(&s1.id).expect("apply s1");
        assert!(dir.path().join("extra.rs").is_file());
        store.rewind_to_turn(0).expect("rewind turn 0");
        assert!(!dir.path().join("extra.rs").exists());
    }

    #[test]
    fn secret_masker_masks_vfs_dotenv_reads_and_nested_files() {
        let dir = tempdir().expect("tempdir");
        let mut vfs = SpeculativeVfs::new(dir.path()).expect("vfs");
        vfs.write_str(".env.local", "SECRET_TOKEN=tok_local_998877\n")
            .expect("env");
        vfs.write_str("logs/run.log", "token=tok_local_998877\n")
            .expect("log");

        let mut masker = SecretMasker::new();
        masker.ingest_vfs_dotenvs(&vfs).expect("ingest");

        let masked_env = vfs
            .read_to_string_masked(".env.local", &masker)
            .expect("read masked env");
        assert_eq!(masked_env, "SECRET_TOKEN=[REDACTED]\n");

        let masked_log = vfs
            .read_to_string_masked("logs/run.log", &masker)
            .expect("read masked log");
        assert_eq!(masked_log, "token=[REDACTED]\n");
    }
}
