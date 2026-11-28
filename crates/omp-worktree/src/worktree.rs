//! Git worktree isolation (`git worktree add --detach`) and conflict-aware 3-way `git merge-file` merge-back.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use tempfile::TempDir;
use thiserror::Error;

/// Errors produced by [`WorktreeManager`] operations.
#[derive(Debug, Error)]
pub enum WorktreeError {
    #[error("invalid worktree id '{0}': must be non-empty ASCII alphanumeric, '-', or '_'")]
    InvalidWorktreeId(String),

    #[error("path '{0}' is not a valid git repository working tree")]
    InvalidRepository(PathBuf),

    #[error("repository '{0}' has no HEAD commit yet")]
    MissingHeadCommit(PathBuf),

    #[error("unsafe or out-of-bounds path: {0}")]
    UnsafePath(String),

    #[error("worktree already exists at {0}")]
    AlreadyExists(PathBuf),

    #[error("worktree '{0}' does not belong to this manager or does not exist")]
    UnknownWorktree(PathBuf),

    #[error("git command failed ({command}): {message}")]
    GitCommand { command: String, message: String },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type WorktreeResult<T> = std::result::Result<T, WorktreeError>;

/// Handle representing a detached git worktree created by [`WorktreeManager`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsolatedWorktree {
    pub id: String,
    pub path: PathBuf,
    pub base_commit: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorktreeChangeKind {
    Added,
    Modified,
    Deleted,
    Renamed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeChangedFile {
    pub path: PathBuf,
    pub kind: WorktreeChangeKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeFileStat {
    pub path: PathBuf,
    pub insertions: usize,
    pub deletions: usize,
    pub binary: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeDiffStat {
    pub files_changed: usize,
    pub insertions: usize,
    pub deletions: usize,
    pub files: Vec<WorktreeFileStat>,
    pub raw: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeConflict {
    pub path: PathBuf,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeBackReport {
    pub merged_files: Vec<PathBuf>,
    pub deleted_files: Vec<PathBuf>,
    pub conflicts: Vec<MergeConflict>,
    pub clean: bool,
}

enum PlannedRepoAction {
    Write { path: PathBuf, bytes: Vec<u8> },
    Delete { path: PathBuf },
}

/// Manages detached git worktrees for isolated subagent execution and 3-way merge-back.
#[derive(Debug, Clone)]
pub struct WorktreeManager {
    repo_root: PathBuf,
    worktree_base: PathBuf,
}

impl WorktreeManager {
    /// Creates a manager anchored at `repo_root`, placing detached worktrees under a
    /// repo-scoped directory in `std::env::temp_dir()`.
    pub fn new(repo_root: impl AsRef<Path>) -> WorktreeResult<Self> {
        let root = validate_git_repo(repo_root.as_ref())?;
        let repo_hash = blake3::hash(root.to_string_lossy().as_bytes()).to_hex();
        let default_base = std::env::temp_dir()
            .join("omp-worktrees")
            .join(&repo_hash[..16]);
        Ok(Self {
            repo_root: root,
            worktree_base: default_base,
        })
    }

    /// Creates a manager storing detached worktrees inside `worktree_base`.
    pub fn with_worktree_base(
        repo_root: impl AsRef<Path>,
        worktree_base: impl AsRef<Path>,
    ) -> WorktreeResult<Self> {
        let root = validate_git_repo(repo_root.as_ref())?;
        let base_ref = worktree_base.as_ref();
        if base_ref.as_os_str().is_empty() {
            return Err(WorktreeError::UnsafePath(
                "worktree base path cannot be empty".to_string(),
            ));
        }
        fs::create_dir_all(base_ref)?;
        let canonical_base = fs::canonicalize(base_ref)?;
        if canonical_base == root {
            return Err(WorktreeError::UnsafePath(
                "worktree base cannot equal repo root".to_string(),
            ));
        }
        Ok(Self {
            repo_root: root,
            worktree_base: canonical_base,
        })
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn worktree_base(&self) -> &Path {
        &self.worktree_base
    }

    /// Spawns an isolated detached git worktree at the repository's current `HEAD`.
    pub fn spawn_isolated(&self, id: &str) -> WorktreeResult<IsolatedWorktree> {
        validate_worktree_id(id)?;
        let base_commit = resolve_head_commit(&self.repo_root)?;

        fs::create_dir_all(&self.worktree_base)?;
        let canonical_base = fs::canonicalize(&self.worktree_base)?;
        let target_path = canonical_base.join(id);
        if target_path.exists() {
            return Err(WorktreeError::AlreadyExists(target_path));
        }

        let target_str = target_path.to_string_lossy().to_string();
        run_git(
            &self.repo_root,
            &["worktree", "add", "--detach", &target_str, &base_commit],
        )?;

        let canonical_target = fs::canonicalize(&target_path)?;
        if !canonical_target.starts_with(&canonical_base) {
            return Err(WorktreeError::UnsafePath(
                canonical_target.display().to_string(),
            ));
        }

        Ok(IsolatedWorktree {
            id: id.to_string(),
            path: canonical_target,
            base_commit,
        })
    }

    /// Lists all added, modified, renamed, and deleted files in `worktree` relative to its base commit.
    pub fn changed_files(
        &self,
        worktree: &IsolatedWorktree,
    ) -> WorktreeResult<Vec<WorktreeChangedFile>> {
        self.validate_worktree_handle(worktree)?;

        let mut changes: BTreeMap<PathBuf, WorktreeChangeKind> = BTreeMap::new();

        // Compare base_commit against the worktree working tree (catches tracked + staged + committed changes).
        let diff_out = run_git_bytes(
            &worktree.path,
            &["diff", "--name-status", "-z", &worktree.base_commit],
        )?;
        parse_name_status_z(&diff_out, &mut changes)?;

        // Include untracked non-ignored files created inside the worktree.
        let untracked_out = run_git_bytes(
            &worktree.path,
            &["ls-files", "--others", "--exclude-standard", "-z"],
        )?;
        for token in untracked_out.split(|&b| b == 0).filter(|t| !t.is_empty()) {
            let rel = normalize_rel_path(Path::new(&String::from_utf8_lossy(token).into_owned()))?;
            changes.entry(rel).or_insert(WorktreeChangeKind::Added);
        }

        Ok(changes
            .into_iter()
            .map(|(path, kind)| WorktreeChangedFile { path, kind })
            .collect())
    }

    /// Computes insertion/deletion statistics for `worktree` relative to its base commit.
    pub fn diff_stat(&self, worktree: &IsolatedWorktree) -> WorktreeResult<WorktreeDiffStat> {
        self.validate_worktree_handle(worktree)?;

        let numstat_bytes = run_git_bytes(
            &worktree.path,
            &["diff", "--numstat", "-z", &worktree.base_commit],
        )?;
        let raw_stat = run_git(&worktree.path, &["diff", "--stat", &worktree.base_commit])?;

        let mut file_stats: BTreeMap<PathBuf, WorktreeFileStat> = BTreeMap::new();
        parse_numstat_z(&numstat_bytes, &mut file_stats)?;

        // Account for untracked files in line counts.
        let untracked_out = run_git_bytes(
            &worktree.path,
            &["ls-files", "--others", "--exclude-standard", "-z"],
        )?;
        for token in untracked_out.split(|&b| b == 0).filter(|t| !t.is_empty()) {
            let rel = normalize_rel_path(Path::new(&String::from_utf8_lossy(token).into_owned()))?;
            if file_stats.contains_key(&rel) {
                continue;
            }
            let full = worktree.path.join(&rel);
            let bytes = fs::read(&full)?;
            let (insertions, binary) = if bytes.contains(&0) {
                (0, true)
            } else {
                (count_lines(&bytes), false)
            };
            file_stats.insert(
                rel.clone(),
                WorktreeFileStat {
                    path: rel,
                    insertions,
                    deletions: 0,
                    binary,
                },
            );
        }

        let files: Vec<WorktreeFileStat> = file_stats.into_values().collect();
        let insertions = files.iter().map(|f| f.insertions).sum();
        let deletions = files.iter().map(|f| f.deletions).sum();
        let files_changed = files.len();

        Ok(WorktreeDiffStat {
            files_changed,
            insertions,
            deletions,
            files,
            raw: raw_stat.trim_end().to_string(),
        })
    }

    /// Atomically merges changes from `worktree` back into `repo_root` using a fast path when
    /// the main workspace matches `base_commit` and 3-way `git merge-file` fallback otherwise.
    ///
    /// If any file has a conflict, no files in `repo_root` are mutated and `report.clean` is `false`.
    pub fn merge_back(&self, worktree: &IsolatedWorktree) -> WorktreeResult<MergeBackReport> {
        self.validate_worktree_handle(worktree)?;
        let changed = self.changed_files(worktree)?;
        if changed.is_empty() {
            return Ok(MergeBackReport {
                merged_files: Vec::new(),
                deleted_files: Vec::new(),
                conflicts: Vec::new(),
                clean: true,
            });
        }

        let scratch = TempDir::new()?;
        let mut actions = Vec::with_capacity(changed.len());
        let mut conflicts = Vec::new();
        let mut merged_files = Vec::new();
        let mut deleted_files = Vec::new();

        for entry in changed {
            let rel = normalize_rel_path(&entry.path)?;
            let main_path = self.repo_root.join(&rel);
            let wt_path = worktree.path.join(&rel);
            ensure_inside_root(&self.repo_root, &main_path)?;
            ensure_inside_root(&worktree.path, &wt_path)?;

            let base_bytes = git_show_blob(&self.repo_root, &worktree.base_commit, &rel)?;
            let main_bytes = read_optional_file(&main_path)?;
            let wt_bytes = read_optional_file(&wt_path)?;

            match plan_file_merge(
                scratch.path(),
                &rel,
                base_bytes.as_deref(),
                main_bytes.as_deref(),
                wt_bytes.as_deref(),
            )? {
                FileMergeDecision::Noop => {}
                FileMergeDecision::Write(bytes) => {
                    merged_files.push(rel.clone());
                    actions.push(PlannedRepoAction::Write {
                        path: main_path,
                        bytes,
                    });
                }
                FileMergeDecision::Delete => {
                    deleted_files.push(rel.clone());
                    actions.push(PlannedRepoAction::Delete { path: main_path });
                }
                FileMergeDecision::Conflict(reason) => {
                    conflicts.push(MergeConflict { path: rel, reason });
                }
            }
        }

        if !conflicts.is_empty() {
            return Ok(MergeBackReport {
                merged_files: Vec::new(),
                deleted_files: Vec::new(),
                conflicts,
                clean: false,
            });
        }

        for action in actions {
            match action {
                PlannedRepoAction::Write { path, bytes } => {
                    if let Some(parent) = path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&path, bytes)?;
                }
                PlannedRepoAction::Delete { path } => {
                    if path.is_file() {
                        fs::remove_file(&path)?;
                    }
                }
            }
        }

        Ok(MergeBackReport {
            merged_files,
            deleted_files,
            conflicts: Vec::new(),
            clean: true,
        })
    }

    /// Removes the detached git worktree and prunes stale git worktree metadata.
    pub fn cleanup(&self, worktree: &IsolatedWorktree) -> WorktreeResult<()> {
        self.validate_worktree_handle(worktree)?;
        let wt_str = worktree.path.to_string_lossy().to_string();
        let remove_res = run_git(&self.repo_root, &["worktree", "remove", "--force", &wt_str]);
        if worktree.path.exists() {
            fs::remove_dir_all(&worktree.path)?;
        }
        let _ = run_git(&self.repo_root, &["worktree", "prune"]);
        if let Err(err) = remove_res
            && worktree.path.exists()
        {
            return Err(err);
        }
        Ok(())
    }

    fn validate_worktree_handle(&self, worktree: &IsolatedWorktree) -> WorktreeResult<()> {
        validate_worktree_id(&worktree.id)?;
        let canonical_base = fs::canonicalize(&self.worktree_base)
            .map_err(|_| WorktreeError::UnknownWorktree(worktree.path.clone()))?;
        let canonical_wt = fs::canonicalize(&worktree.path)
            .map_err(|_| WorktreeError::UnknownWorktree(worktree.path.clone()))?;
        if !canonical_wt.starts_with(&canonical_base) || canonical_wt == canonical_base {
            return Err(WorktreeError::UnknownWorktree(worktree.path.clone()));
        }
        if !canonical_wt.join(".git").exists() {
            return Err(WorktreeError::UnknownWorktree(worktree.path.clone()));
        }
        Ok(())
    }
}

enum FileMergeDecision {
    Noop,
    Write(Vec<u8>),
    Delete,
    Conflict(String),
}

fn plan_file_merge(
    scratch_dir: &Path,
    rel: &Path,
    base: Option<&[u8]>,
    main: Option<&[u8]>,
    wt: Option<&[u8]>,
) -> WorktreeResult<FileMergeDecision> {
    if main == wt {
        return Ok(FileMergeDecision::Noop);
    }

    match (base, main, wt) {
        // Worktree deleted a file.
        (Some(base_b), Some(main_b), None) => {
            if main_b == base_b {
                Ok(FileMergeDecision::Delete)
            } else {
                Ok(FileMergeDecision::Conflict(
                    "file modified in main workspace and deleted in worktree".to_string(),
                ))
            }
        }
        (_, None, None) | (None, Some(_), None) => Ok(FileMergeDecision::Noop),

        // Worktree created a brand new file.
        (None, None, Some(wt_b)) => Ok(FileMergeDecision::Write(wt_b.to_vec())),
        (None, Some(main_b), Some(wt_b)) => {
            // Both main and worktree added the same path with different bytes -> 3-way merge against empty base.
            run_git_merge_file(scratch_dir, rel, &[], main_b, wt_b)
        }

        // Worktree modified a file that was deleted in main.
        (Some(_), None, Some(_)) => Ok(FileMergeDecision::Conflict(
            "file deleted in main workspace and modified in worktree".to_string(),
        )),

        // Both base, main, and worktree have the file.
        (Some(base_b), Some(main_b), Some(wt_b)) => {
            if main_b == base_b {
                // Fast path: main is unchanged since base_commit.
                Ok(FileMergeDecision::Write(wt_b.to_vec()))
            } else {
                // Fallback: 3-way `git merge-file`.
                run_git_merge_file(scratch_dir, rel, base_b, main_b, wt_b)
            }
        }
    }
}

fn run_git_merge_file(
    scratch_dir: &Path,
    rel: &Path,
    base: &[u8],
    main: &[u8],
    wt: &[u8],
) -> WorktreeResult<FileMergeDecision> {
    if base.contains(&0) || main.contains(&0) || wt.contains(&0) {
        return Ok(FileMergeDecision::Conflict(format!(
            "binary file conflict at {}",
            rel.display()
        )));
    }

    let id = blake3::hash(rel.to_string_lossy().as_bytes()).to_hex();
    let base_file = scratch_dir.join(format!("{}_base", &id[..12]));
    let main_file = scratch_dir.join(format!("{}_main", &id[..12]));
    let wt_file = scratch_dir.join(format!("{}_wt", &id[..12]));
    fs::write(&base_file, base)?;
    fs::write(&main_file, main)?;
    fs::write(&wt_file, wt)?;

    let out = Command::new("git")
        .arg("merge-file")
        .arg("-p")
        .arg(&main_file)
        .arg(&base_file)
        .arg(&wt_file)
        .output()?;

    match out.status.code() {
        Some(0) => Ok(FileMergeDecision::Write(out.stdout)),
        Some(code) if (1..128).contains(&code) => Ok(FileMergeDecision::Conflict(format!(
            "3-way merge conflict ({code} conflicting region(s)) at {}",
            rel.display()
        ))),
        _ => Err(WorktreeError::GitCommand {
            command: "git merge-file".to_string(),
            message: String::from_utf8_lossy(&out.stderr).trim().to_string(),
        }),
    }
}

fn validate_git_repo(repo_root: &Path) -> WorktreeResult<PathBuf> {
    if !repo_root.is_dir() {
        return Err(WorktreeError::InvalidRepository(repo_root.to_path_buf()));
    }
    let canonical = fs::canonicalize(repo_root)?;
    let inside = run_git(&canonical, &["rev-parse", "--is-inside-work-tree"])
        .map_err(|_| WorktreeError::InvalidRepository(canonical.clone()))?;
    if inside.trim() != "true" {
        return Err(WorktreeError::InvalidRepository(canonical));
    }
    let toplevel = run_git(&canonical, &["rev-parse", "--show-toplevel"])
        .map_err(|_| WorktreeError::InvalidRepository(canonical.clone()))?;
    let canonical_top = fs::canonicalize(toplevel.trim())
        .map_err(|_| WorktreeError::InvalidRepository(canonical.clone()))?;
    if canonical_top != canonical {
        return Err(WorktreeError::InvalidRepository(canonical));
    }
    Ok(canonical)
}

fn resolve_head_commit(repo_root: &Path) -> WorktreeResult<String> {
    let out = run_git(repo_root, &["rev-parse", "--verify", "HEAD"])
        .map_err(|_| WorktreeError::MissingHeadCommit(repo_root.to_path_buf()))?;
    Ok(out.trim().to_string())
}

fn validate_worktree_id(id: &str) -> WorktreeResult<()> {
    let valid = !id.is_empty()
        && id.len() <= 64
        && !id.starts_with('-')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    if valid {
        Ok(())
    } else {
        Err(WorktreeError::InvalidWorktreeId(id.to_string()))
    }
}

fn normalize_rel_path(path: &Path) -> WorktreeResult<PathBuf> {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                if seg == ".git" {
                    return Err(WorktreeError::UnsafePath(path.display().to_string()));
                }
                out.push(seg);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(WorktreeError::UnsafePath(path.display().to_string()));
            }
        }
    }
    if out.as_os_str().is_empty() {
        return Err(WorktreeError::UnsafePath("empty relative path".to_string()));
    }
    Ok(out)
}

fn ensure_inside_root(root: &Path, candidate: &Path) -> WorktreeResult<()> {
    // Check existing prefix ancestors for symlink escapes.
    let mut probe = root.to_path_buf();
    let rel = candidate
        .strip_prefix(root)
        .map_err(|_| WorktreeError::UnsafePath(candidate.display().to_string()))?;
    for comp in rel.components() {
        if let Component::Normal(seg) = comp {
            probe.push(seg);
            if let Ok(meta) = fs::symlink_metadata(&probe)
                && meta.file_type().is_symlink()
            {
                let target = fs::canonicalize(&probe)
                    .map_err(|_| WorktreeError::UnsafePath(candidate.display().to_string()))?;
                if !target.starts_with(root) {
                    return Err(WorktreeError::UnsafePath(candidate.display().to_string()));
                }
            }
        }
    }
    Ok(())
}

fn read_optional_file(path: &Path) -> WorktreeResult<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(WorktreeError::Io(err)),
    }
}

fn git_show_blob(repo_root: &Path, commit: &str, rel: &Path) -> WorktreeResult<Option<Vec<u8>>> {
    let slash = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/");
    let spec = format!("{commit}:{slash}");
    let out = Command::new("git")
        .current_dir(repo_root)
        .args(["cat-file", "-e", &spec])
        .output()?;
    if !out.status.success() {
        return Ok(None);
    }
    let bytes = run_git_bytes(repo_root, &["show", &spec])?;
    Ok(Some(bytes))
}

fn parse_name_status_z(
    raw: &[u8],
    out: &mut BTreeMap<PathBuf, WorktreeChangeKind>,
) -> WorktreeResult<()> {
    let tokens: Vec<&[u8]> = raw.split(|&b| b == 0).filter(|t| !t.is_empty()).collect();
    let mut i = 0usize;
    while i < tokens.len() {
        let status = String::from_utf8_lossy(tokens[i]);
        i += 1;
        if status.starts_with('R') || status.starts_with('C') {
            if i + 1 >= tokens.len() {
                break;
            }
            let old_rel = normalize_rel_path(Path::new(&*String::from_utf8_lossy(tokens[i])))?;
            let new_rel = normalize_rel_path(Path::new(&*String::from_utf8_lossy(tokens[i + 1])))?;
            i += 2;
            if status.starts_with('R') {
                out.insert(old_rel, WorktreeChangeKind::Deleted);
                out.insert(new_rel, WorktreeChangeKind::Renamed);
            } else {
                out.insert(new_rel, WorktreeChangeKind::Added);
            }
            continue;
        }
        if i >= tokens.len() {
            break;
        }
        let rel = normalize_rel_path(Path::new(&*String::from_utf8_lossy(tokens[i])))?;
        i += 1;
        let kind = match status.chars().next() {
            Some('A') => WorktreeChangeKind::Added,
            Some('D') => WorktreeChangeKind::Deleted,
            _ => WorktreeChangeKind::Modified,
        };
        out.insert(rel, kind);
    }
    Ok(())
}

fn parse_numstat_z(
    raw: &[u8],
    out: &mut BTreeMap<PathBuf, WorktreeFileStat>,
) -> WorktreeResult<()> {
    let mut seen_renames: BTreeSet<PathBuf> = BTreeSet::new();
    let records: Vec<&[u8]> = raw.split(|&b| b == 0).collect();
    let mut i = 0usize;
    while i < records.len() {
        let rec = records[i];
        i += 1;
        if rec.is_empty() {
            continue;
        }
        let text = String::from_utf8_lossy(rec);
        let mut parts = text.splitn(3, '\t');
        let added_str = parts.next().unwrap_or("0");
        let deleted_str = parts.next().unwrap_or("0");
        let path_part = parts.next().unwrap_or("");

        // With `-z` on renames, numstat emits `<ins>\t<del>\t\0<old>\0<new>\0`.
        let rel = if path_part.is_empty() {
            if i + 1 >= records.len() {
                break;
            }
            let new_path = records[i + 1];
            i += 2;
            let p = normalize_rel_path(Path::new(&*String::from_utf8_lossy(new_path)))?;
            seen_renames.insert(p.clone());
            p
        } else {
            normalize_rel_path(Path::new(path_part))?
        };

        let binary = added_str == "-" || deleted_str == "-";
        let insertions = if binary {
            0
        } else {
            added_str.parse::<usize>().unwrap_or(0)
        };
        let deletions = if binary {
            0
        } else {
            deleted_str.parse::<usize>().unwrap_or(0)
        };
        out.insert(
            rel.clone(),
            WorktreeFileStat {
                path: rel,
                insertions,
                deletions,
                binary,
            },
        );
    }
    Ok(())
}

fn count_lines(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let parts = bytes.split(|&b| b == b'\n').count();
    if bytes.ends_with(b"\n") {
        parts.saturating_sub(1)
    } else {
        parts
    }
}

fn run_git(cwd: &Path, args: &[&str]) -> WorktreeResult<String> {
    let bytes = run_git_bytes(cwd, args)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn run_git_bytes(cwd: &Path, args: &[&str]) -> WorktreeResult<Vec<u8>> {
    let out = Command::new("git").current_dir(cwd).args(args).output()?;
    if out.status.success() {
        Ok(out.stdout)
    } else {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let message = if stderr.is_empty() { stdout } else { stderr };
        Err(WorktreeError::GitCommand {
            command: format!("git {}", args.join(" ")),
            message,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn init_temp_git_repo() -> TempDir {
        let dir = TempDir::new().expect("tempdir");
        run_git(dir.path(), &["init"]).expect("git init");
        run_git(dir.path(), &["config", "user.email", "omp@example.com"]).expect("email");
        run_git(dir.path(), &["config", "user.name", "OMP Test"]).expect("name");
        fs::write(
            dir.path().join("lib.rs"),
            "fn one() -> i32 { 1 }\nfn two() -> i32 { 2 }\nfn three() -> i32 { 3 }\nfn four() -> i32 { 4 }\n",
        )
        .expect("write initial file");
        run_git(dir.path(), &["add", "."]).expect("git add");
        run_git(dir.path(), &["commit", "-m", "initial"]).expect("git commit");
        dir
    }

    #[test]
    fn spawn_changed_files_diff_stat_merge_back_and_cleanup() {
        let repo = init_temp_git_repo();
        let wt_base = TempDir::new().expect("wt base");
        let mgr = WorktreeManager::with_worktree_base(repo.path(), wt_base.path()).expect("mgr");

        let wt = mgr.spawn_isolated("agent-a").expect("spawn");
        assert!(wt.path.exists());
        assert!(wt.path.starts_with(mgr.worktree_base()));

        fs::write(
            wt.path.join("lib.rs"),
            "fn one() -> i32 { 10 }\nfn two() -> i32 { 2 }\nfn three() -> i32 { 3 }\nfn four() -> i32 { 4 }\n",
        )
        .expect("modify tracked");
        fs::write(wt.path.join("added.rs"), "pub fn extra() {}\n").expect("add untracked");

        let changed = mgr.changed_files(&wt).expect("changed_files");
        assert_eq!(changed.len(), 2);
        assert!(
            changed
                .iter()
                .any(|c| c.path == Path::new("lib.rs") && c.kind == WorktreeChangeKind::Modified)
        );
        assert!(
            changed
                .iter()
                .any(|c| c.path == Path::new("added.rs") && c.kind == WorktreeChangeKind::Added)
        );

        let stat = mgr.diff_stat(&wt).expect("diff_stat");
        assert_eq!(stat.files_changed, 2);
        assert_eq!(stat.insertions, 2);
        assert_eq!(stat.deletions, 1);

        let report = mgr.merge_back(&wt).expect("merge_back");
        assert!(report.clean);
        assert!(report.conflicts.is_empty());
        assert_eq!(report.merged_files.len(), 2);
        assert!(repo.path().join("added.rs").is_file());
        let main_lib = fs::read_to_string(repo.path().join("lib.rs")).expect("read main lib.rs");
        assert!(main_lib.contains("fn one() -> i32 { 10 }"));

        mgr.cleanup(&wt).expect("cleanup");
        assert!(!wt.path.exists());
    }

    #[test]
    fn three_way_git_merge_file_merges_disjoint_changes_and_detects_conflicts() {
        let repo = init_temp_git_repo();
        let wt_base = TempDir::new().expect("wt base");
        let mgr = WorktreeManager::with_worktree_base(repo.path(), wt_base.path()).expect("mgr");

        let wt_a = mgr.spawn_isolated("subagent-1").expect("spawn 1");
        let wt_b = mgr.spawn_isolated("subagent-2").expect("spawn 2");
        let wt_c = mgr.spawn_isolated("subagent-3").expect("spawn 3");

        // Subagent 1 modifies top function.
        fs::write(
            wt_a.path.join("lib.rs"),
            "fn one() -> i32 { 111 }\nfn two() -> i32 { 2 }\nfn three() -> i32 { 3 }\nfn four() -> i32 { 4 }\n",
        )
        .expect("write wt_a");
        // Subagent 2 modifies bottom function (non-overlapping).
        fs::write(
            wt_b.path.join("lib.rs"),
            "fn one() -> i32 { 1 }\nfn two() -> i32 { 2 }\nfn three() -> i32 { 3 }\nfn four() -> i32 { 444 }\n",
        )
        .expect("write wt_b");
        // Subagent 3 modifies top function too (conflicts with Subagent 1!).
        fs::write(
            wt_c.path.join("lib.rs"),
            "fn one() -> i32 { 999 }\nfn two() -> i32 { 2 }\nfn three() -> i32 { 3 }\nfn four() -> i32 { 4 }\n",
        )
        .expect("write wt_c");

        let rep_a = mgr.merge_back(&wt_a).expect("merge a");
        assert!(rep_a.clean);

        // Merging B onto main triggers 3-way `git merge-file` fallback and succeeds cleanly.
        let rep_b = mgr.merge_back(&wt_b).expect("merge b");
        assert!(rep_b.clean);
        let merged = fs::read_to_string(repo.path().join("lib.rs")).expect("read merged");
        assert!(merged.contains("111"));
        assert!(merged.contains("444"));

        // Merging C conflicts on `fn one` and leaves main untouched.
        let rep_c = mgr.merge_back(&wt_c).expect("merge c");
        assert!(!rep_c.clean);
        assert_eq!(rep_c.conflicts.len(), 1);
        assert_eq!(rep_c.conflicts[0].path, Path::new("lib.rs"));
        let still_valid = fs::read_to_string(repo.path().join("lib.rs")).expect("read main");
        assert!(!still_valid.contains("<<<<<<<"));
        assert!(still_valid.contains("111"));

        mgr.cleanup(&wt_a).expect("cleanup a");
        mgr.cleanup(&wt_b).expect("cleanup b");
        mgr.cleanup(&wt_c).expect("cleanup c");
    }

    #[test]
    fn validates_worktree_ids_and_non_git_directories() {
        let plain_dir = TempDir::new().expect("plain");
        assert!(matches!(
            WorktreeManager::new(plain_dir.path()),
            Err(WorktreeError::InvalidRepository(_))
        ));

        let repo = init_temp_git_repo();
        let mgr = WorktreeManager::new(repo.path()).expect("mgr");
        assert!(matches!(
            mgr.spawn_isolated("../escape"),
            Err(WorktreeError::InvalidWorktreeId(_))
        ));
        assert!(matches!(
            mgr.spawn_isolated("--branch"),
            Err(WorktreeError::InvalidWorktreeId(_))
        ));
        assert!(matches!(
            mgr.spawn_isolated(""),
            Err(WorktreeError::InvalidWorktreeId(_))
        ));
    }
}
