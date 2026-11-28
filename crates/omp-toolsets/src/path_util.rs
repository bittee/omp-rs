use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::error::{ToolsetError, ToolsetResult};

/// Canonicalizes `workspace_root` and verifies it exists as a directory.
pub(crate) fn canonical_workspace_root(workspace_root: &Path) -> ToolsetResult<PathBuf> {
    if workspace_root.as_os_str().is_empty() {
        return Err(ToolsetError::UnsafePath("empty workspace root".to_string()));
    }
    let canon = fs::canonicalize(workspace_root)
        .map_err(|_| ToolsetError::UnsafePath(workspace_root.display().to_string()))?;
    if !canon.is_dir() {
        return Err(ToolsetError::UnsafePath(format!(
            "workspace root '{}' is not a directory",
            workspace_root.display()
        )));
    }
    Ok(canon)
}

/// Resolves an existing file or directory path inside `workspace_root`, rejecting traversal and symlink escapes.
pub(crate) fn resolve_existing_path(workspace_root: &Path, raw: &str) -> ToolsetResult<PathBuf> {
    if raw.trim().is_empty() || raw.contains('\0') {
        return Err(ToolsetError::UnsafePath(raw.to_string()));
    }
    let root = canonical_workspace_root(workspace_root)?;
    let candidate = Path::new(raw);

    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        if candidate
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::Prefix(_)))
        {
            return Err(ToolsetError::UnsafePath(raw.to_string()));
        }
        root.join(candidate)
    };

    let canon = fs::canonicalize(&joined).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            ToolsetError::InvalidArg(format!("path not found: '{raw}'"))
        } else {
            ToolsetError::UnsafePath(raw.to_string())
        }
    })?;

    if !canon.starts_with(&root) {
        return Err(ToolsetError::UnsafePath(raw.to_string()));
    }
    Ok(canon)
}

/// Resolves an existing file path inside `workspace_root`, rejecting traversal and symlink escapes.
pub(crate) fn resolve_existing_file(workspace_root: &Path, raw: &str) -> ToolsetResult<PathBuf> {
    let canon = resolve_existing_path(workspace_root, raw)?;
    if !canon.is_file() {
        return Err(ToolsetError::InvalidArg(format!(
            "path '{raw}' is not a regular file"
        )));
    }
    Ok(canon)
}

/// Resolves a path inside `workspace_root` whose leaf may not yet exist (e.g., `scp` download target).
pub(crate) fn resolve_workspace_target(workspace_root: &Path, raw: &str) -> ToolsetResult<PathBuf> {
    if raw.trim().is_empty() || raw.contains('\0') {
        return Err(ToolsetError::UnsafePath(raw.to_string()));
    }
    let root = canonical_workspace_root(workspace_root)?;
    let candidate = Path::new(raw);

    if candidate.is_absolute() {
        if let Ok(canon) = fs::canonicalize(candidate) {
            if !canon.starts_with(&root) {
                return Err(ToolsetError::UnsafePath(raw.to_string()));
            }
            return Ok(canon);
        }
        let Some(parent) = candidate.parent() else {
            return Err(ToolsetError::UnsafePath(raw.to_string()));
        };
        let Some(name) = candidate.file_name() else {
            return Err(ToolsetError::UnsafePath(raw.to_string()));
        };
        let canon_parent =
            fs::canonicalize(parent).map_err(|_| ToolsetError::UnsafePath(raw.to_string()))?;
        if !canon_parent.starts_with(&root) {
            return Err(ToolsetError::UnsafePath(raw.to_string()));
        }
        return Ok(canon_parent.join(name));
    }

    let mut stack = Vec::new();
    for comp in candidate.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if stack.pop().is_none() {
                    return Err(ToolsetError::UnsafePath(raw.to_string()));
                }
            }
            Component::Normal(seg) => stack.push(seg.to_os_string()),
            Component::RootDir | Component::Prefix(_) => {
                return Err(ToolsetError::UnsafePath(raw.to_string()));
            }
        }
    }
    if stack.is_empty() {
        return Err(ToolsetError::UnsafePath(raw.to_string()));
    }

    let mut current = root.clone();
    for seg in stack {
        current.push(&seg);
        if let Ok(meta) = fs::symlink_metadata(&current)
            && meta.file_type().is_symlink()
        {
            let target = fs::canonicalize(&current)
                .map_err(|_| ToolsetError::UnsafePath(raw.to_string()))?;
            if !target.starts_with(&root) {
                return Err(ToolsetError::UnsafePath(raw.to_string()));
            }
        }
    }
    Ok(current)
}
