use chrono::Utc;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::{OmpError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnRole {
    User,
    Assistant,
    ToolResult,
}

impl TurnRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::ToolResult => "tool_result",
        }
    }

    fn from_str(raw: &str) -> Result<Self> {
        match raw {
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool_result" => Ok(Self::ToolResult),
            other => Err(OmpError::Session(format!("unknown turn role '{other}'"))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionNode {
    pub id: String,
    pub session_id: String,
    pub parent_id: Option<String>,
    pub role: TurnRole,
    pub content: String,
    pub tool_calls_json: Option<String>,
    pub created_at: String,
}

/// Branchable `SQLite` DAG session store supporting `/fork` and `/rewind` without mutating prior nodes.
pub struct SessionStore {
    conn: Connection,
}

impl SessionStore {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                prefix_hash TEXT NOT NULL,
                head_node_id TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS session_nodes (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                parent_id TEXT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_calls_json TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_session ON session_nodes(session_id, parent_id);",
        )?;
        Ok(())
    }

    pub fn create_session(&self, prefix_hash: &str) -> Result<String> {
        let id = Uuid::new_v4().to_string();
        let now = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO sessions (id, prefix_hash, head_node_id, created_at) VALUES (?1, ?2, NULL, ?3)",
            params![id, prefix_hash, now],
        )?;
        Ok(id)
    }

    pub fn append_node(
        &self,
        session_id: &str,
        role: TurnRole,
        content: &str,
        tool_calls_json: Option<&str>,
    ) -> Result<SessionNode> {
        let head: Option<String> = self
            .conn
            .query_row(
                "SELECT head_node_id FROM sessions WHERE id = ?1",
                params![session_id],
                |row| row.get(0),
            )
            .map_err(|_| OmpError::Session(format!("session not found: {session_id}")))?;

        let node = SessionNode {
            id: Uuid::new_v4().to_string(),
            session_id: session_id.to_string(),
            parent_id: head,
            role,
            content: content.to_string(),
            tool_calls_json: tool_calls_json.map(str::to_string),
            created_at: Utc::now().to_rfc3339(),
        };

        self.conn.execute(
            "INSERT INTO session_nodes (id, session_id, parent_id, role, content, tool_calls_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                node.id,
                node.session_id,
                node.parent_id,
                node.role.as_str(),
                node.content,
                node.tool_calls_json,
                node.created_at,
            ],
        )?;

        self.conn.execute(
            "UPDATE sessions SET head_node_id = ?1 WHERE id = ?2",
            params![node.id, session_id],
        )?;

        Ok(node)
    }

    /// Rewinds session head to an ancestor node without deleting branched history.
    pub fn rewind_to(&self, session_id: &str, node_id: &str) -> Result<()> {
        let exists: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM session_nodes WHERE id = ?1 AND session_id = ?2",
            params![node_id, session_id],
            |row| row.get(0),
        )?;
        if exists == 0 {
            return Err(OmpError::Session(format!(
                "node '{node_id}' does not belong to session '{session_id}'"
            )));
        }
        self.conn.execute(
            "UPDATE sessions SET head_node_id = ?1 WHERE id = ?2",
            params![node_id, session_id],
        )?;
        Ok(())
    }

    /// Forks a new session referencing the active branch lineage up to `at_node_id`.
    pub fn fork_from(&self, source_session_id: &str, at_node_id: Option<&str>) -> Result<String> {
        let (prefix_hash, head): (String, Option<String>) = self.conn.query_row(
            "SELECT prefix_hash, head_node_id FROM sessions WHERE id = ?1",
            params![source_session_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let anchor = at_node_id.map(str::to_string).or(head);
        let new_session = self.create_session(&prefix_hash)?;
        if let Some(anchor_id) = anchor {
            let lineage = self.collect_lineage_from_node(&anchor_id)?;
            for item in lineage {
                self.append_node(
                    &new_session,
                    item.role,
                    &item.content,
                    item.tool_calls_json.as_deref(),
                )?;
            }
        }
        Ok(new_session)
    }

    pub fn active_lineage(&self, session_id: &str) -> Result<Vec<SessionNode>> {
        let head: Option<String> = self.conn.query_row(
            "SELECT head_node_id FROM sessions WHERE id = ?1",
            params![session_id],
            |row| row.get(0),
        )?;
        match head {
            Some(h) => self.collect_lineage_from_node(&h),
            None => Ok(Vec::new()),
        }
    }

    fn collect_lineage_from_node(&self, head_node_id: &str) -> Result<Vec<SessionNode>> {
        let mut chain = Vec::new();
        let mut cur = Some(head_node_id.to_string());
        while let Some(id) = cur.take() {
            let (session_id, parent_id, role_raw, content, tool_calls_json, created_at): (
                String,
                Option<String>,
                String,
                String,
                Option<String>,
                String,
            ) = self.conn.query_row(
                "SELECT session_id, parent_id, role, content, tool_calls_json, created_at
                 FROM session_nodes WHERE id = ?1",
                params![id],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                    ))
                },
            )?;
            cur.clone_from(&parent_id);
            chain.push(SessionNode {
                id,
                session_id,
                parent_id,
                role: TurnRole::from_str(&role_raw)?,
                content,
                tool_calls_json,
                created_at,
            });
        }
        chain.reverse();
        Ok(chain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_rewind_and_fork_preserve_branch_integrity() {
        let store = SessionStore::open_in_memory().expect("in-memory sqlite");
        let s1 = store.create_session("prefix_abc").expect("session");
        let n1 = store
            .append_node(&s1, TurnRole::User, "fix bug", None)
            .expect("n1");
        let _n2 = store
            .append_node(&s1, TurnRole::Assistant, "bad attempt", None)
            .expect("n2");

        store.rewind_to(&s1, &n1.id).expect("rewind");
        let n3 = store
            .append_node(&s1, TurnRole::Assistant, "clean fix", None)
            .expect("n3");

        let lineage = store.active_lineage(&s1).expect("lineage");
        assert_eq!(lineage.len(), 2);
        assert_eq!(lineage[0].id, n1.id);
        assert_eq!(lineage[1].id, n3.id);

        let forked = store.fork_from(&s1, Some(&n1.id)).expect("fork");
        let forked_lineage = store.active_lineage(&forked).expect("fork lineage");
        assert_eq!(forked_lineage.len(), 1);
        assert_eq!(forked_lineage[0].content, "fix bug");
    }
}
