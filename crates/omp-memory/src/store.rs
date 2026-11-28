use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, Transaction, params, types::Value};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Dimensionality of deterministic feature-hash embedding vectors.
pub const EMBEDDING_DIM: usize = 64;

static NEXT_ID_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Error)]
pub enum MemoryError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("memory record not found: {0}")]
    NotFound(String),

    #[error("memory record '{0}' is already superseded")]
    AlreadySuperseded(String),

    #[error("invalid memory input: {0}")]
    InvalidInput(String),

    #[error("corrupt stored memory data: {0}")]
    CorruptData(String),

    #[error("memory store lock poisoned")]
    LockPoisoned,
}

pub type MemoryResult<T> = std::result::Result<T, MemoryError>;

/// Memory tier determining durability, ranking weight, and recency half-life.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    Working,
    Episodic,
    Fact,
}

impl MemoryTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Working => "working",
            Self::Episodic => "episodic",
            Self::Fact => "fact",
        }
    }

    pub fn parse(raw: &str) -> MemoryResult<Self> {
        if raw.eq_ignore_ascii_case("working") {
            Ok(Self::Working)
        } else if raw.eq_ignore_ascii_case("episodic") {
            Ok(Self::Episodic)
        } else if raw.eq_ignore_ascii_case("fact") {
            Ok(Self::Fact)
        } else {
            Err(MemoryError::CorruptData(format!(
                "unknown memory tier '{raw}'"
            )))
        }
    }

    const fn ranking_weight(self) -> f64 {
        match self {
            Self::Working => 0.90,
            Self::Episodic => 1.00,
            Self::Fact => 1.25,
        }
    }

    const fn recency_half_life_hours(self) -> f64 {
        match self {
            Self::Working => 24.0,
            Self::Episodic => 168.0,
            Self::Fact => 720.0,
        }
    }
}

/// Input payload for storing a new memory via [`MemoryStore::retain`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewMemory {
    pub tier: MemoryTier,
    pub title: Option<String>,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub session_id: Option<String>,
    pub source: Option<String>,
    #[serde(default = "default_importance")]
    pub importance: f32,
}

const fn default_importance() -> f32 {
    0.5
}

impl Default for NewMemory {
    fn default() -> Self {
        Self {
            tier: MemoryTier::Episodic,
            title: None,
            content: String::new(),
            tags: Vec::new(),
            session_id: None,
            source: None,
            importance: default_importance(),
        }
    }
}

impl NewMemory {
    #[must_use]
    pub fn new(tier: MemoryTier, content: impl Into<String>) -> Self {
        Self {
            tier,
            content: content.into(),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    #[must_use]
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    #[must_use]
    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    #[must_use]
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    #[must_use]
    pub fn with_importance(mut self, importance: f32) -> Self {
        self.importance = importance;
        self
    }
}

/// Persisted memory record retrieved from [`MemoryStore`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: String,
    pub tier: MemoryTier,
    pub title: Option<String>,
    pub content: String,
    pub tags: Vec<String>,
    pub session_id: Option<String>,
    pub source: Option<String>,
    pub importance: f32,
    pub content_hash: String,
    pub embedding: Vec<f32>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub access_count: u64,
    pub superseded_by: Option<String>,
    pub superseded_at: Option<DateTime<Utc>>,
}

/// Hybrid lexical + vector recall query parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallQuery {
    pub query: String,
    #[serde(default = "default_recall_limit")]
    pub limit: usize,
    pub tiers: Option<Vec<MemoryTier>>,
    /// Filters results to records containing at least one matching tag (case-insensitive).
    pub tags: Option<Vec<String>>,
    pub session_id: Option<String>,
    #[serde(default)]
    pub include_superseded: bool,
    pub min_score: Option<f64>,
    #[serde(default)]
    pub now: Option<DateTime<Utc>>,
}

const fn default_recall_limit() -> usize {
    10
}

impl Default for RecallQuery {
    fn default() -> Self {
        Self {
            query: String::new(),
            limit: default_recall_limit(),
            tiers: None,
            tags: None,
            session_id: None,
            include_superseded: false,
            min_score: None,
            now: None,
        }
    }
}

impl RecallQuery {
    #[must_use]
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    #[must_use]
    pub fn with_tiers(mut self, tiers: Vec<MemoryTier>) -> Self {
        self.tiers = Some(tiers);
        self
    }

    #[must_use]
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = Some(tags);
        self
    }

    #[must_use]
    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    #[must_use]
    pub fn with_include_superseded(mut self, include_superseded: bool) -> Self {
        self.include_superseded = include_superseded;
        self
    }

    #[must_use]
    pub fn with_min_score(mut self, min_score: f64) -> Self {
        self.min_score = Some(min_score);
        self
    }

    #[must_use]
    pub fn with_now(mut self, now: DateTime<Utc>) -> Self {
        self.now = Some(now);
        self
    }
}

/// Ranked result returned by [`MemoryStore::recall`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallHit {
    pub record: MemoryRecord,
    pub score: f64,
    pub bm25_score: f64,
    pub vector_score: f64,
    pub recency_score: f64,
}

/// Active and superseded counts across memory tiers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryStats {
    pub working: usize,
    pub episodic: usize,
    pub fact: usize,
    pub superseded: usize,
    pub total_active: usize,
}

/// Hybrid `SQLite` WAL + `FTS5` + vector cosine episodic and procedural memory store.
pub struct MemoryStore {
    conn: Mutex<Connection>,
}

impl MemoryStore {
    /// Opens or creates a WAL-mode `SQLite` memory store at `path`.
    pub fn open(path: impl AsRef<Path>) -> MemoryResult<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "busy_timeout", 5000_i64)?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.init_schema()?;
        Ok(store)
    }

    /// Opens an ephemeral in-memory `SQLite` store for isolated tests.
    pub fn open_in_memory() -> MemoryResult<Self> {
        let conn = Connection::open_in_memory()?;
        conn.pragma_update(None, "busy_timeout", 5000_i64)?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> MemoryResult<()> {
        let conn = self.conn.lock().map_err(|_| MemoryError::LockPoisoned)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS memories (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                tier TEXT NOT NULL CHECK(tier IN ('working', 'episodic', 'fact')),
                title TEXT,
                content TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                tags_text TEXT NOT NULL,
                session_id TEXT,
                source TEXT,
                importance REAL NOT NULL,
                content_hash TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TEXT NOT NULL,
                created_at_epoch REAL NOT NULL,
                updated_at TEXT NOT NULL,
                updated_at_epoch REAL NOT NULL,
                access_count INTEGER NOT NULL DEFAULT 0,
                superseded_by TEXT,
                superseded_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_memories_hash_active
                ON memories(content_hash) WHERE superseded_by IS NULL;
            CREATE INDEX IF NOT EXISTS idx_memories_tier_active
                ON memories(tier) WHERE superseded_by IS NULL;
            CREATE INDEX IF NOT EXISTS idx_memories_session
                ON memories(session_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                title,
                content,
                tags_text,
                content='memories',
                content_rowid='rowid',
                tokenize='unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                INSERT INTO memories_fts(rowid, title, content, tags_text)
                VALUES (new.rowid, COALESCE(new.title, ''), new.content, new.tags_text);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, title, content, tags_text)
                VALUES ('delete', old.rowid, COALESCE(old.title, ''), old.content, old.tags_text);
            END;

            CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF title, content, tags_text ON memories BEGIN
                INSERT INTO memories_fts(memories_fts, rowid, title, content, tags_text)
                VALUES ('delete', old.rowid, COALESCE(old.title, ''), old.content, old.tags_text);
                INSERT INTO memories_fts(rowid, title, content, tags_text)
                VALUES (new.rowid, COALESCE(new.title, ''), new.content, new.tags_text);
            END;",
        )?;
        Ok(())
    }

    /// Retains a memory with `Blake3` content deduplication, deterministic feature-hash embedding,
    /// and automatic `FTS5` index synchronization.
    pub fn retain(&self, memory: NewMemory) -> MemoryResult<MemoryRecord> {
        let mut conn = self.conn.lock().map_err(|_| MemoryError::LockPoisoned)?;
        let tx = conn.transaction()?;
        let record = retain_in_tx(&tx, memory, None)?;
        tx.commit()?;
        Ok(record)
    }

    /// Stores a durable build, test, or architecture lesson in the `Fact` tier.
    pub fn learn(
        &self,
        title: impl Into<String>,
        rule_or_lesson: impl Into<String>,
        tags: Vec<String>,
        session_id: Option<String>,
    ) -> MemoryResult<MemoryRecord> {
        let title_str = title.into();
        let trimmed_title = title_str.trim();
        let new_mem = NewMemory {
            tier: MemoryTier::Fact,
            title: (!trimmed_title.is_empty()).then(|| trimmed_title.to_string()),
            content: rule_or_lesson.into(),
            tags,
            session_id,
            source: Some("learn".to_string()),
            importance: 0.9,
        };
        self.retain(new_mem)
    }

    /// Marks `old_id` as superseded by inserting `replacement` while preserving full history.
    pub fn supersede(&self, old_id: &str, replacement: NewMemory) -> MemoryResult<MemoryRecord> {
        let mut conn = self.conn.lock().map_err(|_| MemoryError::LockPoisoned)?;
        let tx = conn.transaction()?;

        let existing: Option<(i64, Option<String>)> = tx
            .query_row(
                "SELECT rowid, superseded_by FROM memories WHERE id = ?1",
                params![old_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;

        let (old_rowid, already_superseded) =
            existing.ok_or_else(|| MemoryError::NotFound(old_id.to_string()))?;

        if already_superseded.is_some() {
            return Err(MemoryError::AlreadySuperseded(old_id.to_string()));
        }

        let new_record = retain_in_tx(&tx, replacement, Some(old_rowid))?;
        let now = Utc::now();
        let now_rfc3339 = now.to_rfc3339();
        let now_epoch = epoch_seconds(now);

        tx.execute(
            "UPDATE memories
             SET superseded_by = ?1, superseded_at = ?2, updated_at = ?2, updated_at_epoch = ?3
             WHERE rowid = ?4",
            params![new_record.id, now_rfc3339, now_epoch, old_rowid],
        )?;

        tx.commit()?;
        Ok(new_record)
    }

    /// Queries memories combining `FTS5` BM25 lexical rank, cosine vector similarity,
    /// importance/tier weighting, and recency decay.
    pub fn recall(&self, query: RecallQuery) -> MemoryResult<Vec<RecallHit>> {
        let RecallQuery {
            query: raw_query,
            limit,
            tiers,
            tags,
            session_id,
            include_superseded,
            min_score,
            now,
        } = query;

        if limit == 0 || tiers.as_ref().is_some_and(Vec::is_empty) {
            return Ok(Vec::new());
        }

        let trimmed_query = raw_query.trim();
        let has_query = !trimmed_query.is_empty();
        let query_vec = if has_query {
            embed_text(trimmed_query)
        } else {
            [0.0_f32; EMBEDDING_DIM]
        };
        let reference_epoch = epoch_seconds(now.unwrap_or_else(Utc::now));

        let mut conn = self.conn.lock().map_err(|_| MemoryError::LockPoisoned)?;
        let fts_scores = if let Some(match_expr) = build_fts_match_query(trimmed_query) {
            query_fts_scores(&conn, &match_expr)?
        } else {
            HashMap::new()
        };

        let candidates = query_filtered_records(
            &conn,
            tiers.as_deref(),
            session_id.as_deref(),
            include_superseded,
        )?;

        let normalized_tags = tags.map(|list| {
            list.into_iter()
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>()
        });

        let mut scored = score_candidates(
            candidates,
            &fts_scores,
            has_query,
            &query_vec,
            normalized_tags.as_deref(),
            reference_epoch,
            min_score,
        );

        scored.sort_by(|a, b| {
            b.1.score
                .total_cmp(&a.1.score)
                .then_with(|| b.1.record.updated_at.cmp(&a.1.record.updated_at))
                .then_with(|| a.1.record.id.cmp(&b.1.record.id))
        });
        scored.truncate(limit);

        bump_access_counts(&mut conn, &mut scored)?;
        Ok(scored.into_iter().map(|(_, hit)| hit).collect())
    }

    /// Returns active record counts per tier plus total active and superseded counts.
    pub fn stats(&self) -> MemoryResult<MemoryStats> {
        let conn = self.conn.lock().map_err(|_| MemoryError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT tier, superseded_by IS NOT NULL AS is_superseded, COUNT(*)
             FROM memories
             GROUP BY tier, is_superseded",
        )?;

        let mut stats = MemoryStats::default();
        let rows = stmt.query_map([], |row| {
            let tier: String = row.get(0)?;
            let is_superseded: bool = row.get(1)?;
            let count: i64 = row.get(2)?;
            Ok((tier, is_superseded, count))
        })?;

        for row in rows {
            let (tier_raw, is_superseded, count_i64) = row?;
            let count = usize::try_from(count_i64.max(0)).unwrap_or(0);
            if is_superseded {
                stats.superseded += count;
            } else {
                match MemoryTier::parse(&tier_raw)? {
                    MemoryTier::Working => stats.working += count,
                    MemoryTier::Episodic => stats.episodic += count,
                    MemoryTier::Fact => stats.fact += count,
                }
            }
        }
        stats.total_active = stats.working + stats.episodic + stats.fact;
        Ok(stats)
    }

    /// Fetches a single memory record by its ID, including superseded records.
    pub fn get(&self, id: &str) -> MemoryResult<Option<MemoryRecord>> {
        let conn = self.conn.lock().map_err(|_| MemoryError::LockPoisoned)?;
        let mut stmt = conn.prepare(
            "SELECT id, tier, title, content, tags_json, session_id, source,
                    importance, content_hash, embedding, created_at, updated_at,
                    access_count, superseded_by, superseded_at
             FROM memories
             WHERE id = ?1",
        )?;
        stmt.query_row(params![id], decode_memory_record)
            .optional()?
            .transpose()
    }
}

fn score_candidates(
    candidates: Vec<(i64, MemoryRecord, f64)>,
    fts_scores: &HashMap<i64, f64>,
    has_query: bool,
    query_vec: &[f32; EMBEDDING_DIM],
    req_tags: Option<&[String]>,
    reference_epoch: f64,
    min_score: Option<f64>,
) -> Vec<(i64, RecallHit)> {
    let mut scored = Vec::new();
    for (rowid, record, updated_epoch) in candidates {
        if let Some(tags) = req_tags
            && !tags.is_empty()
            && !record_matches_any_tag(&record.tags, tags)
        {
            continue;
        }

        let bm25_score = fts_scores.get(&rowid).copied().unwrap_or(0.0);
        let vector_score = if has_query {
            f64::from(cosine_similarity(query_vec, &record.embedding).max(0.0))
        } else {
            0.0
        };

        if has_query && bm25_score <= 0.0 && vector_score <= 0.0 {
            continue;
        }

        let age_hours = ((reference_epoch - updated_epoch) / 3600.0).max(0.0);
        let recency_score = 0.5_f64.powf(age_hours / record.tier.recency_half_life_hours());
        let tier_weight = record.tier.ranking_weight();
        let importance_factor = 0.6 + 0.4 * f64::from(record.importance.clamp(0.0, 1.0));

        let score = if has_query {
            let text_relevance = 0.55 * bm25_score + 0.45 * vector_score;
            text_relevance * tier_weight * importance_factor * (0.70 + 0.30 * recency_score)
        } else {
            tier_weight * importance_factor * recency_score
        };

        if let Some(threshold) = min_score
            && score < threshold
        {
            continue;
        }

        scored.push((
            rowid,
            RecallHit {
                record,
                score,
                bm25_score,
                vector_score,
                recency_score,
            },
        ));
    }
    scored
}

fn bump_access_counts(conn: &mut Connection, scored: &mut [(i64, RecallHit)]) -> MemoryResult<()> {
    if scored.is_empty() {
        return Ok(());
    }
    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare_cached(
            "UPDATE memories SET access_count = access_count + 1 WHERE rowid = ?1",
        )?;
        for (rowid, hit) in scored {
            stmt.execute(params![*rowid])?;
            hit.record.access_count += 1;
        }
    }
    tx.commit()?;
    Ok(())
}

fn retain_in_tx(
    tx: &Transaction<'_>,
    memory: NewMemory,
    exclude_rowid: Option<i64>,
) -> MemoryResult<MemoryRecord> {
    let NewMemory {
        tier,
        title,
        content,
        tags,
        session_id,
        source,
        importance,
    } = memory;

    if content.trim().is_empty() {
        return Err(MemoryError::InvalidInput(
            "memory content must not be empty".to_string(),
        ));
    }

    let clean_title = title.and_then(|t| {
        let trimmed = t.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    });
    let clean_tags = normalize_tags(tags);
    let clean_importance = normalize_importance(importance);
    let content_hash = content_blake3(&content);

    if let Some((rowid, existing_record)) =
        find_active_duplicate(tx, &content_hash, tier, exclude_rowid)?
    {
        return merge_duplicate_record(
            tx,
            rowid,
            existing_record,
            clean_title,
            clean_tags,
            clean_importance,
        );
    }

    insert_new_record(
        tx,
        tier,
        clean_title,
        content,
        clean_tags,
        session_id,
        source,
        clean_importance,
        content_hash,
    )
}

fn find_active_duplicate(
    tx: &Transaction<'_>,
    content_hash: &str,
    tier: MemoryTier,
    exclude_rowid: Option<i64>,
) -> MemoryResult<Option<(i64, MemoryRecord)>> {
    let existing: Option<(i64, MemoryResult<MemoryRecord>)> = tx
        .query_row(
            "SELECT rowid, id, tier, title, content, tags_json, session_id, source,
                    importance, content_hash, embedding, created_at, updated_at,
                    access_count, superseded_by, superseded_at
             FROM memories
             WHERE content_hash = ?1
               AND tier = ?2
               AND superseded_by IS NULL
               AND (?3 IS NULL OR rowid != ?3)
             LIMIT 1",
            params![content_hash, tier.as_str(), exclude_rowid],
            |row| {
                let rowid: i64 = row.get(0)?;
                let record = decode_memory_record_offset(row, 1)?;
                Ok((rowid, record))
            },
        )
        .optional()?;

    existing
        .map(|(rowid, res)| res.map(|rec| (rowid, rec)))
        .transpose()
}

fn merge_duplicate_record(
    tx: &Transaction<'_>,
    rowid: i64,
    mut existing: MemoryRecord,
    clean_title: Option<String>,
    clean_tags: Vec<String>,
    clean_importance: f32,
) -> MemoryResult<MemoryRecord> {
    let now = Utc::now();
    let now_rfc3339 = now.to_rfc3339();
    let now_epoch = epoch_seconds(now);

    let mut merged_tags = existing.tags.clone();
    let mut tags_changed = false;
    for tag in clean_tags {
        if !merged_tags.iter().any(|t| t.eq_ignore_ascii_case(&tag)) {
            merged_tags.push(tag);
            tags_changed = true;
        }
    }

    let merged_title = existing.title.clone().or(clean_title);
    let title_changed = merged_title != existing.title;
    let merged_importance = existing.importance.max(clean_importance);

    if tags_changed || title_changed {
        let embed_input =
            format_embedding_input(merged_title.as_deref(), &existing.content, &merged_tags);
        let new_embedding = embed_text(&embed_input);
        let tags_json = serde_json::to_string(&merged_tags)?;
        let tags_text = merged_tags.join(" ");
        let embedding_blob = encode_embedding(&new_embedding);

        tx.execute(
            "UPDATE memories
             SET title = ?1, tags_json = ?2, tags_text = ?3, embedding = ?4,
                 importance = ?5, updated_at = ?6, updated_at_epoch = ?7
             WHERE rowid = ?8",
            params![
                merged_title,
                tags_json,
                tags_text,
                embedding_blob,
                merged_importance,
                now_rfc3339,
                now_epoch,
                rowid
            ],
        )?;
        existing.title = merged_title;
        existing.tags = merged_tags;
        existing.embedding = new_embedding.to_vec();
    } else {
        tx.execute(
            "UPDATE memories
             SET importance = ?1, updated_at = ?2, updated_at_epoch = ?3
             WHERE rowid = ?4",
            params![merged_importance, now_rfc3339, now_epoch, rowid],
        )?;
    }

    existing.importance = merged_importance;
    existing.updated_at = now;
    Ok(existing)
}

#[allow(clippy::too_many_arguments)]
fn insert_new_record(
    tx: &Transaction<'_>,
    tier: MemoryTier,
    title: Option<String>,
    content: String,
    tags: Vec<String>,
    session_id: Option<String>,
    source: Option<String>,
    importance: f32,
    content_hash: String,
) -> MemoryResult<MemoryRecord> {
    let now = Utc::now();
    let now_rfc3339 = now.to_rfc3339();
    let now_epoch = epoch_seconds(now);
    let id = generate_memory_id(&content_hash);
    let embed_input = format_embedding_input(title.as_deref(), &content, &tags);
    let embedding = embed_text(&embed_input);
    let embedding_blob = encode_embedding(&embedding);
    let tags_json = serde_json::to_string(&tags)?;
    let tags_text = tags.join(" ");

    tx.execute(
        "INSERT INTO memories (
            id, tier, title, content, tags_json, tags_text, session_id, source,
            importance, content_hash, embedding, created_at, created_at_epoch,
            updated_at, updated_at_epoch, access_count, superseded_by, superseded_at
         ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
            ?9, ?10, ?11, ?12, ?13,
            ?12, ?13, 0, NULL, NULL
         )",
        params![
            id,
            tier.as_str(),
            title,
            content,
            tags_json,
            tags_text,
            session_id,
            source,
            importance,
            content_hash,
            embedding_blob,
            now_rfc3339,
            now_epoch,
        ],
    )?;

    Ok(MemoryRecord {
        id,
        tier,
        title,
        content,
        tags,
        session_id,
        source,
        importance,
        content_hash,
        embedding: embedding.to_vec(),
        created_at: now,
        updated_at: now,
        access_count: 0,
        superseded_by: None,
        superseded_at: None,
    })
}

fn query_fts_scores(conn: &Connection, match_expr: &str) -> MemoryResult<HashMap<i64, f64>> {
    let mut stmt = conn.prepare(
        "SELECT rowid, bm25(memories_fts, 2.0, 1.0, 1.5)
         FROM memories_fts
         WHERE memories_fts MATCH ?1",
    )?;
    let rows = stmt.query_map(params![match_expr], |row| {
        let rowid: i64 = row.get(0)?;
        let raw_bm25: f64 = row.get(1)?;
        Ok((rowid, raw_bm25))
    })?;

    let mut scores = HashMap::new();
    for row in rows {
        let (rowid, raw_bm25) = row?;
        // SQLite FTS5 bm25() returns negative values where more negative = stronger match.
        let magnitude = (-raw_bm25).max(0.0);
        let normalized = magnitude / (1.0 + magnitude);
        scores.insert(rowid, normalized);
    }
    Ok(scores)
}

fn query_filtered_records(
    conn: &Connection,
    tiers: Option<&[MemoryTier]>,
    session_id: Option<&str>,
    include_superseded: bool,
) -> MemoryResult<Vec<(i64, MemoryRecord, f64)>> {
    let mut sql = String::from(
        "SELECT rowid, updated_at_epoch, id, tier, title, content, tags_json, session_id, source,
                importance, content_hash, embedding, created_at, updated_at,
                access_count, superseded_by, superseded_at
         FROM memories
         WHERE 1=1",
    );
    let mut bound: Vec<Value> = Vec::new();

    if !include_superseded {
        sql.push_str(" AND superseded_by IS NULL");
    }

    if let Some(sid) = session_id {
        bound.push(Value::Text(sid.to_string()));
        sql.push_str(" AND session_id = ?");
        sql.push_str(&bound.len().to_string());
    }

    if let Some(tier_list) = tiers {
        sql.push_str(" AND tier IN (");
        for (idx, tier) in tier_list.iter().enumerate() {
            if idx > 0 {
                sql.push_str(", ");
            }
            bound.push(Value::Text(tier.as_str().to_string()));
            sql.push('?');
            sql.push_str(&bound.len().to_string());
        }
        sql.push(')');
    }

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(bound), |row| {
        let rowid: i64 = row.get(0)?;
        let updated_epoch: f64 = row.get(1)?;
        let record = decode_memory_record_offset(row, 2)?;
        Ok((rowid, record, updated_epoch))
    })?;

    let mut out = Vec::new();
    for row in rows {
        let (rowid, record_res, updated_epoch) = row?;
        out.push((rowid, record_res?, updated_epoch));
    }
    Ok(out)
}

fn decode_memory_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<MemoryResult<MemoryRecord>> {
    decode_memory_record_offset(row, 0)
}

fn decode_memory_record_offset(
    row: &rusqlite::Row<'_>,
    offset: usize,
) -> rusqlite::Result<MemoryResult<MemoryRecord>> {
    let id: String = row.get(offset)?;
    let tier_raw: String = row.get(offset + 1)?;
    let title: Option<String> = row.get(offset + 2)?;
    let content: String = row.get(offset + 3)?;
    let tags_json: String = row.get(offset + 4)?;
    let session_id: Option<String> = row.get(offset + 5)?;
    let source: Option<String> = row.get(offset + 6)?;
    let importance: f32 = row.get(offset + 7)?;
    let content_hash: String = row.get(offset + 8)?;
    let embedding_blob: Vec<u8> = row.get(offset + 9)?;
    let created_at_raw: String = row.get(offset + 10)?;
    let updated_at_raw: String = row.get(offset + 11)?;
    let access_count_i64: i64 = row.get(offset + 12)?;
    let superseded_by: Option<String> = row.get(offset + 13)?;
    let superseded_at_raw: Option<String> = row.get(offset + 14)?;

    Ok((|| {
        let tier = MemoryTier::parse(&tier_raw)?;
        let tags: Vec<String> = serde_json::from_str(&tags_json)?;
        let embedding = decode_embedding(&embedding_blob)?;
        let created_at = parse_rfc3339(&created_at_raw)?;
        let updated_at = parse_rfc3339(&updated_at_raw)?;
        let superseded_at = superseded_at_raw
            .as_deref()
            .map(parse_rfc3339)
            .transpose()?;
        let access_count = u64::try_from(access_count_i64.max(0)).unwrap_or(0);

        Ok(MemoryRecord {
            id,
            tier,
            title,
            content,
            tags,
            session_id,
            source,
            importance,
            content_hash,
            embedding,
            created_at,
            updated_at,
            access_count,
            superseded_by,
            superseded_at,
        })
    })())
}

fn parse_rfc3339(raw: &str) -> MemoryResult<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|err| MemoryError::CorruptData(format!("invalid timestamp '{raw}': {err}")))
}

fn epoch_seconds(ts: DateTime<Utc>) -> f64 {
    let secs = ts.timestamp() as f64;
    let subsec = f64::from(ts.timestamp_subsec_nanos()) / 1_000_000_000.0;
    secs + subsec
}

/// Computes canonical lowercase hex `Blake3` hash for content deduplication.
pub fn content_blake3(content: &str) -> String {
    blake3::hash(content.as_bytes()).to_hex().to_string()
}

fn generate_memory_id(content_hash: &str) -> String {
    let seq = NEXT_ID_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = Utc::now().timestamp_nanos_opt().unwrap_or_default();
    let mut hasher = blake3::Hasher::new();
    hasher.update(content_hash.as_bytes());
    hasher.update(&nanos.to_le_bytes());
    hasher.update(&seq.to_le_bytes());
    let hex = hasher.finalize().to_hex();
    format!("mem_{}", &hex.as_str()[..16])
}

fn normalize_tags(tags: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for tag in tags {
        let trimmed = tag.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = trimmed.to_ascii_lowercase();
        if seen.insert(key) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn normalize_importance(raw: f32) -> f32 {
    if raw.is_nan() {
        default_importance()
    } else {
        raw.clamp(0.0, 1.0)
    }
}

fn format_embedding_input(title: Option<&str>, content: &str, tags: &[String]) -> String {
    let mut parts = String::with_capacity(content.len() + 64);
    if let Some(t) = title {
        parts.push_str(t);
        parts.push(' ');
    }
    parts.push_str(content);
    if !tags.is_empty() {
        parts.push(' ');
        parts.push_str(&tags.join(" "));
    }
    parts
}

fn record_matches_any_tag(record_tags: &[String], normalized_required: &[String]) -> bool {
    record_tags.iter().any(|tag| {
        let lower = tag.to_ascii_lowercase();
        normalized_required.iter().any(|req| req == &lower)
    })
}

fn tokenize_alnum(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            for lc in ch.to_lowercase() {
                current.push(lc);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn build_fts_match_query(raw: &str) -> Option<String> {
    let tokens = tokenize_alnum(raw);
    if tokens.is_empty() {
        return None;
    }
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for token in tokens {
        if seen.insert(token.clone()) {
            terms.push(format!("\"{token}\""));
        }
    }
    Some(terms.join(" OR "))
}

/// Computes a deterministic L2-normalized 64-dimensional signed feature-hash embedding
/// combining word unigrams, word bigrams, and character 3-grams.
pub fn embed_text(text: &str) -> [f32; EMBEDDING_DIM] {
    let mut vec = [0.0_f32; EMBEDDING_DIM];
    let tokens = tokenize_alnum(text);
    if tokens.is_empty() {
        return vec;
    }

    for (idx, token) in tokens.iter().enumerate() {
        accumulate_feature(&mut vec, "w", token, 1.0);

        if let Some(next) = tokens.get(idx + 1) {
            let bigram = format!("{token}_{next}");
            accumulate_feature(&mut vec, "b", &bigram, 0.7);
        }

        let chars: Vec<char> = token.chars().collect();
        if chars.len() >= 3 {
            for win in chars.windows(3) {
                let trigram: String = win.iter().collect();
                accumulate_feature(&mut vec, "c", &trigram, 0.35);
            }
        }
    }

    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

fn accumulate_feature(vec: &mut [f32; EMBEDDING_DIM], namespace: &str, feature: &str, weight: f32) {
    let mut hasher = blake3::Hasher::new();
    hasher.update(namespace.as_bytes());
    hasher.update(&[0]);
    hasher.update(feature.as_bytes());
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    let bucket =
        (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize) % EMBEDDING_DIM;
    let sign = if (bytes[4] & 1) == 0 {
        1.0_f32
    } else {
        -1.0_f32
    };
    vec[bucket] += sign * weight;
}

/// Computes cosine similarity between two equal-length vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f32;
    let mut norm_a = 0.0_f32;
    let mut norm_b = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f32::EPSILON {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

fn encode_embedding(vec: &[f32; EMBEDDING_DIM]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(EMBEDDING_DIM * 4);
    for &val in vec {
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    bytes
}

fn decode_embedding(blob: &[u8]) -> MemoryResult<Vec<f32>> {
    if blob.len() != EMBEDDING_DIM * 4 {
        return Err(MemoryError::CorruptData(format!(
            "expected {} embedding bytes, got {}",
            EMBEDDING_DIM * 4,
            blob.len()
        )));
    }
    let mut out = Vec::with_capacity(EMBEDDING_DIM);
    for chunk in blob.chunks_exact(4) {
        let arr = [chunk[0], chunk[1], chunk[2], chunk[3]];
        out.push(f32::from_le_bytes(arr));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use chrono::Duration;
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn wal_persistence_and_stats_work() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("memory.sqlite");

        {
            let store = MemoryStore::open(&db_path).expect("open store");
            store
                .retain(
                    NewMemory::new(MemoryTier::Working, "Current refactor focuses on parser")
                        .with_session_id("sess-1"),
                )
                .expect("retain working");
            store
                .retain(
                    NewMemory::new(MemoryTier::Episodic, "Fixed timeout bug in HTTP client")
                        .with_tags(vec!["http".to_string(), "bugfix".to_string()]),
                )
                .expect("retain episodic");
            store
                .learn(
                    "Clippy policy",
                    "Always run cargo clippy with -D warnings before committing",
                    vec!["rust".to_string(), "ci".to_string()],
                    Some("sess-1".to_string()),
                )
                .expect("learn fact");

            let stats = store.stats().expect("stats");
            assert_eq!(stats.working, 1);
            assert_eq!(stats.episodic, 1);
            assert_eq!(stats.fact, 1);
            assert_eq!(stats.superseded, 0);
            assert_eq!(stats.total_active, 3);
        }

        // Re-open from disk to verify durable WAL persistence.
        let reopened = MemoryStore::open(&db_path).expect("reopen store");
        let stats = reopened.stats().expect("stats after reopen");
        assert_eq!(stats.total_active, 3);
        assert_eq!(stats.fact, 1);
    }

    #[test]
    fn blake3_deduplication_prevents_duplicates_and_merges_tags() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");

        let first = store
            .retain(
                NewMemory::new(
                    MemoryTier::Episodic,
                    "SQLite WAL mode allows concurrent readers with a single writer",
                )
                .with_tags(vec!["sqlite".to_string()])
                .with_importance(0.4),
            )
            .expect("first retain");

        let second = store
            .retain(
                NewMemory::new(
                    MemoryTier::Episodic,
                    "SQLite WAL mode allows concurrent readers with a single writer",
                )
                .with_tags(vec!["SQLite".to_string(), "concurrency".to_string()])
                .with_importance(0.85),
            )
            .expect("second retain");

        assert_eq!(first.id, second.id);
        assert_eq!(first.content_hash, second.content_hash);
        assert!((second.importance - 0.85).abs() < 1e-5);
        assert_eq!(second.tags, vec!["sqlite", "concurrency"]);

        let stats = store.stats().expect("stats");
        assert_eq!(stats.episodic, 1);
        assert_eq!(stats.total_active, 1);

        // Merged tag should be searchable via FTS5 after trigger sync.
        let hits = store
            .recall(RecallQuery::new("concurrency"))
            .expect("recall merged tag");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.id, first.id);
    }

    #[test]
    fn embedding_is_deterministic_normalized_and_semantically_aligned() {
        let v1 = embed_text("Rust clippy diagnostics and compiler warnings");
        let v2 = embed_text("Rust clippy diagnostics and compiler warnings");
        let v_similar = embed_text("Rust compiler diagnostic warning");
        let v_unrelated = embed_text("strawberry cheesecake recipe with sugar");

        for (a, b) in v1.iter().zip(&v2) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let norm: f32 = v1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);

        let sim_self = cosine_similarity(&v1, &v2);
        let sim_related = cosine_similarity(&v1, &v_similar);
        let sim_unrelated = cosine_similarity(&v1, &v_unrelated);

        assert!((sim_self - 1.0).abs() < 1e-4);
        assert!(sim_related > sim_unrelated);
        assert!(sim_related > 0.3);
    }

    #[test]
    fn hybrid_fts5_and_vector_cosine_recall_ranks_relevant_hits() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");

        let target = store
            .learn(
                "Cargo Workspace Verification",
                "Run boat_verify.ps1 to execute cargo fmt, clippy, and unit tests remotely",
                vec!["cargo".to_string(), "verification".to_string()],
                None,
            )
            .expect("learn target");

        let morphological = store
            .retain(
                NewMemory::new(
                    MemoryTier::Episodic,
                    "Investigated compilation failures in remote sandbox verification",
                )
                .with_importance(0.6),
            )
            .expect("retain morphological");

        let unrelated = store
            .retain(
                NewMemory::new(
                    MemoryTier::Episodic,
                    "Frontend CSS flexbox alignment for sidebar buttons",
                )
                .with_importance(0.9),
            )
            .expect("retain unrelated");

        // Exact + vector match puts `target` first.
        let hits = store
            .recall(RecallQuery::new("boat_verify clippy tests"))
            .expect("recall exact");
        assert!(!hits.is_empty());
        assert_eq!(hits[0].record.id, target.id);
        assert!(hits[0].bm25_score > 0.0);
        assert!(hits[0].vector_score > 0.0);
        assert_ne!(hits[0].record.id, unrelated.id);

        // Vector-only morphological match (no exact FTS5 token for "compiling" vs "compilation")
        // still recovers `morphological` via character 3-gram cosine similarity.
        let vec_hits = store
            .recall(RecallQuery::new("compiling sandbox"))
            .expect("recall vector");
        assert!(
            vec_hits.iter().any(|h| h.record.id == morphological.id),
            "expected morphological match via hybrid vector similarity"
        );
    }

    #[test]
    fn supersede_marks_old_fact_and_filters_by_default() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");

        let old = store
            .learn(
                "Legacy Runner",
                "Use local cargo test directly on Windows",
                vec!["build".to_string()],
                Some("s1".to_string()),
            )
            .expect("learn old");

        let replacement = store
            .supersede(
                &old.id,
                NewMemory::new(
                    MemoryTier::Fact,
                    "Use boat_verify.ps1 on remote Linux sandbox instead of local Windows cargo",
                )
                .with_title("Remote Runner")
                .with_tags(vec!["build".to_string(), "boat".to_string()])
                .with_importance(0.95),
            )
            .expect("supersede");

        // History preserved in direct lookup.
        let old_loaded = store.get(&old.id).expect("get old").expect("old exists");
        assert_eq!(
            old_loaded.superseded_by.as_deref(),
            Some(replacement.id.as_str())
        );
        assert!(old_loaded.superseded_at.is_some());

        // Stats reflect 1 active fact and 1 superseded record.
        let stats = store.stats().expect("stats");
        assert_eq!(stats.fact, 1);
        assert_eq!(stats.superseded, 1);
        assert_eq!(stats.total_active, 1);

        // Default recall excludes superseded fact.
        let active_hits = store
            .recall(RecallQuery::new("cargo Windows"))
            .expect("recall active");
        assert!(active_hits.iter().all(|h| h.record.id != old.id));
        assert!(active_hits.iter().any(|h| h.record.id == replacement.id));

        // Explicit include_superseded surfaces historical record too.
        let all_hits = store
            .recall(RecallQuery::new("cargo Windows").with_include_superseded(true))
            .expect("recall with superseded");
        assert!(all_hits.iter().any(|h| h.record.id == old.id));
        assert!(all_hits.iter().any(|h| h.record.id == replacement.id));

        // Double-superseding returns AlreadySuperseded.
        let err = store
            .supersede(&old.id, NewMemory::new(MemoryTier::Fact, "another"))
            .expect_err("double supersede must fail");
        assert!(matches!(err, MemoryError::AlreadySuperseded(_)));
    }

    #[test]
    fn recall_respects_filters_and_recency_decay() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");

        let a = store
            .retain(
                NewMemory::new(MemoryTier::Working, "Inspecting token streaming parser")
                    .with_session_id("sess-a")
                    .with_tags(vec!["sse".to_string()])
                    .with_importance(0.8),
            )
            .expect("retain a");
        let _b = store
            .retain(
                NewMemory::new(MemoryTier::Episodic, "Inspecting token streaming backoff")
                    .with_session_id("sess-b")
                    .with_tags(vec!["http".to_string()])
                    .with_importance(0.8),
            )
            .expect("retain b");

        let filtered = store
            .recall(
                RecallQuery::new("token streaming")
                    .with_tiers(vec![MemoryTier::Working])
                    .with_session_id("sess-a")
                    .with_tags(vec!["SSE".to_string()]),
            )
            .expect("filtered recall");
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].record.id, a.id);

        // Verify recency decay decreases score as reference timestamp advances.
        let now_hits = store
            .recall(RecallQuery::new("token streaming").with_now(a.updated_at))
            .expect("now recall");
        let future_hits = store
            .recall(RecallQuery::new("token streaming").with_now(a.updated_at + Duration::days(30)))
            .expect("future recall");

        assert!(now_hits[0].recency_score > future_hits[0].recency_score);
        assert!(now_hits[0].score > future_hits[0].score);
    }

    #[test]
    fn empty_content_and_fts_special_chars_are_handled_safely() {
        let store = MemoryStore::open_in_memory().expect("in-memory store");

        let err = store
            .retain(NewMemory::new(MemoryTier::Working, "   \n\t  "))
            .expect_err("empty content rejected");
        assert!(matches!(err, MemoryError::InvalidInput(_)));

        store
            .retain(NewMemory::new(
                MemoryTier::Episodic,
                "Handle FTS5 punctuation like -D warnings, foo::bar(), and NOT/OR operators",
            ))
            .expect("retain punctuation");

        let hits = store
            .recall(RecallQuery::new("-D warnings NOT foo::bar()? \"unclosed"))
            .expect("fts query with operators must not fail");
        assert_eq!(hits.len(), 1);
    }
}
