//! Stage 3 hybrid `SQLite` `FTS5` + vector cosine episodic and procedural memory store.

pub mod store;

pub use store::{
    EMBEDDING_DIM, MemoryError, MemoryRecord, MemoryResult, MemoryStats, MemoryStore, MemoryTier,
    NewMemory, RecallHit, RecallQuery, content_blake3, cosine_similarity, embed_text,
};
