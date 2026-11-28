use std::collections::BTreeMap;

use omp_core::config::WireProtocol;
use omp_core::error::{OmpError, Result};
use omp_core::session::{SessionNode, TurnRole};
use omp_core::skills::{ProjectContextSlice, SkillIndexEntry};
use omp_core::tool::{
    CoreToolId, ToolDefinition, ToolsetSpec, frozen_core_tool_definitions, lazy_toolset_catalog,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const PREFIX_SCHEMA_VERSION: &str = "omp-kv-prefix-v1";

#[derive(Serialize)]
struct CanonicalPrefixView<'a> {
    version: &'static str,
    system_prompt: &'a str,
    static_repo_map: &'a str,
    core_tools: &'a [ToolDefinition],
}

/// Immutable, Blake3-verified prompt prefix (`system_prompt` + `static_repo_map` + frozen 6 core tools).
///
/// Once constructed, none of its fields may be mutated; every request built from it asserts that
/// the serialized prefix bytes still match `prefix_blake3()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrozenPrefix {
    system_prompt: String,
    static_repo_map: String,
    core_tools: Vec<ToolDefinition>,
    canonical_bytes: Vec<u8>,
    blake3_bytes: [u8; 32],
    blake3_hex: String,
}

impl FrozenPrefix {
    /// Creates a new `FrozenPrefix` locked to `omp_core::tool::frozen_core_tool_definitions()`.
    pub fn new(system_prompt: impl Into<String>, static_repo_map: impl Into<String>) -> Self {
        let system_prompt = system_prompt.into();
        let static_repo_map = static_repo_map.into();
        let core_tools = frozen_core_tool_definitions();
        let canonical_bytes =
            Self::serialize_canonical(&system_prompt, &static_repo_map, &core_tools);
        let hash = blake3::hash(&canonical_bytes);
        let blake3_bytes = *hash.as_bytes();
        let blake3_hex = hash.to_hex().to_string();
        Self {
            system_prompt,
            static_repo_map,
            core_tools,
            canonical_bytes,
            blake3_bytes,
            blake3_hex,
        }
    }

    /// Creates a `FrozenPrefix` with explicit tool definitions, verifying they match the frozen 6-tool surface.
    pub fn with_core_tools(
        system_prompt: impl Into<String>,
        static_repo_map: impl Into<String>,
        core_tools: Vec<ToolDefinition>,
    ) -> Result<Self> {
        Self::validate_core_tools(&core_tools)?;
        let system_prompt = system_prompt.into();
        let static_repo_map = static_repo_map.into();
        let canonical_bytes =
            Self::serialize_canonical(&system_prompt, &static_repo_map, &core_tools);
        let hash = blake3::hash(&canonical_bytes);
        let blake3_bytes = *hash.as_bytes();
        let blake3_hex = hash.to_hex().to_string();
        Ok(Self {
            system_prompt,
            static_repo_map,
            core_tools,
            canonical_bytes,
            blake3_bytes,
            blake3_hex,
        })
    }

    fn validate_core_tools(tools: &[ToolDefinition]) -> Result<()> {
        if tools.len() != CoreToolId::ALL.len() {
            return Err(OmpError::InvalidArgs {
                tool: "frozen_prefix".to_string(),
                message: format!(
                    "frozen prefix requires exactly {} core tools, got {}; lazy toolsets must mount in TailDelta",
                    CoreToolId::ALL.len(),
                    tools.len()
                ),
            });
        }
        for (expected, actual) in CoreToolId::ALL.iter().zip(tools.iter()) {
            if actual.name != expected.as_str() {
                return Err(OmpError::InvalidArgs {
                    tool: "frozen_prefix".to_string(),
                    message: format!(
                        "frozen core tool mismatch: expected '{}', got '{}'",
                        expected.as_str(),
                        actual.name
                    ),
                });
            }
        }
        Ok(())
    }

    fn serialize_canonical(
        system_prompt: &str,
        static_repo_map: &str,
        core_tools: &[ToolDefinition],
    ) -> Vec<u8> {
        let view = CanonicalPrefixView {
            version: PREFIX_SCHEMA_VERSION,
            system_prompt,
            static_repo_map,
            core_tools,
        };
        serde_json::to_vec(&view).unwrap_or_default()
    }

    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    pub fn static_repo_map(&self) -> &str {
        &self.static_repo_map
    }

    pub fn core_tools(&self) -> &[ToolDefinition] {
        &self.core_tools
    }

    pub fn canonical_bytes(&self) -> &[u8] {
        &self.canonical_bytes
    }

    /// Returns the canonical 64-char hex Blake3 digest of the frozen prefix.
    pub fn prefix_blake3(&self) -> &str {
        &self.blake3_hex
    }

    /// Returns the raw 32-byte Blake3 digest of the frozen prefix.
    pub const fn prefix_blake3_bytes(&self) -> [u8; 32] {
        self.blake3_bytes
    }

    /// Renders the frozen system prompt + static repository map block.
    pub fn combined_system_text(&self) -> String {
        if self.static_repo_map.trim().is_empty() {
            self.system_prompt.clone()
        } else {
            format!(
                "{}\n\n<repo_map>\n{}\n</repo_map>",
                self.system_prompt, self.static_repo_map
            )
        }
    }

    /// Re-serializes and verifies byte-for-byte immutability against the stored Blake3 digest.
    pub fn verify(&self) -> Result<()> {
        Self::validate_core_tools(&self.core_tools)?;
        let recomputed =
            Self::serialize_canonical(&self.system_prompt, &self.static_repo_map, &self.core_tools);
        let hash = blake3::hash(&recomputed);
        if recomputed != self.canonical_bytes || *hash.as_bytes() != self.blake3_bytes {
            return Err(OmpError::Session(format!(
                "KV-cache prefix invariant violated: expected {}, got {}",
                self.blake3_hex,
                hash.to_hex()
            )));
        }
        Ok(())
    }
}

/// Recorded tool invocation stored inside an assistant `TurnMessage`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Append-only conversation turn message committed to KV-cache history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnMessage {
    pub role: TurnRole,
    pub content: String,
    pub tool_calls: Vec<ToolCallRecord>,
    pub tool_call_id: Option<String>,
    pub tool_name: Option<String>,
}

impl TurnMessage {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: TurnRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: TurnRole::Assistant,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn assistant_with_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<ToolCallRecord>,
    ) -> Self {
        Self {
            role: TurnRole::Assistant,
            content: content.into(),
            tool_calls,
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn tool_result(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: TurnRole::ToolResult,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
            tool_name: Some(tool_name.into()),
        }
    }

    /// Converts an `omp_core::session::SessionNode` into a structured `TurnMessage`.
    pub fn from_session_node(node: &SessionNode) -> Result<Self> {
        let tool_calls = match &node.tool_calls_json {
            Some(raw) if !raw.trim().is_empty() => {
                serde_json::from_str::<Vec<ToolCallRecord>>(raw)?
            }
            _ => Vec::new(),
        };
        Ok(Self {
            role: node.role,
            content: node.content.clone(),
            tool_calls,
            tool_call_id: None,
            tool_name: None,
        })
    }

    fn canonical_blake3(&self) -> [u8; 32] {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        *blake3::hash(&bytes).as_bytes()
    }
}

/// Lazily mounted power toolset guide & schema injected ONLY into `TailDelta`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MountedToolsetGuide {
    pub name: String,
    pub summary: String,
    pub operations: Vec<String>,
    pub schema: Option<Value>,
    pub guide: Option<String>,
}

impl MountedToolsetGuide {
    pub fn from_spec(spec: &ToolsetSpec, guide: Option<String>, schema: Option<Value>) -> Self {
        Self {
            name: spec.name.clone(),
            summary: spec.summary.clone(),
            operations: spec.operations.clone(),
            schema,
            guide,
        }
    }
}

/// Ephemeral per-turn tail context appended strictly AFTER the frozen prefix and turn history.
///
/// Changing git status, LSP diagnostics, newly mounted `load_toolset` guides/schemas, or TTSR
/// corrective rules here never alters `prefix_blake3()` or invalidates prior KV-cache blocks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailDelta {
    pub git_status: Option<String>,
    pub diagnostics: Vec<String>,
    pub mounted_toolsets: BTreeMap<String, MountedToolsetGuide>,
    pub ttsr_injections: Vec<String>,
    pub notes: Vec<String>,
    #[serde(default)]
    pub project_context: Vec<ProjectContextSlice>,
    #[serde(default)]
    pub skill_index: Vec<SkillIndexEntry>,
    #[serde(default)]
    pub activated_skills: BTreeMap<String, String>,
    #[serde(default)]
    pub compaction_checkpoint: Option<String>,
}

impl TailDelta {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.git_status
            .as_deref()
            .is_none_or(|s| s.trim().is_empty())
            && self.diagnostics.is_empty()
            && self.mounted_toolsets.is_empty()
            && self.ttsr_injections.is_empty()
            && self.notes.is_empty()
            && self.project_context.is_empty()
            && self.skill_index.is_empty()
            && self.activated_skills.is_empty()
            && self
                .compaction_checkpoint
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
    }

    /// Mounts a known catalog toolset from `omp_core::tool::lazy_toolset_catalog()` into the tail.
    pub fn mount_toolset(
        &mut self,
        name: &str,
        guide: Option<String>,
        schema: Option<Value>,
    ) -> Result<()> {
        let catalog = lazy_toolset_catalog();
        let spec = catalog
            .get(name)
            .ok_or_else(|| OmpError::UnknownTool(name.to_string()))?;
        self.mounted_toolsets.insert(
            name.to_string(),
            MountedToolsetGuide::from_spec(spec, guide, schema),
        );
        Ok(())
    }

    /// Mounts an arbitrary/plugin toolset guide into the tail without touching the frozen prefix.
    pub fn mount_custom_toolset(&mut self, entry: MountedToolsetGuide) {
        self.mounted_toolsets.insert(entry.name.clone(), entry);
    }

    pub fn push_diagnostic(&mut self, diagnostic: impl Into<String>) {
        self.diagnostics.push(diagnostic.into());
    }

    pub fn push_ttsr_injection(&mut self, instruction: impl Into<String>) {
        self.ttsr_injections.push(instruction.into());
    }

    pub fn push_note(&mut self, note: impl Into<String>) {
        self.notes.push(note.into());
    }

    pub fn set_project_context(&mut self, context: Vec<ProjectContextSlice>) {
        self.project_context = context;
    }

    pub fn set_skill_index(&mut self, index: Vec<SkillIndexEntry>) {
        self.skill_index = index;
    }

    pub fn activate_skill(&mut self, name: impl Into<String>, body: impl Into<String>) {
        self.activated_skills.insert(name.into(), body.into());
    }

    pub fn set_compaction_checkpoint(&mut self, summary: Option<String>) {
        self.compaction_checkpoint = summary.filter(|s| !s.trim().is_empty());
    }

    /// Merges another `TailDelta` after `self` deterministically.
    #[must_use]
    pub fn merged_with(&self, overlay: &Self) -> Self {
        let mut out = self.clone();
        if let Some(status) = &overlay.git_status {
            out.git_status = Some(status.clone());
        }
        out.diagnostics.extend(overlay.diagnostics.iter().cloned());
        for (k, v) in &overlay.mounted_toolsets {
            out.mounted_toolsets.insert(k.clone(), v.clone());
        }
        out.ttsr_injections
            .extend(overlay.ttsr_injections.iter().cloned());
        out.notes.extend(overlay.notes.iter().cloned());
        if !overlay.project_context.is_empty() {
            out.project_context.clone_from(&overlay.project_context);
        }
        if !overlay.skill_index.is_empty() {
            out.skill_index.clone_from(&overlay.skill_index);
        }
        for (k, v) in &overlay.activated_skills {
            out.activated_skills.insert(k.clone(), v.clone());
        }
        if let Some(cp) = &overlay.compaction_checkpoint {
            out.compaction_checkpoint = Some(cp.clone());
        }
        out
    }

    /// Renders a deterministic `<tail_delta>` block, or `None` if all fields are empty.
    pub fn render(&self) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let mut sections = Vec::new();

        if !self.project_context.is_empty() {
            let rendered: Vec<String> = self
                .project_context
                .iter()
                .map(|s| format!("<!-- {} -->\n{}", s.relative_path, s.content.trim()))
                .collect();
            sections.push(format!(
                "<project_context>\n{}\n</project_context>",
                rendered.join("\n\n")
            ));
        }
        if !self.skill_index.is_empty() {
            let rendered: Vec<String> = self
                .skill_index
                .iter()
                .map(|s| format!("- {}: {}", s.name, s.description))
                .collect();
            sections.push(format!(
                "<available_skills>\n{}\n</available_skills>",
                rendered.join("\n")
            ));
        }
        if !self.activated_skills.is_empty() {
            let rendered: Vec<String> = self
                .activated_skills
                .iter()
                .map(|(name, body)| format!("## skill:{name}\n{}", body.trim()))
                .collect();
            sections.push(format!(
                "<activated_skills>\n{}\n</activated_skills>",
                rendered.join("\n---\n")
            ));
        }
        if let Some(checkpoint) = &self.compaction_checkpoint
            && !checkpoint.trim().is_empty()
        {
            sections.push(format!(
                "<compaction_checkpoint>\n{}\n</compaction_checkpoint>",
                checkpoint.trim()
            ));
        }
        if let Some(git) = &self.git_status
            && !git.trim().is_empty()
        {
            sections.push(format!("<git_status>\n{}\n</git_status>", git.trim()));
        }
        if !self.diagnostics.is_empty() {
            sections.push(format!(
                "<diagnostics>\n{}\n</diagnostics>",
                self.diagnostics.join("\n")
            ));
        }
        if !self.mounted_toolsets.is_empty() {
            let mut toolset_blocks = Vec::with_capacity(self.mounted_toolsets.len());
            for entry in self.mounted_toolsets.values() {
                let mut block = format!(
                    "toolset={} ops=[{}] summary={}",
                    entry.name,
                    entry.operations.join(","),
                    entry.summary
                );
                if let Some(guide) = &entry.guide {
                    block.push_str("\nguide: ");
                    block.push_str(guide);
                }
                if let Some(schema) = &entry.schema {
                    block.push_str("\nschema: ");
                    block.push_str(&schema.to_string());
                }
                toolset_blocks.push(block);
            }
            sections.push(format!(
                "<mounted_toolsets>\n{}\n</mounted_toolsets>",
                toolset_blocks.join("\n---\n")
            ));
        }
        if !self.ttsr_injections.is_empty() {
            sections.push(format!(
                "<stream_rule_corrections>\n{}\n</stream_rule_corrections>",
                self.ttsr_injections.join("\n")
            ));
        }
        if !self.notes.is_empty() {
            sections.push(format!(
                "<tail_notes>\n{}\n</tail_notes>",
                self.notes.join("\n")
            ));
        }

        Some(format!(
            "<tail_delta>\n{}\n</tail_delta>",
            sections.join("\n")
        ))
    }

    pub fn blake3_hex(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        blake3::hash(&bytes).to_hex().to_string()
    }
}

/// Request builder enforcing a byte-identical frozen KV-cache prefix, strict append-only
/// turn history, and tail-only ephemeral context (`TailDelta`).
#[derive(Debug, Clone)]
pub struct PrefixLockedRequestBuilder {
    prefix: FrozenPrefix,
    baseline_prefix_blake3: [u8; 32],
    baseline_wire_prefixes: BTreeMap<String, [u8; 32]>,
    turns: Vec<TurnMessage>,
    turn_hashes: Vec<[u8; 32]>,
    mounted_toolsets: BTreeMap<String, MountedToolsetGuide>,
}

impl PrefixLockedRequestBuilder {
    /// Creates a builder whose prefix is permanently locked to `system_prompt` +
    /// `static_repo_map` + `frozen_core_tool_definitions()`.
    pub fn new(system_prompt: impl Into<String>, static_repo_map: impl Into<String>) -> Self {
        Self::from_frozen_prefix(FrozenPrefix::new(system_prompt, static_repo_map))
    }

    pub fn from_frozen_prefix(prefix: FrozenPrefix) -> Self {
        let baseline_prefix_blake3 = prefix.prefix_blake3_bytes();
        let mut baseline_wire_prefixes = BTreeMap::new();
        for wire in [
            WireProtocol::OpenAiChat,
            WireProtocol::AnthropicMessages,
            WireProtocol::GeminiGenerate,
        ] {
            baseline_wire_prefixes.insert(
                wire_key(wire).to_string(),
                compute_wire_prefix_bytes_hash(&prefix, wire),
            );
        }
        Self {
            prefix,
            baseline_prefix_blake3,
            baseline_wire_prefixes,
            turns: Vec::new(),
            turn_hashes: Vec::new(),
            mounted_toolsets: BTreeMap::new(),
        }
    }

    pub fn prefix(&self) -> &FrozenPrefix {
        &self.prefix
    }

    /// Returns the immutable Blake3 hex hash of the frozen prefix.
    pub fn prefix_blake3(&self) -> &str {
        self.prefix.prefix_blake3()
    }

    pub const fn prefix_blake3_bytes(&self) -> [u8; 32] {
        self.baseline_prefix_blake3
    }

    pub fn turns(&self) -> &[TurnMessage] {
        &self.turns
    }

    pub fn mounted_toolsets(&self) -> &BTreeMap<String, MountedToolsetGuide> {
        &self.mounted_toolsets
    }

    /// Verifies that the canonical frozen prefix, every wire-protocol prefix, and every previously
    /// appended turn remain byte-identical to their recorded Blake3 hashes.
    pub fn assert_prefix_invariant(&self) -> Result<()> {
        self.prefix.verify()?;
        if self.prefix.prefix_blake3_bytes() != self.baseline_prefix_blake3 {
            return Err(OmpError::Session(
                "KV-cache baseline prefix Blake3 mismatch".to_string(),
            ));
        }
        for wire in [
            WireProtocol::OpenAiChat,
            WireProtocol::AnthropicMessages,
            WireProtocol::GeminiGenerate,
        ] {
            let current = compute_wire_prefix_bytes_hash(&self.prefix, wire);
            let expected = self
                .baseline_wire_prefixes
                .get(wire_key(wire))
                .copied()
                .ok_or_else(|| {
                    OmpError::Session("missing baseline wire prefix hash".to_string())
                })?;
            if current != expected {
                return Err(OmpError::Session(format!(
                    "wire prefix hash mutated for {wire:?}"
                )));
            }
        }
        self.verify_append_only_history()?;
        Ok(())
    }

    fn verify_append_only_history(&self) -> Result<()> {
        if self.turns.len() != self.turn_hashes.len() {
            return Err(OmpError::Session(
                "turn history hash length mismatch".to_string(),
            ));
        }
        for (idx, (turn, expected)) in self.turns.iter().zip(self.turn_hashes.iter()).enumerate() {
            if &turn.canonical_blake3() != expected {
                return Err(OmpError::Session(format!(
                    "append-only turn history violated at turn index {idx}"
                )));
            }
        }
        Ok(())
    }

    /// Appends a new turn to the strictly append-only history after verifying existing turns.
    pub fn append_turn(&mut self, turn: TurnMessage) -> Result<()> {
        self.assert_prefix_invariant()?;
        let hash = turn.canonical_blake3();
        self.turns.push(turn);
        self.turn_hashes.push(hash);
        Ok(())
    }

    pub fn append_user(&mut self, content: impl Into<String>) -> Result<()> {
        self.append_turn(TurnMessage::user(content))
    }

    pub fn append_assistant(
        &mut self,
        content: impl Into<String>,
        tool_calls: Vec<ToolCallRecord>,
    ) -> Result<()> {
        self.append_turn(TurnMessage::assistant_with_tool_calls(content, tool_calls))
    }

    pub fn append_tool_result(
        &mut self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Result<()> {
        self.append_turn(TurnMessage::tool_result(call_id, tool_name, content))
    }

    /// Synchronizes new nodes from an `omp_core::session::SessionStore` lineage.
    ///
    /// Rejects any attempt to shrink or mutate already-committed turns (use `fork_at` instead).
    pub fn sync_from_lineage(&mut self, lineage: &[SessionNode]) -> Result<usize> {
        self.assert_prefix_invariant()?;
        if lineage.len() < self.turns.len() {
            return Err(OmpError::Session(format!(
                "append-only violation: lineage length {} is shorter than committed turns {}; use fork_at() for rewind",
                lineage.len(),
                self.turns.len()
            )));
        }
        for (idx, (existing, node)) in self.turns.iter().zip(lineage.iter()).enumerate() {
            let candidate = TurnMessage::from_session_node(node)?;
            if existing.role != candidate.role || existing.content != candidate.content {
                return Err(OmpError::Session(format!(
                    "append-only violation: committed turn {idx} was modified in lineage"
                )));
            }
        }
        let mut appended = 0usize;
        for node in &lineage[self.turns.len()..] {
            let turn = TurnMessage::from_session_node(node)?;
            self.append_turn(turn)?;
            appended += 1;
        }
        Ok(appended)
    }

    /// Forks a new `PrefixLockedRequestBuilder` preserving the exact frozen prefix and the
    /// first `keep_turns` committed turns (used on `/rewind` or `/fork`).
    pub fn fork_at(&self, keep_turns: usize) -> Result<Self> {
        self.assert_prefix_invariant()?;
        if keep_turns > self.turns.len() {
            return Err(OmpError::Session(format!(
                "cannot fork at turn {keep_turns}; only {} turns exist",
                self.turns.len()
            )));
        }
        let mut forked = Self::from_frozen_prefix(self.prefix.clone());
        for turn in &self.turns[..keep_turns] {
            forked.append_turn(turn.clone())?;
        }
        forked.mounted_toolsets.clone_from(&self.mounted_toolsets);
        Ok(forked)
    }

    /// Drops the oldest turns while preserving the most recent `keep_recent` turns and the
    /// immutable KV-cache prefix invariant (caller stores the structured summary in `TailDelta`).
    pub fn compact_oldest_turns(&mut self, keep_recent: usize) -> Result<usize> {
        self.assert_prefix_invariant()?;
        if self.turns.len() <= keep_recent {
            return Ok(0);
        }
        let drop_count = self.turns.len() - keep_recent;
        let retained = self.turns.split_off(drop_count);
        self.turns = retained;
        self.turn_hashes = self
            .turns
            .iter()
            .map(TurnMessage::canonical_blake3)
            .collect();
        self.assert_prefix_invariant()?;
        Ok(drop_count)
    }

    /// Fast heuristic token estimate (`~bytes/4`) across frozen prefix and committed turns.
    pub fn estimate_total_tokens(&self) -> usize {
        let prefix_bytes = self.prefix.system_prompt().len() + self.prefix.static_repo_map().len();
        let turn_bytes: usize = self
            .turns
            .iter()
            .map(|t| {
                let tc_len: usize = t
                    .tool_calls
                    .iter()
                    .map(|c| c.arguments_json.len() + 24)
                    .sum();
                t.content.len() + tc_len + 16
            })
            .sum();
        (prefix_bytes + turn_bytes).div_ceil(4)
    }

    /// Lazily mounts a core-catalog toolset into the session tail without touching the frozen prefix.
    pub fn mount_toolset(
        &mut self,
        name: &str,
        guide: Option<String>,
        schema: Option<Value>,
    ) -> Result<()> {
        let catalog = lazy_toolset_catalog();
        let spec = catalog
            .get(name)
            .ok_or_else(|| OmpError::UnknownTool(name.to_string()))?;
        self.mounted_toolsets.insert(
            name.to_string(),
            MountedToolsetGuide::from_spec(spec, guide, schema),
        );
        self.assert_prefix_invariant()
    }

    /// Lazily mounts a custom toolset into the tail without mutating the frozen prefix.
    pub fn mount_custom_toolset(&mut self, entry: MountedToolsetGuide) -> Result<()> {
        self.mounted_toolsets.insert(entry.name.clone(), entry);
        self.assert_prefix_invariant()
    }

    /// Builds an immutable `CacheLockedRequest`, asserting prefix and history invariants first.
    pub fn build(&self, tail_delta: &TailDelta) -> Result<CacheLockedRequest> {
        self.assert_prefix_invariant()?;

        let mut base_tail = TailDelta::new();
        base_tail.mounted_toolsets = self.mounted_toolsets.clone();
        let combined_tail = base_tail.merged_with(tail_delta);

        let history_bytes = serde_json::to_vec(&self.turns).unwrap_or_default();
        let history_blake3 = blake3::hash(&history_bytes).to_hex().to_string();
        let tail_blake3 = combined_tail.blake3_hex();

        Ok(CacheLockedRequest {
            prefix: self.prefix.clone(),
            turns: self.turns.clone(),
            tail_delta: combined_tail,
            history_blake3,
            history_bytes_len: history_bytes.len(),
            tail_blake3,
        })
    }
}

/// Built request whose prefix (`system_prompt` + `static_repo_map` + 6 frozen tools) is locked
/// and separated from append-only `turns` and ephemeral `tail_delta`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheLockedRequest {
    prefix: FrozenPrefix,
    turns: Vec<TurnMessage>,
    tail_delta: TailDelta,
    history_blake3: String,
    history_bytes_len: usize,
    tail_blake3: String,
}

impl CacheLockedRequest {
    pub fn prefix(&self) -> &FrozenPrefix {
        &self.prefix
    }

    pub fn prefix_blake3(&self) -> &str {
        self.prefix.prefix_blake3()
    }

    pub fn history_blake3(&self) -> &str {
        &self.history_blake3
    }

    pub fn tail_blake3(&self) -> &str {
        &self.tail_blake3
    }

    pub fn tools(&self) -> &[ToolDefinition] {
        self.prefix.core_tools()
    }

    pub fn turns(&self) -> &[TurnMessage] {
        &self.turns
    }

    pub fn tail_delta(&self) -> &TailDelta {
        &self.tail_delta
    }

    /// Verifies that the built request still matches an expected `prefix_blake3()` baseline.
    pub fn assert_prefix_matches(&self, expected_blake3: &str) -> Result<()> {
        self.prefix.verify()?;
        if self.prefix.prefix_blake3() != expected_blake3 {
            return Err(OmpError::Session(format!(
                "KV-cache prefix mismatch: expected {expected_blake3}, actual {}",
                self.prefix.prefix_blake3()
            )));
        }
        Ok(())
    }

    pub fn estimated_prefix_tokens(&self) -> u64 {
        estimate_tokens(self.prefix.canonical_bytes().len())
    }

    pub fn estimated_history_tokens(&self) -> u64 {
        estimate_tokens(self.history_bytes_len)
    }

    pub fn estimated_tail_tokens(&self) -> u64 {
        self.tail_delta
            .render()
            .map_or(0, |rendered| estimate_tokens(rendered.len()))
    }

    /// Computes the Blake3 hash of ONLY the wire-serialized prefix (`tools` + `system`) for `wire`.
    ///
    /// Proves byte-identical wire serialization across turns and lazy toolset mounting.
    pub fn wire_prefix_blake3(&self, wire: WireProtocol) -> String {
        let bytes = compute_wire_prefix_bytes(&self.prefix, wire);
        blake3::hash(&bytes).to_hex().to_string()
    }

    /// Renders the request into the provider-specific JSON payload with frozen prefix first,
    /// append-only turn history in the middle, and `TailDelta` strictly at the tail.
    pub fn to_wire_payload(&self, wire: WireProtocol, model: &str, max_tokens: u32) -> Value {
        match wire {
            WireProtocol::OpenAiChat => self.to_openai_payload(model, max_tokens),
            WireProtocol::AnthropicMessages => self.to_anthropic_payload(model, max_tokens),
            WireProtocol::GeminiGenerate => self.to_gemini_payload(max_tokens),
        }
    }

    fn to_openai_payload(&self, model: &str, max_tokens: u32) -> Value {
        let tools = openai_tools_json(self.prefix.core_tools());
        let mut messages = Vec::with_capacity(self.turns.len() + 2);
        messages.push(json!({
            "role": "system",
            "content": self.prefix.combined_system_text()
        }));

        for turn in &self.turns {
            match turn.role {
                TurnRole::User => {
                    messages.push(json!({
                        "role": "user",
                        "content": turn.content
                    }));
                }
                TurnRole::Assistant => {
                    if turn.tool_calls.is_empty() {
                        messages.push(json!({
                            "role": "assistant",
                            "content": turn.content
                        }));
                    } else {
                        let calls: Vec<Value> = turn
                            .tool_calls
                            .iter()
                            .map(|tc| {
                                json!({
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments_json
                                    }
                                })
                            })
                            .collect();
                        let content = if turn.content.is_empty() {
                            Value::Null
                        } else {
                            Value::String(turn.content.clone())
                        };
                        messages.push(json!({
                            "role": "assistant",
                            "content": content,
                            "tool_calls": calls
                        }));
                    }
                }
                TurnRole::ToolResult => {
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": turn.tool_call_id.as_deref().unwrap_or(""),
                        "content": turn.content
                    }));
                }
            }
        }

        if let Some(tail) = self.tail_delta.render() {
            messages.push(json!({
                "role": "user",
                "content": tail
            }));
        }

        json!({
            "model": model,
            "max_tokens": max_tokens,
            "stream": true,
            "stream_options": { "include_usage": true },
            "tools": tools,
            "messages": messages
        })
    }

    fn to_anthropic_payload(&self, model: &str, max_tokens: u32) -> Value {
        let tools = anthropic_tools_json(self.prefix.core_tools());
        let system = anthropic_system_json(&self.prefix);
        let mut messages: Vec<Value> = Vec::new();

        for turn in &self.turns {
            match turn.role {
                TurnRole::User => {
                    push_anthropic_user_block(
                        &mut messages,
                        json!({ "type": "text", "text": turn.content }),
                    );
                }
                TurnRole::Assistant => {
                    let mut blocks = Vec::new();
                    if !turn.content.is_empty() {
                        blocks.push(json!({ "type": "text", "text": turn.content }));
                    }
                    for tc in &turn.tool_calls {
                        let input: Value =
                            serde_json::from_str(&tc.arguments_json).unwrap_or_else(|_| json!({}));
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": input
                        }));
                    }
                    if blocks.is_empty() {
                        blocks.push(json!({ "type": "text", "text": "" }));
                    }
                    messages.push(json!({
                        "role": "assistant",
                        "content": blocks
                    }));
                }
                TurnRole::ToolResult => {
                    push_anthropic_user_block(
                        &mut messages,
                        json!({
                            "type": "tool_result",
                            "tool_use_id": turn.tool_call_id.as_deref().unwrap_or(""),
                            "content": turn.content
                        }),
                    );
                }
            }
        }

        if let Some(tail) = self.tail_delta.render() {
            push_anthropic_user_block(&mut messages, json!({ "type": "text", "text": tail }));
        }

        json!({
            "model": model,
            "max_tokens": max_tokens,
            "stream": true,
            "system": system,
            "tools": tools,
            "messages": messages
        })
    }

    fn to_gemini_payload(&self, max_tokens: u32) -> Value {
        let tools = gemini_tools_json(self.prefix.core_tools());
        let system_instruction = gemini_system_json(&self.prefix);
        let mut contents: Vec<Value> = Vec::new();

        for turn in &self.turns {
            match turn.role {
                TurnRole::User => {
                    push_gemini_user_part(&mut contents, json!({ "text": turn.content }));
                }
                TurnRole::Assistant => {
                    let mut parts = Vec::new();
                    if !turn.content.is_empty() {
                        parts.push(json!({ "text": turn.content }));
                    }
                    for tc in &turn.tool_calls {
                        let args: Value =
                            serde_json::from_str(&tc.arguments_json).unwrap_or_else(|_| json!({}));
                        parts.push(json!({
                            "functionCall": {
                                "name": tc.name,
                                "args": args
                            }
                        }));
                    }
                    if parts.is_empty() {
                        parts.push(json!({ "text": "" }));
                    }
                    contents.push(json!({
                        "role": "model",
                        "parts": parts
                    }));
                }
                TurnRole::ToolResult => {
                    push_gemini_user_part(
                        &mut contents,
                        json!({
                            "functionResponse": {
                                "name": turn.tool_name.as_deref().unwrap_or("tool"),
                                "response": { "content": turn.content }
                            }
                        }),
                    );
                }
            }
        }

        if let Some(tail) = self.tail_delta.render() {
            push_gemini_user_part(&mut contents, json!({ "text": tail }));
        }

        json!({
            "systemInstruction": system_instruction,
            "tools": tools,
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens
            }
        })
    }
}

fn estimate_tokens(byte_len: usize) -> u64 {
    if byte_len == 0 {
        0
    } else {
        ((byte_len as u64) / 4).max(1)
    }
}

const fn wire_key(wire: WireProtocol) -> &'static str {
    match wire {
        WireProtocol::OpenAiChat => "openai_chat",
        WireProtocol::AnthropicMessages => "anthropic_messages",
        WireProtocol::GeminiGenerate => "gemini_generate",
    }
}

fn openai_tools_json(tools: &[ToolDefinition]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters
                    }
                })
            })
            .collect(),
    )
}

fn anthropic_tools_json(tools: &[ToolDefinition]) -> Value {
    let last_idx = tools.len().saturating_sub(1);
    Value::Array(
        tools
            .iter()
            .enumerate()
            .map(|(idx, t)| {
                let mut obj = json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters
                });
                if idx == last_idx
                    && let Some(map) = obj.as_object_mut()
                {
                    map.insert("cache_control".to_string(), json!({ "type": "ephemeral" }));
                }
                obj
            })
            .collect(),
    )
}

fn anthropic_system_json(prefix: &FrozenPrefix) -> Value {
    json!([{
        "type": "text",
        "text": prefix.combined_system_text(),
        "cache_control": { "type": "ephemeral" }
    }])
}

fn gemini_tools_json(tools: &[ToolDefinition]) -> Value {
    let decls: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters
            })
        })
        .collect();
    json!([{ "functionDeclarations": decls }])
}

fn gemini_system_json(prefix: &FrozenPrefix) -> Value {
    json!({
        "parts": [{ "text": prefix.combined_system_text() }]
    })
}

fn compute_wire_prefix_bytes(prefix: &FrozenPrefix, wire: WireProtocol) -> Vec<u8> {
    let view = match wire {
        WireProtocol::OpenAiChat => json!({
            "tools": openai_tools_json(prefix.core_tools()),
            "system": {
                "role": "system",
                "content": prefix.combined_system_text()
            }
        }),
        WireProtocol::AnthropicMessages => json!({
            "tools": anthropic_tools_json(prefix.core_tools()),
            "system": anthropic_system_json(prefix)
        }),
        WireProtocol::GeminiGenerate => json!({
            "tools": gemini_tools_json(prefix.core_tools()),
            "systemInstruction": gemini_system_json(prefix)
        }),
    };
    serde_json::to_vec(&view).unwrap_or_default()
}

fn compute_wire_prefix_bytes_hash(prefix: &FrozenPrefix, wire: WireProtocol) -> [u8; 32] {
    let bytes = compute_wire_prefix_bytes(prefix, wire);
    *blake3::hash(&bytes).as_bytes()
}

fn push_anthropic_user_block(messages: &mut Vec<Value>, block: Value) {
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("user")
        && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        arr.push(block);
        return;
    }
    messages.push(json!({
        "role": "user",
        "content": [block]
    }));
}

fn push_gemini_user_part(contents: &mut Vec<Value>, part: Value) {
    if let Some(last) = contents.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("user")
        && let Some(arr) = last.get_mut("parts").and_then(Value::as_array_mut)
    {
        arr.push(part);
        return;
    }
    contents.push(json!({
        "role": "user",
        "parts": [part]
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_prefix_stays_byte_immutable_across_lazy_toolset_mounting() {
        let mut builder = PrefixLockedRequestBuilder::new(
            "You are omp-rs, a deterministic coding agent.",
            "crates/omp-core/src/lib.rs: config, tool, session",
        );
        let initial_hash = builder.prefix_blake3().to_string();

        let turn0_req = builder.build(&TailDelta::new()).expect("build turn 0");
        assert_eq!(turn0_req.prefix_blake3(), initial_hash);
        assert_eq!(turn0_req.tools().len(), 6);

        let openai_prefix_0 = turn0_req.wire_prefix_blake3(WireProtocol::OpenAiChat);
        let anthropic_prefix_0 = turn0_req.wire_prefix_blake3(WireProtocol::AnthropicMessages);
        let gemini_prefix_0 = turn0_req.wire_prefix_blake3(WireProtocol::GeminiGenerate);

        builder
            .append_user("Launch a remote boat sandbox")
            .expect("user turn");
        builder
            .append_assistant(
                "Mounting boat toolset.",
                vec![ToolCallRecord {
                    id: "call_1".to_string(),
                    name: "load_toolset".to_string(),
                    arguments_json: r#"{"toolset":"boat","op":"create"}"#.to_string(),
                }],
            )
            .expect("assistant turn");
        builder
            .append_tool_result("call_1", "load_toolset", "mounted boat")
            .expect("tool result");

        // Lazy-mount multiple toolsets and mutate dynamic TailDelta diagnostics/git status.
        builder
            .mount_toolset(
                "boat",
                Some("Use boat exec for remote builds.".to_string()),
                Some(json!({"type": "object", "properties": {"id": {"type": "string"}}})),
            )
            .expect("mount boat");
        builder
            .mount_toolset("dap", Some("Attach LLDB breakpoints.".to_string()), None)
            .expect("mount dap");

        let mut tail = TailDelta::new();
        tail.git_status = Some("M crates/omp-llm/src/kv_cache.rs".to_string());
        tail.push_diagnostic("warning: 0 issues");
        tail.push_ttsr_injection("Never invoke local cargo on Windows.");

        let turn1_req = builder.build(&tail).expect("build turn 1");

        // Core prefix invariant must remain 100% byte-identical.
        assert_eq!(builder.prefix_blake3(), initial_hash);
        assert_eq!(turn1_req.prefix_blake3(), initial_hash);
        turn1_req
            .assert_prefix_matches(&initial_hash)
            .expect("prefix match");
        assert_eq!(turn1_req.tools().len(), 6);

        // Wire-level frozen prefixes across all 3 providers must stay byte-identical.
        assert_eq!(
            turn1_req.wire_prefix_blake3(WireProtocol::OpenAiChat),
            openai_prefix_0
        );
        assert_eq!(
            turn1_req.wire_prefix_blake3(WireProtocol::AnthropicMessages),
            anthropic_prefix_0
        );
        assert_eq!(
            turn1_req.wire_prefix_blake3(WireProtocol::GeminiGenerate),
            gemini_prefix_0
        );

        // Mounted toolsets & tail delta live ONLY at the very tail of wire payloads.
        let openai_wire =
            turn1_req.to_wire_payload(WireProtocol::OpenAiChat, "gpt-5.2-codex", 4096);
        assert_eq!(openai_wire["tools"].as_array().expect("tools").len(), 6);
        let msgs = openai_wire["messages"].as_array().expect("messages");
        let last_msg = msgs.last().expect("tail message")["content"]
            .as_str()
            .expect("tail content");
        assert!(last_msg.contains("<tail_delta>"));
        assert!(last_msg.contains("toolset=boat"));
        assert!(last_msg.contains("toolset=dap"));
        assert!(
            !msgs[0]["content"]
                .as_str()
                .expect("sys")
                .contains("toolset=boat")
        );

        let anthropic_wire =
            turn1_req.to_wire_payload(WireProtocol::AnthropicMessages, "claude-opus-4-6", 4096);
        assert_eq!(anthropic_wire["tools"].as_array().expect("tools").len(), 6);
        let a_msgs = anthropic_wire["messages"].as_array().expect("a msgs");
        let a_tail = a_msgs.last().expect("a last").to_string();
        assert!(a_tail.contains("<tail_delta>"));
        assert!(a_tail.contains("toolset=boat"));

        let gemini_wire =
            turn1_req.to_wire_payload(WireProtocol::GeminiGenerate, "gemini-2.5-pro", 4096);
        let g_decls = gemini_wire["tools"][0]["functionDeclarations"]
            .as_array()
            .expect("decls");
        assert_eq!(g_decls.len(), 6);
        let g_tail = gemini_wire["contents"]
            .as_array()
            .expect("contents")
            .last()
            .expect("g last")
            .to_string();
        assert!(g_tail.contains("toolset=boat"));
    }

    #[test]
    fn frozen_prefix_rejects_extra_tools_and_enforces_append_only_history() {
        let mut extra_tools = frozen_core_tool_definitions();
        extra_tools.push(extra_tools[0].clone());
        let err = FrozenPrefix::with_core_tools("sys", "map", extra_tools)
            .expect_err("extra tools must fail");
        assert!(err.to_string().contains("exactly 6 core tools"));

        let mut builder = PrefixLockedRequestBuilder::new("sys", "map");
        builder.append_user("first").expect("first");
        builder.append_assistant("ack", Vec::new()).expect("second");

        // Rewind via fork_at preserves frozen prefix without mutating original.
        let forked = builder.fork_at(1).expect("fork");
        assert_eq!(forked.prefix_blake3(), builder.prefix_blake3());
        assert_eq!(forked.turns().len(), 1);
        assert_eq!(builder.turns().len(), 2);

        // Mutating an existing turn in lineage must be rejected by sync_from_lineage.
        let mutated_lineage = vec![SessionNode {
            id: "n1".to_string(),
            session_id: "s1".to_string(),
            parent_id: None,
            role: TurnRole::User,
            content: "tampered".to_string(),
            tool_calls_json: None,
            created_at: "2026-01-01T00:00:00Z".to_string(),
        }];
        let sync_err = builder
            .sync_from_lineage(&mutated_lineage)
            .expect_err("tampered lineage must error");
        assert!(sync_err.to_string().contains("append-only violation"));
    }
}
