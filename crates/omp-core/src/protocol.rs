use serde::{Deserialize, Serialize};

use crate::config::ModelRole;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TurnStarted {
        turn_index: usize,
        model: String,
    },
    RoleChanged {
        role: ModelRole,
    },
    TextDelta {
        text: String,
    },
    ToolPreflightStarted {
        call_id: String,
        tool_name: String,
    },
    ToolCompleted {
        call_id: String,
        tool_name: String,
        elapsed_ms: f64,
        is_error: bool,
    },
    TurnMetrics {
        input_tokens: u64,
        cached_tokens: u64,
        output_tokens: u64,
        kv_cache_hit_pct: f64,
    },
    TurnFinished {
        stop_reason: String,
    },
    SkillActivated {
        name: String,
    },
    AdvisorVerdict {
        passed: bool,
        summary: String,
    },
    LoopStallDetected {
        signature: String,
        repeat_count: usize,
    },
    ContextCompacted {
        removed_turns: usize,
        summary_bytes: usize,
    },
    SystemNotice {
        message: String,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum UiCommand {
    SubmitPrompt {
        text: String,
    },
    RewindLastTurn,
    ForkSession {
        label: Option<String>,
    },
    NewSession,
    CommitVfs,
    DiscardVfs,
    ShowStatus,
    RecallMemory {
        query: String,
    },
    SetModel {
        model: Option<String>,
    },
    SetRole {
        role: Option<String>,
    },
    ManageSkills {
        action: String,
        name: Option<String>,
    },
    CompactContext,
    InitProjectGuide {
        force: bool,
    },
    ToggleAudit {
        enabled: Option<bool>,
    },
    SetPermissions {
        mode: Option<String>,
    },
    AbortStream,
    Quit,
}
