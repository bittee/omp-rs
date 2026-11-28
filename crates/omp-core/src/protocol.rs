use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TurnStarted {
        turn_index: usize,
        model: String,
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
    Error {
        message: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum UiCommand {
    SubmitPrompt { text: String },
    RewindLastTurn,
    AbortStream,
    Quit,
}
