use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEvent, MouseEventKind};
use omp_core::config::ModelRole;
use omp_core::protocol::{AgentEvent, UiCommand};
use serde::{Deserialize, Serialize};

/// Execution lifecycle state for a live tool call pill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolPillStatus {
    Preflight,
    Running,
    Done,
    Error,
}

impl ToolPillStatus {
    /// Short uppercase badge label rendered inside the status strip.
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::Preflight => "PREFLIGHT",
            Self::Running => "RUNNING",
            Self::Done => "DONE",
            Self::Error => "ERROR",
        }
    }

    /// Returns `true` when the tool call is still in flight.
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Preflight | Self::Running)
    }
}

/// Retained status pill representing a preflighting, running, or finished tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallPill {
    pub call_id: String,
    pub tool_name: String,
    pub status: ToolPillStatus,
    pub elapsed_ms: f64,
    pub detail: Option<String>,
    pub preflight_during_stream: bool,
    #[serde(skip, default = "Instant::now")]
    pub started_at: Instant,
    #[serde(skip)]
    pub stream_overlap_recorded: bool,
}

/// Retained status badge representing a delegated worker subagent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentStatus {
    pub id: String,
    pub role: ModelRole,
    pub task: String,
    pub status: ToolPillStatus,
    pub elapsed_ms: f64,
    #[serde(skip, default = "Instant::now")]
    pub started_at: Instant,
}

/// Classification for a single line inside an inline diff hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffLineKind {
    FileHeader,
    HunkHeader,
    Context,
    Added,
    Removed,
}

/// Single line inside an [`InlineDiffHunk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub old_line: Option<usize>,
    pub new_line: Option<usize>,
    pub content: String,
}

/// Structured unified diff hunk rendered inline inside the transcript pane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InlineDiffHunk {
    pub file_path: String,
    pub header: String,
    pub lines: Vec<DiffLine>,
}

impl InlineDiffHunk {
    /// Parses unified diff text into one or more [`InlineDiffHunk`] values.
    pub fn from_unified(file_path: impl Into<String>, unified: &str) -> Vec<Self> {
        let file_path = file_path.into();
        let mut hunks = Vec::new();
        let mut current: Option<Self> = None;
        let mut old_ln: usize = 0;
        let mut new_ln: usize = 0;

        for raw_line in unified.lines() {
            if raw_line.starts_with("@@") {
                if let Some(prev) = current.take() {
                    hunks.push(prev);
                }
                let (o, n) = parse_hunk_start_lines(raw_line);
                old_ln = o;
                new_ln = n;
                current = Some(Self {
                    file_path: file_path.clone(),
                    header: raw_line.to_string(),
                    lines: vec![DiffLine {
                        kind: DiffLineKind::HunkHeader,
                        old_line: None,
                        new_line: None,
                        content: raw_line.to_string(),
                    }],
                });
                continue;
            }

            if raw_line.starts_with("--- ") || raw_line.starts_with("+++ ") {
                if let Some(hunk) = &mut current {
                    hunk.lines.push(DiffLine {
                        kind: DiffLineKind::FileHeader,
                        old_line: None,
                        new_line: None,
                        content: raw_line.to_string(),
                    });
                }
                continue;
            }

            let hunk = current.get_or_insert_with(|| Self {
                file_path: file_path.clone(),
                header: "@@ -1 +1 @@".to_string(),
                lines: Vec::new(),
            });

            if let Some(added) = raw_line.strip_prefix('+') {
                let line_no = if new_ln > 0 { Some(new_ln) } else { None };
                if new_ln > 0 {
                    new_ln += 1;
                }
                hunk.lines.push(DiffLine {
                    kind: DiffLineKind::Added,
                    old_line: None,
                    new_line: line_no,
                    content: added.to_string(),
                });
            } else if let Some(removed) = raw_line.strip_prefix('-') {
                let line_no = if old_ln > 0 { Some(old_ln) } else { None };
                if old_ln > 0 {
                    old_ln += 1;
                }
                hunk.lines.push(DiffLine {
                    kind: DiffLineKind::Removed,
                    old_line: line_no,
                    new_line: None,
                    content: removed.to_string(),
                });
            } else {
                let ctx = raw_line.strip_prefix(' ').unwrap_or(raw_line);
                let o_no = if old_ln > 0 { Some(old_ln) } else { None };
                let n_no = if new_ln > 0 { Some(new_ln) } else { None };
                if old_ln > 0 {
                    old_ln += 1;
                }
                if new_ln > 0 {
                    new_ln += 1;
                }
                hunk.lines.push(DiffLine {
                    kind: DiffLineKind::Context,
                    old_line: o_no,
                    new_line: n_no,
                    content: ctx.to_string(),
                });
            }
        }

        if let Some(last) = current {
            hunks.push(last);
        }
        hunks
    }
}

fn parse_hunk_start_lines(header: &str) -> (usize, usize) {
    // Expected format: `@@ -old_start,old_len +new_start,new_len @@ ...`
    let mut old_start = 1usize;
    let mut new_start = 1usize;
    for part in header.split_whitespace() {
        if let Some(rest) = part.strip_prefix('-') {
            if let Some(num) = rest.split(',').next().and_then(|s| s.parse::<usize>().ok()) {
                old_start = num;
            }
        } else if let Some(rest) = part.strip_prefix('+')
            && let Some(num) = rest.split(',').next().and_then(|s| s.parse::<usize>().ok())
        {
            new_start = num;
        }
    }
    (old_start, new_start)
}

/// Structural classification for a streamed markdown line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarkdownLineKind {
    Heading { level: u8 },
    Paragraph,
    Bullet { indent: usize },
    Quote,
    CodeFenceStart { lang: Option<String> },
    CodeFenceEnd,
    CodeLine { lang: Option<String> },
    DiffHeader,
    DiffHunkHeader,
    DiffAdded,
    DiffRemoved,
    DiffContext,
}

/// Incremental parsed markdown line inside an assistant transcript block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarkdownLine {
    pub kind: MarkdownLineKind,
    pub text: String,
}

/// Streaming assistant transcript block supporting `O(delta)` incremental line parsing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssistantMarkdownStream {
    pub raw_markdown: String,
    pub lines: Vec<MarkdownLine>,
    pub partial_line: String,
    pub active_code_lang: Option<String>,
    pub is_streaming: bool,
}

impl AssistantMarkdownStream {
    /// Creates an empty active streaming assistant block.
    pub fn new_streaming() -> Self {
        Self {
            raw_markdown: String::new(),
            lines: Vec::new(),
            partial_line: String::new(),
            active_code_lang: None,
            is_streaming: true,
        }
    }

    /// Appends a streamed text delta in `O(delta.len())` time without reparsing prior lines.
    pub fn push_delta(&mut self, delta: &str) {
        self.raw_markdown.push_str(delta);
        let mut remaining = delta;
        while let Some(nl_idx) = remaining.find('\n') {
            self.partial_line.push_str(&remaining[..nl_idx]);
            self.commit_partial_line();
            remaining = &remaining[nl_idx + 1..];
        }
        if !remaining.is_empty() {
            self.partial_line.push_str(remaining);
        }
    }

    /// Flushes any trailing partial line and marks the stream finished.
    pub fn finish(&mut self) {
        if !self.partial_line.is_empty() {
            self.commit_partial_line();
        }
        self.is_streaming = false;
    }

    /// Classifies the currently incomplete trailing line for live 60fps rendering.
    pub fn classify_partial(&self) -> Option<MarkdownLine> {
        if self.partial_line.is_empty() {
            return None;
        }
        Some(classify_line(
            self.partial_line.trim_end_matches('\r'),
            self.active_code_lang.as_deref(),
        ))
    }

    fn commit_partial_line(&mut self) {
        let raw = std::mem::take(&mut self.partial_line);
        let trimmed_cr = raw.trim_end_matches('\r');
        let trimmed_ws = trimmed_cr.trim_start();

        if let Some(fence_rest) = trimmed_ws.strip_prefix("```") {
            if self.active_code_lang.is_some() {
                self.active_code_lang = None;
                self.lines.push(MarkdownLine {
                    kind: MarkdownLineKind::CodeFenceEnd,
                    text: trimmed_cr.to_string(),
                });
            } else {
                let lang_str = fence_rest.trim();
                let lang = if lang_str.is_empty() {
                    None
                } else {
                    Some(lang_str.to_string())
                };
                self.active_code_lang.clone_from(&lang);
                self.lines.push(MarkdownLine {
                    kind: MarkdownLineKind::CodeFenceStart { lang },
                    text: trimmed_cr.to_string(),
                });
            }
            return;
        }

        let parsed = classify_line(trimmed_cr, self.active_code_lang.as_deref());
        self.lines.push(parsed);
    }
}

fn classify_line(line: &str, active_code_lang: Option<&str>) -> MarkdownLine {
    if let Some(lang) = active_code_lang {
        if lang.eq_ignore_ascii_case("diff") || lang.eq_ignore_ascii_case("patch") {
            if line.starts_with("@@") {
                return MarkdownLine {
                    kind: MarkdownLineKind::DiffHunkHeader,
                    text: line.to_string(),
                };
            }
            if line.starts_with("--- ")
                || line.starts_with("+++ ")
                || line.starts_with("diff --git")
            {
                return MarkdownLine {
                    kind: MarkdownLineKind::DiffHeader,
                    text: line.to_string(),
                };
            }
            if line.starts_with('+') {
                return MarkdownLine {
                    kind: MarkdownLineKind::DiffAdded,
                    text: line.to_string(),
                };
            }
            if line.starts_with('-') {
                return MarkdownLine {
                    kind: MarkdownLineKind::DiffRemoved,
                    text: line.to_string(),
                };
            }
            return MarkdownLine {
                kind: MarkdownLineKind::DiffContext,
                text: line.to_string(),
            };
        }

        return MarkdownLine {
            kind: MarkdownLineKind::CodeLine {
                lang: Some(lang.to_string()),
            },
            text: line.to_string(),
        };
    }

    let trimmed = line.trim_start();
    if let Some(heading_text) = trimmed.strip_prefix("### ") {
        return MarkdownLine {
            kind: MarkdownLineKind::Heading { level: 3 },
            text: heading_text.to_string(),
        };
    }
    if let Some(heading_text) = trimmed.strip_prefix("## ") {
        return MarkdownLine {
            kind: MarkdownLineKind::Heading { level: 2 },
            text: heading_text.to_string(),
        };
    }
    if let Some(heading_text) = trimmed.strip_prefix("# ") {
        return MarkdownLine {
            kind: MarkdownLineKind::Heading { level: 1 },
            text: heading_text.to_string(),
        };
    }
    if let Some(quote) = trimmed.strip_prefix("> ") {
        return MarkdownLine {
            kind: MarkdownLineKind::Quote,
            text: quote.to_string(),
        };
    }
    let indent = line.len().saturating_sub(trimmed.len());
    if let Some(bullet) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
    {
        return MarkdownLine {
            kind: MarkdownLineKind::Bullet { indent },
            text: bullet.to_string(),
        };
    }

    MarkdownLine {
        kind: MarkdownLineKind::Paragraph,
        text: line.to_string(),
    }
}

/// Entry rendered inside the main scrolling transcript / inline diff pane.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "entry", rename_all = "snake_case")]
pub enum TranscriptEntry {
    User {
        text: String,
    },
    Assistant(AssistantMarkdownStream),
    Diff {
        file_path: String,
        hunks: Vec<InlineDiffHunk>,
    },
    Error {
        message: String,
    },
    System {
        message: String,
    },
}

/// Retained KV-cache, token throughput, and stream-ahead savings telemetry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub turn_index: usize,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_output_tokens: u64,
    pub kv_cache_hit_pct: f64,
    pub stream_ahead_savings_ms: f64,
    pub tokens_per_sec: f64,
    pub is_streaming: bool,
    pub last_stop_reason: Option<String>,
}

/// Pure retained-mode state powering the decoupled 60fps differential TUI.
#[derive(Debug, Clone)]
pub struct TuiState {
    pub active_role: ModelRole,
    pub active_model: String,
    pub telemetry: TelemetrySnapshot,
    pub transcript: Vec<TranscriptEntry>,
    pub tool_pills: Vec<ToolCallPill>,
    pub subagents: Vec<SubagentStatus>,
    pub input: String,
    pub cursor_byte: usize,
    pub scroll_offset: usize,
    pub auto_scroll: bool,
    pub should_quit: bool,
    frame_generation: u64,
    max_tool_pills: usize,
    stream_started_at: Option<Instant>,
    turn_finished_at: Option<Instant>,
    stream_chars_this_turn: usize,
    pending_desktop_notification: Option<String>,
    slash_selected_idx: usize,
}

/// Metadata entry for interactive TUI slash command discovery and Tab completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommandSpec {
    pub name: &'static str,
    pub usage: &'static str,
    pub summary: &'static str,
    pub takes_arg: bool,
}

/// Complete catalog of built-in interactive `omp` TUI slash commands.
pub const SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        name: "/model",
        usage: "/model [name]",
        summary: "Show tier models or switch active coder model",
        takes_arg: true,
    },
    SlashCommandSpec {
        name: "/role",
        usage: "/role [auto|explorer|fast|coder|advisor]",
        summary: "Override or reset active model routing role",
        takes_arg: true,
    },
    SlashCommandSpec {
        name: "/skills",
        usage: "/skills [activate <name>]",
        summary: "List discovered SKILL.md skills or activate one",
        takes_arg: true,
    },
    SlashCommandSpec {
        name: "/init",
        usage: "/init [--force]",
        summary: "Analyze repo and generate AGENTS.md context guide",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/compact",
        usage: "/compact",
        summary: "Compact older conversation turns via Fast role",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/audit",
        usage: "/audit [on|off]",
        summary: "Show or toggle Advisor pre-finish diff audit",
        takes_arg: true,
    },
    SlashCommandSpec {
        name: "/permissions",
        usage: "/permissions [interactive|non-interactive]",
        summary: "Inspect or switch shell AST permission mode",
        takes_arg: true,
    },
    SlashCommandSpec {
        name: "/status",
        usage: "/status",
        summary: "Show session, prefix Blake3, VFS, and mounted toolsets",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/memory",
        usage: "/memory <query>",
        summary: "Search hybrid FTS5 + vector session memory",
        takes_arg: true,
    },
    SlashCommandSpec {
        name: "/rewind",
        usage: "/rewind",
        summary: "Rewind session and CoW VFS to previous turn checkpoint",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/fork",
        usage: "/fork [label]",
        summary: "Branch SQLite session preserving immutable KV prefix",
        takes_arg: true,
    },
    SlashCommandSpec {
        name: "/commit",
        usage: "/commit",
        summary: "Flush SpeculativeVfs changes to disk + LSP delta check",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/discard",
        usage: "/discard",
        summary: "Discard uncommitted SpeculativeVfs changes",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/new",
        usage: "/new",
        summary: "Start fresh session sharing locked KV prefix",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/help",
        usage: "/help",
        summary: "Show all slash commands and shortcuts",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/abort",
        usage: "/abort",
        summary: "Cancel active streaming response",
        takes_arg: false,
    },
    SlashCommandSpec {
        name: "/quit",
        usage: "/quit",
        summary: "Exit omp cleanly",
        takes_arg: false,
    },
];

impl Default for TuiState {
    fn default() -> Self {
        Self::new()
    }
}

enum SlashParse {
    Prompt,
    HandledLocal,
    Emit(UiCommand),
}

impl TuiState {
    /// Constructs a fresh [`TuiState`] initialized in `Coder` role.
    pub fn new() -> Self {
        Self {
            active_role: ModelRole::Coder,
            active_model: "gpt-5.2-codex".to_string(),
            telemetry: TelemetrySnapshot::default(),
            transcript: Vec::new(),
            tool_pills: Vec::new(),
            subagents: Vec::new(),
            input: String::new(),
            cursor_byte: 0,
            scroll_offset: 0,
            auto_scroll: true,
            should_quit: false,
            frame_generation: 1,
            max_tool_pills: 16,
            stream_started_at: None,
            turn_finished_at: None,
            stream_chars_this_turn: 0,
            pending_desktop_notification: None,
            slash_selected_idx: 0,
        }
    }

    /// Matching built-in slash commands when input begins with `/` and has no arguments yet.
    pub fn slash_suggestions(&self) -> Vec<&'static SlashCommandSpec> {
        let trimmed = self.input.trim_start();
        if !trimmed.starts_with('/') || trimmed.contains(' ') {
            return Vec::new();
        }
        let lower = trimmed.to_ascii_lowercase();
        SLASH_COMMANDS
            .iter()
            .filter(|spec| spec.name.starts_with(&lower))
            .collect()
    }

    /// Currently highlighted suggestion index inside [`Self::slash_suggestions`].
    pub const fn slash_selected_index(&self) -> usize {
        self.slash_selected_idx
    }

    /// Consumes and clears any queued desktop notification triggered by `TurnFinished`.
    pub fn take_desktop_notification(&mut self) -> Option<String> {
        self.pending_desktop_notification.take()
    }

    /// Monotonic generation counter incremented on every visible state change.
    pub const fn generation(&self) -> u64 {
        self.frame_generation
    }

    fn bump_generation(&mut self) {
        self.frame_generation = self.frame_generation.wrapping_add(1);
    }

    /// Explicitly updates the active model role badge (`Explorer`, `Coder`, `Advisor`, etc.).
    pub fn set_model_role(&mut self, role: ModelRole) {
        if self.active_role != role {
            self.active_role = role;
            self.bump_generation();
        }
    }

    /// Returns a human-readable badge label for [`Self::active_role`].
    pub const fn role_badge_label(&self) -> &'static str {
        role_badge_label(self.active_role)
    }

    /// Appends a user prompt into the transcript history.
    pub fn push_user_message(&mut self, text: impl Into<String>) {
        self.finish_active_assistant_stream();
        self.transcript
            .push(TranscriptEntry::User { text: text.into() });
        self.auto_scroll = true;
        self.bump_generation();
    }

    /// Appends an informational system message into the transcript.
    pub fn push_system_message(&mut self, message: impl Into<String>) {
        self.finish_active_assistant_stream();
        self.transcript.push(TranscriptEntry::System {
            message: message.into(),
        });
        self.auto_scroll = true;
        self.bump_generation();
    }

    /// Appends pre-parsed inline diff hunks into the transcript pane.
    pub fn push_diff(&mut self, file_path: impl Into<String>, hunks: Vec<InlineDiffHunk>) {
        if hunks.is_empty() {
            return;
        }
        self.finish_active_assistant_stream();
        self.transcript.push(TranscriptEntry::Diff {
            file_path: file_path.into(),
            hunks,
        });
        self.auto_scroll = true;
        self.bump_generation();
    }

    /// Parses a unified diff string and appends an inline diff entry into the transcript.
    pub fn push_unified_diff(&mut self, file_path: impl Into<String>, unified_diff: &str) {
        let path = file_path.into();
        let hunks = InlineDiffHunk::from_unified(path.clone(), unified_diff);
        self.push_diff(path, hunks);
    }

    /// Marks or inserts a tool call pill in `Running` status with an optional detail label.
    pub fn set_tool_running(
        &mut self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        detail: Option<String>,
    ) {
        self.set_tool_running_at(call_id, tool_name, detail, Instant::now());
    }

    /// Deterministic timestamped variant of [`Self::set_tool_running`].
    pub fn set_tool_running_at(
        &mut self,
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        detail: Option<String>,
        now: Instant,
    ) {
        let call_id = call_id.into();
        let tool_name = tool_name.into();
        if let Some(pill) = self.tool_pills.iter_mut().find(|p| p.call_id == call_id) {
            pill.status = ToolPillStatus::Running;
            if detail.is_some() {
                pill.detail = detail;
            }
        } else {
            self.push_tool_pill(ToolCallPill {
                call_id,
                tool_name,
                status: ToolPillStatus::Running,
                elapsed_ms: 0.0,
                detail,
                preflight_during_stream: self.telemetry.is_streaming,
                started_at: now,
                stream_overlap_recorded: false,
            });
        }
        self.bump_generation();
    }

    /// Updates or inserts a live subagent status badge for the status strip.
    pub fn upsert_subagent(
        &mut self,
        id: impl Into<String>,
        role: ModelRole,
        task: impl Into<String>,
        status: ToolPillStatus,
        elapsed_ms: f64,
    ) {
        self.upsert_subagent_at(id, role, task, status, elapsed_ms, Instant::now());
    }

    /// Deterministic timestamped variant of [`Self::upsert_subagent`].
    pub fn upsert_subagent_at(
        &mut self,
        id: impl Into<String>,
        role: ModelRole,
        task: impl Into<String>,
        status: ToolPillStatus,
        elapsed_ms: f64,
        now: Instant,
    ) {
        let id = id.into();
        let task = task.into();
        if let Some(existing) = self.subagents.iter_mut().find(|s| s.id == id) {
            existing.role = role;
            existing.task = task;
            existing.status = status;
            existing.elapsed_ms = elapsed_ms;
        } else {
            if self.subagents.len() >= 8
                && let Some(pos) = self.subagents.iter().position(|s| !s.status.is_active())
            {
                self.subagents.remove(pos);
            }
            self.subagents.push(SubagentStatus {
                id,
                role,
                task,
                status,
                elapsed_ms,
                started_at: now,
            });
        }
        self.bump_generation();
    }

    /// Accumulates explicit stream-ahead overlap time saved (in milliseconds).
    pub fn record_stream_ahead_savings_ms(&mut self, saved_ms: f64) {
        if saved_ms > 0.0 && saved_ms.is_finite() {
            self.telemetry.stream_ahead_savings_ms += saved_ms;
            self.bump_generation();
        }
    }

    /// Applies an [`AgentEvent`] from the agent runtime using [`Instant::now`].
    pub fn apply_agent_event(&mut self, event: &AgentEvent) {
        self.apply_agent_event_at(event, Instant::now());
    }

    /// Applies an [`AgentEvent`] at an explicit monotonic timestamp for deterministic tests.
    pub fn apply_agent_event_at(&mut self, event: &AgentEvent, now: Instant) {
        match event {
            AgentEvent::TurnStarted { turn_index, model } => {
                self.on_turn_started(*turn_index, model, now);
            }
            AgentEvent::RoleChanged { role } => {
                self.set_model_role(*role);
            }
            AgentEvent::TextDelta { text } => self.on_text_delta(text, now),
            AgentEvent::ToolPreflightStarted { call_id, tool_name } => {
                self.on_tool_preflight_started(call_id, tool_name, now);
            }
            AgentEvent::ToolCompleted {
                call_id,
                tool_name,
                elapsed_ms,
                is_error,
            } => self.on_tool_completed(call_id, tool_name, *elapsed_ms, *is_error, now),
            AgentEvent::TurnMetrics {
                input_tokens,
                cached_tokens,
                output_tokens,
                kv_cache_hit_pct,
            } => self.on_turn_metrics(
                *input_tokens,
                *cached_tokens,
                *output_tokens,
                *kv_cache_hit_pct,
                now,
            ),
            AgentEvent::TurnFinished { stop_reason } => {
                self.telemetry.is_streaming = false;
                self.telemetry.last_stop_reason = Some(stop_reason.clone());
                self.turn_finished_at = Some(now);
                self.pending_desktop_notification =
                    Some(format!("omp turn finished ({stop_reason})"));
                self.finish_active_assistant_stream();
                self.bump_generation();
            }
            AgentEvent::SkillActivated { name } => {
                self.push_system_message(format!("Skill activated: {name}"));
            }
            AgentEvent::AdvisorVerdict { passed, summary } => {
                let tag = if *passed { "PASS" } else { "BLOCKING_ISSUES" };
                self.push_system_message(format!("Advisor audit [{tag}]: {summary}"));
            }
            AgentEvent::LoopStallDetected {
                signature,
                repeat_count,
            } => {
                self.push_system_message(format!(
                    "Loop stall detected ({repeat_count}x, sig {signature})"
                ));
            }
            AgentEvent::ContextCompacted {
                removed_turns,
                summary_bytes,
            } => {
                self.push_system_message(format!(
                    "Compacted {removed_turns} old turns ({summary_bytes}B checkpoint)"
                ));
            }
            AgentEvent::SystemNotice { message } => {
                self.push_system_message(message.clone());
            }
            AgentEvent::Error { message } => {
                self.telemetry.is_streaming = false;
                self.turn_finished_at = Some(now);
                self.finish_active_assistant_stream();
                self.transcript.push(TranscriptEntry::Error {
                    message: message.clone(),
                });
                self.bump_generation();
            }
        }
    }

    fn on_turn_started(&mut self, turn_index: usize, model: &str, now: Instant) {
        self.finish_active_assistant_stream();
        self.telemetry.turn_index = turn_index;
        self.telemetry.is_streaming = true;
        self.telemetry.last_stop_reason = None;
        self.active_model = model.to_string();
        if let Some(inferred) = infer_role_from_model(model) {
            self.active_role = inferred;
        }
        self.stream_started_at = Some(now);
        self.turn_finished_at = None;
        self.stream_chars_this_turn = 0;
        self.bump_generation();
    }

    fn on_text_delta(&mut self, text: &str, now: Instant) {
        self.telemetry.is_streaming = true;
        self.stream_chars_this_turn = self.stream_chars_this_turn.saturating_add(text.len());
        if let Some(started) = self.stream_started_at {
            let secs = now.saturating_duration_since(started).as_secs_f64();
            if secs >= 0.05 {
                self.telemetry.tokens_per_sec = (self.stream_chars_this_turn as f64 / 4.0) / secs;
            }
        } else {
            self.stream_started_at = Some(now);
        }

        let needs_new_block = !matches!(
            self.transcript.last(),
            Some(TranscriptEntry::Assistant(stream)) if stream.is_streaming
        );
        if needs_new_block {
            self.transcript.push(TranscriptEntry::Assistant(
                AssistantMarkdownStream::new_streaming(),
            ));
        }
        if let Some(TranscriptEntry::Assistant(stream)) = self.transcript.last_mut() {
            stream.push_delta(text);
        }
        self.bump_generation();
    }

    fn on_tool_preflight_started(&mut self, call_id: &str, tool_name: &str, now: Instant) {
        let during_stream = self.telemetry.is_streaming;
        if let Some(pill) = self.tool_pills.iter_mut().find(|p| p.call_id == call_id) {
            pill.tool_name = tool_name.to_string();
            pill.status = ToolPillStatus::Preflight;
            pill.started_at = now;
            pill.elapsed_ms = 0.0;
            pill.preflight_during_stream = during_stream;
            pill.stream_overlap_recorded = false;
        } else {
            self.push_tool_pill(ToolCallPill {
                call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                status: ToolPillStatus::Preflight,
                elapsed_ms: 0.0,
                detail: None,
                preflight_during_stream: during_stream,
                started_at: now,
                stream_overlap_recorded: false,
            });
        }
        if tool_name == "subagent" {
            self.upsert_subagent_at(
                call_id.to_string(),
                ModelRole::Explorer,
                "delegated task",
                ToolPillStatus::Preflight,
                0.0,
                now,
            );
        }
        self.bump_generation();
    }

    fn on_tool_completed(
        &mut self,
        call_id: &str,
        tool_name: &str,
        elapsed_ms: f64,
        is_error: bool,
        now: Instant,
    ) {
        let status = if is_error {
            ToolPillStatus::Error
        } else {
            ToolPillStatus::Done
        };

        let mut overlap_to_add = 0.0;
        if let Some(pill) = self.tool_pills.iter_mut().find(|p| p.call_id == call_id) {
            pill.tool_name = tool_name.to_string();
            pill.status = status;
            pill.elapsed_ms = elapsed_ms;
            if pill.preflight_during_stream && !pill.stream_overlap_recorded {
                let stream_end = if self.telemetry.is_streaming {
                    now
                } else {
                    self.turn_finished_at.unwrap_or(now)
                };
                let window_ms = stream_end
                    .saturating_duration_since(pill.started_at)
                    .as_secs_f64()
                    * 1000.0;
                overlap_to_add = elapsed_ms.min(window_ms.max(0.0));
                pill.stream_overlap_recorded = true;
            }
        } else {
            self.push_tool_pill(ToolCallPill {
                call_id: call_id.to_string(),
                tool_name: tool_name.to_string(),
                status,
                elapsed_ms,
                detail: None,
                preflight_during_stream: false,
                started_at: now,
                stream_overlap_recorded: true,
            });
        }

        if overlap_to_add > 0.0 {
            self.telemetry.stream_ahead_savings_ms += overlap_to_add;
        }
        if let Some(sub) = self.subagents.iter_mut().find(|s| s.id == call_id) {
            sub.status = status;
            sub.elapsed_ms = elapsed_ms;
        }
        self.bump_generation();
    }

    fn on_turn_metrics(
        &mut self,
        input_tokens: u64,
        cached_tokens: u64,
        output_tokens: u64,
        kv_cache_hit_pct: f64,
        now: Instant,
    ) {
        self.telemetry.input_tokens = input_tokens;
        self.telemetry.cached_tokens = cached_tokens;
        self.telemetry.output_tokens = output_tokens;
        self.telemetry.total_input_tokens = self
            .telemetry
            .total_input_tokens
            .saturating_add(input_tokens);
        self.telemetry.total_cached_tokens = self
            .telemetry
            .total_cached_tokens
            .saturating_add(cached_tokens);
        self.telemetry.total_output_tokens = self
            .telemetry
            .total_output_tokens
            .saturating_add(output_tokens);
        self.telemetry.kv_cache_hit_pct = kv_cache_hit_pct;
        if let Some(started) = self.stream_started_at {
            let secs = now.saturating_duration_since(started).as_secs_f64();
            if secs > 0.001 && output_tokens > 0 {
                self.telemetry.tokens_per_sec = output_tokens as f64 / secs;
            }
        }
        self.bump_generation();
    }

    /// Advances live elapsed millisecond timers on active pills and subagents.
    /// Returns `true` when at least one active item updated (requiring a frame redraw).
    pub fn tick(&mut self, now: Instant) -> bool {
        let mut changed = false;
        for pill in &mut self.tool_pills {
            if pill.status.is_active() {
                let elapsed = now.saturating_duration_since(pill.started_at).as_secs_f64() * 1000.0;
                if (elapsed - pill.elapsed_ms).abs() >= 0.5 {
                    pill.elapsed_ms = elapsed;
                    changed = true;
                }
            }
        }
        for sub in &mut self.subagents {
            if sub.status.is_active() {
                let elapsed = now.saturating_duration_since(sub.started_at).as_secs_f64() * 1000.0;
                if (elapsed - sub.elapsed_ms).abs() >= 0.5 {
                    sub.elapsed_ms = elapsed;
                    changed = true;
                }
            }
        }
        if changed {
            self.bump_generation();
        }
        changed
    }

    /// Processes a terminal keystroke and optionally produces a [`UiCommand`] for the backend.
    pub fn handle_key_event(&mut self, key: KeyEvent) -> Option<UiCommand> {
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return None;
        }

        if key.modifiers.contains(KeyModifiers::CONTROL)
            && let ControlKeyAction::Handled(cmd) = self.handle_control_key(key.code)
        {
            return cmd;
        }

        match key.code {
            KeyCode::Esc => {
                let can_abort = self.telemetry.is_streaming
                    || self.tool_pills.iter().any(|p| p.status.is_active());
                can_abort.then_some(UiCommand::AbortStream)
            }
            KeyCode::Enter => self.handle_enter_key(),
            KeyCode::Tab => {
                self.autocomplete_selected_slash_command();
                None
            }
            KeyCode::Char(c) => {
                self.insert_char(c);
                None
            }
            KeyCode::Backspace => {
                self.backspace_char();
                None
            }
            KeyCode::Delete => {
                self.delete_char();
                None
            }
            KeyCode::Left => {
                self.move_cursor_left();
                None
            }
            KeyCode::Right => {
                self.move_cursor_right();
                None
            }
            KeyCode::Home => {
                self.move_cursor_start();
                None
            }
            KeyCode::End => {
                self.move_cursor_end();
                None
            }
            KeyCode::PageUp => {
                self.scroll_up(8);
                None
            }
            KeyCode::PageDown => {
                self.scroll_down(8);
                None
            }
            KeyCode::Up => {
                if self.slash_suggestions().is_empty() {
                    self.scroll_up(1);
                } else {
                    self.move_slash_selection(-1);
                }
                None
            }
            KeyCode::Down => {
                if self.slash_suggestions().is_empty() {
                    self.scroll_down(1);
                } else {
                    self.move_slash_selection(1);
                }
                None
            }
            _ => None,
        }
    }

    fn handle_control_key(&mut self, code: KeyCode) -> ControlKeyAction {
        match code {
            KeyCode::Char('c' | 'C') => {
                if self.telemetry.is_streaming {
                    return ControlKeyAction::Handled(Some(UiCommand::AbortStream));
                }
                self.should_quit = true;
                self.bump_generation();
                ControlKeyAction::Handled(Some(UiCommand::Quit))
            }
            KeyCode::Char('q' | 'Q') => {
                self.should_quit = true;
                self.bump_generation();
                ControlKeyAction::Handled(Some(UiCommand::Quit))
            }
            KeyCode::Char('u' | 'U') => {
                self.scroll_up(10);
                ControlKeyAction::Handled(None)
            }
            KeyCode::Char('d' | 'D') => {
                self.scroll_down(10);
                ControlKeyAction::Handled(None)
            }
            KeyCode::Char('a' | 'A') => {
                self.move_cursor_start();
                ControlKeyAction::Handled(None)
            }
            KeyCode::Char('e' | 'E') => {
                self.move_cursor_end();
                ControlKeyAction::Handled(None)
            }
            _ => ControlKeyAction::Unhandled,
        }
    }

    fn move_cursor_start(&mut self) {
        if self.cursor_byte != 0 {
            self.cursor_byte = 0;
            self.bump_generation();
        }
    }

    fn move_cursor_end(&mut self) {
        if self.cursor_byte != self.input.len() {
            self.cursor_byte = self.input.len();
            self.bump_generation();
        }
    }

    /// Handles mouse wheel scrolling inside the transcript pane.
    pub fn handle_mouse_event(&mut self, mouse: MouseEvent) {
        match mouse.kind {
            MouseEventKind::ScrollUp => self.scroll_up(3),
            MouseEventKind::ScrollDown => self.scroll_down(3),
            _ => {}
        }
    }

    /// Scrolls the transcript viewport upward by `lines` and pauses auto-scroll.
    pub fn scroll_up(&mut self, lines: usize) {
        self.auto_scroll = false;
        self.scroll_offset = self.scroll_offset.saturating_add(lines);
        self.bump_generation();
    }

    /// Scrolls the transcript viewport downward by `lines`, re-enabling auto-scroll at bottom.
    pub fn scroll_down(&mut self, lines: usize) {
        if self.scroll_offset <= lines {
            self.scroll_offset = 0;
            self.auto_scroll = true;
        } else {
            self.scroll_offset = self.scroll_offset.saturating_sub(lines);
        }
        self.bump_generation();
    }

    /// Snaps the viewport back to the bottom of the transcript.
    pub fn scroll_to_bottom(&mut self) {
        if !self.auto_scroll || self.scroll_offset != 0 {
            self.auto_scroll = true;
            self.scroll_offset = 0;
            self.bump_generation();
        }
    }

    /// Returns the display column offset of the cursor within [`Self::input`].
    pub fn cursor_char_offset(&self) -> usize {
        self.input[..self.cursor_byte].chars().count()
    }

    /// Returns the recommended sleep duration before the next frame tick when idle.
    pub const fn idle_sleep_hint(&self, frame_interval: Duration) -> Duration {
        frame_interval
    }

    fn handle_enter_key(&mut self) -> Option<UiCommand> {
        let suggestions = self.slash_suggestions();
        let trimmed = self.input.trim();
        if !suggestions.is_empty()
            && !suggestions
                .iter()
                .any(|spec| spec.name.eq_ignore_ascii_case(trimmed))
        {
            let idx = self.slash_selected_idx.min(suggestions.len() - 1);
            let spec = suggestions[idx];
            if spec.takes_arg {
                self.autocomplete_selected_slash_command();
                return None;
            }
            self.input = spec.name.to_string();
            self.cursor_byte = self.input.len();
            self.slash_selected_idx = 0;
        }
        self.submit_input()
    }

    fn move_slash_selection(&mut self, delta: isize) {
        let count = self.slash_suggestions().len();
        if count == 0 {
            self.slash_selected_idx = 0;
            return;
        }
        let current = self.slash_selected_idx.min(count - 1);
        let next = if delta < 0 {
            current.checked_sub(1).unwrap_or(count - 1)
        } else {
            (current + 1) % count
        };
        if self.slash_selected_idx != next {
            self.slash_selected_idx = next;
            self.bump_generation();
        }
    }

    fn autocomplete_selected_slash_command(&mut self) {
        let suggestions = self.slash_suggestions();
        if suggestions.is_empty() {
            return;
        }
        let idx = self.slash_selected_idx.min(suggestions.len() - 1);
        let spec = suggestions[idx];
        self.input = if spec.takes_arg {
            format!("{} ", spec.name)
        } else {
            spec.name.to_string()
        };
        self.cursor_byte = self.input.len();
        self.slash_selected_idx = 0;
        self.bump_generation();
    }

    fn submit_input(&mut self) -> Option<UiCommand> {
        let trimmed = self.input.trim().to_string();
        self.input.clear();
        self.cursor_byte = 0;
        self.slash_selected_idx = 0;
        self.bump_generation();

        if trimmed.is_empty() {
            return None;
        }

        match self.try_parse_slash_command(&trimmed) {
            SlashParse::Emit(cmd) => Some(cmd),
            SlashParse::HandledLocal => None,
            SlashParse::Prompt => {
                self.push_user_message(trimmed.clone());
                Some(UiCommand::SubmitPrompt { text: trimmed })
            }
        }
    }

    fn try_parse_slash_command(&mut self, trimmed: &str) -> SlashParse {
        if !trimmed.starts_with('/') {
            return SlashParse::Prompt;
        }
        let (head_raw, rest_raw) = match trimmed.split_once(char::is_whitespace) {
            Some((h, r)) => (h, r.trim()),
            None => (trimmed, ""),
        };
        let head = head_raw.to_ascii_lowercase();
        let arg = (!rest_raw.is_empty()).then(|| rest_raw.to_string());

        match head.as_str() {
            "/quit" | "/exit" => {
                self.should_quit = true;
                SlashParse::Emit(UiCommand::Quit)
            }
            "/rewind" => {
                self.push_system_message("Requested rewind to previous turn.");
                SlashParse::Emit(UiCommand::RewindLastTurn)
            }
            "/abort" => SlashParse::Emit(UiCommand::AbortStream),
            "/commit" => {
                self.push_system_message("Requested speculative VFS commit to disk.");
                SlashParse::Emit(UiCommand::CommitVfs)
            }
            "/discard" => {
                self.push_system_message("Requested discard of uncommitted speculative edits.");
                SlashParse::Emit(UiCommand::DiscardVfs)
            }
            "/status" => SlashParse::Emit(UiCommand::ShowStatus),
            "/new" | "/clear" => {
                self.push_system_message("Starting fresh session...");
                SlashParse::Emit(UiCommand::NewSession)
            }
            "/compact" => {
                self.push_system_message("Compacting older conversation turns...");
                SlashParse::Emit(UiCommand::CompactContext)
            }
            "/help" => {
                let mut lines = vec!["Built-in slash commands:".to_string()];
                for spec in SLASH_COMMANDS {
                    lines.push(format!("  {:<42} {}", spec.usage, spec.summary));
                }
                self.push_system_message(lines.join("\n"));
                SlashParse::HandledLocal
            }
            "/model" => {
                if let Some(ref model_name) = arg {
                    self.active_model.clone_from(model_name);
                }
                SlashParse::Emit(UiCommand::SetModel { model: arg })
            }
            "/role" => SlashParse::Emit(UiCommand::SetRole { role: arg }),
            "/skills" => self.parse_skills_slash(rest_raw),
            "/init" => {
                let force = rest_raw
                    .split_whitespace()
                    .any(|flag| flag == "--force" || flag == "-f");
                SlashParse::Emit(UiCommand::InitProjectGuide { force })
            }
            "/audit" => self.parse_audit_slash(rest_raw),
            "/permissions" => SlashParse::Emit(UiCommand::SetPermissions { mode: arg }),
            "/fork" => {
                self.push_system_message("Forking session branch...");
                SlashParse::Emit(UiCommand::ForkSession { label: arg })
            }
            "/memory" => arg.map_or_else(
                || {
                    self.push_system_message("Usage: /memory <search query>");
                    SlashParse::HandledLocal
                },
                |query| SlashParse::Emit(UiCommand::RecallMemory { query }),
            ),
            _ if !head_raw[1..].contains('/') => {
                self.push_system_message(format!(
                    "Unknown command '{head_raw}'. Type /help or type '/' + Tab for suggestions."
                ));
                SlashParse::HandledLocal
            }
            _ => SlashParse::Prompt,
        }
    }

    fn parse_skills_slash(&mut self, rest_raw: &str) -> SlashParse {
        match rest_raw.split_once(char::is_whitespace) {
            Some((sub, name)) if sub.eq_ignore_ascii_case("activate") => {
                let trimmed_name = name.trim();
                if trimmed_name.is_empty() {
                    self.push_system_message("Usage: /skills [activate <name>]");
                    SlashParse::HandledLocal
                } else {
                    SlashParse::Emit(UiCommand::ManageSkills {
                        action: "activate".to_string(),
                        name: Some(trimmed_name.to_string()),
                    })
                }
            }
            _ if rest_raw.is_empty() || rest_raw.eq_ignore_ascii_case("list") => {
                SlashParse::Emit(UiCommand::ManageSkills {
                    action: "list".to_string(),
                    name: None,
                })
            }
            _ if rest_raw.eq_ignore_ascii_case("activate") => {
                self.push_system_message("Usage: /skills activate <name>");
                SlashParse::HandledLocal
            }
            _ => SlashParse::Emit(UiCommand::ManageSkills {
                action: "activate".to_string(),
                name: Some(rest_raw.to_string()),
            }),
        }
    }

    fn parse_audit_slash(&mut self, rest_raw: &str) -> SlashParse {
        match rest_raw.to_ascii_lowercase().as_str() {
            "" => SlashParse::Emit(UiCommand::ToggleAudit { enabled: None }),
            "on" | "true" | "enable" | "enabled" => SlashParse::Emit(UiCommand::ToggleAudit {
                enabled: Some(true),
            }),
            "off" | "false" | "disable" | "disabled" => SlashParse::Emit(UiCommand::ToggleAudit {
                enabled: Some(false),
            }),
            _ => {
                self.push_system_message("Usage: /audit [on|off]");
                SlashParse::HandledLocal
            }
        }
    }

    fn insert_char(&mut self, ch: char) {
        self.input.insert(self.cursor_byte, ch);
        self.cursor_byte += ch.len_utf8();
        self.slash_selected_idx = 0;
        self.bump_generation();
    }

    fn backspace_char(&mut self) {
        if self.cursor_byte == 0 {
            return;
        }
        if let Some((prev_idx, _)) = self.input[..self.cursor_byte].char_indices().next_back() {
            self.input.remove(prev_idx);
            self.cursor_byte = prev_idx;
            self.slash_selected_idx = 0;
            self.bump_generation();
        }
    }

    fn delete_char(&mut self) {
        if self.cursor_byte >= self.input.len() {
            return;
        }
        self.input.remove(self.cursor_byte);
        self.bump_generation();
    }

    fn move_cursor_left(&mut self) {
        if self.cursor_byte == 0 {
            return;
        }
        if let Some((prev_idx, _)) = self.input[..self.cursor_byte].char_indices().next_back() {
            self.cursor_byte = prev_idx;
            self.bump_generation();
        }
    }

    fn move_cursor_right(&mut self) {
        if self.cursor_byte >= self.input.len() {
            return;
        }
        if let Some(ch) = self.input[self.cursor_byte..].chars().next() {
            self.cursor_byte += ch.len_utf8();
            self.bump_generation();
        }
    }

    fn finish_active_assistant_stream(&mut self) {
        if let Some(TranscriptEntry::Assistant(stream)) = self.transcript.last_mut()
            && stream.is_streaming
        {
            stream.finish();
        }
    }

    fn push_tool_pill(&mut self, pill: ToolCallPill) {
        if self.tool_pills.len() >= self.max_tool_pills {
            if let Some(pos) = self.tool_pills.iter().position(|p| !p.status.is_active()) {
                self.tool_pills.remove(pos);
            } else {
                self.tool_pills.remove(0);
            }
        }
        self.tool_pills.push(pill);
    }
}

enum ControlKeyAction {
    Handled(Option<UiCommand>),
    Unhandled,
}

/// Returns the compact display badge string for a [`ModelRole`].
pub const fn role_badge_label(role: ModelRole) -> &'static str {
    match role {
        ModelRole::Explorer => "EXPLORER",
        ModelRole::Fast => "FAST",
        ModelRole::Coder => "CODER",
        ModelRole::Advisor => "ADVISOR",
        ModelRole::Router => "ROUTER",
        ModelRole::Compactor => "COMPACTOR",
    }
}

fn infer_role_from_model(model: &str) -> Option<ModelRole> {
    let lower = model.to_ascii_lowercase();
    if lower.contains("explorer") || lower.contains("deepseek") || lower.contains("haiku") {
        Some(ModelRole::Explorer)
    } else if lower.contains("advisor") || lower.contains("opus") {
        Some(ModelRole::Advisor)
    } else if lower.contains("router") {
        Some(ModelRole::Router)
    } else if lower.contains("compactor") {
        Some(ModelRole::Compactor)
    } else if lower.contains("coder") || lower.contains("codex") || lower.contains("sonnet") {
        Some(ModelRole::Coder)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_markdown_parses_split_tokens_and_diff_fences() {
        let mut state = TuiState::new();
        let t0 = Instant::now();
        state.apply_agent_event_at(
            &AgentEvent::TurnStarted {
                turn_index: 1,
                model: "deepseek-chat".to_string(),
            },
            t0,
        );
        assert_eq!(state.active_role, ModelRole::Explorer);

        let chunks = [
            "# Fix\n",
            "- patched bug\n",
            "```di",
            "ff\n--- a/foo.rs\n+++ b/foo.rs\n@@ -1,2 +1,2 @@\n",
            "-let x = 1;\n",
            "+let x = 2;\n",
            "```\nDone",
        ];
        for chunk in chunks {
            state.apply_agent_event_at(
                &AgentEvent::TextDelta {
                    text: chunk.to_string(),
                },
                t0 + Duration::from_millis(50),
            );
        }

        assert!(matches!(
            state.transcript.last(),
            Some(TranscriptEntry::Assistant(s)) if s.classify_partial().is_some()
        ));

        state.apply_agent_event_at(
            &AgentEvent::TurnFinished {
                stop_reason: "end_turn".to_string(),
            },
            t0 + Duration::from_millis(200),
        );

        let Some(TranscriptEntry::Assistant(stream)) = state.transcript.last() else {
            panic!("expected assistant transcript entry");
        };
        assert!(!stream.is_streaming);
        assert!(
            stream
                .lines
                .iter()
                .any(|l| l.kind == MarkdownLineKind::Heading { level: 1 } && l.text == "Fix")
        );
        assert!(
            stream
                .lines
                .iter()
                .any(|l| l.kind == MarkdownLineKind::DiffRemoved && l.text == "-let x = 1;")
        );
        assert!(
            stream
                .lines
                .iter()
                .any(|l| l.kind == MarkdownLineKind::DiffAdded && l.text == "+let x = 2;")
        );
        assert!(
            stream
                .lines
                .iter()
                .any(|l| l.kind == MarkdownLineKind::Paragraph && l.text == "Done")
        );
    }

    #[test]
    fn tool_pills_track_preflight_running_done_error_and_stream_ahead_savings() {
        let mut state = TuiState::new();
        let t0 = Instant::now();
        state.apply_agent_event_at(
            &AgentEvent::TurnStarted {
                turn_index: 1,
                model: "gpt-5.2-codex".to_string(),
            },
            t0,
        );
        state.apply_agent_event_at(
            &AgentEvent::ToolPreflightStarted {
                call_id: "c1".to_string(),
                tool_name: "read".to_string(),
            },
            t0 + Duration::from_millis(20),
        );
        assert_eq!(state.tool_pills[0].status, ToolPillStatus::Preflight);

        assert!(state.tick(t0 + Duration::from_millis(35)));
        assert!((state.tool_pills[0].elapsed_ms - 15.0).abs() < 0.1);

        state.set_tool_running_at(
            "c1",
            "read",
            Some("src/lib.rs".to_string()),
            t0 + Duration::from_millis(40),
        );
        assert_eq!(state.tool_pills[0].status, ToolPillStatus::Running);

        state.apply_agent_event_at(
            &AgentEvent::ToolCompleted {
                call_id: "c1".to_string(),
                tool_name: "read".to_string(),
                elapsed_ms: 18.5,
                is_error: false,
            },
            t0 + Duration::from_millis(45),
        );
        assert_eq!(state.tool_pills[0].status, ToolPillStatus::Done);
        assert!((state.telemetry.stream_ahead_savings_ms - 18.5).abs() < 0.01);

        state.apply_agent_event_at(
            &AgentEvent::ToolCompleted {
                call_id: "c2".to_string(),
                tool_name: "exec".to_string(),
                elapsed_ms: 9.0,
                is_error: true,
            },
            t0 + Duration::from_millis(55),
        );
        assert_eq!(state.tool_pills[1].status, ToolPillStatus::Error);
    }

    #[test]
    fn utf8_input_editing_and_commands_work_safely() {
        let mut state = TuiState::new();
        for ch in "🦀 hi".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        state.handle_key_event(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE));
        state.handle_key_event(KeyEvent::new(KeyCode::Char('!'), KeyModifiers::NONE));
        assert_eq!(state.input, "🦀 h!i");

        let cmd = state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(cmd, Some(UiCommand::SubmitPrompt { text }) if text == "🦀 h!i"));
        assert!(state.input.is_empty());

        for ch in "/rewind".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::RewindLastTurn)
        ));
    }

    #[test]
    fn unified_diff_parser_extracts_line_numbers_and_hunk_lines() {
        let diff = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10,3 +10,3 @@\n fn main() {\n-    old();\n+    new();\n }\n";
        let hunks = InlineDiffHunk::from_unified("src/main.rs", diff);
        assert_eq!(hunks.len(), 1);
        assert_eq!(hunks[0].lines[0].kind, DiffLineKind::HunkHeader);
        assert_eq!(hunks[0].lines[2].kind, DiffLineKind::Removed);
        assert_eq!(hunks[0].lines[2].old_line, Some(11));
        assert_eq!(hunks[0].lines[3].kind, DiffLineKind::Added);
        assert_eq!(hunks[0].lines[3].new_line, Some(11));
    }

    #[test]
    fn extended_slash_commands_and_role_events_update_state() {
        let mut state = TuiState::new();
        for ch in "/fork experiment".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::ForkSession { label }) if label.as_deref() == Some("experiment")
        ));

        for ch in "/memory hashline".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::RecallMemory { query }) if query == "hashline"
        ));

        for ch in "/commit".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::CommitVfs)
        ));

        state.apply_agent_event(&AgentEvent::RoleChanged {
            role: ModelRole::Advisor,
        });
        assert_eq!(state.active_role, ModelRole::Advisor);

        state.apply_agent_event(&AgentEvent::SystemNotice {
            message: "VFS committed".to_string(),
        });
        assert!(state.transcript.iter().any(|entry| matches!(
            entry,
            TranscriptEntry::System { message } if message == "VFS committed"
        )));
    }

    #[test]
    fn slash_command_suggestions_tab_autocomplete_and_new_commands_work() {
        let mut state = TuiState::new();
        for ch in "/m".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        let matches = state.slash_suggestions();
        assert_eq!(
            matches.iter().map(|s| s.name).collect::<Vec<_>>(),
            vec!["/model", "/memory"]
        );
        assert_eq!(state.slash_selected_index(), 0);

        state.handle_key_event(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        assert_eq!(state.slash_selected_index(), 1);
        state.handle_key_event(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE));
        assert_eq!(state.slash_selected_index(), 0);

        // Tab completes `/model ` so the user can type a model name.
        state.handle_key_event(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(state.input, "/model ");
        assert_eq!(state.slash_suggestions().len(), 0);

        for ch in "claude-sonnet-4-5".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        let cmd = state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        assert!(matches!(
            cmd,
            Some(UiCommand::SetModel { model: Some(ref m) }) if m == "claude-sonnet-4-5"
        ));
        assert_eq!(state.active_model, "claude-sonnet-4-5");

        // Partial prefix + Enter autocompletes when takes_arg, or executes when no arg needed.
        for ch in "/role advisor".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::SetRole { role: Some(ref r) }) if r == "advisor"
        ));

        for ch in "/skills activate omp-configure".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::ManageSkills { ref action, name: Some(ref n) })
                if action == "activate" && n == "omp-configure"
        ));

        for ch in "/compact".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::CompactContext)
        ));

        for ch in "/init --force".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::InitProjectGuide { force: true })
        ));

        for ch in "/audit off".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::ToggleAudit {
                enabled: Some(false)
            })
        ));

        for ch in "/permissions non-interactive".chars() {
            state.handle_key_event(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE));
        }
        assert!(matches!(
            state.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Some(UiCommand::SetPermissions { mode: Some(ref m) }) if m == "non-interactive"
        ));
    }
}
