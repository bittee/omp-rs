use std::collections::BTreeMap;

use omp_core::config::WireProtocol;
use omp_core::error::{OmpError, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Complete, validated tool call emitted mid-stream as soon as its JSON arguments balance.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallReady {
    pub index: usize,
    pub call_id: String,
    pub name: String,
    pub arguments_raw: String,
    pub arguments: Value,
}

/// Normalized provider token & KV-cache usage snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
}

impl TokenUsage {
    /// Percentage of input tokens served from KV prompt cache (`0.0..=100.0`).
    pub fn kv_cache_hit_pct(self) -> f64 {
        if self.input_tokens == 0 {
            0.0
        } else {
            (self.cached_tokens as f64 / self.input_tokens as f64) * 100.0
        }
    }
}

/// Incremental stream event produced by `StreamScanner`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamEvent {
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        text: String,
    },
    ToolCallStarted {
        index: usize,
        call_id: String,
        name: String,
    },
    ToolCallDelta {
        index: usize,
        call_id: String,
        name: String,
        arguments_delta: String,
        accumulated_arguments: String,
    },
    /// Emitted immediately when a tool call's JSON arguments balance and close mid-stream.
    ToolCallReady(ToolCallReady),
    Usage(TokenUsage),
    Done {
        stop_reason: String,
        usage: TokenUsage,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum JsonScanPhase {
    #[default]
    WaitingForStart,
    Scanning,
    Balanced,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum StringScanState {
    #[default]
    Outside,
    Inside {
        escaped: bool,
    },
}

/// Incremental balanced-JSON object/array boundary scanner that handles arbitrarily split
/// UTF-8 chunks, nested braces/brackets, string literals, and escape sequences (`\"`, `\\`).
#[derive(Debug, Clone, Default)]
pub struct JsonBalanceScanner {
    phase: JsonScanPhase,
    string_state: StringScanState,
    depth: usize,
}

impl JsonBalanceScanner {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn is_started(&self) -> bool {
        !matches!(self.phase, JsonScanPhase::WaitingForStart)
    }

    pub const fn is_balanced(&self) -> bool {
        matches!(self.phase, JsonScanPhase::Balanced)
    }

    /// Feeds the next partial JSON fragment and returns `true` the instant the top-level
    /// JSON object/array balances and closes.
    pub fn push_str(&mut self, fragment: &str) -> bool {
        if self.phase == JsonScanPhase::Balanced {
            return true;
        }
        for &b in fragment.as_bytes() {
            if self.phase == JsonScanPhase::WaitingForStart {
                if b.is_ascii_whitespace() {
                    continue;
                }
                if b == b'{' || b == b'[' {
                    self.phase = JsonScanPhase::Scanning;
                    self.depth = 1;
                }
                continue;
            }

            match self.string_state {
                StringScanState::Inside { escaped: true } => {
                    self.string_state = StringScanState::Inside { escaped: false };
                }
                StringScanState::Inside { escaped: false } => {
                    if b == b'\\' {
                        self.string_state = StringScanState::Inside { escaped: true };
                    } else if b == b'"' {
                        self.string_state = StringScanState::Outside;
                    }
                }
                StringScanState::Outside => match b {
                    b'"' => self.string_state = StringScanState::Inside { escaped: false },
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => {
                        self.depth = self.depth.saturating_sub(1);
                        if self.depth == 0 {
                            self.phase = JsonScanPhase::Balanced;
                            return true;
                        }
                    }
                    _ => {}
                },
            }
        }
        self.phase == JsonScanPhase::Balanced
    }
}

#[derive(Debug, Clone, Default)]
struct PendingToolCall {
    index: usize,
    call_id: String,
    name: String,
    raw_args: String,
    fallback_input: Option<Value>,
    scanner: JsonBalanceScanner,
    started_emitted: bool,
    ready_emitted: bool,
}

impl PendingToolCall {
    fn new(index: usize) -> Self {
        Self {
            index,
            ..Self::default()
        }
    }

    fn maybe_emit_start(&mut self, out: &mut Vec<StreamEvent>) {
        if !self.started_emitted && !self.name.is_empty() {
            if self.call_id.is_empty() {
                self.call_id = format!("call_{}", self.index);
            }
            out.push(StreamEvent::ToolCallStarted {
                index: self.index,
                call_id: self.call_id.clone(),
                name: self.name.clone(),
            });
            self.started_emitted = true;
        }
    }

    fn push_args_fragment(&mut self, fragment: &str, out: &mut Vec<StreamEvent>) {
        if self.ready_emitted || fragment.is_empty() {
            return;
        }
        self.maybe_emit_start(out);
        self.raw_args.push_str(fragment);
        out.push(StreamEvent::ToolCallDelta {
            index: self.index,
            call_id: self.effective_call_id(),
            name: self.name.clone(),
            arguments_delta: fragment.to_string(),
            accumulated_arguments: self.raw_args.clone(),
        });

        if self.scanner.push_str(fragment) {
            self.emit_ready_from_raw(out);
        }
    }

    fn effective_call_id(&self) -> String {
        if self.call_id.is_empty() {
            format!("call_{}", self.index)
        } else {
            self.call_id.clone()
        }
    }

    fn emit_ready_from_raw(&mut self, out: &mut Vec<StreamEvent>) {
        if self.ready_emitted {
            return;
        }
        self.ready_emitted = true;
        self.maybe_emit_start(out);
        match serde_json::from_str::<Value>(&self.raw_args) {
            Ok(parsed) => {
                out.push(StreamEvent::ToolCallReady(ToolCallReady {
                    index: self.index,
                    call_id: self.effective_call_id(),
                    name: self.name.clone(),
                    arguments_raw: self.raw_args.clone(),
                    arguments: parsed,
                }));
            }
            Err(err) => {
                out.push(StreamEvent::Error {
                    message: format!("malformed JSON arguments for tool '{}': {err}", self.name),
                });
            }
        }
    }

    fn finalize_if_empty(&mut self, out: &mut Vec<StreamEvent>) {
        if self.ready_emitted || !self.started_emitted {
            return;
        }
        if self.raw_args.trim().is_empty() {
            let fallback = self.fallback_input.clone().unwrap_or_else(|| json!({}));
            let raw = serde_json::to_string(&fallback).unwrap_or_else(|_| "{}".to_string());
            self.ready_emitted = true;
            out.push(StreamEvent::ToolCallReady(ToolCallReady {
                index: self.index,
                call_id: self.effective_call_id(),
                name: self.name.clone(),
                arguments_raw: raw,
                arguments: fallback,
            }));
        }
    }
}

/// Zero-copy incremental SSE chunk parser & mid-stream balanced-JSON tool-call detector.
///
/// Supports `WireProtocol::OpenAiChat`, `WireProtocol::AnthropicMessages`, and
/// `WireProtocol::GeminiGenerate`.
pub struct StreamScanner {
    wire: WireProtocol,
    pending_line: Vec<u8>,
    event_name: String,
    has_event_name: bool,
    data_buf: String,
    has_data: bool,
    pending_tools: BTreeMap<usize, PendingToolCall>,
    next_gemini_call_idx: usize,
    usage: TokenUsage,
    stop_reason: Option<String>,
    done_emitted: bool,
}

impl StreamScanner {
    pub fn new(wire: WireProtocol) -> Self {
        Self {
            wire,
            pending_line: Vec::new(),
            event_name: String::new(),
            has_event_name: false,
            data_buf: String::new(),
            has_data: false,
            pending_tools: BTreeMap::new(),
            next_gemini_call_idx: 0,
            usage: TokenUsage::default(),
            stop_reason: None,
            done_emitted: false,
        }
    }

    pub const fn wire_protocol(&self) -> WireProtocol {
        self.wire
    }

    pub const fn usage(&self) -> TokenUsage {
        self.usage
    }

    /// Feeds an incremental SSE byte slice, returning newly decoded `StreamEvent`s.
    pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<StreamEvent>> {
        let mut events = Vec::new();
        self.feed_into(chunk, &mut events)?;
        Ok(events)
    }

    /// Zero-copy incremental SSE parser appending decoded events directly into `out`.
    ///
    /// Complete SSE lines inside `chunk` are parsed directly as UTF-8 slices without copying
    /// line bytes; only partial lines split across network chunks are buffered in `pending_line`.
    pub fn feed_into(&mut self, chunk: &[u8], out: &mut Vec<StreamEvent>) -> Result<()> {
        let mut pos = 0usize;

        if !self.pending_line.is_empty() {
            if let Some(rel_nl) = chunk.iter().position(|&b| b == b'\n') {
                self.pending_line.extend_from_slice(&chunk[..rel_nl]);
                let completed = std::mem::take(&mut self.pending_line);
                let line = trim_cr(&completed);
                let consumed_blank = self.process_line(line, &chunk[rel_nl + 1..], out)?;
                self.pending_line = completed;
                self.pending_line.clear();
                pos = rel_nl + 1;
                if consumed_blank {
                    pos += leading_blank_len(&chunk[pos..]);
                }
            } else {
                self.pending_line.extend_from_slice(chunk);
                return Ok(());
            }
        }

        while pos < chunk.len() {
            let slice = &chunk[pos..];
            let Some(rel_nl) = slice.iter().position(|&b| b == b'\n') else {
                self.pending_line.extend_from_slice(slice);
                break;
            };
            let line = trim_cr(&slice[..rel_nl]);
            let after_line = &slice[rel_nl + 1..];
            pos += rel_nl + 1;
            if self.process_line(line, after_line, out)? {
                pos += leading_blank_len(&chunk[pos..]);
            }
        }

        Ok(())
    }

    /// Flushes any trailing buffered SSE event at EOF and finalizes pending stream state.
    pub fn finish(&mut self) -> Result<Vec<StreamEvent>> {
        let mut out = Vec::new();
        if !self.pending_line.is_empty() {
            let leftover = std::mem::take(&mut self.pending_line);
            let line = trim_cr(&leftover);
            self.process_line(line, &[], &mut out)?;
        }
        if self.has_data {
            let payload = std::mem::take(&mut self.data_buf);
            self.has_data = false;
            self.dispatch_payload(&payload, &mut out)?;
            self.data_buf = payload;
            self.data_buf.clear();
            self.clear_event_name();
        }
        self.finalize_pending_empty_tools(&mut out);
        if !self.done_emitted && self.stop_reason.is_some() {
            self.emit_done(&mut out);
        }
        Ok(out)
    }

    fn clear_event_name(&mut self) {
        self.event_name.clear();
        self.has_event_name = false;
    }

    fn process_line(
        &mut self,
        line: &[u8],
        after_line: &[u8],
        out: &mut Vec<StreamEvent>,
    ) -> Result<bool> {
        if line.is_empty() {
            if self.has_data {
                let payload = std::mem::take(&mut self.data_buf);
                self.has_data = false;
                let res = self.dispatch_payload(&payload, out);
                self.data_buf = payload;
                self.data_buf.clear();
                self.clear_event_name();
                res?;
            } else {
                self.clear_event_name();
            }
            return Ok(false);
        }

        if line.starts_with(b":") {
            return Ok(false);
        }

        let text = std::str::from_utf8(line).map_err(|e| OmpError::Provider {
            provider: format!("{:?}", self.wire),
            message: format!("invalid UTF-8 in SSE stream: {e}"),
        })?;

        if let Some(rest) = text.strip_prefix("event:") {
            let name = rest.strip_prefix(' ').unwrap_or(rest).trim();
            self.event_name.clear();
            self.event_name.push_str(name);
            self.has_event_name = true;
            return Ok(false);
        }

        if let Some(rest) = text.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            // Zero-copy fast path: single-line `data:` immediately followed by a blank line.
            if !self.has_data && leading_blank_len(after_line) > 0 {
                self.dispatch_payload(payload, out)?;
                self.clear_event_name();
                return Ok(true);
            }
            if self.has_data {
                self.data_buf.push('\n');
            }
            self.data_buf.push_str(payload);
            self.has_data = true;
        }

        Ok(false)
    }

    fn dispatch_payload(&mut self, payload: &str, out: &mut Vec<StreamEvent>) -> Result<()> {
        let trimmed = payload.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if trimmed == "[DONE]" {
            self.finalize_pending_empty_tools(out);
            self.emit_done(out);
            return Ok(());
        }

        let value: Value = serde_json::from_str(trimmed)?;
        match self.wire {
            WireProtocol::OpenAiChat => self.handle_openai_json(&value, out),
            WireProtocol::AnthropicMessages => self.handle_anthropic_json(&value, out),
            WireProtocol::GeminiGenerate => self.handle_gemini_json(&value, out),
        }
        Ok(())
    }

    fn handle_openai_json(&mut self, value: &Value, out: &mut Vec<StreamEvent>) {
        if let Some(err) = value.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map_or_else(|| err.to_string(), str::to_string);
            out.push(StreamEvent::Error { message: msg });
            return;
        }

        if let Some(usage) = value.get("usage").and_then(Value::as_object) {
            let input_tokens = usage
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.input_tokens);
            let output_tokens = usage
                .get("completion_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.output_tokens);
            let cached_tokens = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.cached_tokens);
            self.usage = TokenUsage {
                input_tokens,
                cached_tokens,
                output_tokens,
            };
            out.push(StreamEvent::Usage(self.usage));
        }

        let Some(choices) = value.get("choices").and_then(Value::as_array) else {
            return;
        };

        for choice in choices {
            if let Some(delta) = choice.get("delta") {
                if let Some(reasoning) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    && !reasoning.is_empty()
                {
                    out.push(StreamEvent::ThinkingDelta {
                        text: reasoning.to_string(),
                    });
                }

                if let Some(content) = delta.get("content").and_then(Value::as_str)
                    && !content.is_empty()
                {
                    out.push(StreamEvent::TextDelta {
                        text: content.to_string(),
                    });
                }

                if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tool_calls {
                        let idx = tc
                            .get("index")
                            .and_then(Value::as_u64)
                            .map_or(0, |n| n as usize);
                        let entry = self
                            .pending_tools
                            .entry(idx)
                            .or_insert_with(|| PendingToolCall::new(idx));
                        if let Some(id) = tc.get("id").and_then(Value::as_str)
                            && !id.is_empty()
                        {
                            entry.call_id = id.to_string();
                        }
                        if let Some(func) = tc.get("function") {
                            if let Some(name) = func.get("name").and_then(Value::as_str)
                                && !name.is_empty()
                            {
                                entry.name = name.to_string();
                            }
                            entry.maybe_emit_start(out);
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                entry.push_args_fragment(args, out);
                            }
                        }
                    }
                }
            }

            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str)
                && !reason.is_empty()
            {
                self.stop_reason = Some(reason.to_string());
                self.finalize_pending_empty_tools(out);
            }
        }
    }

    fn handle_anthropic_json(&mut self, value: &Value, out: &mut Vec<StreamEvent>) {
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .or_else(|| self.has_event_name.then_some(self.event_name.as_str()))
            .unwrap_or("");

        match kind {
            "error" => {
                let msg = value
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .map_or_else(|| value.to_string(), str::to_string);
                out.push(StreamEvent::Error { message: msg });
            }
            "message_start" => {
                if let Some(usage) = value
                    .get("message")
                    .and_then(|m| m.get("usage"))
                    .and_then(Value::as_object)
                {
                    self.update_anthropic_usage(usage);
                    out.push(StreamEvent::Usage(self.usage));
                }
            }
            "content_block_start" => self.handle_anthropic_block_start(value, out),
            "content_block_delta" => self.handle_anthropic_block_delta(value, out),
            "content_block_stop" => {
                let idx = value
                    .get("index")
                    .and_then(Value::as_u64)
                    .map_or(0, |n| n as usize);
                if let Some(entry) = self.pending_tools.get_mut(&idx) {
                    entry.finalize_if_empty(out);
                }
            }
            "message_delta" => {
                if let Some(reason) = value
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    self.stop_reason = Some(reason.to_string());
                }
                if let Some(usage) = value.get("usage").and_then(Value::as_object) {
                    self.update_anthropic_usage(usage);
                    out.push(StreamEvent::Usage(self.usage));
                }
            }
            "message_stop" => {
                self.finalize_pending_empty_tools(out);
                self.emit_done(out);
            }
            _ => {}
        }
    }

    fn handle_anthropic_block_start(&mut self, value: &Value, out: &mut Vec<StreamEvent>) {
        let idx = value
            .get("index")
            .and_then(Value::as_u64)
            .map_or(0, |n| n as usize);
        let Some(block) = value.get("content_block") else {
            return;
        };
        match block.get("type").and_then(Value::as_str) {
            Some("tool_use") => {
                let mut entry = PendingToolCall::new(idx);
                if let Some(id) = block.get("id").and_then(Value::as_str) {
                    entry.call_id = id.to_string();
                }
                if let Some(name) = block.get("name").and_then(Value::as_str) {
                    entry.name = name.to_string();
                }
                entry.maybe_emit_start(out);

                if let Some(input) = block.get("input") {
                    if let Some(obj) = input.as_object()
                        && !obj.is_empty()
                    {
                        let raw = serde_json::to_string(input).unwrap_or_else(|_| "{}".to_string());
                        entry.raw_args.clone_from(&raw);
                        entry.ready_emitted = true;
                        out.push(StreamEvent::ToolCallReady(ToolCallReady {
                            index: idx,
                            call_id: entry.effective_call_id(),
                            name: entry.name.clone(),
                            arguments_raw: raw,
                            arguments: input.clone(),
                        }));
                    } else {
                        entry.fallback_input = Some(input.clone());
                    }
                }
                self.pending_tools.insert(idx, entry);
            }
            Some("text") => {
                if let Some(text) = block.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    out.push(StreamEvent::TextDelta {
                        text: text.to_string(),
                    });
                }
            }
            Some("thinking") => {
                if let Some(thinking) = block.get("thinking").and_then(Value::as_str)
                    && !thinking.is_empty()
                {
                    out.push(StreamEvent::ThinkingDelta {
                        text: thinking.to_string(),
                    });
                }
            }
            _ => {}
        }
    }

    fn handle_anthropic_block_delta(&mut self, value: &Value, out: &mut Vec<StreamEvent>) {
        let idx = value
            .get("index")
            .and_then(Value::as_u64)
            .map_or(0, |n| n as usize);
        let Some(delta) = value.get("delta") else {
            return;
        };
        match delta.get("type").and_then(Value::as_str) {
            Some("text_delta") => {
                if let Some(text) = delta.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    out.push(StreamEvent::TextDelta {
                        text: text.to_string(),
                    });
                }
            }
            Some("thinking_delta") => {
                if let Some(text) = delta.get("thinking").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    out.push(StreamEvent::ThinkingDelta {
                        text: text.to_string(),
                    });
                }
            }
            Some("input_json_delta") => {
                if let Some(partial) = delta.get("partial_json").and_then(Value::as_str) {
                    let entry = self
                        .pending_tools
                        .entry(idx)
                        .or_insert_with(|| PendingToolCall::new(idx));
                    entry.push_args_fragment(partial, out);
                }
            }
            _ => {}
        }
    }

    fn update_anthropic_usage(&mut self, usage: &serde_json::Map<String, Value>) {
        let uncached = usage.get("input_tokens").and_then(Value::as_u64);
        let cache_read = usage.get("cache_read_input_tokens").and_then(Value::as_u64);
        let cache_create = usage
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64);
        if uncached.is_some() || cache_read.is_some() || cache_create.is_some() {
            let read_toks = cache_read.unwrap_or(self.usage.cached_tokens);
            let create_toks = cache_create.unwrap_or(0);
            let uncached_toks = uncached.unwrap_or(0);
            self.usage.cached_tokens = read_toks;
            self.usage.input_tokens = uncached_toks + read_toks + create_toks;
        }
        if let Some(out_toks) = usage.get("output_tokens").and_then(Value::as_u64) {
            self.usage.output_tokens = out_toks;
        }
    }

    fn handle_gemini_json(&mut self, value: &Value, out: &mut Vec<StreamEvent>) {
        if let Some(err) = value.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map_or_else(|| err.to_string(), str::to_string);
            out.push(StreamEvent::Error { message: msg });
            return;
        }

        if let Some(usage) = value.get("usageMetadata").and_then(Value::as_object) {
            let input_tokens = usage
                .get("promptTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.input_tokens);
            let cached_tokens = usage
                .get("cachedContentTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.cached_tokens);
            let output_tokens = usage
                .get("candidatesTokenCount")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.output_tokens);
            self.usage = TokenUsage {
                input_tokens,
                cached_tokens,
                output_tokens,
            };
            out.push(StreamEvent::Usage(self.usage));
        }

        let Some(candidates) = value.get("candidates").and_then(Value::as_array) else {
            return;
        };

        for candidate in candidates {
            if let Some(parts) = candidate
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                for part in parts {
                    if let Some(text) = part.get("text").and_then(Value::as_str)
                        && !text.is_empty()
                    {
                        if part.get("thought").and_then(Value::as_bool) == Some(true) {
                            out.push(StreamEvent::ThinkingDelta {
                                text: text.to_string(),
                            });
                        } else {
                            out.push(StreamEvent::TextDelta {
                                text: text.to_string(),
                            });
                        }
                    }

                    if let Some(fc) = part.get("functionCall")
                        && let Some(name) = fc.get("name").and_then(Value::as_str)
                    {
                        let idx = self.next_gemini_call_idx;
                        self.next_gemini_call_idx += 1;
                        let call_id = fc
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map_or_else(|| format!("gemini_call_{idx}"), str::to_string);
                        out.push(StreamEvent::ToolCallStarted {
                            index: idx,
                            call_id: call_id.clone(),
                            name: name.to_string(),
                        });

                        let args_val = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                        match args_val {
                            Value::String(fragment) => {
                                let mut entry = PendingToolCall::new(idx);
                                entry.call_id = call_id;
                                entry.name = name.to_string();
                                entry.started_emitted = true;
                                entry.push_args_fragment(&fragment, out);
                                self.pending_tools.insert(idx, entry);
                            }
                            other => {
                                let raw = serde_json::to_string(&other)
                                    .unwrap_or_else(|_| "{}".to_string());
                                out.push(StreamEvent::ToolCallReady(ToolCallReady {
                                    index: idx,
                                    call_id,
                                    name: name.to_string(),
                                    arguments_raw: raw,
                                    arguments: other,
                                }));
                            }
                        }
                    }
                }
            }

            if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str)
                && !reason.is_empty()
            {
                self.stop_reason = Some(reason.to_string());
                self.finalize_pending_empty_tools(out);
                self.emit_done(out);
            }
        }
    }

    fn finalize_pending_empty_tools(&mut self, out: &mut Vec<StreamEvent>) {
        for entry in self.pending_tools.values_mut() {
            entry.finalize_if_empty(out);
        }
    }

    fn emit_done(&mut self, out: &mut Vec<StreamEvent>) {
        if self.done_emitted {
            return;
        }
        self.done_emitted = true;
        let stop_reason = self
            .stop_reason
            .clone()
            .unwrap_or_else(|| "stop".to_string());
        out.push(StreamEvent::Done {
            stop_reason,
            usage: self.usage,
        });
    }
}

fn trim_cr(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn leading_blank_len(bytes: &[u8]) -> usize {
    if bytes.starts_with(b"\n") {
        1
    } else if bytes.starts_with(b"\r\n") {
        2
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openai_sse_emits_tool_call_ready_mid_stream_before_second_call_and_stop_reason() {
        let mut scanner = StreamScanner::new(WireProtocol::OpenAiChat);

        // Chunk 1: prose + start of tool call 0 with escaped braces inside string literal.
        let chunk1 = br#"data: {"choices":[{"index":0,"delta":{"content":"Inspecting "},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_read_0","type":"function","function":{"name":"read","arguments":"{\"path\":\"src/"}}]},"finish_reason":null}]}

"#;
        let ev1 = scanner.feed(chunk1).expect("chunk1");
        assert!(
            ev1.iter()
                .any(|e| matches!(e, StreamEvent::TextDelta { text } if text == "Inspecting "))
        );
        assert!(ev1.iter().any(|e| matches!(e, StreamEvent::ToolCallStarted { call_id, name, .. } if call_id == "call_read_0" && name == "read")));
        assert!(
            !ev1.iter()
                .any(|e| matches!(e, StreamEvent::ToolCallReady(_)))
        );

        // Chunk 2: closes call 0 mid-stream while call 1 is ONLY partially streamed!
        let chunk2 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"lib.rs\",\"start_line\":1}"}}]},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_search_1","type":"function","function":{"name":"search","arguments":"{\"pattern\":\"fn main() { let s = \\\"}\\\"; }\""}}]},"finish_reason":null}]}

"#;
        let ev2 = scanner.feed(chunk2).expect("chunk2");
        let ready_calls: Vec<&ToolCallReady> = ev2
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCallReady(tc) => Some(tc),
                _ => None,
            })
            .collect();
        // Tool call 0 MUST emit ToolCallReady right now, mid-stream, while call 1 is still open and finish_reason is null!
        assert_eq!(ready_calls.len(), 1);
        assert_eq!(ready_calls[0].call_id, "call_read_0");
        assert_eq!(ready_calls[0].name, "read");
        assert_eq!(ready_calls[0].arguments["path"], "src/lib.rs");
        assert_eq!(ready_calls[0].arguments["start_line"], 1);
        assert!(!ev2.iter().any(|e| matches!(e, StreamEvent::Done { .. })));

        // Chunk 3: closes call 1, sends finish_reason, usage, and [DONE].
        let chunk3 = br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"}"}}]},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: {"choices":[],"usage":{"prompt_tokens":2000,"completion_tokens":44,"prompt_tokens_details":{"cached_tokens":1800}}}

data: [DONE]

"#;
        let ev3 = scanner.feed(chunk3).expect("chunk3");
        let ready2: Vec<&ToolCallReady> = ev3
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCallReady(tc) => Some(tc),
                _ => None,
            })
            .collect();
        assert_eq!(ready2.len(), 1);
        assert_eq!(ready2[0].call_id, "call_search_1");
        assert_eq!(
            ready2[0].arguments["pattern"],
            "fn main() { let s = \"}\"; }"
        );

        let done = ev3
            .iter()
            .find_map(|e| match e {
                StreamEvent::Done { stop_reason, usage } => Some((stop_reason, *usage)),
                _ => None,
            })
            .expect("done event");
        assert_eq!(done.0, "tool_calls");
        assert_eq!(done.1.input_tokens, 2000);
        assert_eq!(done.1.cached_tokens, 1800);
        assert!((done.1.kv_cache_hit_pct() - 90.0).abs() < 0.001);
    }

    #[test]
    fn anthropic_sse_handles_arbitrary_byte_splits_and_mid_stream_tool_ready() {
        let stream = concat!(
            "event: message_start\r\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":200,\"cache_read_input_tokens\":1800,\"cache_creation_input_tokens\":0}}}\r\n\r\n",
            "event: content_block_start\r\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read\",\"input\":{}}}\r\n\r\n",
            "event: content_block_delta\r\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\\\"src/\"}}\r\n\r\n",
            "event: content_block_delta\r\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"main.rs\\\"}\"}}\r\n\r\n",
            "event: content_block_start\r\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\r\n\r\n",
            "event: content_block_delta\r\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Done reading.\"}}\r\n\r\n",
            "event: message_delta\r\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":29}}\r\n\r\n",
            "event: message_stop\r\n",
            "data: {\"type\":\"message_stop\"}\r\n\r\n"
        );

        let mut scanner = StreamScanner::new(WireProtocol::AnthropicMessages);
        let mut all_events = Vec::new();
        let mut ready_seen_at_chunk = None;
        let mut done_seen_at_chunk = None;

        // Feed in awkward 19-byte chunks splitting lines, headers, and UTF-8/JSON boundaries.
        for (chunk_idx, chunk) in stream.as_bytes().chunks(19).enumerate() {
            let evs = scanner.feed(chunk).expect("chunk parse");
            for ev in evs {
                if matches!(ev, StreamEvent::ToolCallReady(_)) && ready_seen_at_chunk.is_none() {
                    ready_seen_at_chunk = Some(chunk_idx);
                }
                if matches!(ev, StreamEvent::Done { .. }) && done_seen_at_chunk.is_none() {
                    done_seen_at_chunk = Some(chunk_idx);
                }
                all_events.push(ev);
            }
        }
        all_events.extend(scanner.finish().expect("finish"));

        let ready_chunk = ready_seen_at_chunk.expect("ready emitted");
        let done_chunk = done_seen_at_chunk.expect("done emitted");
        assert!(
            ready_chunk < done_chunk,
            "tool ready must emit mid-stream before message_stop"
        );

        let ready_count = all_events
            .iter()
            .filter(|e| matches!(e, StreamEvent::ToolCallReady(_)))
            .count();
        assert_eq!(ready_count, 1);

        let done_usage = all_events
            .iter()
            .find_map(|e| match e {
                StreamEvent::Done { usage, .. } => Some(*usage),
                _ => None,
            })
            .expect("done");
        assert_eq!(done_usage.input_tokens, 2000);
        assert_eq!(done_usage.cached_tokens, 1800);
        assert_eq!(done_usage.output_tokens, 29);
    }

    #[test]
    fn gemini_sse_emits_mid_stream_function_call_and_usage() {
        let mut scanner = StreamScanner::new(WireProtocol::GeminiGenerate);
        let chunk1 = b"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Checking \"},{\"functionCall\":{\"name\":\"search\",\"args\":{\"pattern\":\"KV\"}}}]}}]}\n\n";
        let ev1 = scanner.feed(chunk1).expect("gemini chunk1");
        assert!(
            ev1.iter()
                .any(|e| matches!(e, StreamEvent::TextDelta { text } if text == "Checking "))
        );
        let ready = ev1
            .iter()
            .find_map(|e| match e {
                StreamEvent::ToolCallReady(tc) => Some(tc),
                _ => None,
            })
            .expect("mid-stream gemini tool ready");
        assert_eq!(ready.name, "search");
        assert_eq!(ready.arguments["pattern"], "KV");
        assert!(!ev1.iter().any(|e| matches!(e, StreamEvent::Done { .. })));

        let chunk2 = b"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Continuing\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":1200,\"cachedContentTokenCount\":960,\"candidatesTokenCount\":22}}\n\n";
        let ev2 = scanner.feed(chunk2).expect("gemini chunk2");
        let done = ev2
            .iter()
            .find_map(|e| match e {
                StreamEvent::Done { stop_reason, usage } => Some((stop_reason, *usage)),
                _ => None,
            })
            .expect("gemini done");
        assert_eq!(done.0, "STOP");
        assert_eq!(done.1.input_tokens, 1200);
        assert_eq!(done.1.cached_tokens, 960);
        assert_eq!(done.1.output_tokens, 22);
    }

    #[test]
    fn balanced_json_scanner_handles_nested_strings_and_escaped_quotes() {
        let mut scanner = JsonBalanceScanner::new();
        assert!(!scanner.push_str("  {\"a\": \"hello \\\"}\\\" \\\\"));
        assert!(!scanner.push_str("still_in_string }"));
        assert!(!scanner.push_str("\", \"b\": [1, {\"c\": 2}]"));
        assert!(scanner.push_str("}"));
    }

    #[test]
    fn sse_scanner_preserves_multibyte_utf8_across_chunk_splits_and_empty_anthropic_input() {
        let mut scanner = StreamScanner::new(WireProtocol::OpenAiChat);
        let payload = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"🦀 fast\"}}]}\n\ndata: [DONE]\n\n";
        let bytes = payload.as_bytes();
        // Split right inside the 4-byte crab emoji.
        let crab_pos = payload.find('🦀').expect("crab");
        let (first, second) = bytes.split_at(crab_pos + 2);
        let mut events = scanner.feed(first).expect("first");
        events.extend(scanner.feed(second).expect("second"));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::TextDelta { text } if text == "🦀 fast"))
        );

        let mut a_scanner = StreamScanner::new(WireProtocol::AnthropicMessages);
        let a_payload = concat!(
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_empty\",\"name\":\"exec\",\"input\":{}}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n"
        );
        let a_events = a_scanner.feed(a_payload.as_bytes()).expect("a events");
        let ready = a_events
            .iter()
            .find_map(|e| match e {
                StreamEvent::ToolCallReady(tc) => Some(tc),
                _ => None,
            })
            .expect("empty input finalized at content_block_stop");
        assert_eq!(ready.call_id, "toolu_empty");
        assert_eq!(ready.arguments, json!({}));
    }
}
