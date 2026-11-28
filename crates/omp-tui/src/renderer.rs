use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use omp_core::config::ModelRole;
use ratatui::backend::{Backend, CrosstermBackend};
use ratatui::layout::{Constraint, Direction, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph, Wrap};
use ratatui::{Frame, Terminal, TerminalOptions, Viewport};

use crate::state::{
    DiffLineKind, InlineDiffHunk, MarkdownLine, MarkdownLineKind, ToolPillStatus, TranscriptEntry,
    TuiState, role_badge_label,
};

/// DEC private mode 2026: begin synchronized terminal output update.
pub const SYNC_UPDATE_START: &[u8] = b"\x1b[?2026h";
/// DEC private mode 2026: end synchronized terminal output update.
pub const SYNC_UPDATE_END: &[u8] = b"\x1b[?2026l";

/// Formats a safe OSC 9 desktop notification + BEL (`\x1b]9;<sanitized>\x07`),
/// stripping any control characters to prevent terminal escape injection.
pub fn format_osc9_bell_notification(message: &str) -> Vec<u8> {
    let clean: String = message
        .chars()
        .filter(|ch| !ch.is_control())
        .take(160)
        .collect();
    format!("\x1b]9;{clean}\x07").into_bytes()
}

/// Wraps an already encoded terminal ANSI payload inside `\x1b[?2026h` ... `\x1b[?2026l`.
pub fn wrap_synchronized_frame(payload: &[u8]) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(SYNC_UPDATE_START.len() + payload.len() + SYNC_UPDATE_END.len());
    out.extend_from_slice(SYNC_UPDATE_START);
    out.extend_from_slice(payload);
    out.extend_from_slice(SYNC_UPDATE_END);
    out
}

#[derive(Debug)]
struct SyncFrameInner<W: Write> {
    sink: W,
    frame_buf: Vec<u8>,
    in_frame: bool,
}

/// Thread-safe buffering writer for [`CrosstermBackend`] that emits each differential frame
/// atomically between `\x1b[?2026h` and `\x1b[?2026l`.
#[derive(Debug)]
pub struct SyncFrameWriter<W: Write> {
    inner: Arc<Mutex<SyncFrameInner<W>>>,
}

impl<W: Write> Clone for SyncFrameWriter<W> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<W: Write> SyncFrameWriter<W> {
    /// Wraps an output sink such as [`std::io::Stdout`] or an in-memory buffer.
    pub fn new(sink: W) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SyncFrameInner {
                sink,
                frame_buf: Vec::with_capacity(8192),
                in_frame: false,
            })),
        }
    }

    /// Starts collecting a synchronized frame buffer beginning with `\x1b[?2026h`.
    pub fn begin_frame(&self) -> io::Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("sync frame writer lock poisoned"))?;
        guard.frame_buf.clear();
        guard.frame_buf.extend_from_slice(SYNC_UPDATE_START);
        guard.in_frame = true;
        Ok(())
    }

    /// Appends `\x1b[?2026l` and writes the entire frame to the underlying sink in one flush.
    pub fn end_frame(&self) -> io::Result<usize> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("sync frame writer lock poisoned"))?;
        if !guard.in_frame {
            guard.sink.flush()?;
            return Ok(0);
        }
        guard.frame_buf.extend_from_slice(SYNC_UPDATE_END);
        guard.in_frame = false;
        let len = guard.frame_buf.len();
        let mut payload = std::mem::take(&mut guard.frame_buf);
        let res = guard
            .sink
            .write_all(&payload)
            .and_then(|()| guard.sink.flush());
        payload.clear();
        guard.frame_buf = payload;
        res?;
        Ok(len)
    }

    /// Runs a read-only inspection closure against the underlying output sink.
    pub fn inspect_sink<R>(&self, f: impl FnOnce(&W) -> R) -> io::Result<R> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("sync frame writer lock poisoned"))?;
        Ok(f(&guard.sink))
    }

    /// Writes an auxiliary control sequence (e.g. OSC 9 desktop notification) directly to the sink.
    pub fn write_control_bytes(&self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("sync frame writer lock poisoned"))?;
        guard.sink.write_all(bytes)?;
        guard.sink.flush()
    }
}

impl<W: Write> Write for SyncFrameWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("sync frame writer lock poisoned"))?;
        if guard.in_frame {
            guard.frame_buf.extend_from_slice(buf);
            Ok(buf.len())
        } else {
            guard.sink.write(buf)
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| io::Error::other("sync frame writer lock poisoned"))?;
        if guard.in_frame {
            // Defer flushing until `end_frame` emits `\x1b[?2026l` atomically.
            Ok(())
        } else {
            guard.sink.flush()
        }
    }
}

/// Synchronized [`CrosstermBackend`] terminal wrapper preserving buffer diffs across frames.
pub struct SyncTerminal<W: Write> {
    terminal: Terminal<CrosstermBackend<SyncFrameWriter<W>>>,
    writer: SyncFrameWriter<W>,
    fixed_size: Option<(u16, u16)>,
}

impl<W: Write> SyncTerminal<W> {
    /// Creates a dynamic-viewport synchronized terminal attached to a live TTY sink.
    pub fn new(sink: W) -> io::Result<Self> {
        let writer = SyncFrameWriter::new(sink);
        let backend = CrosstermBackend::new(writer.clone());
        let terminal = Terminal::new(backend)?;
        Ok(Self {
            terminal,
            writer,
            fixed_size: None,
        })
    }

    /// Creates a fixed-viewport synchronized terminal (ideal for headless or non-TTY tests).
    pub fn with_fixed_size(sink: W, width: u16, height: u16) -> io::Result<Self> {
        let writer = SyncFrameWriter::new(sink);
        let backend = CrosstermBackend::new(writer.clone());
        let terminal = Terminal::with_options(
            backend,
            TerminalOptions {
                viewport: Viewport::Fixed(Rect::new(0, 0, width, height)),
            },
        )?;
        Ok(Self {
            terminal,
            writer,
            fixed_size: Some((width, height)),
        })
    }

    /// Clears the terminal screen buffer.
    pub fn clear(&mut self) -> io::Result<()> {
        self.terminal.clear()
    }

    /// Returns the shared [`SyncFrameWriter`] handle for inspecting written bytes.
    pub const fn writer(&self) -> &SyncFrameWriter<W> {
        &self.writer
    }

    fn area(&self) -> io::Result<(u16, u16)> {
        if let Some(fixed) = self.fixed_size {
            return Ok(fixed);
        }
        let size = self.terminal.size()?;
        Ok((size.width, size.height))
    }
}

/// Differential retained-mode renderer for [`TuiState`].
#[derive(Debug, Default)]
pub struct TuiRenderer {
    last_generation: Option<u64>,
    last_area: Option<(u16, u16)>,
}

impl TuiRenderer {
    /// Creates a new [`TuiRenderer`] with no previously drawn frame.
    pub const fn new() -> Self {
        Self {
            last_generation: None,
            last_area: None,
        }
    }

    /// Invalidates cached generation state so the next render always draws.
    pub fn invalidate(&mut self) {
        self.last_generation = None;
        self.last_area = None;
    }

    /// Renders a frame onto any [`ratatui`] [`Backend`] only if state or viewport size changed.
    /// Returns `Ok(true)` when a frame was drawn and `Ok(false)` when skipped cleanly.
    pub fn render_if_dirty<B: Backend>(
        &mut self,
        terminal: &mut Terminal<B>,
        state: &TuiState,
    ) -> io::Result<bool>
    where
        B::Error: std::fmt::Display,
    {
        let size = terminal
            .size()
            .map_err(|e| io::Error::other(e.to_string()))?;
        let area = (size.width, size.height);
        if self.last_generation == Some(state.generation()) && self.last_area == Some(area) {
            return Ok(false);
        }

        terminal
            .draw(|frame| self.draw_frame(frame, state))
            .map_err(|e| io::Error::other(e.to_string()))?;
        self.last_generation = Some(state.generation());
        self.last_area = Some(area);
        Ok(true)
    }

    /// Renders a differential frame wrapped inside `\x1b[?2026h` ... `\x1b[?2026l` when dirty.
    /// Returns `Ok(Some(bytes_written))` when drawn, or `Ok(None)` when skipped.
    pub fn render_synchronized<W: Write>(
        &mut self,
        sync_terminal: &mut SyncTerminal<W>,
        state: &TuiState,
    ) -> io::Result<Option<usize>> {
        let area = sync_terminal.area()?;
        if self.last_generation == Some(state.generation()) && self.last_area == Some(area) {
            return Ok(None);
        }

        sync_terminal.writer.begin_frame()?;
        if let Err(err) = sync_terminal
            .terminal
            .draw(|frame| self.draw_frame(frame, state))
        {
            let _ = sync_terminal.writer.end_frame();
            return Err(err);
        }
        let bytes = sync_terminal.writer.end_frame()?;
        self.last_generation = Some(state.generation());
        self.last_area = Some(area);
        Ok(Some(bytes))
    }

    /// Pure [`Frame`] layout pass rendering Header, Transcript/Diff, Tool/Subagent Strip, and Input.
    pub fn draw_frame(&self, frame: &mut Frame<'_>, state: &TuiState) {
        let area = frame.area();
        if area.width == 0 || area.height == 0 {
            return;
        }

        let (header_h, strip_h, input_h) = if area.height >= 12 {
            (3, 3, 3)
        } else if area.height >= 6 {
            (1, 1, 2)
        } else {
            (1, 1, 1)
        };

        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(header_h),
                Constraint::Min(1),
                Constraint::Length(strip_h),
                Constraint::Length(input_h),
            ])
            .split(area);

        render_header(frame, chunks[0], state);
        render_transcript(frame, chunks[1], state);
        render_status_strip(frame, chunks[2], state);
        render_input_bar(frame, chunks[3], state);
        render_slash_suggestions(frame, area, chunks[3], state);
    }
}

fn render_header(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let role_color = role_color(state.active_role);
    let kv_pct = state.telemetry.kv_cache_hit_pct;
    let kv_color = if kv_pct >= 90.0 {
        Color::Green
    } else if kv_pct >= 70.0 {
        Color::Yellow
    } else {
        Color::LightRed
    };
    let stream_badge = if state.telemetry.is_streaming {
        Span::styled(
            " LIVE ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            " IDLE ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::DarkGray)
                .add_modifier(Modifier::BOLD),
        )
    };

    let line = Line::from(vec![
        Span::styled(
            " omp-rs ",
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" [{}] ", role_badge_label(state.active_role)),
            Style::default()
                .fg(Color::Black)
                .bg(role_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(&state.active_model, Style::default().fg(Color::Cyan)),
        Span::raw(format!(" T{} ", state.telemetry.turn_index)),
        stream_badge,
        Span::raw(" | "),
        Span::styled(
            format!(
                "KV {:.1}% ({}/{})",
                kv_pct, state.telemetry.cached_tokens, state.telemetry.input_tokens
            ),
            Style::default().fg(kv_color).add_modifier(Modifier::BOLD),
        ),
        Span::raw(" | "),
        Span::styled(
            format!("Ahead +{:.0}ms", state.telemetry.stream_ahead_savings_ms),
            Style::default().fg(Color::LightMagenta),
        ),
        Span::raw(" | "),
        Span::styled(
            format!("{:.0} tok/s", state.telemetry.tokens_per_sec),
            Style::default().fg(Color::Yellow),
        ),
    ]);

    let widget = if area.height >= 3 {
        Paragraph::new(line).block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .title(" Telemetry "),
        )
    } else {
        Paragraph::new(line)
    };
    frame.render_widget(widget, area);
}

fn render_transcript(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let use_borders = area.height >= 4 && area.width >= 6;
    let inner_height = if use_borders {
        area.height.saturating_sub(2) as usize
    } else {
        area.height as usize
    };
    let inner_width = if use_borders {
        area.width.saturating_sub(2).max(1) as usize
    } else {
        area.width.max(1) as usize
    };

    let mut lines: Vec<Line<'static>> = Vec::new();
    for entry in &state.transcript {
        push_entry_lines(&mut lines, entry);
    }

    if lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "Ready. Type a prompt below or press Ctrl+Q to quit.",
            Style::default().fg(Color::DarkGray),
        )));
    }

    let wrapped_count = estimate_wrapped_lines(&lines, inner_width);
    let max_scroll = wrapped_count.saturating_sub(inner_height);
    let scroll_y = if state.auto_scroll {
        max_scroll
    } else {
        max_scroll.saturating_sub(state.scroll_offset.min(max_scroll))
    };

    let scroll_u16 = u16::try_from(scroll_y).unwrap_or(u16::MAX);
    let paragraph = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll_u16, 0));

    if use_borders {
        let mode_label = if state.auto_scroll {
            " Transcript [AUTO] ".to_string()
        } else {
            format!(" Transcript [+{}↑] ", state.scroll_offset)
        };
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .title(mode_label);
        frame.render_widget(paragraph.block(block), area);
    } else {
        frame.render_widget(paragraph, area);
    }
}

fn push_entry_lines(out: &mut Vec<Line<'static>>, entry: &TranscriptEntry) {
    match entry {
        TranscriptEntry::User { text } => {
            out.push(Line::from(vec![
                Span::styled(
                    "you> ",
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(text.clone(), Style::default().fg(Color::White)),
            ]));
        }
        TranscriptEntry::Assistant(stream) => {
            for line in &stream.lines {
                out.push(render_markdown_line(line));
            }
            if let Some(partial) = stream.classify_partial() {
                out.push(render_markdown_line(&partial));
            }
        }
        TranscriptEntry::Diff { file_path, hunks } => {
            out.push(Line::from(Span::styled(
                format!("── diff: {file_path} ──"),
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD),
            )));
            for hunk in hunks {
                push_diff_hunk_lines(out, hunk);
            }
        }
        TranscriptEntry::Error { message } => {
            out.push(Line::from(vec![
                Span::styled(
                    "error> ",
                    Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                ),
                Span::styled(message.clone(), Style::default().fg(Color::LightRed)),
            ]));
        }
        TranscriptEntry::System { message } => {
            out.push(Line::from(Span::styled(
                format!("* {message}"),
                Style::default().fg(Color::DarkGray),
            )));
        }
    }
}

fn push_diff_hunk_lines(out: &mut Vec<Line<'static>>, hunk: &InlineDiffHunk) {
    for line in &hunk.lines {
        let old_col = line
            .old_line
            .map_or_else(|| "    ".to_string(), |n| format!("{n:>4}"));
        let new_col = line
            .new_line
            .map_or_else(|| "    ".to_string(), |n| format!("{n:>4}"));
        match line.kind {
            DiffLineKind::FileHeader => out.push(Line::from(Span::styled(
                line.content.clone(),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ))),
            DiffLineKind::HunkHeader => out.push(Line::from(Span::styled(
                line.content.clone(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ))),
            DiffLineKind::Added => out.push(Line::from(vec![
                Span::styled(
                    format!("{old_col} {new_col} | "),
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled(
                    format!("+{}", line.content),
                    Style::default().fg(Color::Green),
                ),
            ])),
            DiffLineKind::Removed => out.push(Line::from(vec![
                Span::styled(
                    format!("{old_col} {new_col} | "),
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled(
                    format!("-{}", line.content),
                    Style::default().fg(Color::Red),
                ),
            ])),
            DiffLineKind::Context => out.push(Line::from(vec![
                Span::styled(
                    format!("{old_col} {new_col} | "),
                    Style::default().fg(Color::DarkGray),
                ),
                Span::styled(
                    format!(" {}", line.content),
                    Style::default().fg(Color::Gray),
                ),
            ])),
        }
    }
}

fn render_markdown_line(line: &MarkdownLine) -> Line<'static> {
    match &line.kind {
        MarkdownLineKind::Heading { level } => {
            let prefix = "#".repeat(usize::from(*level));
            Line::from(Span::styled(
                format!("{prefix} {}", line.text),
                Style::default()
                    .fg(Color::LightYellow)
                    .add_modifier(Modifier::BOLD),
            ))
        }
        MarkdownLineKind::Bullet { indent } => {
            let mut spans = vec![
                Span::raw(" ".repeat(*indent)),
                Span::styled("• ", Style::default().fg(Color::Cyan)),
            ];
            spans.extend(parse_inline_spans(&line.text, Style::default()));
            Line::from(spans)
        }
        MarkdownLineKind::Quote => Line::from(vec![
            Span::styled("│ ", Style::default().fg(Color::Blue)),
            Span::styled(
                line.text.clone(),
                Style::default()
                    .fg(Color::Gray)
                    .add_modifier(Modifier::ITALIC),
            ),
        ]),
        MarkdownLineKind::CodeFenceStart { .. } | MarkdownLineKind::CodeFenceEnd => Line::from(
            Span::styled(line.text.clone(), Style::default().fg(Color::DarkGray)),
        ),
        MarkdownLineKind::CodeLine { .. } => Line::from(Span::styled(
            format!("  {}", line.text),
            Style::default().fg(Color::Yellow),
        )),
        MarkdownLineKind::DiffHeader => Line::from(Span::styled(
            line.text.clone(),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )),
        MarkdownLineKind::DiffHunkHeader => Line::from(Span::styled(
            line.text.clone(),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )),
        MarkdownLineKind::DiffAdded => Line::from(Span::styled(
            line.text.clone(),
            Style::default().fg(Color::Green),
        )),
        MarkdownLineKind::DiffRemoved => Line::from(Span::styled(
            line.text.clone(),
            Style::default().fg(Color::Red),
        )),
        MarkdownLineKind::DiffContext => Line::from(Span::styled(
            line.text.clone(),
            Style::default().fg(Color::Gray),
        )),
        MarkdownLineKind::Paragraph => Line::from(parse_inline_spans(&line.text, Style::default())),
    }
}

fn parse_inline_spans(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let next_bold = rest.find("**");
        let next_code = rest.find('`');
        let next_marker = match (next_bold, next_code) {
            (Some(b), Some(c)) => Some(b.min(c)),
            (Some(b), None) => Some(b),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        };

        let Some(pos) = next_marker else {
            spans.push(Span::styled(rest.to_string(), base));
            break;
        };

        if pos > 0 {
            spans.push(Span::styled(rest[..pos].to_string(), base));
        }

        if rest[pos..].starts_with("**") {
            let after_open = &rest[pos + 2..];
            if let Some(end) = after_open.find("**") {
                spans.push(Span::styled(
                    after_open[..end].to_string(),
                    base.add_modifier(Modifier::BOLD),
                ));
                rest = &after_open[end + 2..];
                continue;
            }
            spans.push(Span::styled("**".to_string(), base));
            rest = after_open;
        } else {
            let after_open = &rest[pos + 1..];
            if let Some(end) = after_open.find('`') {
                spans.push(Span::styled(
                    after_open[..end].to_string(),
                    base.fg(Color::Yellow),
                ));
                rest = &after_open[end + 1..];
                continue;
            }
            spans.push(Span::styled("`".to_string(), base));
            rest = after_open;
        }
    }
    if spans.is_empty() {
        spans.push(Span::raw(String::new()));
    }
    spans
}

fn render_status_strip(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let mut spans: Vec<Span<'static>> = Vec::new();

    for sub in &state.subagents {
        let (fg, bg) = pill_colors(sub.status);
        spans.push(Span::styled(
            format!(
                " SUB:{} {} {:.0}ms ",
                role_badge_label(sub.role),
                sub.status.badge_label(),
                sub.elapsed_ms
            ),
            Style::default().fg(fg).bg(bg).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
    }

    for pill in &state.tool_pills {
        let (fg, bg) = pill_colors(pill.status);
        let detail = pill.detail.as_deref().map_or_default(|d| format!("({d})"));
        spans.push(Span::styled(
            format!(
                " {} {} {:.0}ms{} ",
                pill.status.badge_label(),
                pill.tool_name,
                pill.elapsed_ms,
                detail
            ),
            Style::default().fg(fg).bg(bg).add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
    }

    if spans.is_empty() {
        spans.push(Span::styled(
            "idle — stream-ahead tool preflight armed",
            Style::default().fg(Color::DarkGray),
        ));
    }

    let line = Line::from(spans);
    let widget = if area.height >= 3 {
        Paragraph::new(line).block(
            Block::default()
                .borders(Borders::ALL)
                .border_type(BorderType::Rounded)
                .title(" Subagents & Tools "),
        )
    } else {
        Paragraph::new(line)
    };
    frame.render_widget(widget, area);
}

fn render_input_bar(frame: &mut Frame<'_>, area: Rect, state: &TuiState) {
    let use_borders = area.height >= 3 && area.width >= 4;
    let prompt_prefix = "> ";
    let prefix_chars = prompt_prefix.chars().count();

    let inner_width = if use_borders {
        area.width.saturating_sub(2) as usize
    } else {
        area.width as usize
    };
    let available_input_cols = inner_width.saturating_sub(prefix_chars).max(1);
    let cursor_chars = state.cursor_char_offset();
    let horiz_offset = cursor_chars.saturating_sub(available_input_cols.saturating_sub(1));

    let visible_input: String = state.input.chars().skip(horiz_offset).collect();
    let line = Line::from(vec![
        Span::styled(
            prompt_prefix,
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(visible_input),
    ]);

    if use_borders {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .title(
                " Prompt [/ commands | Tab: complete | Enter: send | Esc: abort | Ctrl+Q: quit] ",
            );
        frame.render_widget(Paragraph::new(line).block(block), area);
        let cursor_x = area
            .x
            .saturating_add(1)
            .saturating_add(prefix_chars as u16)
            .saturating_add(cursor_chars.saturating_sub(horiz_offset) as u16)
            .min(area.x.saturating_add(area.width.saturating_sub(2)));
        let cursor_y = area.y.saturating_add(1);
        if area.width >= 3 && area.height >= 3 {
            frame.set_cursor_position(Position::new(cursor_x, cursor_y));
        }
    } else {
        frame.render_widget(Paragraph::new(line), area);
        if area.width > prefix_chars as u16 {
            let cursor_x = area
                .x
                .saturating_add(prefix_chars as u16)
                .saturating_add(cursor_chars.saturating_sub(horiz_offset) as u16)
                .min(area.x.saturating_add(area.width.saturating_sub(1)));
            frame.set_cursor_position(Position::new(cursor_x, area.y));
        }
    }
}

fn render_slash_suggestions(
    frame: &mut Frame<'_>,
    screen_area: Rect,
    input_area: Rect,
    state: &TuiState,
) {
    let suggestions = state.slash_suggestions();
    if suggestions.is_empty() || screen_area.width < 24 || input_area.y < 4 {
        return;
    }

    let max_visible = suggestions
        .len()
        .min(8)
        .min(input_area.y.saturating_sub(2) as usize);
    if max_visible == 0 {
        return;
    }

    let selected = state.slash_selected_index().min(suggestions.len() - 1);
    let window_start = selected
        .saturating_sub(max_visible.saturating_sub(1))
        .min(suggestions.len().saturating_sub(max_visible));
    let visible = &suggestions[window_start..window_start + max_visible];

    let popup_h = (max_visible as u16).saturating_add(2);
    let popup_w = screen_area.width.saturating_sub(2).min(96);
    let popup_y = input_area.y.saturating_sub(popup_h);
    let popup_area = Rect::new(screen_area.x.saturating_add(1), popup_y, popup_w, popup_h);

    let lines: Vec<Line<'_>> = visible
        .iter()
        .enumerate()
        .map(|(offset, spec)| {
            let is_selected = window_start + offset == selected;
            let row_style = if is_selected {
                Style::default()
                    .bg(Color::DarkGray)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            let prefix = if is_selected { "▸ " } else { "  " };
            let cmd_style = Style::default()
                .fg(if is_selected {
                    Color::LightCyan
                } else {
                    Color::Cyan
                })
                .add_modifier(Modifier::BOLD);
            Line::from(vec![
                Span::styled(prefix, cmd_style),
                Span::styled(format!("{:<26} ", spec.usage), cmd_style),
                Span::styled(spec.summary, Style::default().fg(Color::Gray)),
            ])
            .style(row_style)
        })
        .collect();

    let title = format!(
        " Slash Commands ({}/{} | ↑↓ select | Tab complete | Enter run) ",
        selected + 1,
        suggestions.len()
    );
    let popup = Paragraph::new(lines).block(
        Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Rounded)
            .border_style(Style::default().fg(Color::Cyan))
            .title(title),
    );
    frame.render_widget(Clear, popup_area);
    frame.render_widget(popup, popup_area);
}

fn estimate_wrapped_lines(lines: &[Line<'_>], width: usize) -> usize {
    let w = width.max(1);
    lines
        .iter()
        .map(|line| {
            let chars: usize = line.spans.iter().map(|s| s.content.chars().count()).sum();
            chars.max(1).div_ceil(w)
        })
        .sum()
}

const fn role_color(role: ModelRole) -> Color {
    match role {
        ModelRole::Explorer => Color::Green,
        ModelRole::Fast => Color::LightBlue,
        ModelRole::Coder => Color::Cyan,
        ModelRole::Advisor => Color::Magenta,
        ModelRole::Router => Color::Yellow,
        ModelRole::Compactor => Color::Gray,
    }
}

const fn pill_colors(status: ToolPillStatus) -> (Color, Color) {
    match status {
        ToolPillStatus::Preflight => (Color::Black, Color::Yellow),
        ToolPillStatus::Running => (Color::Black, Color::Cyan),
        ToolPillStatus::Done => (Color::Black, Color::Green),
        ToolPillStatus::Error => (Color::White, Color::Red),
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use omp_core::protocol::AgentEvent;
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::*;

    fn buffer_text(backend: &TestBackend) -> String {
        let buf = backend.buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    fn build_sample_state_with_diff() -> TuiState {
        let mut state = TuiState::new();
        let t0 = Instant::now();
        state.set_model_role(ModelRole::Advisor);
        state.push_user_message("Patch the cache key");
        state.apply_agent_event_at(
            &AgentEvent::TurnStarted {
                turn_index: 2,
                model: "claude-opus-4-6".to_string(),
            },
            t0,
        );
        state.apply_agent_event_at(
            &AgentEvent::TextDelta {
                text: "## Analysis\nUpdated prefix handling.\n".to_string(),
            },
            t0 + Duration::from_millis(60),
        );
        state.push_unified_diff(
            "crates/omp-llm/src/cache.rs",
            "@@ -4,3 +4,3 @@\n fn key() {\n-    old_key();\n+    stable_key();\n }\n",
        );
        state.apply_agent_event_at(
            &AgentEvent::ToolPreflightStarted {
                call_id: "call_1".to_string(),
                tool_name: "hash_edit".to_string(),
            },
            t0 + Duration::from_millis(70),
        );
        state.apply_agent_event_at(
            &AgentEvent::ToolCompleted {
                call_id: "call_1".to_string(),
                tool_name: "hash_edit".to_string(),
                elapsed_ms: 14.0,
                is_error: false,
            },
            t0 + Duration::from_millis(85),
        );
        state.apply_agent_event_at(
            &AgentEvent::TurnMetrics {
                input_tokens: 10_000,
                cached_tokens: 9_450,
                output_tokens: 320,
                kv_cache_hit_pct: 94.5,
            },
            t0 + Duration::from_millis(90),
        );
        state
    }

    #[test]
    fn test_backend_renders_telemetry_pills_and_colored_inline_diff_without_panic() {
        let state = build_sample_state_with_diff();
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).expect("create test terminal");
        let mut renderer = TuiRenderer::new();

        assert!(
            renderer
                .render_if_dirty(&mut terminal, &state)
                .expect("first render")
        );
        // Second call with unchanged generation & size must be a zero-work differential skip.
        assert!(
            !renderer
                .render_if_dirty(&mut terminal, &state)
                .expect("clean skip")
        );

        let screen_text = buffer_text(terminal.backend());
        assert!(
            screen_text.contains("[ADVISOR]"),
            "missing role badge:\n{screen_text}"
        );
        assert!(
            screen_text.contains("KV 94.5%"),
            "missing KV hit %:\n{screen_text}"
        );
        assert!(
            screen_text.contains("Ahead +14ms"),
            "missing stream-ahead telemetry:\n{screen_text}"
        );
        assert!(
            screen_text.contains("DONE hash_edit 14ms"),
            "missing tool pill:\n{screen_text}"
        );
        assert!(
            screen_text.contains("-    old_key();"),
            "missing removed diff line:\n{screen_text}"
        );
        assert!(
            screen_text.contains("+    stable_key();"),
            "missing added diff line:\n{screen_text}"
        );

        let buf = terminal.backend().buffer();
        let mut saw_red_minus = false;
        let mut saw_green_plus = false;
        for y in 0..buf.area.height {
            let mut row = String::new();
            for x in 0..buf.area.width {
                row.push_str(buf[(x, y)].symbol());
            }
            if let Some(col) = row.find("-    old_key();") {
                saw_red_minus = buf[(col as u16, y)].fg == Color::Red;
            }
            if let Some(col) = row.find("+    stable_key();") {
                saw_green_plus = buf[(col as u16, y)].fg == Color::Green;
            }
        }
        assert!(saw_red_minus, "expected red style on removed diff line");
        assert!(saw_green_plus, "expected green style on added diff line");
    }

    #[test]
    fn test_backend_handles_tiny_dimensions_without_panic() {
        let state = build_sample_state_with_diff();
        let mut renderer = TuiRenderer::new();
        for (w, h) in [(0, 0), (1, 1), (8, 3), (20, 6)] {
            let mut tiny = Terminal::new(TestBackend::new(w, h)).expect("tiny terminal");
            renderer.invalidate();
            assert!(renderer.render_if_dirty(&mut tiny, &state).is_ok());
        }
    }

    #[test]
    fn synchronized_renderer_wraps_differential_frames_with_dec_2026_escapes() {
        let mut state = TuiState::new();
        let mut sync_terminal =
            SyncTerminal::with_fixed_size(Vec::<u8>::new(), 80, 24).expect("sync terminal");
        let mut renderer = TuiRenderer::new();

        let first_bytes = renderer
            .render_synchronized(&mut sync_terminal, &state)
            .expect("initial synchronized render")
            .expect("dirty frame should emit bytes");
        assert!(first_bytes > 0);

        let frame1 = sync_terminal
            .writer()
            .inspect_sink(Clone::clone)
            .expect("inspect sink");
        assert!(frame1.starts_with(SYNC_UPDATE_START));
        assert!(frame1.ends_with(SYNC_UPDATE_END));

        // Unchanged state must emit 0 bytes.
        assert!(
            renderer
                .render_synchronized(&mut sync_terminal, &state)
                .expect("clean skip")
                .is_none()
        );
        let unchanged_len = sync_terminal
            .writer()
            .inspect_sink(Vec::len)
            .expect("inspect len");
        assert_eq!(unchanged_len, frame1.len());

        // Single token update emits only differential bytes wrapped cleanly in 2026h/2026l.
        let prev_len = unchanged_len;
        state.apply_agent_event(&AgentEvent::TextDelta {
            text: "hello".to_string(),
        });
        let delta_bytes = renderer
            .render_synchronized(&mut sync_terminal, &state)
            .expect("delta render")
            .expect("delta frame should emit bytes");
        assert!(delta_bytes < first_bytes);
        let all_bytes = sync_terminal
            .writer()
            .inspect_sink(Clone::clone)
            .expect("inspect sink");
        let frame2 = &all_bytes[prev_len..];
        assert!(frame2.starts_with(SYNC_UPDATE_START));
        assert!(frame2.ends_with(SYNC_UPDATE_END));
    }

    #[test]
    fn osc9_bell_notification_strips_control_bytes() {
        let bytes = format_osc9_bell_notification("done\x1b[31m\nnow");
        assert!(bytes.starts_with(b"\x1b]9;"));
        assert!(bytes.ends_with(b"\x07"));
        let inner = &bytes[4..bytes.len() - 1];
        assert!(!inner.contains(&b'\x1b'));
        assert!(!inner.contains(&b'\n'));
        assert_eq!(inner, b"done[31mnow");
    }

    #[test]
    fn slash_command_popup_renders_matching_commands_when_typing_slash() {
        let mut state = TuiState::new();
        for ch in "/m".chars() {
            state.handle_key_event(crossterm::event::KeyEvent::new(
                crossterm::event::KeyCode::Char(ch),
                crossterm::event::KeyModifiers::NONE,
            ));
        }
        let backend = TestBackend::new(100, 24);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        let mut renderer = TuiRenderer::new();
        assert!(
            renderer
                .render_if_dirty(&mut terminal, &state)
                .expect("render")
        );

        let screen = buffer_text(terminal.backend());
        assert!(
            screen.contains("Slash Commands"),
            "missing popup title:\n{screen}"
        );
        assert!(
            screen.contains("/model [name]"),
            "missing /model item:\n{screen}"
        );
        assert!(
            screen.contains("/memory <query>"),
            "missing /memory item:\n{screen}"
        );
    }
}
