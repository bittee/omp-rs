use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, TryRecvError, TrySendError};
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event as CrosstermEvent, KeyEvent, MouseEvent,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use omp_core::protocol::{AgentEvent, UiCommand};
use ratatui::Terminal;
use ratatui::backend::Backend;

use crate::renderer::{SyncTerminal, TuiRenderer, format_osc9_bell_notification};
use crate::state::TuiState;

/// Terminal or synthetic input events consumed by [`TuiRuntime`].
#[derive(Debug, Clone, Copy)]
pub enum UiInputEvent {
    Key(KeyEvent),
    Mouse(MouseEvent),
    Resize(u16, u16),
}

/// Non-blocking input source feeding the dedicated UI thread.
pub trait InputSource: Send + 'static {
    /// Polls for an input event waiting at most `timeout`.
    fn poll_event(&mut self, timeout: Duration) -> io::Result<Option<UiInputEvent>>;
}

/// Live terminal input source backed by [`crossterm::event`].
#[derive(Debug, Default)]
pub struct CrosstermInputSource;

impl InputSource for CrosstermInputSource {
    fn poll_event(&mut self, timeout: Duration) -> io::Result<Option<UiInputEvent>> {
        if !event::poll(timeout)? {
            return Ok(None);
        }
        match event::read()? {
            CrosstermEvent::Key(k) => Ok(Some(UiInputEvent::Key(k))),
            CrosstermEvent::Mouse(m) => Ok(Some(UiInputEvent::Mouse(m))),
            CrosstermEvent::Resize(w, h) => Ok(Some(UiInputEvent::Resize(w, h))),
            _ => Ok(None),
        }
    }
}

/// Lock-free channel input source useful for headless integration and stress tests.
#[derive(Debug, Clone)]
pub struct ChannelInputSource {
    rx: Receiver<UiInputEvent>,
}

impl ChannelInputSource {
    /// Wraps a `crossbeam_channel::Receiver<UiInputEvent>`.
    pub const fn new(rx: Receiver<UiInputEvent>) -> Self {
        Self { rx }
    }
}

impl InputSource for ChannelInputSource {
    fn poll_event(&mut self, timeout: Duration) -> io::Result<Option<UiInputEvent>> {
        let res = if timeout.is_zero() {
            self.rx.try_recv().map(Some).or_else(|e| match e {
                TryRecvError::Empty => Ok(None),
                TryRecvError::Disconnected => Err(TryRecvError::Disconnected),
            })
        } else {
            match self.rx.recv_timeout(timeout) {
                Ok(ev) => Ok(Some(ev)),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => Ok(None),
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    Err(TryRecvError::Disconnected)
                }
            }
        };

        match res {
            Ok(ev) => Ok(ev),
            Err(_) => Ok(None),
        }
    }
}

/// Tuning parameters for the decoupled 60fps UI runtime loop.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeConfig {
    pub target_fps: u32,
    pub max_events_per_frame: usize,
    pub max_input_per_frame: usize,
    pub event_drain_budget: Duration,
    pub exit_on_disconnect: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            target_fps: 60,
            max_events_per_frame: 1024,
            max_input_per_frame: 128,
            event_drain_budget: Duration::from_millis(4),
            exit_on_disconnect: false,
        }
    }
}

impl RuntimeConfig {
    /// Returns the frame pacing interval derived from [`Self::target_fps`].
    pub fn frame_interval(&self) -> Duration {
        let fps = u64::from(self.target_fps.max(1));
        Duration::from_nanos(1_000_000_000 / fps)
    }
}

/// Summary telemetry produced when [`TuiRuntime`] exits.
#[derive(Debug, Clone, Default)]
pub struct RuntimeStats {
    pub frames_rendered: u64,
    pub agent_events_processed: u64,
    pub input_events_processed: u64,
    pub commands_sent: u64,
    pub dropped_commands: u64,
    pub last_generation: u64,
    pub transcript_len: usize,
    pub total_output_tokens: u64,
}

/// Handle to a background dedicated UI thread started via [`TuiRuntime`].
pub struct RuntimeHandle {
    stop_flag: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<io::Result<RuntimeStats>>>,
}

impl RuntimeHandle {
    /// Signals the background UI thread to stop cleanly on its next frame tick.
    pub fn request_stop(&self) {
        self.stop_flag.store(true, Ordering::Release);
    }

    /// Signals stop if needed and joins the dedicated UI thread, returning [`RuntimeStats`].
    pub fn stop_and_join(mut self) -> io::Result<RuntimeStats> {
        self.stop_flag.store(true, Ordering::Release);
        match self.join_handle.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| io::Error::other("omp-tui runtime thread panicked"))?,
            None => Ok(RuntimeStats::default()),
        }
    }

    /// Waits for the UI thread to exit naturally (e.g. via [`UiCommand::Quit`]) and returns stats.
    pub fn join(mut self) -> io::Result<RuntimeStats> {
        match self.join_handle.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| io::Error::other("omp-tui runtime thread panicked"))?,
            None => Ok(RuntimeStats::default()),
        }
    }
}

impl Drop for RuntimeHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Decoupled 60fps UI runtime executing on a dedicated OS thread over `crossbeam_channel`.
pub struct TuiRuntime;

impl TuiRuntime {
    /// Spawns a dedicated non-blocking UI thread rendering onto a new [`SyncTerminal`].
    pub fn spawn_synchronized<W, I>(
        writer: W,
        input: I,
        event_rx: Receiver<AgentEvent>,
        cmd_tx: Sender<UiCommand>,
        config: RuntimeConfig,
    ) -> io::Result<RuntimeHandle>
    where
        W: Write + Send + 'static,
        I: InputSource,
    {
        let sync_terminal = SyncTerminal::new(writer)?;
        Self::spawn_synchronized_terminal(sync_terminal, input, event_rx, cmd_tx, config)
    }

    /// Spawns a dedicated non-blocking UI thread rendering onto an existing [`SyncTerminal`].
    pub fn spawn_synchronized_terminal<W, I>(
        mut sync_terminal: SyncTerminal<W>,
        mut input: I,
        event_rx: Receiver<AgentEvent>,
        cmd_tx: Sender<UiCommand>,
        config: RuntimeConfig,
    ) -> io::Result<RuntimeHandle>
    where
        W: Write + Send + 'static,
        I: InputSource,
    {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop_flag);
        let join_handle = thread::Builder::new()
            .name("omp-tui-sync".to_string())
            .spawn(move || {
                let mut ui_state = TuiState::new();
                let mut renderer = TuiRenderer::new();
                run_loop_with(
                    &mut input,
                    &event_rx,
                    &cmd_tx,
                    &mut ui_state,
                    config,
                    &thread_stop,
                    |s| {
                        let drawn = renderer
                            .render_synchronized(&mut sync_terminal, s)?
                            .is_some();
                        if let Some(msg) = s.take_desktop_notification() {
                            let osc = format_osc9_bell_notification(&msg);
                            let _ = sync_terminal.writer().write_control_bytes(&osc);
                        }
                        Ok(drawn)
                    },
                )
            })?;

        Ok(RuntimeHandle {
            stop_flag,
            join_handle: Some(join_handle),
        })
    }

    /// Spawns a dedicated non-blocking UI thread rendering onto any [`ratatui`] [`Backend`].
    pub fn spawn_with_terminal<B, I>(
        mut terminal: Terminal<B>,
        mut input: I,
        event_rx: Receiver<AgentEvent>,
        cmd_tx: Sender<UiCommand>,
        config: RuntimeConfig,
    ) -> io::Result<RuntimeHandle>
    where
        B: Backend + Send + 'static,
        B::Error: std::fmt::Display,
        I: InputSource,
    {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop_flag);
        let join_handle = thread::Builder::new()
            .name("omp-tui-loop".to_string())
            .spawn(move || {
                let mut ui_state = TuiState::new();
                let mut renderer = TuiRenderer::new();
                run_loop_with(
                    &mut input,
                    &event_rx,
                    &cmd_tx,
                    &mut ui_state,
                    config,
                    &thread_stop,
                    |s| renderer.render_if_dirty(&mut terminal, s),
                )
            })?;

        Ok(RuntimeHandle {
            stop_flag,
            join_handle: Some(join_handle),
        })
    }
}

/// Runs the synchronized 60fps interactive terminal UI on stdout with panic-safe cleanup.
pub fn run_terminal_tui(
    event_rx: &Receiver<AgentEvent>,
    cmd_tx: &Sender<UiCommand>,
    config: RuntimeConfig,
) -> Result<RuntimeStats> {
    let _guard = TerminalModeGuard::enter()?;
    let mut sync_terminal = SyncTerminal::new(io::stdout())?;
    sync_terminal.clear()?;

    let mut input = CrosstermInputSource;
    let mut ui_state = TuiState::new();
    let mut renderer = TuiRenderer::new();
    let stop_flag = AtomicBool::new(false);

    let outcome = run_loop_with(
        &mut input,
        event_rx,
        cmd_tx,
        &mut ui_state,
        config,
        &stop_flag,
        |s| {
            let drawn = renderer
                .render_synchronized(&mut sync_terminal, s)?
                .is_some();
            if let Some(msg) = s.take_desktop_notification() {
                let osc = format_osc9_bell_notification(&msg);
                let _ = sync_terminal.writer().write_control_bytes(&osc);
            }
            Ok(drawn)
        },
    )?;
    Ok(outcome)
}

/// Runs a headless 60fps loop against any [`Backend`] until stopped or disconnected.
pub fn run_headless_loop<B, I>(
    terminal: &mut Terminal<B>,
    input: &mut I,
    event_rx: &Receiver<AgentEvent>,
    cmd_tx: &Sender<UiCommand>,
    ui_state: &mut TuiState,
    config: RuntimeConfig,
    stop_flag: &AtomicBool,
) -> io::Result<RuntimeStats>
where
    B: Backend,
    B::Error: std::fmt::Display,
    I: InputSource,
{
    let mut renderer = TuiRenderer::new();
    run_loop_with(input, event_rx, cmd_tx, ui_state, config, stop_flag, |s| {
        renderer.render_if_dirty(terminal, s)
    })
}

fn run_loop_with<I, F>(
    input: &mut I,
    event_rx: &Receiver<AgentEvent>,
    cmd_tx: &Sender<UiCommand>,
    ui_state: &mut TuiState,
    config: RuntimeConfig,
    stop_flag: &AtomicBool,
    mut draw_fn: F,
) -> io::Result<RuntimeStats>
where
    I: InputSource,
    F: FnMut(&mut TuiState) -> io::Result<bool>,
{
    let frame_interval = config.frame_interval();
    let mut last_draw = Instant::now()
        .checked_sub(frame_interval)
        .unwrap_or_else(Instant::now);
    let mut metrics = RuntimeStats::default();
    let mut disconnected = false;

    // Initial frame draw.
    if draw_fn(ui_state)? {
        metrics.frames_rendered += 1;
        last_draw = Instant::now();
    }

    while !stop_flag.load(Ordering::Acquire) && !ui_state.should_quit {
        let now = Instant::now();
        let since_draw = now.saturating_duration_since(last_draw);

        // 1. Wait briefly for input only when no agent events are queued; otherwise don't block.
        if event_rx.is_empty() {
            let wait_timeout = frame_interval
                .saturating_sub(since_draw)
                .min(Duration::from_millis(4));
            if let Some(first_input) = input.poll_event(wait_timeout)? {
                dispatch_input(first_input, ui_state, cmd_tx, &mut metrics);
                drain_pending_input(
                    input,
                    ui_state,
                    cmd_tx,
                    &mut metrics,
                    config.max_input_per_frame,
                )?;
            }
        }

        if stop_flag.load(Ordering::Acquire) || ui_state.should_quit {
            break;
        }

        // 2. Drain bounded agent event burst so 200+ tok/s streams never starve input or tools.
        let drain_start = Instant::now();
        for _ in 0..config.max_events_per_frame {
            match event_rx.try_recv() {
                Ok(ev) => {
                    ui_state.apply_agent_event(&ev);
                    metrics.agent_events_processed += 1;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
            if drain_start.elapsed() >= config.event_drain_budget {
                break;
            }
        }

        // 3. Always drain pending keystrokes/mouse after each bounded event slice.
        drain_pending_input(
            input,
            ui_state,
            cmd_tx,
            &mut metrics,
            config.max_input_per_frame,
        )?;
        if stop_flag.load(Ordering::Acquire) || ui_state.should_quit {
            break;
        }

        // 4. Advance live tool/subagent timers and render at most once per 60fps frame window.
        let tick_now = Instant::now();
        ui_state.tick(tick_now);

        if tick_now.saturating_duration_since(last_draw) >= frame_interval && draw_fn(ui_state)? {
            metrics.frames_rendered += 1;
            last_draw = tick_now;
        }

        if disconnected && config.exit_on_disconnect && event_rx.is_empty() {
            // Flush final differential frame before exiting headless/disconnect mode.
            if draw_fn(ui_state)? {
                metrics.frames_rendered += 1;
            }
            break;
        }
    }

    metrics.last_generation = ui_state.generation();
    metrics.transcript_len = ui_state.transcript.len();
    metrics.total_output_tokens = ui_state.telemetry.total_output_tokens;
    Ok(metrics)
}

fn drain_pending_input<I: InputSource>(
    input: &mut I,
    ui_state: &mut TuiState,
    cmd_tx: &Sender<UiCommand>,
    metrics: &mut RuntimeStats,
    limit: usize,
) -> io::Result<()> {
    for _ in 0..limit {
        match input.poll_event(Duration::ZERO)? {
            Some(ev) => dispatch_input(ev, ui_state, cmd_tx, metrics),
            None => break,
        }
    }
    Ok(())
}

fn dispatch_input(
    ev: UiInputEvent,
    ui_state: &mut TuiState,
    cmd_tx: &Sender<UiCommand>,
    metrics: &mut RuntimeStats,
) {
    metrics.input_events_processed += 1;
    match ev {
        UiInputEvent::Key(key) => {
            if let Some(cmd) = ui_state.handle_key_event(key) {
                match cmd_tx.try_send(cmd) {
                    Ok(()) => metrics.commands_sent += 1,
                    Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                        metrics.dropped_commands += 1;
                    }
                }
            }
        }
        UiInputEvent::Mouse(mouse) => ui_state.handle_mouse_event(mouse),
        UiInputEvent::Resize(_, _) => {
            // Size changes are detected automatically by `TuiRenderer::render_if_dirty`.
        }
    }
}

struct TerminalModeGuard;

impl TerminalModeGuard {
    fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(stdout, EnterAlternateScreen, EnableMouseCapture) {
            let _ = disable_raw_mode();
            return Err(err);
        }
        Ok(Self)
    }
}

impl Drop for TerminalModeGuard {
    fn drop(&mut self) {
        let mut stdout = io::stdout();
        let _ = execute!(
            stdout,
            LeaveAlternateScreen,
            DisableMouseCapture,
            crossterm::cursor::Show
        );
        let _ = disable_raw_mode();
    }
}

#[cfg(test)]
mod tests {
    use crossbeam_channel::unbounded;
    use crossterm::event::{KeyCode, KeyModifiers};
    use ratatui::backend::TestBackend;

    use super::*;

    fn send_text_burst(event_tx: &Sender<AgentEvent>, start: usize, end: usize) {
        for i in start..end {
            event_tx
                .send(AgentEvent::TextDelta {
                    text: if i % 20 == 19 {
                        "tok\n".to_string()
                    } else {
                        "tok ".to_string()
                    },
                })
                .expect("send delta");
        }
    }

    #[test]
    fn high_throughput_burst_never_blocks_or_drops_interleaved_keystrokes() {
        let (event_tx, event_rx) = unbounded::<AgentEvent>();
        let (cmd_tx, cmd_rx) = unbounded::<UiCommand>();
        let (input_tx, input_rx) = unbounded::<UiInputEvent>();

        let backend = TestBackend::new(100, 24);
        let terminal = Terminal::new(backend).expect("test terminal");
        let config = RuntimeConfig {
            target_fps: 60,
            exit_on_disconnect: true,
            ..RuntimeConfig::default()
        };

        let handle = TuiRuntime::spawn_with_terminal(
            terminal,
            ChannelInputSource::new(input_rx),
            event_rx,
            cmd_tx,
            config,
        )
        .expect("spawn UI runtime");

        // Stream a 2,400-token burst (>10x faster than 200 tok/s) alongside interleaved keystrokes.
        let burst_start = Instant::now();
        event_tx
            .send(AgentEvent::TurnStarted {
                turn_index: 1,
                model: "gpt-5.2-codex".to_string(),
            })
            .expect("send turn start");

        send_text_burst(&event_tx, 0, 300);
        for ch in "hello".chars() {
            input_tx
                .send(UiInputEvent::Key(KeyEvent::new(
                    KeyCode::Char(ch),
                    KeyModifiers::NONE,
                )))
                .expect("send key");
        }
        input_tx
            .send(UiInputEvent::Key(KeyEvent::new(
                KeyCode::Enter,
                KeyModifiers::NONE,
            )))
            .expect("send enter");

        send_text_burst(&event_tx, 300, 900);
        input_tx
            .send(UiInputEvent::Key(KeyEvent::new(
                KeyCode::Esc,
                KeyModifiers::NONE,
            )))
            .expect("send esc");
        send_text_burst(&event_tx, 900, 1_200);

        // Mid-burst keystrokes must arrive intact while the turn is still streaming.
        let cmd1 = cmd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("receive submit prompt");
        let cmd2 = cmd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("receive abort stream");
        assert!(matches!(cmd1, UiCommand::SubmitPrompt { text } if text == "hello"));
        assert!(matches!(cmd2, UiCommand::AbortStream));

        send_text_burst(&event_tx, 1_200, 2_400);

        event_tx
            .send(AgentEvent::TurnMetrics {
                input_tokens: 4_000,
                cached_tokens: 3_800,
                output_tokens: 2_400,
                kv_cache_hit_pct: 95.0,
            })
            .expect("send metrics");
        event_tx
            .send(AgentEvent::TurnFinished {
                stop_reason: "end_turn".to_string(),
            })
            .expect("send finished");

        // Sender side + burst roundtrip must complete promptly without backpressure stalls.
        assert!(
            burst_start.elapsed() < Duration::from_secs(1),
            "channel send stalled during burst: {:?}",
            burst_start.elapsed()
        );

        // Closing event_tx lets the runtime flush and exit cleanly when exit_on_disconnect = true.
        drop(event_tx);
        let outcome = handle.join().expect("join runtime");
        assert_eq!(outcome.agent_events_processed, 2_403);
        assert_eq!(outcome.commands_sent, 2);
        assert_eq!(outcome.dropped_commands, 0);
        assert_eq!(outcome.total_output_tokens, 2_400);
        assert!(outcome.frames_rendered >= 1);
    }

    #[test]
    fn synchronized_channel_runtime_exits_cleanly_on_quit_key() {
        let (event_tx, event_rx) = unbounded::<AgentEvent>();
        let (cmd_tx, cmd_rx) = unbounded::<UiCommand>();
        let (input_tx, input_rx) = unbounded::<UiInputEvent>();

        let sync_terminal =
            SyncTerminal::with_fixed_size(Vec::<u8>::new(), 80, 24).expect("sync terminal");
        let sink_writer = sync_terminal.writer().clone();

        let handle = TuiRuntime::spawn_synchronized_terminal(
            sync_terminal,
            ChannelInputSource::new(input_rx),
            event_rx,
            cmd_tx,
            RuntimeConfig::default(),
        )
        .expect("spawn synchronized runtime");

        event_tx
            .send(AgentEvent::TextDelta {
                text: "streaming...".to_string(),
            })
            .expect("send delta");
        input_tx
            .send(UiInputEvent::Key(KeyEvent::new(
                KeyCode::Char('q'),
                KeyModifiers::CONTROL,
            )))
            .expect("send ctrl-q");

        let cmd = cmd_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("receive quit");
        assert!(matches!(cmd, UiCommand::Quit));

        let outcome = handle.join().expect("join synchronized runtime");
        assert_eq!(outcome.commands_sent, 1);
        let bytes = sink_writer.inspect_sink(Clone::clone).expect("read sink");
        assert!(bytes.starts_with(crate::renderer::SYNC_UPDATE_START));
        assert!(bytes.ends_with(crate::renderer::SYNC_UPDATE_END));
    }
}
