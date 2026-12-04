//! Opt-in synthetic plugin backend for out-of-process acceptance tests and
//! `mujica --self-check`.
//!
//! Only activated when BOTH `MUJICA_ALLOW_TEST_PLUGIN=1` is set in the helper's
//! environment AND the plugin path has extension `.mujica-test`. Production
//! `VstClient::load` never sets that env var, so normal sessions cannot trigger
//! this backend.

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use mujica_audio::Instrument;
use mujica_audio::render::{RenderOptions, render_with_instrument};
use mujica_audio::synth::Synth;
use mujica_core::song::Timeline;
use mujica_plugin::protocol::{ALLOW_TEST_PLUGIN_ENV, TEST_PLUGIN_EXTENSION};

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct TestSpec {
    /// Display name returned in `HelperEvent::Ready`. Defaults to the file stem.
    name: Option<String>,
    /// Initial output gain (clamped to `0.0..=2.0`, default `1.0`).
    default_gain: Option<f32>,
    /// Artificial sleep during load, for testing async non-blocking UI loads.
    delay_load_ms: Option<u64>,
    /// If set, fail plugin load with this error message.
    fail_load: Option<String>,
    /// Emit raw non-newline bytes to process stdout during load and render to
    /// verify `protocol_out` isolates stdout chatter from JSON IPC.
    stdout_noise: Option<bool>,
    /// Automatically dismiss an opened headless editor after this many ms so
    /// unprompted `HelperEvent::EditorClosed` can be tested on all platforms.
    close_editor_after_ms: Option<u64>,
    /// If set, fail `OpenEditor` with this error message.
    fail_open_editor: Option<String>,
    /// Exit abruptly with status 42 when `SaveState` is requested (simulates a
    /// plugin crash without triggering OS crash-report dialogs).
    crash_on_save: Option<bool>,
    /// Exit abruptly with status 42 when `Render` is requested.
    crash_on_render: Option<bool>,
}

/// True only when both the opt-in env flag and the `.mujica-test` extension match.
pub(crate) fn is_enabled(plugin: &Path) -> bool {
    let env_ok = std::env::var_os(ALLOW_TEST_PLUGIN_ENV).is_some_and(|v| v == "1");
    let ext_ok = plugin
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(TEST_PLUGIN_EXTENSION));
    env_ok && ext_ok
}

pub(crate) struct TestEditorWindow {
    close_at: Option<Instant>,
}

impl TestEditorWindow {
    pub(crate) fn closed_by_user(&self) -> bool {
        self.close_at.is_some_and(|at| Instant::now() >= at)
    }
}

pub(crate) struct TestPlugin {
    pub(crate) name: String,
    pub(crate) state_restored: bool,
    sample_rate: u32,
    spec: TestSpec,
    state_bytes: Mutex<Vec<u8>>,
    gain_bits: Arc<AtomicU32>,
}

impl TestPlugin {
    pub(crate) fn load_with_state(
        plugin: &Path,
        sample_rate: u32,
        initial_state: Option<&[u8]>,
    ) -> Result<Self> {
        let raw = std::fs::read_to_string(plugin)
            .with_context(|| format!("could not read test plugin fixture {}", plugin.display()))?;
        let trimmed = raw.trim();
        let spec: TestSpec = if trimmed.is_empty() {
            TestSpec::default()
        } else {
            serde_json::from_str(trimmed)
                .with_context(|| format!("invalid JSON in test plugin {}", plugin.display()))?
        };

        if spec.stdout_noise == Some(true) {
            emit_stdout_noise("load");
        }
        if let Some(ms) = spec.delay_load_ms {
            std::thread::sleep(Duration::from_millis(ms));
        }
        if let Some(msg) = &spec.fail_load {
            bail!("{msg}");
        }

        let default_gain = spec.default_gain.unwrap_or(1.0).clamp(0.0, 2.0);
        let name = spec.name.clone().unwrap_or_else(|| {
            plugin
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Test Plugin")
                .to_string()
        });

        let (gain, bytes, state_restored) = match initial_state {
            Some(bytes) if !bytes.is_empty() => {
                let parsed = parse_gain(bytes, default_gain)?;
                (parsed, bytes.to_vec(), true)
            }
            _ => (default_gain, encode_gain(default_gain), false),
        };

        Ok(Self {
            name,
            state_restored,
            sample_rate,
            spec,
            state_bytes: Mutex::new(bytes),
            gain_bits: Arc::new(AtomicU32::new(gain.to_bits())),
        })
    }

    pub(crate) fn instrument(&self) -> Box<dyn Instrument> {
        Box::new(TestInstrument::new(
            self.name.clone(),
            self.sample_rate as f32,
            self.gain_bits.clone(),
        ))
    }

    pub(crate) fn open_editor(&self) -> Result<TestEditorWindow> {
        if let Some(msg) = &self.spec.fail_open_editor {
            bail!("{msg}");
        }
        let close_at = self
            .spec
            .close_editor_after_ms
            .map(|ms| Instant::now() + Duration::from_millis(ms));
        Ok(TestEditorWindow { close_at })
    }

    /// Snapshot state for `HelperRequest::SaveState` (honors `crash_on_save`).
    pub(crate) fn state(&self) -> Result<Vec<u8>> {
        if self.spec.crash_on_save == Some(true) {
            eprintln!("helper: test plugin simulated crash on SaveState");
            std::process::exit(42);
        }
        Ok(self.current_state())
    }

    /// Read the current state bytes without triggering `crash_on_save`.
    fn current_state(&self) -> Vec<u8> {
        self.state_bytes
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
    }

    pub(crate) fn load_state(&self, bytes: &[u8]) -> Result<()> {
        let default_gain = self.spec.default_gain.unwrap_or(1.0).clamp(0.0, 2.0);
        let gain = parse_gain(bytes, default_gain)?;
        self.gain_bits.store(gain.to_bits(), Ordering::Relaxed);
        let mut guard = self.state_bytes.lock().unwrap_or_else(|e| e.into_inner());
        *guard = bytes.to_vec();
        Ok(())
    }

    pub(crate) fn render_to_wav(
        &self,
        timeline: &Timeline,
        output: &str,
        sample_rate: u32,
        tail_secs: f64,
        controls: &[(u8, u8, u8)],
    ) -> Result<(String, f64, f32)> {
        if self.spec.stdout_noise == Some(true) {
            emit_stdout_noise("render");
        }
        if self.spec.crash_on_render == Some(true) {
            eprintln!("helper: test plugin simulated crash on Render");
            std::process::exit(42);
        }
        let default_gain = self.spec.default_gain.unwrap_or(1.0).clamp(0.0, 2.0);
        let state = self.current_state();
        let gain = parse_gain(&state, default_gain)?;
        let gain_bits = Arc::new(AtomicU32::new(gain.to_bits()));
        let mut instrument = TestInstrument::new(self.name.clone(), sample_rate as f32, gain_bits);
        for &(channel, controller, value) in controls {
            instrument.control_change(channel, controller, value);
        }
        let stats = render_with_instrument(
            timeline,
            &mut instrument,
            output,
            &RenderOptions {
                sample_rate,
                tail_secs,
                gain: 0.9,
            },
        )?;
        Ok((stats.path, stats.duration, stats.peak))
    }
}

fn encode_gain(gain: f32) -> Vec<u8> {
    format!("mujica-test:gain={gain:.4}").into_bytes()
}

fn parse_gain(bytes: &[u8], fallback: f32) -> Result<f32> {
    if bytes.starts_with(b"INVALID:") {
        bail!("corrupted test plugin state");
    }
    if let Ok(text) = std::str::from_utf8(bytes)
        && let Some((_, rest)) = text.split_once("gain=")
    {
        let token = rest
            .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
            .next()
            .unwrap_or("");
        let parsed: f32 = token
            .parse()
            .with_context(|| format!("invalid gain in test state: {token:?}"))?;
        if !parsed.is_finite() {
            bail!("non-finite gain in test state");
        }
        return Ok(parsed.clamp(0.0, 2.0));
    }
    Ok(fallback)
}

fn emit_stdout_noise(phase: &str) {
    // Deliberately no trailing newline: exercises `protocol_out::take()` even
    // when a plugin writes partial non-JSON bytes directly to stdout.
    let mut stdout = std::io::stdout().lock();
    let _ = write!(stdout, "[test-plugin stdout noise during {phase}]");
    let _ = stdout.flush();
}

struct TestInstrument {
    name: String,
    synth: Synth,
    gain_bits: Arc<AtomicU32>,
    channel_gain: [f32; 16],
}

impl TestInstrument {
    fn new(name: String, sample_rate: f32, gain_bits: Arc<AtomicU32>) -> Self {
        Self {
            name,
            synth: Synth::new(sample_rate),
            gain_bits,
            channel_gain: [1.0; 16],
        }
    }
}

impl Instrument for TestInstrument {
    fn note_on(&mut self, channel: u8, key: u8, velocity: u8) {
        let ch = (channel & 15) as usize;
        let scaled = ((velocity as f32) * self.channel_gain[ch]).round() as u8;
        if scaled == 0 {
            return;
        }
        self.synth.note_on(channel, key, scaled.min(127));
    }

    fn note_off(&mut self, channel: u8, key: u8) {
        self.synth.note_off(channel, key);
    }

    fn all_notes_off(&mut self) {
        self.synth.all_notes_off();
    }

    fn set_sustain(&mut self, channel: u8, down: bool) {
        self.synth.set_sustain(channel, down);
    }

    fn control_change(&mut self, channel: u8, controller: u8, value: u8) {
        if controller == 7 {
            self.channel_gain[(channel & 15) as usize] = value as f32 / 127.0;
        } else {
            self.synth.control_change(channel, controller, value);
        }
    }

    fn process(&mut self, out: &mut [f32], frames: usize) {
        self.synth.process(out, frames);
        let gain = f32::from_bits(self.gain_bits.load(Ordering::Relaxed));
        if (gain - 1.0).abs() > f32::EPSILON {
            for sample in out.iter_mut().take(frames * 2) {
                *sample *= gain;
            }
        }
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        self.synth.set_sample_rate(sample_rate);
    }

    fn name(&self) -> &str {
        &self.name
    }
}
