//! Headless real-time DAW audio, hardware MIDI, SoundFont2, and out-of-process
//! VST3/VST2 engine daemon for Mujica Studio.
//!
//! Speaks line-delimited JSON on stdin/stdout so any UI process (such as the
//! Pion + Invar `mujica_app` shell) can drive real OS audio (`cpal`), live
//! hardware MIDI (`WinMM`/`CoreMIDI`/`ALSA`), 128-GM `A320U.sf2` / custom `.sf2`
//! SoundFonts, out-of-process VST3/VST2 plugins (`mujica-vst-host` — verified with
//! Kontakt 8), and 24-bit WAV offline bounce without FFI link coupling.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use mujica_audio::render::{
    RenderOptions, StemTrackSpec, render_stems_to_wav, render_timeline_to_wav,
    render_with_instrument,
};
use mujica_audio::soundfont::{SoundFontBank, default_soundfont_path, scan_soundfonts};
use mujica_audio::{AudioEngine, Command, MAX_SLOTS, OutputEvent, Route, Synth};
use mujica_core::project::Project;
use mujica_core::song::{
    ControlChange, Hand, Note as SongNote, Song, TimedControl, TimedNote, Timeline,
};
use mujica_core::visual::{AspectPreset, VideoResolution, VisualConfig, VisualTheme};
use mujica_midi::{LiveEvent, MidiHub, PortChange};
use mujica_plugin::client::VstClient;
use mujica_plugin::scan::{scan_folder, scan_plugin_paths};
use mujica_visual::export::{VideoExportOptions, export_video_mp4, find_ffmpeg};
use mujica_visual::{RendererBackend, export_snapshot_png};

#[derive(Debug, Deserialize)]
struct Envelope {
    #[serde(default)]
    id: Option<u64>,
    #[serde(flatten)]
    cmd: EngineCommand,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum EngineCommand {
    Ping,
    Status,
    NoteOn {
        key: u8,
        velocity: u8,
    },
    NoteOff {
        key: u8,
    },
    Sustain {
        value: u8,
    },
    TypingSustain {
        down: bool,
    },
    AllNotesOff,
    SetInput {
        track: u16,
    },
    SetVolume {
        volume: f32,
    },
    SetLoop {
        looping: bool,
    },
    SetSlotGain {
        slot: u8,
        gain: f32,
    },
    SetSlotBypass {
        slot: u8,
        bypassed: bool,
    },
    MetronomeClick {
        accent: bool,
    },
    SetRoutes {
        routes: Vec<RouteDto>,
    },
    ControlChange {
        slot: u8,
        channel: u8,
        controller: u8,
        value: u8,
    },
    ProgramChange {
        slot: u8,
        channel: u8,
        bank: u8,
        program: u8,
    },
    LoadTimeline {
        notes: Vec<NoteDto>,
        #[serde(default)]
        controls: Vec<ControlDto>,
        duration: f64,
    },
    Play {
        #[serde(default)]
        from: Option<f64>,
    },
    TogglePlay,
    Pause,
    Resume,
    Stop,
    StopOrRewind,
    Seek {
        sec: f64,
    },
    ScanPlugins {
        #[serde(default)]
        dir: Option<String>,
    },
    ScanSoundfonts,
    LoadBuiltinPiano {
        slot: u8,
    },
    LoadSoundfont {
        slot: u8,
        path: String,
        #[serde(default)]
        bank: u8,
        #[serde(default)]
        program: u8,
    },
    LoadPlugin {
        slot: u8,
        path: String,
        #[serde(default)]
        state_path: Option<String>,
        #[serde(default)]
        test_plugin: bool,
    },
    UnloadSlot {
        slot: u8,
    },
    OpenPluginEditor {
        slot: u8,
    },
    ClosePluginEditor {
        slot: u8,
    },
    SavePluginState {
        slot: u8,
        path: String,
    },
    LoadPluginState {
        slot: u8,
        path: String,
    },
    ListMidiPorts,
    ConnectMidi {
        name: String,
    },
    DisconnectMidi,
    BounceWav {
        path: String,
        #[serde(default)]
        sample_rate: Option<u32>,
        #[serde(default)]
        tail_secs: Option<f64>,
        #[serde(default)]
        gain: Option<f32>,
    },
    BounceStems {
        dir: String,
        #[serde(default)]
        tracks: Vec<StemTrackDto>,
        #[serde(default)]
        sample_rate: Option<u32>,
        #[serde(default)]
        tail_secs: Option<f64>,
        #[serde(default)]
        gain: Option<f32>,
        #[serde(default = "default_true")]
        include_master: bool,
    },
    ExportVideo {
        path: String,
        #[serde(default)]
        resolution: Option<String>,
        #[serde(default)]
        aspect: Option<String>,
        #[serde(default)]
        fps: Option<u32>,
        #[serde(default)]
        theme: Option<String>,
        #[serde(default)]
        tail_secs: Option<f64>,
        #[serde(default)]
        sample_rate: Option<u32>,
        #[serde(default)]
        preview_secs: Option<f64>,
    },
    Shutdown,
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

#[derive(Debug, Deserialize)]
struct StemTrackDto {
    track_index: u16,
    name: String,
    #[serde(default)]
    bank: u8,
    #[serde(default)]
    program: u8,
    #[serde(default = "default_one")]
    gain: f32,
}

#[derive(Debug, Deserialize)]
struct RouteDto {
    slot: u8,
    channel: u8,
}

#[derive(Debug, Deserialize)]
struct NoteDto {
    key: u8,
    velocity: u8,
    #[serde(default)]
    channel: u8,
    #[serde(default)]
    track: u16,
    #[serde(default)]
    track_id: u64,
    #[serde(default)]
    hand: Option<String>,
    #[serde(default)]
    voice: u8,
    start: f64,
    end: f64,
}

#[derive(Debug, Deserialize)]
struct ControlDto {
    controller: u8,
    value: u8,
    #[serde(default)]
    channel: u8,
    #[serde(default)]
    track: u16,
    #[serde(default)]
    track_id: u64,
    time: f64,
}

#[derive(Debug, Serialize)]
struct PluginInfoDto {
    name: String,
    path: String,
    format: &'static str,
}

#[derive(Debug, Serialize)]
struct SoundFontInfoDto {
    name: String,
    path: String,
}

#[derive(Debug, Serialize)]
struct ActivePluginDto {
    slot: u8,
    name: String,
    path: String,
    pid: u32,
    editor_open: bool,
}

#[derive(Debug, Serialize)]
struct StatusSnapshot {
    playing: bool,
    position: f64,
    duration: f64,
    peak: f32,
    slot_peaks: Vec<f32>,
    sample_rate: u32,
    output: String,
    silent: bool,
    glitches: u32,
    midi_port: Option<String>,
    midi_ports: Vec<String>,
    active_plugins: Vec<ActivePluginDto>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum EngineEvent {
    Ready {
        version: &'static str,
        sample_rate: u32,
        output: String,
        silent: bool,
        midi_ports: Vec<String>,
        plugins: Vec<PluginInfoDto>,
        soundfonts: Vec<SoundFontInfoDto>,
        default_soundfont: Option<String>,
    },
    Reply {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<u64>,
        ok: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        data: Option<serde_json::Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    Meter {
        playing: bool,
        position: f64,
        duration: f64,
        peak: f32,
        slot_peaks: Vec<f32>,
        sample_rate: u32,
        output: String,
        glitches: u32,
        midi_port: Option<String>,
        active_plugins: usize,
    },
    Midi {
        kind: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        key: Option<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        velocity: Option<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        value: Option<u8>,
    },
    OutputNotice {
        kind: &'static str,
        message: String,
    },
    PortChange {
        kind: &'static str,
        port: String,
    },
}

struct Daemon {
    audio: AudioEngine,
    midi: MidiHub,
    plugins: HashMap<u8, VstClient>,
    timeline: Timeline,
    default_sf2: Option<PathBuf>,
}

impl Daemon {
    fn new() -> Self {
        let mut audio = AudioEngine::new();
        let tx = audio.sender();
        let sink: mujica_midi::NoteSink = Arc::new(move |ev: LiveEvent| {
            let cmd = match ev {
                LiveEvent::NoteOn { key, velocity } => Command::NoteOn { key, velocity },
                LiveEvent::NoteOff { key } => Command::NoteOff { key },
                LiveEvent::Sustain(v) => Command::Sustain(v),
            };
            let _ = tx.send(cmd);
        });
        let midi = MidiHub::new(sink);

        // If a local GM SoundFont (e.g. A320U.sf2) is already installed, load it
        // onto slot 0 so out-of-the-box playback uses real GM piano/instruments.
        let scanned_sf = scan_soundfonts();
        let default_sf2 = default_soundfont_path(&scanned_sf);
        if let Some(ref sf_path) = default_sf2 {
            if let Ok(bank) = SoundFontBank::load(sf_path) {
                if let Ok(inst) = bank.instantiate(audio.sample_rate()) {
                    audio.set_slot(0, Some(Box::new(inst)));
                }
            }
        }

        Self {
            audio,
            midi,
            plugins: HashMap::new(),
            timeline: Timeline::default(),
            default_sf2,
        }
    }

    fn current_midi_port(&self) -> Option<String> {
        let ports = self.midi.ports();
        self.midi.selected().and_then(|i| ports.get(i).cloned())
    }

    fn snapshot(&mut self) -> StatusSnapshot {
        let st = self.audio.status();
        let mut active_plugins: Vec<ActivePluginDto> = self
            .plugins
            .iter_mut()
            .map(|(&slot, client)| ActivePluginDto {
                slot,
                name: client.name.clone(),
                path: client.path.display().to_string(),
                pid: client.pid(),
                editor_open: client.editor_open(),
            })
            .collect();
        active_plugins.sort_by_key(|p| p.slot);
        let slot_peaks = st.slot_peaks[..16.min(MAX_SLOTS)].to_vec();
        StatusSnapshot {
            playing: st.playing,
            position: st.position,
            duration: st.duration,
            peak: st.peak,
            slot_peaks,
            sample_rate: st.sample_rate,
            output: st.output,
            silent: self.audio.is_silent(),
            glitches: st.glitches,
            midi_port: self.current_midi_port(),
            midi_ports: self.midi.ports(),
            active_plugins,
        }
    }

    fn ready_event(&self) -> EngineEvent {
        let st = self.audio.status();
        let plugins = scan_plugin_paths()
            .into_iter()
            .map(|p| PluginInfoDto {
                name: p.name,
                path: p.path.display().to_string(),
                format: if p.vst2 { "vst2" } else { "vst3" },
            })
            .collect();
        let soundfonts = scan_soundfonts()
            .into_iter()
            .map(|s| SoundFontInfoDto {
                name: s.name,
                path: s.path.display().to_string(),
            })
            .collect();
        EngineEvent::Ready {
            version: env!("CARGO_PKG_VERSION"),
            sample_rate: st.sample_rate,
            output: st.output,
            silent: self.audio.is_silent(),
            midi_ports: self.midi.ports(),
            plugins,
            soundfonts,
            default_soundfont: self.default_sf2.as_ref().map(|p| p.display().to_string()),
        }
    }

    fn handle(&mut self, cmd: EngineCommand) -> Result<(Option<serde_json::Value>, bool)> {
        match cmd {
            EngineCommand::Ping => Ok((Some(serde_json::json!({ "pong": true })), false)),
            EngineCommand::Status => Ok((Some(serde_json::to_value(self.snapshot())?), false)),
            EngineCommand::NoteOn { key, velocity } => {
                self.audio.note_on(key, velocity);
                Ok((None, false))
            }
            EngineCommand::NoteOff { key } => {
                self.audio.note_off(key);
                Ok((None, false))
            }
            EngineCommand::Sustain { value } => {
                self.audio.sustain(value);
                Ok((None, false))
            }
            EngineCommand::TypingSustain { down } => {
                self.audio.typing_sustain(down);
                Ok((None, false))
            }
            EngineCommand::AllNotesOff => {
                self.audio.send(Command::AllNotesOff);
                Ok((None, false))
            }
            EngineCommand::SetInput { track } => {
                self.audio.send(Command::SetInput(track));
                Ok((None, false))
            }
            EngineCommand::SetVolume { volume } => {
                self.audio.set_volume(volume.clamp(0.0, 2.0));
                Ok((None, false))
            }
            EngineCommand::SetLoop { looping } => {
                self.audio.set_loop(looping);
                Ok((None, false))
            }
            EngineCommand::SetSlotGain { slot, gain } => {
                if (slot as usize) >= MAX_SLOTS {
                    bail!("slot {slot} out of range (max {})", MAX_SLOTS - 1);
                }
                self.audio.send(Command::SetSlotGain {
                    slot,
                    gain: gain.clamp(0.0, 4.0),
                });
                Ok((None, false))
            }
            EngineCommand::SetSlotBypass { slot, bypassed } => {
                if (slot as usize) >= MAX_SLOTS {
                    bail!("slot {slot} out of range (max {})", MAX_SLOTS - 1);
                }
                self.audio.send(Command::SetSlotBypass { slot, bypassed });
                Ok((
                    Some(serde_json::json!({ "slot": slot, "bypassed": bypassed })),
                    false,
                ))
            }
            EngineCommand::MetronomeClick { accent } => {
                self.audio.send(Command::MetronomeClick { accent });
                Ok((None, false))
            }
            EngineCommand::SetRoutes { routes } => {
                let rs = routes
                    .into_iter()
                    .map(|r| Route {
                        slot: r.slot.min((MAX_SLOTS - 1) as u8),
                        channel: r.channel.min(15),
                    })
                    .collect();
                self.audio.send(Command::SetRoutes(rs));
                Ok((None, false))
            }
            EngineCommand::ControlChange {
                slot,
                channel,
                controller,
                value,
            } => {
                self.audio.send(Command::ControlChange {
                    slot: slot.min((MAX_SLOTS - 1) as u8),
                    channel: channel.min(15),
                    controller: controller.min(127),
                    value: value.min(127),
                });
                Ok((None, false))
            }
            EngineCommand::ProgramChange {
                slot,
                channel,
                bank,
                program,
            } => {
                self.audio.send(Command::ProgramChange {
                    slot: slot.min((MAX_SLOTS - 1) as u8),
                    channel: channel.min(15),
                    bank: bank.min(127),
                    program: program.min(127),
                });
                Ok((None, false))
            }
            EngineCommand::LoadTimeline {
                notes,
                controls,
                duration,
            } => {
                let mut timed_notes: Vec<TimedNote> = notes
                    .into_iter()
                    .map(|n| TimedNote {
                        key: n.key.min(127),
                        velocity: n.velocity.min(127),
                        channel: n.channel.min(15),
                        track: n.track,
                        track_id: n.track_id,
                        hand: match n.hand.as_deref() {
                            Some("left") | Some("lh") => Some(Hand::Left),
                            Some("right") | Some("rh") => Some(Hand::Right),
                            _ => None,
                        },
                        voice: n.voice,
                        start: n.start.max(0.0),
                        end: n.end.max(n.start.max(0.0)),
                    })
                    .collect();
                timed_notes.sort_by(|a, b| a.start.total_cmp(&b.start));
                let mut timed_controls: Vec<TimedControl> = controls
                    .into_iter()
                    .map(|c| TimedControl {
                        controller: c.controller.min(127),
                        value: c.value.min(127),
                        channel: c.channel.min(15),
                        track: c.track,
                        track_id: c.track_id,
                        time: c.time.max(0.0),
                    })
                    .collect();
                timed_controls.sort_by(|a, b| a.time.total_cmp(&b.time));
                let note_count = timed_notes.len();
                let control_count = timed_controls.len();
                let tl = Timeline {
                    notes: timed_notes,
                    controls: timed_controls,
                    duration: duration.max(0.0),
                };
                self.timeline = tl.clone();
                self.audio.update(tl);
                Ok((
                    Some(serde_json::json!({
                        "notes": note_count,
                        "controls": control_count,
                        "duration": duration.max(0.0),
                    })),
                    false,
                ))
            }
            EngineCommand::Play { from } => {
                let start = from.unwrap_or_else(|| self.audio.status().position);
                self.audio.play(self.timeline.clone(), start.max(0.0));
                Ok((None, false))
            }
            EngineCommand::TogglePlay => {
                let _ = self.audio.toggle_play(self.timeline.clone());
                Ok((None, false))
            }
            EngineCommand::Pause => {
                self.audio.pause();
                Ok((None, false))
            }
            EngineCommand::Resume => {
                self.audio.resume();
                Ok((None, false))
            }
            EngineCommand::Stop => {
                self.audio.stop();
                Ok((None, false))
            }
            EngineCommand::StopOrRewind => {
                let _ = self.audio.stop_or_rewind();
                Ok((None, false))
            }
            EngineCommand::Seek { sec } => {
                self.audio.seek(sec.max(0.0));
                Ok((None, false))
            }
            EngineCommand::ScanPlugins { dir } => {
                let found = match dir {
                    Some(d) if !d.is_empty() => scan_folder(Path::new(&d)),
                    _ => scan_plugin_paths(),
                };
                let list: Vec<PluginInfoDto> = found
                    .into_iter()
                    .map(|p| PluginInfoDto {
                        name: p.name,
                        path: p.path.display().to_string(),
                        format: if p.vst2 { "vst2" } else { "vst3" },
                    })
                    .collect();
                Ok((Some(serde_json::to_value(list)?), false))
            }
            EngineCommand::ScanSoundfonts => {
                let list: Vec<SoundFontInfoDto> = scan_soundfonts()
                    .into_iter()
                    .map(|s| SoundFontInfoDto {
                        name: s.name,
                        path: s.path.display().to_string(),
                    })
                    .collect();
                Ok((Some(serde_json::to_value(list)?), false))
            }
            EngineCommand::LoadBuiltinPiano { slot } => {
                if (slot as usize) >= MAX_SLOTS {
                    bail!("slot {slot} out of range");
                }
                let synth = Synth::new(self.audio.sample_rate() as f32);
                self.audio.set_slot(slot, Some(Box::new(synth)));
                self.plugins.remove(&slot);
                Ok((Some(serde_json::json!({ "slot": slot, "instrument": "Built-in Piano" })), false))
            }
            EngineCommand::LoadSoundfont {
                slot,
                path,
                bank,
                program,
            } => {
                if (slot as usize) >= MAX_SLOTS {
                    bail!("slot {slot} out of range");
                }
                let sf = SoundFontBank::load(&path)
                    .with_context(|| format!("failed to load SoundFont {path}"))?;
                let sf_name = sf.name().to_string();
                let mut inst = sf.instantiate(self.audio.sample_rate())?;
                inst.select_preset(0, bank.min(127), program.min(127));
                self.audio.set_slot(slot, Some(Box::new(inst)));
                self.plugins.remove(&slot);
                Ok((
                    Some(serde_json::json!({
                        "slot": slot,
                        "name": sf_name,
                        "bank": bank,
                        "program": program,
                    })),
                    false,
                ))
            }
            EngineCommand::LoadPlugin {
                slot,
                path,
                state_path,
                test_plugin,
            } => {
                if (slot as usize) >= MAX_SLOTS {
                    bail!("slot {slot} out of range");
                }
                let state = state_path.as_deref().map(Path::new);
                let client = if test_plugin {
                    VstClient::load_test(&path, self.audio.sample_rate(), state)?
                } else {
                    VstClient::load(&path, self.audio.sample_rate(), state)?
                };
                let info = ActivePluginDto {
                    slot,
                    name: client.name.clone(),
                    path: client.path.display().to_string(),
                    pid: client.pid(),
                    editor_open: false,
                };
                let inst = client.instrument();
                self.audio.set_slot(slot, Some(Box::new(inst)));
                self.plugins.insert(slot, client);
                Ok((Some(serde_json::to_value(info)?), false))
            }
            EngineCommand::UnloadSlot { slot } => {
                if (slot as usize) >= MAX_SLOTS {
                    bail!("slot {slot} out of range");
                }
                self.audio.set_slot(slot, None);
                self.plugins.remove(&slot);
                Ok((Some(serde_json::json!({ "slot": slot })), false))
            }
            EngineCommand::OpenPluginEditor { slot } => {
                let client = self
                    .plugins
                    .get_mut(&slot)
                    .with_context(|| format!("no plugin loaded in slot {slot}"))?;
                client.open_editor()?;
                Ok((Some(serde_json::json!({ "slot": slot, "editor_open": true })), false))
            }
            EngineCommand::ClosePluginEditor { slot } => {
                let client = self
                    .plugins
                    .get_mut(&slot)
                    .with_context(|| format!("no plugin loaded in slot {slot}"))?;
                client.close_editor()?;
                Ok((Some(serde_json::json!({ "slot": slot, "editor_open": false })), false))
            }
            EngineCommand::SavePluginState { slot, path } => {
                let client = self
                    .plugins
                    .get_mut(&slot)
                    .with_context(|| format!("no plugin loaded in slot {slot}"))?;
                let bytes = client.save_state(Path::new(&path))?;
                Ok((Some(serde_json::json!({ "slot": slot, "bytes": bytes, "path": path })), false))
            }
            EngineCommand::LoadPluginState { slot, path } => {
                let client = self
                    .plugins
                    .get_mut(&slot)
                    .with_context(|| format!("no plugin loaded in slot {slot}"))?;
                client.load_state(Path::new(&path))?;
                Ok((Some(serde_json::json!({ "slot": slot, "path": path })), false))
            }
            EngineCommand::ListMidiPorts => {
                self.midi.refresh();
                Ok((
                    Some(serde_json::json!({
                        "ports": self.midi.ports(),
                        "selected": self.current_midi_port(),
                    })),
                    false,
                ))
            }
            EngineCommand::ConnectMidi { name } => {
                self.midi.connect_by_name(&name)?;
                Ok((
                    Some(serde_json::json!({ "connected": self.current_midi_port() })),
                    false,
                ))
            }
            EngineCommand::DisconnectMidi => {
                self.midi.disconnect();
                Ok((Some(serde_json::json!({ "connected": null })), false))
            }
            EngineCommand::BounceWav {
                path,
                sample_rate,
                tail_secs,
                gain,
            } => {
                let opts = RenderOptions {
                    sample_rate: sample_rate.unwrap_or(self.audio.sample_rate()),
                    tail_secs: tail_secs.unwrap_or(2.0),
                    gain: gain.unwrap_or(0.9),
                };
                let stats = if let Some(ref sf_path) = self.default_sf2 {
                    if let Ok(bank) = SoundFontBank::load(sf_path) {
                        if let Ok(mut inst) = bank.instantiate(opts.sample_rate) {
                            render_with_instrument(&self.timeline, &mut inst, &path, &opts)?
                        } else {
                            render_timeline_to_wav(&self.timeline, &path, &opts)?
                        }
                    } else {
                        render_timeline_to_wav(&self.timeline, &path, &opts)?
                    }
                } else {
                    render_timeline_to_wav(&self.timeline, &path, &opts)?
                };
                Ok((
                    Some(serde_json::json!({
                        "path": stats.path,
                        "frames": stats.frames,
                        "duration": stats.duration,
                        "peak": stats.peak,
                        "sample_rate": opts.sample_rate,
                    })),
                    false,
                ))
            }
            EngineCommand::BounceStems {
                dir,
                tracks,
                sample_rate,
                tail_secs,
                gain,
                include_master,
            } => {
                let opts = RenderOptions {
                    sample_rate: sample_rate.unwrap_or(self.audio.sample_rate()),
                    tail_secs: tail_secs.unwrap_or(2.0),
                    gain: gain.unwrap_or(0.9),
                };
                let specs: Vec<StemTrackSpec> = tracks
                    .into_iter()
                    .map(|t| StemTrackSpec {
                        track_index: t.track_index,
                        name: t.name,
                        bank: t.bank,
                        program: t.program,
                        gain: t.gain,
                    })
                    .collect();
                let report = render_stems_to_wav(
                    &self.timeline,
                    &dir,
                    &specs,
                    include_master,
                    self.default_sf2.as_deref(),
                    &opts,
                )?;
                let stems_json: Vec<serde_json::Value> = report
                    .stems
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "track_index": s.track_index,
                            "name": s.name,
                            "path": s.path,
                            "frames": s.frames,
                            "duration": s.duration,
                            "peak": s.peak,
                            "is_master": s.is_master,
                        })
                    })
                    .collect();
                Ok((
                    Some(serde_json::json!({
                        "dir": report.dir,
                        "sample_rate": report.sample_rate,
                        "count": report.stems.len(),
                        "stems": stems_json,
                    })),
                    false,
                ))
            }
            EngineCommand::ExportVideo {
                path,
                resolution,
                aspect,
                fps,
                theme,
                tail_secs,
                sample_rate,
                preview_secs,
            } => {
                let mut visual = VisualConfig::default();
                visual.resolution = match resolution.as_deref() {
                    Some("720p") => VideoResolution::Hd720,
                    Some("4k") | Some("4K") | Some("2160p") => VideoResolution::Uhd4k,
                    _ => VideoResolution::Fhd1080,
                };
                visual.aspect = match aspect.as_deref() {
                    Some("9:16") | Some("portrait") => AspectPreset::Portrait9x16,
                    _ => AspectPreset::Landscape16x9,
                };
                if let Some(f) = fps {
                    visual.fps = f.clamp(24, 60);
                }
                visual.theme = match theme.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("concert") => VisualTheme::Concert,
                    Some("ember") => VisualTheme::Ember,
                    Some("aurora") => VisualTheme::Aurora,
                    _ => VisualTheme::Obsidian,
                };
                visual.repair();

                let project = timeline_to_visual_project(&self.timeline);
                let out_path = PathBuf::from(&path);
                let is_png_target = out_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("png"));

                if is_png_target || find_ffmpeg().is_none() {
                    let png_path = if is_png_target {
                        out_path.clone()
                    } else {
                        out_path.with_extension("png")
                    };
                    let t = preview_secs
                        .unwrap_or_else(|| (self.timeline.duration * 0.25).min(2.0).max(0.1));
                    let (w, h) = visual.dimensions();
                    let backend = export_snapshot_png(
                        &project,
                        t,
                        visual,
                        RendererBackend::Auto,
                        &png_path,
                    )?;
                    Ok((
                        Some(serde_json::json!({
                            "format": "png",
                            "path": png_path.display().to_string(),
                            "width": w,
                            "height": h,
                            "backend": backend.short_label(),
                            "ffmpeg_found": find_ffmpeg().is_some(),
                        })),
                        false,
                    ))
                } else {
                    let tail = tail_secs.unwrap_or(1.5).max(0.0);
                    let sr = sample_rate.unwrap_or(self.audio.sample_rate());
                    let wav_tmp = std::env::temp_dir().join(format!(
                        "mujica-video-audio-{}.wav",
                        std::process::id()
                    ));
                    let render_opts = RenderOptions {
                        sample_rate: sr,
                        tail_secs: tail,
                        gain: 0.9,
                    };
                    let _ = render_timeline_to_wav(&self.timeline, &wav_tmp, &render_opts)?;
                    let cancel = AtomicBool::new(false);
                    let vopts = VideoExportOptions {
                        visual,
                        audio_wav: wav_tmp.clone(),
                        output_mp4: out_path,
                        tail_secs: tail,
                        backend: RendererBackend::Auto,
                        ffmpeg_path: None,
                    };
                    let stats = export_video_mp4(&project, &vopts, &cancel, |_| {});
                    let _ = std::fs::remove_file(&wav_tmp);
                    let stats = stats?;
                    Ok((
                        Some(serde_json::json!({
                            "format": "mp4",
                            "path": stats.output_path,
                            "width": stats.width,
                            "height": stats.height,
                            "fps": stats.fps,
                            "frames": stats.frames,
                            "duration": stats.duration_secs,
                            "backend": stats.backend.short_label(),
                            "ffmpeg_found": true,
                        })),
                        false,
                    ))
                }
            }
            EngineCommand::Shutdown => {
                self.audio.stop();
                for slot in self.plugins.keys().copied().collect::<Vec<_>>() {
                    self.audio.set_slot(slot, None);
                }
                self.plugins.clear();
                Ok((Some(serde_json::json!({ "bye": true })), true))
            }
        }
    }

    fn drain_telemetry(&mut self, emit: &mut impl FnMut(&EngineEvent) -> io::Result<()>) -> io::Result<()> {
        if let Some(change) = self.midi.poll() {
            let (kind, port) = match change {
                PortChange::Connected(p) => ("connected", p),
                PortChange::Disconnected(p) => ("disconnected", p),
            };
            emit(&EngineEvent::PortChange { kind, port })?;
        }
        for ev in self.midi.drain() {
            let msg = match ev.event {
                LiveEvent::NoteOn { key, velocity } => EngineEvent::Midi {
                    kind: "note_on",
                    key: Some(key),
                    velocity: Some(velocity),
                    value: None,
                },
                LiveEvent::NoteOff { key } => EngineEvent::Midi {
                    kind: "note_off",
                    key: Some(key),
                    velocity: None,
                    value: None,
                },
                LiveEvent::Sustain(v) => EngineEvent::Midi {
                    kind: "sustain",
                    key: None,
                    velocity: None,
                    value: Some(v),
                },
            };
            emit(&msg)?;
        }
        for notice in self.audio.drain_output_events() {
            let (kind, message) = match notice {
                OutputEvent::Rerouted { device } => ("rerouted", format!("Output rerouted to {device}")),
                OutputEvent::Lost => ("lost", "Output device lost — paused on silent clock".to_string()),
                OutputEvent::Recovered { device } => ("recovered", format!("Output recovered: {device}")),
                OutputEvent::SampleRateMismatch {
                    device,
                    device_rate,
                    engine_rate,
                } => (
                    "sample_rate_mismatch",
                    format!("{device} runs at {device_rate} Hz (engine expects {engine_rate} Hz)"),
                ),
                OutputEvent::Glitch => ("glitch", "Audio buffer underrun".to_string()),
                OutputEvent::Error(e) => ("error", e),
            };
            emit(&EngineEvent::OutputNotice { kind, message })?;
        }
        Ok(())
    }
}

fn write_event(out: &mut impl Write, event: &EngineEvent) -> io::Result<()> {
    serde_json::to_writer(&mut *out, event).map_err(io::Error::other)?;
    out.write_all(b"\n")?;
    out.flush()
}

fn run_stdio_loop(emit_meters: bool) -> Result<()> {
    let mut daemon = Daemon::new();
    let mut out = io::stdout().lock();

    let ready = daemon.ready_event();
    write_event(&mut out, &ready)?;

    let (line_tx, line_rx) = mpsc::channel::<String>();
    thread::spawn(move || {
        let stdin = io::stdin();
        let reader = BufReader::new(stdin.lock());
        for line in reader.lines() {
            match line {
                Ok(l) => {
                    if line_tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    let mut last_meter = Instant::now();
    loop {
        match line_rx.recv_timeout(Duration::from_millis(16)) {
            Ok(line) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let (reply, should_exit) = match serde_json::from_str::<Envelope>(trimmed) {
                    Ok(env) => match daemon.handle(env.cmd) {
                        Ok((data, exit)) => (
                            EngineEvent::Reply {
                                id: env.id,
                                ok: true,
                                data,
                                error: None,
                            },
                            exit,
                        ),
                        Err(err) => (
                            EngineEvent::Reply {
                                id: env.id,
                                ok: false,
                                data: None,
                                error: Some(format!("{err:#}")),
                            },
                            false,
                        ),
                    },
                    Err(err) => (
                        EngineEvent::Reply {
                            id: None,
                            ok: false,
                            data: None,
                            error: Some(format!("invalid JSON command: {err}")),
                        },
                        false,
                    ),
                };
                if write_event(&mut out, &reply).is_err() || should_exit {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        let mut emit = |ev: &EngineEvent| write_event(&mut out, ev);
        if daemon.drain_telemetry(&mut emit).is_err() {
            break;
        }
        if emit_meters && last_meter.elapsed() >= Duration::from_millis(50) {
            last_meter = Instant::now();
            let st = daemon.audio.status();
            let ev = EngineEvent::Meter {
                playing: st.playing,
                position: st.position,
                duration: st.duration,
                peak: st.peak,
                slot_peaks: st.slot_peaks[..16.min(MAX_SLOTS)].to_vec(),
                sample_rate: st.sample_rate,
                output: st.output,
                glitches: st.glitches,
                midi_port: daemon.current_midi_port(),
                active_plugins: daemon.plugins.len(),
            };
            if write_event(&mut out, &ev).is_err() {
                break;
            }
        }
    }

    Ok(())
}

fn timeline_to_visual_project(timeline: &Timeline) -> Project {
    // Song::empty() uses 480 TPQ at 120 BPM => 960 ticks/sec.
    const TICKS_PER_SEC: f64 = 960.0;
    let mut song = Song::empty();
    song.notes = timeline
        .notes
        .iter()
        .map(|n| {
            let start_tick = (n.start.max(0.0) * TICKS_PER_SEC).round() as u64;
            let dur_ticks = ((n.end - n.start).max(0.02) * TICKS_PER_SEC).round().max(1.0) as u64;
            SongNote {
                key: n.key,
                velocity: n.velocity,
                channel: n.channel,
                start_tick,
                duration_ticks: dur_ticks,
            }
        })
        .collect();
    song.controls = timeline
        .controls
        .iter()
        .map(|c| ControlChange {
            controller: c.controller,
            value: c.value,
            channel: c.channel,
            tick: (c.time.max(0.0) * TICKS_PER_SEC).round() as u64,
        })
        .collect();
    Project::from_song(&song)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut emit_meters = true;
    for arg in &args[1..] {
        match arg.as_str() {
            "--version" | "-V" => {
                println!("mujica-engine {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--no-meters" => emit_meters = false,
            _ => {}
        }
    }
    run_stdio_loop(emit_meters)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_timeline_transport_and_wav_bounce() {
        let mut daemon = Daemon::new();

        // Ping + status
        let (pong, exit) = daemon.handle(EngineCommand::Ping).unwrap();
        assert!(!exit);
        assert_eq!(pong.unwrap()["pong"], true);

        let (st, _) = daemon.handle(EngineCommand::Status).unwrap();
        assert!(st.unwrap()["sample_rate"].as_u64().unwrap() >= 44_100);

        // Load a real C-major chord timeline
        let (tl, _) = daemon
            .handle(EngineCommand::LoadTimeline {
                notes: vec![
                    NoteDto {
                        key: 60,
                        velocity: 96,
                        channel: 0,
                        track: 0,
                        track_id: 1,
                        hand: Some("right".into()),
                        voice: 1,
                        start: 0.0,
                        end: 0.5,
                    },
                    NoteDto {
                        key: 64,
                        velocity: 90,
                        channel: 0,
                        track: 0,
                        track_id: 1,
                        hand: Some("right".into()),
                        voice: 1,
                        start: 0.1,
                        end: 0.6,
                    },
                    NoteDto {
                        key: 67,
                        velocity: 88,
                        channel: 0,
                        track: 0,
                        track_id: 1,
                        hand: Some("right".into()),
                        voice: 1,
                        start: 0.2,
                        end: 0.7,
                    },
                ],
                controls: vec![ControlDto {
                    controller: 64,
                    value: 127,
                    channel: 0,
                    track: 0,
                    track_id: 1,
                    time: 0.0,
                }],
                duration: 0.8,
            })
            .unwrap();
        assert_eq!(tl.unwrap()["notes"], 3);

        // Transport play -> pause -> seek -> stop
        daemon.handle(EngineCommand::Play { from: Some(0.0) }).unwrap();
        thread::sleep(Duration::from_millis(40));
        daemon.handle(EngineCommand::Pause).unwrap();
        daemon.handle(EngineCommand::Seek { sec: 0.25 }).unwrap();
        daemon.handle(EngineCommand::Stop).unwrap();

        // Bounce 24-bit WAV and verify real audio signal
        let wav_path = std::env::temp_dir().join("mujica_engine_test_bounce.wav");
        let _ = std::fs::remove_file(&wav_path);
        let (res, _) = daemon
            .handle(EngineCommand::BounceWav {
                path: wav_path.display().to_string(),
                sample_rate: Some(48_000),
                tail_secs: Some(0.3),
                gain: Some(0.9),
            })
            .unwrap();
        let res = res.unwrap();
        assert!(res["frames"].as_u64().unwrap() > 40_000);
        assert!(res["peak"].as_f64().unwrap() > 0.01, "expected audible WAV peak");

        let reader = hound::WavReader::open(&wav_path).unwrap();
        assert_eq!(reader.spec().channels, 2);
        assert_eq!(reader.spec().bits_per_sample, 24);
        assert_eq!(reader.spec().sample_rate, 48_000);
        let _ = std::fs::remove_file(&wav_path);

        // Shutdown
        let (_, exit) = daemon.handle(EngineCommand::Shutdown).unwrap();
        assert!(exit);
    }

    #[test]
    fn v07_metronome_bypass_stems_and_video_export() {
        let mut daemon = Daemon::new();

        // Metronome click + slot bypass commands succeed cleanly
        daemon
            .handle(EngineCommand::MetronomeClick { accent: true })
            .unwrap();
        daemon
            .handle(EngineCommand::MetronomeClick { accent: false })
            .unwrap();
        let (byp, _) = daemon
            .handle(EngineCommand::SetSlotBypass {
                slot: 1,
                bypassed: true,
            })
            .unwrap();
        assert_eq!(byp.unwrap()["bypassed"], true);

        // Load a two-track timeline (Right Hand on track 0, Left Hand on track 1)
        daemon
            .handle(EngineCommand::LoadTimeline {
                notes: vec![
                    NoteDto {
                        key: 72,
                        velocity: 96,
                        channel: 0,
                        track: 0,
                        track_id: 1,
                        hand: Some("right".into()),
                        voice: 1,
                        start: 0.0,
                        end: 0.45,
                    },
                    NoteDto {
                        key: 48,
                        velocity: 88,
                        channel: 1,
                        track: 1,
                        track_id: 2,
                        hand: Some("left".into()),
                        voice: 1,
                        start: 0.05,
                        end: 0.5,
                    },
                ],
                controls: vec![],
                duration: 0.6,
            })
            .unwrap();

        // Bounce 24-bit per-track stems + master WAV
        let stems_dir = std::env::temp_dir().join("mujica_v07_stems_test");
        let _ = std::fs::remove_dir_all(&stems_dir);
        let (stems_res, _) = daemon
            .handle(EngineCommand::BounceStems {
                dir: stems_dir.display().to_string(),
                tracks: vec![
                    StemTrackDto {
                        track_index: 0,
                        name: "Right Hand".into(),
                        bank: 0,
                        program: 0,
                        gain: 1.0,
                    },
                    StemTrackDto {
                        track_index: 1,
                        name: "Left Hand".into(),
                        bank: 0,
                        program: 0,
                        gain: 0.9,
                    },
                ],
                sample_rate: Some(48_000),
                tail_secs: Some(0.2),
                gain: Some(0.9),
                include_master: true,
            })
            .unwrap();
        let stems_val = stems_res.unwrap();
        assert_eq!(stems_val["count"], 3); // Master + 2 tracks
        let _ = std::fs::remove_dir_all(&stems_dir);

        // Export 1080p performance visual snapshot PNG (deterministic across GPU/CPU)
        let png_path = std::env::temp_dir().join("mujica_v07_stage_preview.png");
        let _ = std::fs::remove_file(&png_path);
        let (vid_res, _) = daemon
            .handle(EngineCommand::ExportVideo {
                path: png_path.display().to_string(),
                resolution: Some("720p".into()),
                aspect: Some("16:9".into()),
                fps: Some(30),
                theme: Some("obsidian".into()),
                tail_secs: Some(0.2),
                sample_rate: Some(48_000),
                preview_secs: Some(0.15),
            })
            .unwrap();
        let vid_val = vid_res.unwrap();
        assert_eq!(vid_val["format"], "png");
        assert_eq!(vid_val["width"], 1280);
        assert_eq!(vid_val["height"], 720);
        assert!(png_path.is_file());
        let _ = std::fs::remove_file(&png_path);

        let (_, exit) = daemon.handle(EngineCommand::Shutdown).unwrap();
        assert!(exit);
    }
}
