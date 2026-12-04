//! Real-time audio output plus the clock that drives both sound and visuals.
//!
//! The engine deliberately keeps one authoritative timeline position in frames.
//! The UI reads it through atomics; the audio callback advances it.  If no audio
//! device is available (common on CI / remote Windows sessions) a silent timer
//! thread runs the same code path so the visualizer remains usable.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use parking_lot::Mutex;

use super::Instrument;
use mujica_core::song::{CC_SUSTAIN, TimedNote, Timeline};

const CHUNK: usize = 64;
const MAX_BLOCK: usize = 8192;
const SILENT_BLOCK: usize = 240; // 5 ms at 48 kHz
const SILENT_TICK: Duration = Duration::from_millis(5);
const MAX_SILENT_CATCHUP_BLOCKS: usize = 8;
const PROBE_INTERVAL: Duration = Duration::from_secs(2);
const RAW_EVENT_CAP: usize = 64;
const NO_OUTPUT_LABEL: &str = "No output device";
const SILENT_NO_DEVICE_LABEL: &str = "Silent (no audio device)";
const SILENT_MISMATCH_LABEL: &str = "Silent (sample rate mismatch)";

/// Instrument slots the engine mixes. Slot 0 is the shared built-in piano
/// that tracks fall back to; the session assigns the others.
pub const MAX_SLOTS: usize = 32;

/// Where a track's notes go: an instrument slot and the MIDI channel on it.
/// Tracks that share a plugin (Kontakt) share its slot on different channels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Route {
    pub slot: u8,
    pub channel: u8,
}

pub enum Command {
    /// Live input, played on the input track's route (see `SetInput`).
    NoteOn {
        key: u8,
        velocity: u8,
    },
    NoteOff {
        key: u8,
    },
    /// The hardware sustain pedal (raw CC 64 value, `0..=127`).
    Sustain(u8),
    /// Musical Typing's pedal key. Held together with the hardware pedal, the
    /// pedal stays down until both are up.
    TypingSustain(bool),
    AllNotesOff,
    /// Put an instrument in a slot, or empty it.
    SetSlot {
        slot: u8,
        instrument: Option<Box<dyn Instrument>>,
        /// Signalled after the old instrument has been dropped on the audio
        /// thread, so the UI can safely release the last plugin reference.
        ack: Option<crossbeam_channel::Sender<()>>,
    },
    /// The route of every track, by track index (`TimedNote::track`).
    SetRoutes(Vec<Route>),
    /// New routes and live-input track together, as one change: a held pedal
    /// moves only from the old input route to the final one, never through an
    /// in-between pairing of new routes with the old input index.
    SetRoutesAndInput {
        routes: Vec<Route>,
        input: u16,
    },
    /// New routes, live-input track, and updated timeline together so track
    /// deletions or reorders chase playback controls against the matching
    /// timeline in one atomic step.
    SetRoutesAndTimeline {
        routes: Vec<Route>,
        input: u16,
        timeline: Timeline,
    },
    /// Linear output gain of a slot: the track's fader, or for a shared
    /// plugin the loudest of its tracks.
    SetSlotGain {
        slot: u8,
        gain: f32,
    },
    /// Non-destructively bypass (mute output while keeping plugin DSP drained)
    /// a single instrument/plugin rack slot.
    SetSlotBypass {
        slot: u8,
        bypassed: bool,
    },
    /// Synthesize an immediate zero-latency studio metronome click directly on
    /// the audio thread (downbeat accent = high pitch, normal beat = lower).
    MetronomeClick {
        accent: bool,
    },
    /// The track live input plays, by index.
    SetInput(u16),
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
    Play {
        timeline: Timeline,
        from: f64,
    },
    /// Play / Pause, decided on the audio thread so that it follows the
    /// commands queued before it: playing, pause; stopped at the start or the
    /// end, play `timeline` from the start; stopped elsewhere, resume.
    TogglePlay {
        timeline: Timeline,
    },
    /// Stop as in Logic, decided on the audio thread like `TogglePlay`:
    /// playing, pause where the playhead is; stopped, go back to the start.
    /// Pedals the player holds stay down either way.
    StopOrRewind,
    /// Swap in an edited timeline without restarting: the position stays,
    /// notes still sounding and still in it keep sounding, and only notes
    /// that were removed or changed stop. Works while paused too, so Resume
    /// plays the edit.
    Update {
        timeline: Timeline,
    },
    Pause,
    Resume,
    Stop,
    /// `Stop`, but the pedals the player holds stay down (around a take). The
    /// engine's own pedal state is used, so a pedal-up already queued ahead of
    /// this is not undone.
    StopKeepingPedals,
    Seek(f64),
    SetLoop(bool),
    SetVolume(f32),
}

/// Something that happened to the output stream, reported by the audio backend.
#[derive(Clone, Debug, PartialEq)]
pub enum OutputEvent {
    /// The system default output changed and the stream followed it (for
    /// example, a USB MIDI keyboard that is also an audio interface was
    /// plugged in). `device` is the new output's name.
    Rerouted { device: String },
    /// The output device went away or the stream was invalidated. Playback is
    /// paused and the silent clock takes over while Mujica watches for a device
    /// to return.
    Lost,
    /// A real output stream was opened again after running on the silent
    /// clock. Playback stays paused until the user resumes it.
    Recovered { device: String },
    /// A default output device is available, but it does not support the
    /// engine's sample rate (loaded plugins are fixed at `engine_rate`). Mujica
    /// stays silent until a matching device appears or the app is restarted.
    SampleRateMismatch {
        device: String,
        device_rate: u32,
        engine_rate: u32,
    },
    /// The device asked for audio faster than it was produced; a click is
    /// possible. Counted rather than reported one by one.
    Glitch,
    /// Any other backend error, as text.
    Error(String),
}

#[derive(Clone, Debug)]
pub struct EngineStatus {
    pub playing: bool,
    pub position: f64,
    pub duration: f64,
    pub peak: f32,
    /// Peak of each slot after its gain, for the track meters.
    pub slot_peaks: [f32; MAX_SLOTS],
    pub sample_rate: u32,
    pub output: String,
    pub sample_accurate: bool,
    /// Audio glitches (underruns/overruns) since the engine started.
    pub glitches: u32,
}

struct Shared {
    position_frames: AtomicU64,
    duration_frames: AtomicU64,
    playing: AtomicBool,
    peak: AtomicU32,
    slot_peaks: [AtomicU32; MAX_SLOTS],
    sample_rate: AtomicU32,
    glitches: AtomicU32,
    /// How many `TogglePlay` / `StopOrRewind` the audio thread has applied.
    /// Stored after their effect, so a reader that sees it also sees the state.
    transport_done: AtomicU64,
}

struct ActiveNote {
    /// The track's stable id, to find the note again after an edit.
    track_id: u64,
    route: Route,
    key: u8,
    end_frame: u64,
    /// The block in which its voice was struck (its start frame).
    struck_at: u64,
}

/// Something the audio thread swapped out and wants the UI thread to free.
///
/// A large `Vec` is past glibc's mmap threshold, so dropping it is a `munmap` syscall
/// inside the callback. Both kinds go back over the trash channel instead.
#[allow(dead_code)] // payloads are freed on the UI side, never read
#[derive(Debug)]
enum Retired {
    Timeline(Timeline),
    Routes(Vec<Route>),
}

struct Core {
    slots: Vec<Option<Box<dyn Instrument>>>,
    gains: [f32; MAX_SLOTS],
    bypassed: [bool; MAX_SLOTS],
    click_phase: f32,
    click_freq: f32,
    click_remaining: u32,
    click_total: u32,
    click_gain: f32,
    routes: Vec<Route>,
    input: u16,
    /// Where each live key went, so its note-off follows it even if the
    /// input track changes while the key is down.
    held: [Option<Route>; 128],
    /// Live hardware sustain pedal depth (`0..=127`) and Musical Typing's
    /// binary pedal key. Effective live sustain is `127` when `typing_sustain`
    /// is down, otherwise `hw_sustain`.
    hw_sustain: u8,
    typing_sustain: bool,
    /// Last playback-driven CC 64 sustain value per (slot, channel). Kept
    /// separate from `pedals` so pausing/seeking lifts playback sustain without
    /// touching a pedal the live player holds down.
    playback_sustain: [[u8; 16]; MAX_SLOTS],
    /// Last effective CC 64 value actually sent to each (slot, channel), used
    /// to avoid redundant MIDI CC traffic and keep half-pedal values accurate.
    sent_sustain: [[u8; 16]; MAX_SLOTS],
    timeline: Option<Timeline>,
    next_note: usize,
    next_control: usize,
    active: Vec<ActiveNote>,
    /// Scratch for notes released in the current chunk. Preallocated so the
    /// audio callback never allocates.
    ended: Vec<(Route, u8)>,
    pos_frames: u64,
    duration_frames: u64,
    playing: bool,
    looping: bool,
    volume: f32,
    sample_rate: f64,
    scratch: Vec<f32>,
    /// One slot's output for the current chunk, before it is mixed.
    slot_buf: Vec<f32>,
    /// Replaced timelines and route lists go back to the UI thread to be freed, so the
    /// audio callback doesn't call the allocator.
    trash: crossbeam_channel::Sender<Retired>,
    /// What didn't fit in `trash`, kept until a slot frees. Its capacity is reserved up
    /// front, so holding one never allocates; past that, the newest still waits in
    /// `timeline` until the next update.
    retired: Vec<Retired>,
    /// A command that would retire a payload, held while `retired` is full so the
    /// callback never frees it. Applied (before anything newer) once there is room.
    deferred: Option<Command>,
    shared: Arc<Shared>,
}

/// Notes the engine tracks at once. Beyond this, new ones are dropped
/// instead of growing the list in the audio callback.
const MAX_ACTIVE: usize = 512;

/// Retired timelines `Core` can hold without allocating, beyond `trash`.
const RETIRED_CAP: usize = 64;

impl Core {
    fn new(
        sample_rate: u32,
        shared: Arc<Shared>,
        trash: crossbeam_channel::Sender<Retired>,
    ) -> Self {
        Self {
            slots: std::iter::repeat_with(|| None).take(MAX_SLOTS).collect(),
            gains: [1.0; MAX_SLOTS],
            bypassed: [false; MAX_SLOTS],
            click_phase: 0.0,
            click_freq: 1000.0,
            click_remaining: 0,
            click_total: 1,
            click_gain: 0.0,
            routes: Vec::new(),
            input: 0,
            held: [None; 128],
            hw_sustain: 0,
            typing_sustain: false,
            playback_sustain: [[0; 16]; MAX_SLOTS],
            sent_sustain: [[0; 16]; MAX_SLOTS],
            timeline: None,
            next_note: 0,
            next_control: 0,
            active: Vec::with_capacity(MAX_ACTIVE),
            ended: Vec::with_capacity(MAX_ACTIVE),
            pos_frames: 0,
            duration_frames: 0,
            playing: false,
            looping: false,
            volume: 0.9,
            sample_rate: sample_rate as f64,
            scratch: vec![0.0; MAX_BLOCK * 2],
            slot_buf: vec![0.0; CHUNK * 2],
            trash,
            retired: Vec::with_capacity(RETIRED_CAP),
            deferred: None,
            shared,
        }
    }

    fn route(&self, track: u16) -> Route {
        self.routes.get(track as usize).copied().unwrap_or_default()
    }

    fn slot(&mut self, route: Route) -> Option<&mut Box<dyn Instrument>> {
        self.slots
            .get_mut(route.slot as usize)
            .and_then(Option::as_mut)
    }

    fn all_notes_off(&mut self) {
        for instrument in self.slots.iter_mut().flatten() {
            instrument.all_notes_off();
        }
        // Nothing sounds any more, so no note owns a key: a later live press and
        // release of one must not be held back on behalf of a silenced note.
        self.active.clear();
        self.held = [None; 128];
        self.hw_sustain = 0;
        self.typing_sustain = false;
        self.playback_sustain = [[0; 16]; MAX_SLOTS];
        self.sent_sustain = [[0; 16]; MAX_SLOTS];
    }

    fn live_sustain(&self) -> u8 {
        if self.typing_sustain {
            127
        } else {
            self.hw_sustain
        }
    }

    fn sustain(&self) -> bool {
        self.live_sustain() > 0
    }

    fn effective_sustain(&self, route: Route) -> u8 {
        let slot = route.slot as usize;
        let ch = (route.channel & 15) as usize;
        if slot >= MAX_SLOTS {
            return 0;
        }
        let playback = self.playback_sustain[slot][ch];
        if self.route(self.input) == route {
            self.live_sustain().max(playback)
        } else {
            playback
        }
    }

    /// Push the combined (live + playback) sustain value for `route` if it
    /// changed since the last message sent to that slot/channel. Uses
    /// `set_sustain` for full off/on (0/127) and `control_change` for half-pedal
    /// values (1..=126) so plugins receive continuous damper depth.
    fn sync_sustain(&mut self, route: Route) {
        let slot = route.slot as usize;
        let ch = (route.channel & 15) as usize;
        if slot >= MAX_SLOTS {
            return;
        }
        let target = self.effective_sustain(route);
        if self.sent_sustain[slot][ch] == target {
            return;
        }
        self.sent_sustain[slot][ch] = target;
        let route = Route {
            slot: route.slot,
            channel: ch as u8,
        };
        if let Some(i) = self.slot(route) {
            match target {
                0 => i.set_sustain(route.channel, false),
                127 => i.set_sustain(route.channel, true),
                v => i.control_change(route.channel, CC_SUSTAIN, v),
            }
        }
    }

    /// Recompute `playback_sustain` from `timeline.controls` up to `pos_frames`
    /// and sync any changed `(slot, channel)` routes. Zero-allocation: uses a
    /// fixed stack array so it is safe on the audio thread.
    fn chase_controls(&mut self) {
        let mut desired = [[0u8; 16]; MAX_SLOTS];
        let mut idx = 0usize;
        if let Some(timeline) = &self.timeline {
            let sr = self.sample_rate;
            let pos = self.pos_frames;
            idx = timeline
                .controls
                .partition_point(|c| ((c.time.max(0.0) * sr) as u64) < pos);
            for c in &timeline.controls[..idx] {
                if c.controller != CC_SUSTAIN {
                    continue;
                }
                let route = self.route(c.track);
                let slot = route.slot as usize;
                let ch = (route.channel & 15) as usize;
                if slot < MAX_SLOTS {
                    desired[slot][ch] = c.value.min(127);
                }
            }
        }
        self.next_control = idx;
        for slot in 0..MAX_SLOTS {
            for ch in 0..16 {
                if self.playback_sustain[slot][ch] != desired[slot][ch] {
                    self.playback_sustain[slot][ch] = desired[slot][ch];
                    self.sync_sustain(Route {
                        slot: slot as u8,
                        channel: ch as u8,
                    });
                }
            }
        }
    }

    /// The live input moved from `before` to the current input route (a new
    /// input track, or new routes): a held pedal follows it without disturbing
    /// playback sustain on either route.
    fn hand_pedal_over(&mut self, before: Route) {
        let now = self.route(self.input);
        if before != now {
            self.sync_sustain(before);
            self.sync_sustain(now);
        }
    }

    /// Count a transport command as applied. The position goes out first, so a
    /// reader that sees the count also sees where the command left the playhead.
    fn ack_transport(&mut self) {
        self.shared
            .position_frames
            .store(self.pos_frames, Ordering::Release);
        self.shared.transport_done.fetch_add(1, Ordering::Release);
    }

    fn play(&mut self, timeline: Timeline, from: f64) {
        self.release_playback();
        self.duration_frames = (timeline.duration * self.sample_rate).ceil() as u64;
        self.pos_frames = (from.max(0.0) * self.sample_rate) as u64;
        self.next_note = timeline.notes.partition_point(|n| n.start < from.max(0.0));
        if let Some(old) = self.timeline.replace(timeline) {
            self.retire(Retired::Timeline(old));
        }
        self.playing = true;
        self.chase_controls();
        self.shared
            .duration_frames
            .store(self.duration_frames, Ordering::Relaxed);
        self.shared.playing.store(true, Ordering::Release);
    }

    fn pause(&mut self) {
        self.playing = false;
        self.release_playback();
        self.shared.playing.store(false, Ordering::Release);
    }

    fn stop_keeping_pedals(&mut self) {
        let hw = self.hw_sustain;
        let typing = self.typing_sustain;
        self.stop();
        // all_notes_off lifted the instrument's pedal: put it back down.
        self.hw_sustain = hw;
        self.typing_sustain = typing;
        if self.sustain() {
            let route = self.route(self.input);
            self.sync_sustain(route);
        }
    }

    fn stop(&mut self) {
        self.playing = false;
        self.pos_frames = 0;
        self.next_note = 0;
        self.next_control = 0;
        self.active.clear();
        self.all_notes_off();
        self.shared.playing.store(false, Ordering::Release);
        self.shared.position_frames.store(0, Ordering::Release);
    }

    /// Update hardware sustain depth (`0..=127`) and sync the input route.
    fn set_hw_sustain(&mut self, value: u8) {
        self.hw_sustain = value.min(127);
        let route = self.route(self.input);
        self.sync_sustain(route);
    }

    /// Update Musical Typing's pedal key and sync the input route.
    fn set_typing_sustain(&mut self, down: bool) {
        self.typing_sustain = down;
        let route = self.route(self.input);
        self.sync_sustain(route);
    }

    /// Whether a playback note or the player is sounding `key` on `route`.
    fn sounding(&self, route: Route, key: u8) -> bool {
        self.active.iter().any(|a| a.route == route && a.key == key)
            || self.held[key as usize & 127] == Some(route)
    }

    /// Note-on for `key` on `route`. If it is already sounding there (another
    /// playback note, or the player), end that voice first: one voice per key and
    /// route, as on an instrument, so every note-on is matched by one note-off.
    fn strike(&mut self, route: Route, key: u8, velocity: u8) {
        self.strike_at(route, key, velocity, None);
    }

    /// `strike` for playback. Notes struck in the same block (frames from
    /// `block`) on a voice already struck in that block share it instead of
    /// retriggering: hundreds of identical starts would otherwise send an
    /// off/on pair each and overflow a plugin's per-block event batch.
    fn strike_at(&mut self, route: Route, key: u8, velocity: u8, block: Option<u64>) {
        if let Some(block) = block
            && self
                .active
                .iter()
                .any(|a| a.route == route && a.key == key && a.struck_at >= block)
        {
            return;
        }
        let again = self.sounding(route, key);
        if let Some(i) = self.slot(route) {
            if again {
                i.note_off(route.channel, key);
            }
            i.note_on(route.channel, key, velocity);
        }
    }

    /// Note-off for a playback note, unless that voice still has to sound:
    /// another playback note of the same key on the same route, or the player
    /// holding the key there. Whichever ends last sends the note-off.
    fn release(&mut self, route: Route, key: u8) {
        if !self.sounding(route, key)
            && let Some(i) = self.slot(route)
        {
            i.note_off(route.channel, key);
        }
    }

    /// Note-offs for the voices in `ended`. A key and route is one voice (see
    /// `strike`), so several owners ending together send one note-off. Sorting
    /// and dedup work in place: nothing allocates in the callback.
    fn release_ended(&mut self) {
        self.ended
            .sort_unstable_by_key(|(r, k)| (r.slot, r.channel, *k));
        self.ended.dedup();
        for i in 0..self.ended.len() {
            let (route, key) = self.ended[i];
            self.release(route, key);
        }
    }

    /// End every playback note and playback sustain, leaving what the player
    /// holds alone: keys still down and the live sustain pedal. Transport moves
    /// (loop, seek, play, pause) use this; only Stop and AllNotesOff reset
    /// everything.
    fn release_playback(&mut self) {
        self.ended.clear();
        self.ended
            .extend(self.active.drain(..).map(|a| (a.route, a.key)));
        self.release_ended();
        for slot in 0..MAX_SLOTS {
            for ch in 0..16 {
                if self.playback_sustain[slot][ch] != 0 {
                    self.playback_sustain[slot][ch] = 0;
                    self.sync_sustain(Route {
                        slot: slot as u8,
                        channel: ch as u8,
                    });
                }
            }
        }
    }

    fn apply(&mut self, command: Command) {
        match command {
            Command::NoteOn { key, velocity } => {
                let route = self.route(self.input);
                self.strike(route, key, velocity);
                self.held[key as usize & 127] = Some(route);
            }
            Command::NoteOff { key } => {
                let route = self.held[key as usize & 127]
                    .take()
                    .unwrap_or_else(|| self.route(self.input));
                // Playback is sounding the same key there: it ends it.
                let playing = self.active.iter().any(|a| a.route == route && a.key == key);
                if !playing && let Some(i) = self.slot(route) {
                    i.note_off(route.channel, key);
                }
            }
            Command::Sustain(val) => self.set_hw_sustain(val),
            Command::TypingSustain(down) => self.set_typing_sustain(down),
            Command::AllNotesOff => self.all_notes_off(),
            Command::SetSlot {
                slot,
                instrument,
                ack,
            } => {
                if let Some(cell) = self.slots.get_mut(slot as usize) {
                    if let Some(old) = cell.as_mut() {
                        old.all_notes_off();
                    }
                    *cell = instrument.map(|mut i| {
                        i.set_sample_rate(self.sample_rate as f32);
                        i
                    });
                    // Notes on the old instrument are gone with it.
                    self.active.retain(|n| n.route.slot != slot);
                    // Fresh instrument starts with pedal up; push any active
                    // live or playback sustain across all channels of this slot.
                    self.sent_sustain[slot as usize] = [0; 16];
                    for ch in 0..16u8 {
                        self.sync_sustain(Route { slot, channel: ch });
                    }
                }
                if let Some(ack) = ack {
                    let _ = ack.send(());
                }
            }
            Command::SetRoutes(routes) => {
                let before = self.route(self.input);
                let old = std::mem::replace(&mut self.routes, routes);
                self.retire(Retired::Routes(old));
                self.hand_pedal_over(before);
                if self.playing {
                    self.chase_controls();
                }
            }
            Command::SetSlotGain { slot, gain } => {
                if let Some(g) = self.gains.get_mut(slot as usize) {
                    *g = gain.clamp(0.0, 2.0);
                }
            }
            Command::SetSlotBypass { slot, bypassed } => {
                if let Some(b) = self.bypassed.get_mut(slot as usize) {
                    *b = bypassed;
                }
            }
            Command::MetronomeClick { accent } => {
                let dur_samples = ((self.sample_rate * 0.036) as u32).max(64);
                self.click_phase = 0.0;
                self.click_freq = if accent { 1568.0 } else { 1046.5 };
                self.click_total = dur_samples;
                self.click_remaining = dur_samples;
                self.click_gain = if accent { 0.34 } else { 0.22 };
            }
            Command::SetRoutesAndInput { routes, input } => {
                let before = self.route(self.input);
                let old = std::mem::replace(&mut self.routes, routes);
                self.input = input;
                self.retire(Retired::Routes(old));
                self.hand_pedal_over(before);
                if self.playing {
                    self.chase_controls();
                }
            }
            Command::SetRoutesAndTimeline {
                routes,
                input,
                timeline,
            } => {
                let before = self.route(self.input);
                let old = std::mem::replace(&mut self.routes, routes);
                self.input = input;
                self.retire(Retired::Routes(old));
                self.hand_pedal_over(before);
                self.update(timeline);
            }
            Command::SetInput(track) => {
                let before = self.route(self.input);
                self.input = track;
                self.hand_pedal_over(before);
            }
            Command::ControlChange {
                slot,
                channel,
                controller,
                value,
            } => {
                if let Some(i) = self.slot(Route { slot, channel }) {
                    i.control_change(channel, controller, value);
                }
            }
            Command::ProgramChange {
                slot,
                channel,
                bank,
                program,
            } => {
                if let Some(i) = self.slot(Route { slot, channel }) {
                    i.program_change(channel, bank, program);
                }
            }
            Command::Play { timeline, from } => self.play(timeline, from),
            Command::TogglePlay { timeline } => {
                // Near the end counts as the end, as the UI used to decide.
                let near_end = (0.05 * self.sample_rate) as u64;
                if self.playing {
                    self.pause();
                    self.retire(Retired::Timeline(timeline));
                } else if self.timeline.is_none()
                    || self.pos_frames == 0
                    || self.pos_frames + near_end >= self.duration_frames
                {
                    self.play(timeline, 0.0);
                } else {
                    // The current timeline is up to date: every edit sends Update.
                    self.playing = true;
                    self.chase_controls();
                    self.shared.playing.store(true, Ordering::Release);
                    self.retire(Retired::Timeline(timeline));
                }
                self.ack_transport();
            }
            Command::StopOrRewind => {
                if self.playing {
                    self.pause();
                } else {
                    self.stop_keeping_pedals();
                }
                self.ack_transport();
            }
            Command::Update { timeline } => self.update(timeline),
            Command::Pause => self.pause(),
            Command::Resume => {
                if self.timeline.is_some() {
                    self.playing = true;
                    self.chase_controls();
                    self.shared.playing.store(true, Ordering::Release);
                }
            }
            Command::Stop => self.stop(),
            Command::StopKeepingPedals => self.stop_keeping_pedals(),
            Command::Seek(sec) => {
                let sec = sec.max(0.0);
                self.pos_frames = (sec * self.sample_rate) as u64;
                self.release_playback();
                if let Some(timeline) = &self.timeline {
                    self.next_note = timeline.notes.partition_point(|n| n.start < sec);
                    self.next_control = timeline.controls.partition_point(|c| {
                        ((c.time.max(0.0) * self.sample_rate) as u64) < self.pos_frames
                    });
                    self.shared
                        .position_frames
                        .store(self.pos_frames, Ordering::Release);
                }
                if self.playing {
                    self.chase_controls();
                }
            }
            Command::SetLoop(looping) => self.looping = looping,
            Command::SetVolume(volume) => self.volume = volume.clamp(0.0, 2.0),
        }
    }

    fn update(&mut self, timeline: Timeline) {
        let sr = self.sample_rate;
        let pos = self.pos_frames;
        let frame = |t: f64| (t * sr) as u64;
        let covers = |n: &TimedNote| frame(n.start) < pos && frame(n.end) > pos;
        // Notes that started before now. Those after it play as usual.
        let started = timeline.notes.partition_point(|n| frame(n.start) < pos);
        let now = &timeline.notes[..started];

        // Keep a sounding note if the new timeline still has it: same track
        // (by stable id) and key, covering now. Move its end to the new
        // end; stop it otherwise. Nothing here allocates: this runs in the
        // audio callback.
        let ended = &mut self.ended;
        ended.clear();
        self.active.retain_mut(|a| {
            let found = now
                .iter()
                .rev()
                .find(|n| n.track_id == a.track_id && n.key == a.key && covers(n));
            match found {
                Some(n) => {
                    a.end_frame = frame(n.end).max(pos + 1);
                    true
                }
                None => {
                    ended.push((a.route, a.key));
                    false
                }
            }
        });
        self.release_ended();

        // While playing, start edited notes that now cover the playhead but
        // aren't sounding: one dragged back under it, or a new one drawn
        // there. A voice is one (track, key), as on an instrument, so a key
        // that is already sounding isn't started twice. Paused, Resume picks
        // up at `started` like any seek.
        if self.playing {
            for n in now.iter().filter(|n| covers(n)) {
                let sounding = self
                    .active
                    .iter()
                    .any(|a| a.track_id == n.track_id && a.key == n.key);
                // Only start what can be tracked, so every note-on gets its
                // note-off.
                if sounding || self.active.len() == self.active.capacity() {
                    continue;
                }
                let route = self
                    .routes
                    .get(n.track as usize)
                    .copied()
                    .unwrap_or_default();
                if self.slot(route).is_none() {
                    continue;
                }
                self.strike_at(route, n.key, n.velocity, Some(pos));
                self.active.push(ActiveNote {
                    track_id: n.track_id,
                    route,
                    key: n.key,
                    end_frame: frame(n.end).max(pos + 1),
                    struck_at: pos,
                });
            }
        }

        self.next_note = started;
        self.duration_frames = (timeline.duration * sr).ceil() as u64;
        self.shared
            .duration_frames
            .store(self.duration_frames, Ordering::Relaxed);
        if let Some(old) = self.timeline.replace(timeline) {
            self.retire(Retired::Timeline(old));
        }
        if self.playing {
            self.chase_controls();
        } else if let Some(timeline) = &self.timeline {
            self.next_control = timeline
                .controls
                .partition_point(|c| ((c.time.max(0.0) * sr) as u64) < pos);
        }
    }

    /// Send a replaced timeline or route list to the UI thread to be freed. If the
    /// channel is full, hold it (and any earlier ones) until it has room, so the audio
    /// thread never frees one.
    fn retire(&mut self, old: Retired) {
        while let Some(t) = self.retired.pop() {
            if let Err(e) = self.trash.try_send(t) {
                self.retired.push(e.into_inner());
                break;
            }
        }
        if let Err(e) = self.trash.try_send(old) {
            let old = e.into_inner();
            if self.retired.len() < self.retired.capacity() {
                self.retired.push(old);
            } else {
                // `drain` defers retiring commands until there is room, so the
                // callback never gets here; only a direct `apply` (tests) can.
                drop(old);
            }
        }
    }

    fn reset_to_start(&mut self) {
        self.pos_frames = 0;
        self.next_note = 0;
        self.next_control = 0;
        self.release_playback();
        self.shared.position_frames.store(0, Ordering::Release);
    }

    /// Apply queued commands. A command that hands a timeline or route list back
    /// for freeing waits (with everything queued after it, so order is kept) while
    /// the retirement storage is full, rather than be applied and freed here.
    fn drain(&mut self, rx: &mut CommandRx) {
        // Hand held payloads back on every call, even with nothing queued, so the
        // reserve empties as soon as the UI makes room.
        let _ = self.has_retire_room(0);
        let retire_slots = |cmd: &Command| match cmd {
            Command::SetRoutesAndTimeline { .. } => 2,
            Command::Play { .. }
            | Command::TogglePlay { .. }
            | Command::Update { .. }
            | Command::SetRoutes(_)
            | Command::SetRoutesAndInput { .. } => 1,
            _ => 0,
        };
        if let Some(command) = self.deferred.take() {
            let slots = retire_slots(&command);
            if slots > 0 && !self.has_retire_room(slots) {
                self.deferred = Some(command);
                return;
            }
            self.apply(command);
        }
        while let Some(command) = rx.try_recv() {
            let slots = retire_slots(&command);
            if slots > 0 && !self.has_retire_room(slots) {
                self.deferred = Some(command);
                return;
            }
            self.apply(command);
        }
    }

    /// Whether `slots` more replaced payloads can be retired without freeing them here.
    fn has_retire_room(&mut self, slots: usize) -> bool {
        while let Some(t) = self.retired.pop() {
            if let Err(e) = self.trash.try_send(t) {
                self.retired.push(e.into_inner());
                break;
            }
        }
        self.retired.len() + slots <= self.retired.capacity()
    }

    /// Fill a device buffer of `channels` interleaved channels. `render` stops at
    /// MAX_BLOCK, so a larger buffer is rendered in pieces; the meters then report
    /// the loudest of all pieces, not just the last.
    fn fill_output(&mut self, data: &mut [f32], channels: usize) {
        let channels = channels.max(1);
        let frames = data.len() / channels;
        let mut peak = 0.0f32;
        let mut slot_peaks = [0.0f32; MAX_SLOTS];
        let mut rendered = 0usize;
        while rendered < frames {
            let piece = (frames - rendered).min(MAX_BLOCK);
            let (p, slots) = self.render_piece(piece);
            peak = peak.max(p);
            for (max, s) in slot_peaks.iter_mut().zip(slots) {
                *max = max.max(s);
            }
            for frame in 0..piece {
                let l = self.scratch[frame * 2];
                let r = self.scratch[frame * 2 + 1];
                let at = rendered + frame;
                if channels == 1 {
                    data[at] = (l + r) * 0.5;
                } else {
                    data[at * channels] = l;
                    data[at * channels + 1] = r;
                    for ch in 2..channels {
                        data[at * channels + ch] = (l + r) * 0.5;
                    }
                }
            }
            rendered += piece;
        }
        self.publish(peak, slot_peaks);
    }

    /// Render interleaved stereo frames into `scratch` and return that slice.
    fn render(&mut self, frames: usize) -> &[f32] {
        let frames = frames.min(MAX_BLOCK);
        let (peak, slot_peaks) = self.render_piece(frames);
        self.publish(peak, slot_peaks);
        &self.scratch[..frames * 2]
    }

    fn publish(&self, peak: f32, slot_peaks: [f32; MAX_SLOTS]) {
        self.shared
            .position_frames
            .store(self.pos_frames, Ordering::Release);
        self.shared.peak.store(peak.to_bits(), Ordering::Relaxed);
        for (cell, p) in self.shared.slot_peaks.iter().zip(slot_peaks) {
            cell.store(p.to_bits(), Ordering::Relaxed);
        }
    }

    /// Render up to MAX_BLOCK frames into `scratch`; returns the master and slot
    /// peaks without publishing them.
    fn render_piece(&mut self, frames: usize) -> (f32, [f32; MAX_SLOTS]) {
        let frames = frames.min(MAX_BLOCK);
        let mut done = 0usize;
        let mut peak = 0.0f32;
        let mut slot_peaks = [0.0f32; MAX_SLOTS];

        while done < frames {
            let mut chunk = CHUNK.min(frames - done);
            if self.playing {
                let start = self.pos_frames;
                chunk = self.trigger(start, start + chunk as u64);
                let end = start + chunk as u64;
                if end >= self.duration_frames && self.duration_frames > 0 {
                    if self.looping {
                        self.reset_to_start();
                    } else {
                        self.pos_frames = self.duration_frames;
                        self.playing = false;
                        self.release_playback();
                        self.shared.playing.store(false, Ordering::Release);
                    }
                } else {
                    self.pos_frames = end;
                }
            }

            let out = &mut self.scratch[done * 2..(done + chunk) * 2];
            out.fill(0.0);
            let buf = &mut self.slot_buf[..chunk * 2];
            for (index, cell) in self.slots.iter_mut().enumerate() {
                let Some(instrument) = cell else { continue };
                // Every slot runs each chunk, even a silent one: a plugin
                // host's audio ring has to keep draining.
                instrument.process(buf, chunk);
                let gain = if self.bypassed[index] {
                    0.0
                } else {
                    self.gains[index]
                };
                for (mix, sample) in out.iter_mut().zip(buf.iter()) {
                    let s = sample * gain;
                    slot_peaks[index] = slot_peaks[index].max(s.abs());
                    *mix += s;
                }
            }
            if self.click_remaining > 0 {
                let phase_inc =
                    std::f32::consts::TAU * self.click_freq / (self.sample_rate as f32).max(1.0);
                let total = self.click_total.max(1) as f32;
                for frame in 0..chunk {
                    if self.click_remaining == 0 {
                        break;
                    }
                    let env = (self.click_remaining as f32 / total).powi(2);
                    let s = (self.click_phase.sin()
                        + 0.35 * (self.click_phase * 2.0).sin())
                        * env
                        * self.click_gain;
                    out[frame * 2] += s;
                    out[frame * 2 + 1] += s;
                    self.click_phase += phase_inc;
                    if self.click_phase >= std::f32::consts::TAU {
                        self.click_phase -= std::f32::consts::TAU;
                    }
                    self.click_remaining -= 1;
                }
            }
            for sample in out.iter_mut() {
                *sample = (*sample * self.volume).clamp(-1.0, 1.0);
                peak = peak.max(sample.abs());
            }
            done += chunk;
        }
        (peak, slot_peaks)
    }

    /// Dispatch playback events within `[start, end)` and return the sub-block
    /// length (`<= end - start`) to render. When a note struck inside the block
    /// also ends before `end`, the block is shortened to that note's `end_frame`
    /// so it renders audibly and its note-off runs before any later control or
    /// note-on at or after `end_frame`.
    fn trigger(&mut self, start: u64, end: u64) -> usize {
        if self.timeline.is_none() {
            return (end - start) as usize;
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum NextKind {
            NoteOff(usize),
            Control,
            NoteOn,
        }

        let mut limit = end;

        // Dispatch NoteOff, Control, and NoteOn in chronological frame order
        // within `[start, limit)` without allocating. For equal frames,
        // NoteOff (0) < Control (1) < NoteOn (2) so back-to-back notes on the
        // same key retrigger cleanly and a same-tick repedal releases the old
        // chord before catching the new one.
        loop {
            while let Some(ctrl) = self
                .timeline
                .as_ref()
                .and_then(|t| t.controls.get(self.next_control))
            {
                let f = (ctrl.time.max(0.0) * self.sample_rate) as u64;
                if f < start {
                    self.next_control += 1;
                } else {
                    break;
                }
            }
            while let Some(note) = self
                .timeline
                .as_ref()
                .and_then(|t| t.notes.get(self.next_note))
            {
                let f = (note.start.max(0.0) * self.sample_rate) as u64;
                if f < start {
                    self.next_note += 1;
                } else {
                    break;
                }
            }

            let mut best: Option<(u64, u8, NextKind)> = None;
            for (idx, note) in self.active.iter().enumerate() {
                if note.end_frame <= limit && note.struck_at < start {
                    let cand = (note.end_frame, 0u8, NextKind::NoteOff(idx));
                    if best.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
                        best = Some(cand);
                    }
                }
            }
            if let Some(ctrl) = self
                .timeline
                .as_ref()
                .and_then(|t| t.controls.get(self.next_control))
            {
                let f = (ctrl.time.max(0.0) * self.sample_rate) as u64;
                if f < limit {
                    let cand = (f, 1u8, NextKind::Control);
                    if best.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
                        best = Some(cand);
                    }
                }
            }
            if let Some(note) = self
                .timeline
                .as_ref()
                .and_then(|t| t.notes.get(self.next_note))
            {
                let f = (note.start.max(0.0) * self.sample_rate) as u64;
                if f < limit {
                    let cand = (f, 2u8, NextKind::NoteOn);
                    if best.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
                        best = Some(cand);
                    }
                }
            }

            let Some((_, _, kind)) = best else {
                break;
            };
            match kind {
                NextKind::NoteOff(idx) => {
                    let note = self.active.remove(idx);
                    self.release(note.route, note.key);
                }
                NextKind::Control => {
                    let ctrl = self.timeline.as_ref().unwrap().controls[self.next_control];
                    self.next_control += 1;
                    let route = self.route(ctrl.track);
                    if ctrl.controller == CC_SUSTAIN {
                        let slot = route.slot as usize;
                        let ch = (route.channel & 15) as usize;
                        if slot < MAX_SLOTS {
                            self.playback_sustain[slot][ch] = ctrl.value.min(127);
                            self.sync_sustain(route);
                        }
                    } else if let Some(i) = self.slot(route) {
                        i.control_change(
                            route.channel,
                            ctrl.controller.min(127),
                            ctrl.value.min(127),
                        );
                    }
                }
                NextKind::NoteOn => {
                    let note = self.timeline.as_ref().unwrap().notes[self.next_note];
                    self.next_note += 1;
                    let note_start = (note.start.max(0.0) * self.sample_rate) as u64;
                    let route = self
                        .routes
                        .get(note.track as usize)
                        .copied()
                        .unwrap_or_default();
                    // At the cap, drop the note rather than grow `active` here.
                    if self.active.len() == self.active.capacity() {
                        continue;
                    }
                    if self.slot(route).is_none() {
                        continue;
                    }
                    self.strike_at(route, note.key, note.velocity, Some(start));
                    let note_end = ((note.end * self.sample_rate) as u64).max(note_start + 1);
                    if note_end < limit {
                        limit = note_end;
                    }
                    self.active.push(ActiveNote {
                        track_id: note.track_id,
                        route,
                        key: note.key,
                        end_frame: note_end,
                        struck_at: note_start,
                    });
                }
            }
        }
        (limit - start) as usize
    }
}

/// Shared state driven by either the live audio stream or [`NullClock`].
///
/// Keeping `Core` and `CommandRx` together lets ownership pass cleanly between
/// a real output stream and the silent fallback when a device is lost and later
/// recovered, without rebuilding slots, routes, or the playhead.
struct Driver {
    core: Core,
    rx: CommandRx,
}

trait ActiveStream: Send {}
impl ActiveStream for cpal::Stream {}

struct OpenedStream {
    stream: Box<dyn ActiveStream>,
    sample_rate: u32,
    name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ProbeOutcome {
    Unavailable,
    Ready,
    SampleRateMismatch { device: String, default_rate: u32 },
}

enum ReopenResult {
    Opened(OpenedStream),
    Unavailable,
    SampleRateMismatch { device: String, default_rate: u32 },
    Failed(String),
}

struct EventSink {
    stream_gen: u64,
    shared: Arc<Shared>,
    lost: Arc<AtomicBool>,
    tx: crossbeam_channel::Sender<(u64, OutputEvent)>,
}

impl EventSink {
    fn emit(&self, event: OutputEvent) {
        if event == OutputEvent::Glitch {
            self.shared.glitches.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if event == OutputEvent::Lost {
            self.lost.store(true, Ordering::Release);
        }
        let _ = self.tx.try_send((self.stream_gen, event));
    }
}

trait OutputBackend: Send + Sync {
    fn open_initial(&self, driver: Arc<Mutex<Driver>>, sink: EventSink) -> Result<OpenedStream>;

    fn probe(&self, sample_rate: u32) -> ProbeOutcome;

    fn open_at_rate(
        &self,
        sample_rate: u32,
        driver: Arc<Mutex<Driver>>,
        sink: EventSink,
    ) -> ReopenResult;
}

struct NullClock {
    stop_tx: crossbeam_channel::Sender<()>,
    handle: Option<JoinHandle<()>>,
}

impl NullClock {
    fn start(driver: Arc<Mutex<Driver>>, sample_rate: u32) -> Self {
        let (stop_tx, stop_rx) = crossbeam_channel::bounded::<()>(1);
        let handle = thread::Builder::new()
            .name("mujica-silent-clock".into())
            .spawn(move || {
                let start = Instant::now();
                let mut produced_frames = 0u64;
                loop {
                    {
                        let mut driver = driver.lock();
                        let Driver { core, rx } = &mut *driver;
                        core.drain(rx);
                    }
                    let elapsed = start.elapsed().as_secs_f64();
                    let target = (elapsed * sample_rate as f64) as u64;
                    let max_catchup = (SILENT_BLOCK * MAX_SILENT_CATCHUP_BLOCKS) as u64;
                    if target.saturating_sub(produced_frames) > max_catchup {
                        produced_frames = target.saturating_sub(SILENT_BLOCK as u64);
                    }
                    let mut blocks = 0;
                    while produced_frames < target && blocks < MAX_SILENT_CATCHUP_BLOCKS {
                        produced_frames += SILENT_BLOCK as u64;
                        let mut driver = driver.lock();
                        let Driver { core, rx } = &mut *driver;
                        core.drain(rx);
                        core.render(SILENT_BLOCK);
                        blocks += 1;
                    }
                    match stop_rx.recv_timeout(SILENT_TICK) {
                        Ok(()) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                    }
                }
            })
            .expect("failed to spawn silent clock");
        Self {
            stop_tx,
            handle: Some(handle),
        }
    }
}

impl Drop for NullClock {
    fn drop(&mut self) {
        let _ = self.stop_tx.try_send(());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct DeviceProbe {
    stop_tx: crossbeam_channel::Sender<()>,
    handle: Option<JoinHandle<()>>,
    latest: Arc<Mutex<Option<ProbeOutcome>>>,
}

impl DeviceProbe {
    fn start(backend: Arc<dyn OutputBackend>, sample_rate: u32, interval: Duration) -> Self {
        let (stop_tx, stop_rx) = crossbeam_channel::bounded::<()>(1);
        let latest = Arc::new(Mutex::new(None));
        let thread_latest = latest.clone();
        let handle = thread::Builder::new()
            .name("mujica-audio-probe".into())
            .spawn(move || {
                loop {
                    match stop_rx.recv_timeout(interval) {
                        Ok(()) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
                        Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                    }
                    let outcome = backend.probe(sample_rate);
                    *thread_latest.lock() = Some(outcome);
                }
            })
            .expect("failed to spawn audio device probe");
        Self {
            stop_tx,
            handle: Some(handle),
            latest,
        }
    }

    fn take(&self) -> Option<ProbeOutcome> {
        self.latest.lock().take()
    }
}

impl Drop for DeviceProbe {
    fn drop(&mut self) {
        let _ = self.stop_tx.try_send(());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub struct AudioEngine {
    shared: Arc<Shared>,
    tx: CommandTx,
    driver: Arc<Mutex<Driver>>,
    backend: Arc<dyn OutputBackend>,
    probe_interval: Duration,
    probe: Option<DeviceProbe>,
    stream: Option<Box<dyn ActiveStream>>,
    null_clock: Option<NullClock>,
    stream_gen: u64,
    stream_lost: Option<Arc<AtomicBool>>,
    sample_rate: u32,
    output: String,
    raw_event_tx: crossbeam_channel::Sender<(u64, OutputEvent)>,
    raw_events: crossbeam_channel::Receiver<(u64, OutputEvent)>,
    queued_events: Vec<OutputEvent>,
    last_mismatch: Option<(String, u32)>,
    last_reopen_error: Option<String>,
    trash: crossbeam_channel::Receiver<Retired>,
    /// How many `TogglePlay` / `StopOrRewind` were sent (see `transport_done`).
    transport_sent: AtomicU64,
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        // Stop background drivers explicitly before `driver` and channels drop
        // so no thread outlives the engine or races teardown.
        self.probe = None;
        self.stream = None;
        self.null_clock = None;
    }
}

impl AudioEngine {
    /// Open the default output. Every instrument slot starts empty; fill
    /// them with [`AudioEngine::set_slot`].
    pub fn new() -> Self {
        Self::with_backend(Arc::new(CpalBackend), PROBE_INTERVAL)
    }

    fn with_backend(backend: Arc<dyn OutputBackend>, probe_interval: Duration) -> Self {
        let shared = Arc::new(Shared {
            position_frames: AtomicU64::new(0),
            duration_frames: AtomicU64::new(0),
            playing: AtomicBool::new(false),
            peak: AtomicU32::new(0),
            slot_peaks: std::array::from_fn(|_| AtomicU32::new(0)),
            sample_rate: AtomicU32::new(48_000),
            glitches: AtomicU32::new(0),
            transport_done: AtomicU64::new(0),
        });
        let (raw_event_tx, raw_events) = crossbeam_channel::bounded(RAW_EVENT_CAP);
        let (tx, rx) = command_channel(COMMAND_CAP);
        let (trash_tx, trash) = crossbeam_channel::bounded::<Retired>(8);
        let driver = Arc::new(Mutex::new(Driver {
            core: Core::new(48_000, shared.clone(), trash_tx),
            rx,
        }));

        let initial_gen = 1;
        let initial_lost = Arc::new(AtomicBool::new(false));
        let sink = EventSink {
            stream_gen: initial_gen,
            shared: shared.clone(),
            lost: initial_lost.clone(),
            tx: raw_event_tx.clone(),
        };

        // Try the default output device first.
        match backend.open_initial(driver.clone(), sink) {
            Ok(opened) => {
                shared
                    .sample_rate
                    .store(opened.sample_rate, Ordering::Relaxed);
                Self {
                    shared,
                    tx,
                    driver,
                    backend,
                    probe_interval,
                    probe: None,
                    stream: Some(opened.stream),
                    null_clock: None,
                    stream_gen: initial_gen,
                    stream_lost: Some(initial_lost),
                    sample_rate: opened.sample_rate,
                    output: opened.name,
                    raw_event_tx,
                    raw_events,
                    queued_events: Vec::new(),
                    last_mismatch: None,
                    last_reopen_error: None,
                    trash,
                    transport_sent: AtomicU64::new(0),
                }
            }
            Err(err) => {
                // No device: keep a real-time clock, run the synth silently,
                // and watch for a device to come back.
                eprintln!("no audio output device ({err}); running silent clock");
                let sample_rate = 48_000;
                shared.sample_rate.store(sample_rate, Ordering::Relaxed);
                driver.lock().core.sample_rate = sample_rate as f64;
                let null_clock = NullClock::start(driver.clone(), sample_rate);
                let probe = DeviceProbe::start(backend.clone(), sample_rate, probe_interval);
                Self {
                    shared,
                    tx,
                    driver,
                    backend,
                    probe_interval,
                    probe: Some(probe),
                    stream: None,
                    null_clock: Some(null_clock),
                    stream_gen: initial_gen + 1,
                    stream_lost: None,
                    sample_rate,
                    output: SILENT_NO_DEVICE_LABEL.to_string(),
                    raw_event_tx,
                    raw_events,
                    queued_events: Vec::new(),
                    last_mismatch: None,
                    last_reopen_error: None,
                    trash,
                    transport_sent: AtomicU64::new(0),
                }
            }
        }
    }

    fn make_event_sink(&self, stream_gen: u64, lost: Arc<AtomicBool>) -> EventSink {
        EventSink {
            stream_gen,
            shared: self.shared.clone(),
            lost,
            tx: self.raw_event_tx.clone(),
        }
    }

    fn stream_is_lost(&self) -> bool {
        self.stream_lost
            .as_ref()
            .is_some_and(|lost| lost.load(Ordering::Acquire))
    }

    fn start_silent_clock(&mut self) {
        if self.null_clock.is_none() {
            self.null_clock = Some(NullClock::start(self.driver.clone(), self.sample_rate));
        }
    }

    fn start_probe(&mut self) {
        if self.probe.is_none() {
            self.probe = Some(DeviceProbe::start(
                self.backend.clone(),
                self.sample_rate,
                self.probe_interval,
            ));
        }
    }

    fn enter_silent_after_loss(&mut self) {
        // Drop the dead stream before touching `driver` or starting NullClock
        // so the two never overlap.
        self.stream = None;
        self.stream_lost = None;
        self.stream_gen += 1;
        self.output = NO_OUTPUT_LABEL.to_string();
        self.last_mismatch = None;
        self.last_reopen_error = None;

        // Drain everything queued before the device died (including any waiting
        // `SetSlot` ack and any commands deferred while retirement storage was
        // full), then pause playback while keeping playhead and pedals.
        {
            let mut driver = self.driver.lock();
            let Driver { core, rx } = &mut *driver;
            loop {
                self.reclaim();
                core.drain(rx);
                if core.deferred.is_none() {
                    break;
                }
            }
            core.pause();
        }
        self.reclaim();

        self.start_silent_clock();
        self.start_probe();
    }

    fn handle_stream_lost(&mut self) {
        if self.stream.is_none() {
            return;
        }
        self.enter_silent_after_loss();
        self.queued_events.push(OutputEvent::Lost);
    }

    fn report_rate_mismatch(
        &mut self,
        device: String,
        default_rate: u32,
        out: &mut Vec<OutputEvent>,
    ) {
        self.output = SILENT_MISMATCH_LABEL.to_string();
        let key = (device.clone(), default_rate);
        if self.last_mismatch.as_ref() != Some(&key) {
            self.last_mismatch = Some(key);
            out.push(OutputEvent::SampleRateMismatch {
                device,
                device_rate: default_rate,
                engine_rate: self.sample_rate,
            });
        }
    }

    fn poll_probe(&mut self, out: &mut Vec<OutputEvent>) {
        let Some(outcome) = self.probe.as_ref().and_then(DeviceProbe::take) else {
            return;
        };
        match outcome {
            ProbeOutcome::Unavailable => {
                self.last_mismatch = None;
                self.last_reopen_error = None;
                if self.output == SILENT_MISMATCH_LABEL {
                    self.output = NO_OUTPUT_LABEL.to_string();
                }
            }
            ProbeOutcome::SampleRateMismatch {
                device,
                default_rate,
            } => {
                self.last_reopen_error = None;
                self.report_rate_mismatch(device, default_rate, out);
            }
            ProbeOutcome::Ready => {
                self.try_reopen(out);
            }
        }
    }

    fn try_reopen(&mut self, out: &mut Vec<OutputEvent>) {
        // Stop NullClock first so it never competes with the new stream.
        self.null_clock = None;
        // Clear any stale mismatch label before attempting to reopen; the
        // mismatch branch restores it if a mismatch is confirmed again.
        self.output = NO_OUTPUT_LABEL.to_string();

        // Allocate a fresh generation up front so even a failed stream's late
        // events can never collide with a future stream.
        self.stream_gen += 1;
        let stream_gen = self.stream_gen;
        let lost_flag = Arc::new(AtomicBool::new(false));
        let sink = self.make_event_sink(stream_gen, lost_flag.clone());

        match self
            .backend
            .open_at_rate(self.sample_rate, self.driver.clone(), sink)
        {
            ReopenResult::Opened(opened) => {
                self.stream_lost = Some(lost_flag);
                self.stream = Some(opened.stream);
                self.probe = None;
                self.last_mismatch = None;
                self.last_reopen_error = None;
                self.output = opened.name.clone();
                out.push(OutputEvent::Recovered {
                    device: opened.name,
                });
            }
            ReopenResult::SampleRateMismatch {
                device,
                default_rate,
            } => {
                self.start_silent_clock();
                self.last_reopen_error = None;
                self.report_rate_mismatch(device, default_rate, out);
            }
            ReopenResult::Unavailable => {
                self.start_silent_clock();
                self.last_mismatch = None;
                self.last_reopen_error = None;
            }
            ReopenResult::Failed(message) => {
                self.start_silent_clock();
                self.last_mismatch = None;
                if self.last_reopen_error.as_deref() != Some(message.as_str()) {
                    self.last_reopen_error = Some(message.clone());
                    out.push(OutputEvent::Error(message));
                }
            }
        }
    }

    /// Whether the engine is currently running on the silent clock (no live
    /// output stream).
    pub fn is_silent(&self) -> bool {
        self.stream.is_none()
    }

    pub fn status(&self) -> EngineStatus {
        // The UI reads this every frame, so retired payloads are freed even when it
        // sends nothing, and a command the callback held back for room goes through.
        self.reclaim();
        let sample_rate = self.shared.sample_rate.load(Ordering::Relaxed);
        EngineStatus {
            playing: self.shared.playing.load(Ordering::Acquire),
            position: self.shared.position_frames.load(Ordering::Acquire) as f64
                / sample_rate.max(1) as f64,
            duration: self.shared.duration_frames.load(Ordering::Relaxed) as f64
                / sample_rate.max(1) as f64,
            peak: f32::from_bits(self.shared.peak.load(Ordering::Relaxed)),
            slot_peaks: std::array::from_fn(|i| {
                f32::from_bits(self.shared.slot_peaks[i].load(Ordering::Relaxed))
            }),
            sample_rate,
            output: self.output.clone(),
            sample_accurate: self.stream.is_some(),
            glitches: self.shared.glitches.load(Ordering::Relaxed),
        }
    }

    /// Output events since the last call. Handles device loss (switching to the
    /// silent clock), automatic recovery when a matching device returns, and
    /// route changes. Call once per UI frame.
    pub fn drain_output_events(&mut self) -> Vec<OutputEvent> {
        let mut out = std::mem::take(&mut self.queued_events);
        let mut saw_lost = self.stream_is_lost();

        for (event_gen, event) in self.raw_events.try_iter() {
            if event_gen != self.stream_gen {
                continue;
            }
            match event {
                OutputEvent::Lost => saw_lost = true,
                OutputEvent::Rerouted { ref device } => {
                    self.output = device.clone();
                    out.push(event);
                }
                other => out.push(other),
            }
        }

        if saw_lost && self.stream.is_some() {
            self.enter_silent_after_loss();
            out.push(OutputEvent::Lost);
        }

        if self.stream.is_none() {
            self.poll_probe(&mut out);
        }

        out
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// A cloneable command sender, used by the MIDI callback to reach the audio
    /// thread without going through the UI at 60 fps. Sending never blocks.
    pub fn sender(&self) -> CommandTx {
        self.tx.clone()
    }

    /// Free the timelines and route lists the audio thread swapped out.
    fn reclaim(&self) {
        while self.trash.try_recv().is_ok() {}
    }

    pub fn send(&self, command: Command) {
        self.reclaim();
        let _ = self.tx.send(command);
    }

    pub fn note_on(&self, key: u8, velocity: u8) {
        self.send(Command::NoteOn { key, velocity });
    }

    pub fn note_off(&self, key: u8) {
        self.send(Command::NoteOff { key });
    }

    pub fn sustain(&self, value: u8) {
        self.send(Command::Sustain(value.min(127)));
    }

    pub fn typing_sustain(&self, down: bool) {
        self.send(Command::TypingSustain(down));
    }

    pub fn play(&self, timeline: Timeline, from: f64) {
        self.send(Command::Play { timeline, from });
    }

    /// Play / Pause; see [`Command::TogglePlay`]. Returns a ticket for
    /// [`transport_applied`](Self::transport_applied).
    pub fn toggle_play(&self, timeline: Timeline) -> u64 {
        self.send(Command::TogglePlay { timeline });
        self.transport_sent.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Stop, or go back to the start if stopped; see [`Command::StopOrRewind`].
    /// Returns a ticket for [`transport_applied`](Self::transport_applied).
    pub fn stop_or_rewind(&self) -> u64 {
        self.send(Command::StopOrRewind);
        self.transport_sent.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Whether the transport command with this ticket (and every one before
    /// it) has been applied, so [`status`](Self::status) shows its result.
    pub fn transport_applied(&self, ticket: u64) -> bool {
        self.shared.transport_done.load(Ordering::Acquire) >= ticket
    }

    /// Replace what plays with an edited timeline; see [`Command::Update`].
    pub fn update(&self, timeline: Timeline) {
        self.send(Command::Update { timeline });
    }

    pub fn pause(&self) {
        self.send(Command::Pause);
    }

    pub fn resume(&self) {
        self.send(Command::Resume);
    }

    pub fn stop(&self) {
        self.send(Command::Stop);
    }

    /// Stop, keeping the pedals that are down (see [`Command::StopKeepingPedals`]).
    pub fn stop_keeping_pedals(&self) {
        self.send(Command::StopKeepingPedals);
    }

    pub fn seek(&self, sec: f64) {
        self.send(Command::Seek(sec));
    }

    pub fn set_loop(&self, looping: bool) {
        self.send(Command::SetLoop(looping));
    }

    pub fn set_volume(&self, volume: f32) {
        self.send(Command::SetVolume(volume));
    }

    /// Put `instrument` in `slot` (None empties it). Waits for the audio
    /// thread to release the previous one, so the caller may then drop the
    /// last reference to its plugin host on the UI thread.
    pub fn set_slot(&mut self, slot: u8, instrument: Option<Box<dyn Instrument>>) {
        if self.stream_is_lost() {
            self.handle_stream_lost();
        }
        let (ack_tx, ack_rx) = crossbeam_channel::bounded(1);
        let command = Command::SetSlot {
            slot,
            instrument,
            ack: Some(ack_tx),
        };
        if self.tx.send(command).is_err() {
            return; // The audio thread is gone.
        }
        // Keep freeing retired payloads while waiting: the callback may be holding
        // a retiring command (and this one behind it) until there is room.
        let deadline = Instant::now() + Duration::from_millis(750);
        while Instant::now() < deadline {
            self.reclaim();
            if self.stream_is_lost() {
                self.handle_stream_lost();
            }
            match ack_rx.recv_timeout(Duration::from_millis(5)) {
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                // Acknowledged, or dropped unapplied with the audio thread.
                _ => return,
            }
        }
    }
}

/// Commands the bounded queue holds. The callback drains it every block, so it
/// only fills if the device stops calling back.
const COMMAND_CAP: usize = 1024;

/// The audio thread's command queue, as the senders see it.
///
/// Commands go to a bounded queue, so in normal use the audio callback never
/// calls the allocator (crossbeam's unbounded channel frees a block about every
/// 31 messages on the receiving side). Nothing is ever dropped or blocks the
/// sender, though: losing a note-off, pedal-up, `Stop` or `SetSlot` would leave
/// state stuck. When the bounded queue is full, commands go to an unbounded
/// overflow queue instead, and keep going there until the audio thread has
/// taken them all, so each sender's commands stay in order. Only that rare case
/// (a stalled device) touches the allocator on the audio side.
#[derive(Clone)]
pub struct CommandTx {
    fast: crossbeam_channel::Sender<(u64, Command)>,
    overflow: crossbeam_channel::Sender<(u64, Command)>,
    pending: Arc<AtomicUsize>,
    /// Numbers commands as they are sent, so the receiver can merge the two
    /// queues back into each sender's order.
    seq: Arc<AtomicU64>,
}

/// The audio thread went away; the command was not queued.
#[derive(Debug)]
pub struct Disconnected;

impl CommandTx {
    /// Queue `command`. Never blocks and never drops it.
    pub fn send(&self, command: Command) -> Result<(), Disconnected> {
        let item = (self.seq.fetch_add(1, Ordering::AcqRel), command);
        let item = if self.pending.load(Ordering::Acquire) == 0 {
            match self.fast.try_send(item) {
                Ok(()) => return Ok(()),
                Err(crossbeam_channel::TrySendError::Disconnected(_)) => return Err(Disconnected),
                Err(crossbeam_channel::TrySendError::Full(item)) => item,
            }
        } else {
            item
        };
        // Count it before it can be received, so later sends follow it here.
        self.pending.fetch_add(1, Ordering::AcqRel);
        self.overflow.send(item).map_err(|_| {
            self.pending.fetch_sub(1, Ordering::AcqRel);
            Disconnected
        })
    }
}

/// The audio thread's end of [`CommandTx`].
///
/// It holds the next command of each queue and hands out the lower-numbered one.
/// A sender's commands are numbered in the order it sends them, and one that went
/// to the bounded queue before another went to overflow was in the bounded queue
/// before that one could be received. So after taking from overflow the receiver
/// looks at the bounded queue again before choosing: an older command from the
/// same sender cannot be passed over, however the threads interleave.
pub(crate) struct CommandRx {
    fast: crossbeam_channel::Receiver<(u64, Command)>,
    overflow: crossbeam_channel::Receiver<(u64, Command)>,
    pending: Arc<AtomicUsize>,
    next_fast: Option<(u64, Command)>,
    next_overflow: Option<(u64, Command)>,
}

impl CommandRx {
    fn pull_overflow(&mut self) {
        if self.next_overflow.is_none() {
            self.next_overflow = self.overflow.try_recv().ok();
        }
    }

    fn pull_fast(&mut self) {
        if self.next_fast.is_none() {
            self.next_fast = self.fast.try_recv().ok();
        }
    }

    /// The lower-numbered of the held commands.
    fn pop(&mut self) -> Option<Command> {
        let take_fast = match (&self.next_fast, &self.next_overflow) {
            (Some(f), Some(o)) => f.0 < o.0,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => return None,
        };
        if take_fast {
            self.next_fast.take().map(|(_, c)| c)
        } else {
            self.pending.fetch_sub(1, Ordering::AcqRel);
            self.next_overflow.take().map(|(_, c)| c)
        }
    }

    /// The next command, in each sender's order. Overflow first, then the bounded
    /// queue: see the type's docs for why this order matters.
    fn try_recv(&mut self) -> Option<Command> {
        self.pull_overflow();
        self.pull_fast();
        self.pop()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.fast.is_empty()
            && self.overflow.is_empty()
            && self.next_fast.is_none()
            && self.next_overflow.is_none()
    }
}

fn command_channel(cap: usize) -> (CommandTx, CommandRx) {
    let (fast_tx, fast) = crossbeam_channel::bounded(cap);
    let (overflow_tx, overflow) = crossbeam_channel::unbounded();
    let pending = Arc::new(AtomicUsize::new(0));
    (
        CommandTx {
            fast: fast_tx,
            overflow: overflow_tx,
            pending: pending.clone(),
            seq: Arc::new(AtomicU64::new(0)),
        },
        CommandRx {
            fast,
            overflow,
            pending,
            next_fast: None,
            next_overflow: None,
        },
    )
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Map a cpal stream error to what Mujica cares about.
fn classify(err: &cpal::Error) -> OutputEvent {
    use cpal::ErrorKind;
    match err.kind() {
        // cpal has already rerouted the stream; the new device is the default.
        ErrorKind::DeviceChanged => OutputEvent::Rerouted {
            device: default_output_name().unwrap_or_else(|| "default output".to_string()),
        },
        ErrorKind::DeviceNotAvailable
        | ErrorKind::StreamInvalidated
        | ErrorKind::HostUnavailable => OutputEvent::Lost,
        ErrorKind::Xrun => OutputEvent::Glitch,
        _ => OutputEvent::Error(err.to_string()),
    }
}

fn default_output_name() -> Option<String> {
    let device = cpal::default_host().default_output_device()?;
    device.description().ok().map(|d| d.name().to_string())
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "Default output".to_string())
}

enum MatchedConfig {
    Matched { channels: u16 },
    SampleRateMismatch { default_rate: u32 },
    Unsupported,
}

fn choose_config_at_rate(device: &cpal::Device, target_rate: u32) -> MatchedConfig {
    let mut fallback_rate = None;
    if let Ok(default) = device.default_output_config()
        && default.sample_format() == cpal::SampleFormat::F32
        && default.channels() >= 1
    {
        if default.sample_rate() == target_rate {
            return MatchedConfig::Matched {
                channels: default.channels(),
            };
        }
        fallback_rate = Some(default.sample_rate());
    }

    if let Ok(configs) = device.supported_output_configs() {
        let mut best_channels: Option<u16> = None;
        let mut any_f32_rate: Option<u32> = None;
        for range in configs {
            if range.sample_format() != cpal::SampleFormat::F32 || range.channels() < 1 {
                continue;
            }
            if any_f32_rate.is_none() {
                any_f32_rate = Some(range.max_sample_rate());
            }
            if range.min_sample_rate() <= target_rate && target_rate <= range.max_sample_rate() {
                let ch = range.channels();
                let better = match best_channels {
                    None => true,
                    Some(cur) => (ch != 2, ch < 2, ch) < (cur != 2, cur < 2, cur),
                };
                if better {
                    best_channels = Some(ch);
                }
            }
        }
        if let Some(channels) = best_channels {
            return MatchedConfig::Matched { channels };
        }
        if fallback_rate.is_none() {
            fallback_rate = any_f32_rate;
        }
    }

    match fallback_rate {
        Some(default_rate) => MatchedConfig::SampleRateMismatch { default_rate },
        None => MatchedConfig::Unsupported,
    }
}

fn build_cpal_stream(
    device: &cpal::Device,
    sample_rate: u32,
    channels: u16,
    driver: Arc<Mutex<Driver>>,
    sink: EventSink,
) -> Result<cpal::Stream> {
    let config = cpal::StreamConfig {
        channels,
        sample_rate,
        buffer_size: cpal::BufferSize::Default,
    };
    let err_fn = move |err: cpal::Error| {
        sink.emit(classify(&err));
    };
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [f32], _| {
                let Some(mut driver) = driver.try_lock() else {
                    data.fill(0.0);
                    return;
                };
                let Driver { core, rx } = &mut *driver;
                core.drain(rx);
                core.fill_output(data, channels as usize);
            },
            err_fn,
            None,
        )
        .context("failed to build output stream")?;
    stream.play().context("failed to start audio stream")?;
    Ok(stream)
}

struct CpalBackend;

impl OutputBackend for CpalBackend {
    fn open_initial(&self, driver: Arc<Mutex<Driver>>, sink: EventSink) -> Result<OpenedStream> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .context("no default audio output device")?;
        let name = device_name(&device);
        let supported = device
            .default_output_config()
            .context("no default output config")?;
        if supported.sample_format() != cpal::SampleFormat::F32 {
            anyhow::bail!("default output does not support f32 samples");
        }
        if supported.channels() < 1 {
            anyhow::bail!("output device has no channels");
        }
        let sample_rate = supported.sample_rate();
        let channels = supported.channels();
        driver.lock().core.sample_rate = sample_rate as f64;
        let stream = build_cpal_stream(&device, sample_rate, channels, driver, sink)?;
        Ok(OpenedStream {
            stream: Box::new(stream),
            sample_rate,
            name,
        })
    }

    fn probe(&self, sample_rate: u32) -> ProbeOutcome {
        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            return ProbeOutcome::Unavailable;
        };
        let name = device_name(&device);
        match choose_config_at_rate(&device, sample_rate) {
            MatchedConfig::Matched { .. } => ProbeOutcome::Ready,
            MatchedConfig::SampleRateMismatch { default_rate } => {
                ProbeOutcome::SampleRateMismatch {
                    device: name,
                    default_rate,
                }
            }
            MatchedConfig::Unsupported => ProbeOutcome::Unavailable,
        }
    }

    fn open_at_rate(
        &self,
        sample_rate: u32,
        driver: Arc<Mutex<Driver>>,
        sink: EventSink,
    ) -> ReopenResult {
        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            return ReopenResult::Unavailable;
        };
        let name = device_name(&device);
        match choose_config_at_rate(&device, sample_rate) {
            MatchedConfig::Matched { channels } => {
                match build_cpal_stream(&device, sample_rate, channels, driver, sink) {
                    Ok(stream) => ReopenResult::Opened(OpenedStream {
                        stream: Box::new(stream),
                        sample_rate,
                        name,
                    }),
                    Err(err) => ReopenResult::Failed(format!("{err:#}")),
                }
            }
            MatchedConfig::SampleRateMismatch { default_rate } => {
                ReopenResult::SampleRateMismatch {
                    device: name,
                    default_rate,
                }
            }
            MatchedConfig::Unsupported => ReopenResult::Unavailable,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cpal::ErrorKind;

    type Log = Arc<parking_lot::Mutex<Vec<(u8, u8, bool)>>>;

    /// Records (channel, key, on) and outputs a constant 0.5.
    struct Probe(Log);

    impl Instrument for Probe {
        fn note_on(&mut self, channel: u8, key: u8, _velocity: u8) {
            self.0.lock().push((channel, key, true));
        }
        fn note_off(&mut self, channel: u8, key: u8) {
            self.0.lock().push((channel, key, false));
        }
        fn all_notes_off(&mut self) {}
        fn set_sustain(&mut self, _channel: u8, _down: bool) {}
        fn process(&mut self, out: &mut [f32], frames: usize) {
            out[..frames * 2].fill(0.5);
        }
        fn name(&self) -> &str {
            "probe"
        }
    }

    fn core() -> Core {
        let shared = Arc::new(Shared {
            position_frames: AtomicU64::new(0),
            duration_frames: AtomicU64::new(0),
            playing: AtomicBool::new(false),
            peak: AtomicU32::new(0),
            slot_peaks: std::array::from_fn(|_| AtomicU32::new(0)),
            sample_rate: AtomicU32::new(48_000),
            glitches: AtomicU32::new(0),
            transport_done: AtomicU64::new(0),
        });
        // Tests keep the receiver alive so swapped timelines queue up.
        let (trash, keep) = crossbeam_channel::bounded::<Retired>(8);
        std::mem::forget(keep);
        Core::new(48_000, shared, trash)
    }

    fn note(track: u16, key: u8, start: f64) -> TimedNote {
        TimedNote {
            key,
            velocity: 100,
            channel: 0,
            track,
            track_id: 100 + track as u64,
            start,
            end: start + 0.01,
            hand: None,
            voice: 0,
        }
    }

    #[test]
    fn tracks_play_on_their_slot_and_channel_with_their_gain() {
        let mut c = core();
        let (piano, kontakt): (Log, Log) = Default::default();
        for (slot, log) in [(1u8, &piano), (2, &kontakt)] {
            c.apply(Command::SetSlot {
                slot,
                instrument: Some(Box::new(Probe(log.clone()))),
                ack: None,
            });
        }
        // Track 0 on its own piano; tracks 1 and 2 share Kontakt on ch 2 and 3.
        c.apply(Command::SetRoutes(vec![
            Route {
                slot: 1,
                channel: 0,
            },
            Route {
                slot: 2,
                channel: 1,
            },
            Route {
                slot: 2,
                channel: 2,
            },
        ]));
        c.apply(Command::SetSlotGain { slot: 1, gain: 0.5 });
        c.apply(Command::SetVolume(1.0));
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![note(0, 60, 0.0), note(1, 40, 0.0), note(2, 72, 0.0)],
                controls: Vec::new(),
                duration: 1.0,
            },
            from: 0.0,
        });
        let out = c.render(2048).to_vec();
        assert_eq!(*piano.lock(), vec![(0, 60, true), (0, 60, false)]);
        assert_eq!(
            *kontakt.lock(),
            vec![(1, 40, true), (2, 72, true), (1, 40, false), (2, 72, false)]
        );
        // 0.5 * 0.5 from the piano plus 0.5 from Kontakt.
        assert!((out[0] - 0.75).abs() < 1e-6, "{}", out[0]);
        let peaks = &c.shared.slot_peaks;
        assert_eq!(f32::from_bits(peaks[1].load(Ordering::Relaxed)), 0.25);
        assert_eq!(f32::from_bits(peaks[2].load(Ordering::Relaxed)), 0.5);
    }

    #[test]
    fn live_note_off_follows_its_note_on_after_the_input_moves() {
        let mut c = core();
        let (a, b): (Log, Log) = Default::default();
        c.apply(Command::SetSlot {
            slot: 0,
            instrument: Some(Box::new(Probe(a.clone()))),
            ack: None,
        });
        c.apply(Command::SetSlot {
            slot: 1,
            instrument: Some(Box::new(Probe(b.clone()))),
            ack: None,
        });
        c.apply(Command::SetRoutes(vec![
            Route {
                slot: 0,
                channel: 0,
            },
            Route {
                slot: 1,
                channel: 4,
            },
        ]));
        c.apply(Command::SetInput(1));
        c.apply(Command::NoteOn {
            key: 60,
            velocity: 90,
        });
        c.apply(Command::SetInput(0));
        c.apply(Command::NoteOff { key: 60 });
        assert!(a.lock().is_empty());
        assert_eq!(*b.lock(), vec![(4, 60, true), (4, 60, false)]);
    }

    #[test]
    fn route_changes_and_glitches_are_not_reported_as_errors() {
        assert!(matches!(
            classify(&cpal::Error::new(ErrorKind::DeviceChanged)),
            OutputEvent::Rerouted { .. }
        ));
        assert_eq!(
            classify(&cpal::Error::new(ErrorKind::DeviceNotAvailable)),
            OutputEvent::Lost
        );
        assert_eq!(
            classify(&cpal::Error::new(ErrorKind::StreamInvalidated)),
            OutputEvent::Lost
        );
        assert_eq!(
            classify(&cpal::Error::new(ErrorKind::HostUnavailable)),
            OutputEvent::Lost
        );
        assert_eq!(
            classify(&cpal::Error::new(ErrorKind::Xrun)),
            OutputEvent::Glitch
        );
        assert!(matches!(
            classify(&cpal::Error::new(ErrorKind::DeviceBusy)),
            OutputEvent::Error(_)
        ));
    }

    fn long(track: u16, key: u8, start: f64, end: f64) -> TimedNote {
        TimedNote {
            key,
            velocity: 100,
            channel: 0,
            track,
            track_id: 100 + track as u64,
            start,
            end,
            hand: None,
            voice: 0,
        }
    }

    /// Render `frames`, in as many callbacks as `render`'s cap needs.
    fn run(c: &mut Core, mut frames: usize) {
        while frames > 0 {
            let n = frames.min(MAX_BLOCK);
            c.render(n);
            frames -= n;
        }
    }

    fn probe_core() -> (Core, Log) {
        let mut c = core();
        let log: Log = Default::default();
        c.apply(Command::SetSlot {
            slot: 1,
            instrument: Some(Box::new(Probe(log.clone()))),
            ack: None,
        });
        c.apply(Command::SetRoutes(vec![
            Route {
                slot: 1,
                channel: 0,
            },
            Route {
                slot: 1,
                channel: 1,
            },
        ]));
        (c, log)
    }

    /// Every call an instrument gets, in order.
    type Calls = Arc<parking_lot::Mutex<Vec<String>>>;

    struct Recorder(Calls);

    impl Instrument for Recorder {
        fn note_on(&mut self, _: u8, key: u8, _: u8) {
            self.0.lock().push(format!("on {key}"));
        }
        fn note_off(&mut self, _: u8, key: u8) {
            self.0.lock().push(format!("off {key}"));
        }
        fn all_notes_off(&mut self) {
            self.0.lock().push("all off".into());
        }
        fn set_sustain(&mut self, _: u8, down: bool) {
            self.0.lock().push(format!("pedal {down}"));
        }
        fn control_change(&mut self, _: u8, controller: u8, value: u8) {
            self.0.lock().push(format!("cc {controller}={value}"));
        }
        fn process(&mut self, out: &mut [f32], frames: usize) {
            out[..frames * 2].fill(0.0);
        }
        fn name(&self) -> &str {
            "recorder"
        }
    }

    fn recorder_core() -> (Core, Calls) {
        let mut c = core();
        let calls: Calls = Default::default();
        c.apply(Command::SetSlot {
            slot: 1,
            instrument: Some(Box::new(Recorder(calls.clone()))),
            ack: None,
        });
        c.apply(Command::SetRoutes(vec![Route {
            slot: 1,
            channel: 0,
        }]));
        calls.lock().clear();
        (c, calls)
    }

    fn secs(c: &mut Core, s: f64) {
        run(c, (s * 48_000.0) as usize);
    }

    /// Review (M24): Stop and Play are decided in command order on the audio
    /// thread, so quick sequences sent before the thread runs still do the
    /// right thing.
    #[test]
    fn stop_and_play_follow_the_commands_before_them() {
        let (mut c, _) = recorder_core();
        let tl = || Timeline {
            notes: vec![long(0, 60, 0.0, 5.0)],
            controls: Vec::new(),
            duration: 10.0,
        };
        c.apply(Command::TogglePlay { timeline: tl() });
        assert!(c.playing, "stopped at 0: play");
        secs(&mut c, 1.0);
        let at = c.pos_frames;
        // Stop, Stop with nothing in between: pause in place, then the start.
        c.apply(Command::StopOrRewind);
        assert!(!c.playing);
        assert_eq!(c.pos_frames, at, "first Stop stays put");
        c.apply(Command::StopOrRewind);
        assert_eq!(c.pos_frames, 0, "second Stop goes to the start");
        // Play, Stop, Play: resume where the Stop left it.
        c.apply(Command::TogglePlay { timeline: tl() });
        secs(&mut c, 1.0);
        let at = c.pos_frames;
        c.apply(Command::StopOrRewind);
        c.apply(Command::TogglePlay { timeline: tl() });
        assert!(c.playing, "Stop then Play plays");
        assert_eq!(c.pos_frames, at, "resumed in place");
        c.apply(Command::TogglePlay { timeline: tl() });
        assert!(!c.playing, "Play again pauses");
        // Paused near the end, Play restarts from 0 and Stop follows in the same
        // drain, before any audio is rendered: the published position is 0.
        c.apply(Command::Seek(9.99));
        c.apply(Command::TogglePlay { timeline: tl() });
        c.apply(Command::StopOrRewind);
        assert_eq!(c.shared.transport_done.load(Ordering::Acquire), 9);
        assert_eq!(c.shared.position_frames.load(Ordering::Acquire), 0);
    }

    /// Review M6: two overlapping playback notes on one key. The first ending
    /// must not cut the second; the key goes off once, when the last one ends.
    #[test]
    fn overlapping_notes_on_a_key_end_with_the_last() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.0, 1.0), long(0, 60, 0.5, 2.0)],
                controls: Vec::new(),
                duration: 3.0,
            },
            from: 0.0,
        });
        secs(&mut c, 1.5);
        // One voice per key: the re-strike ends the first, so every note-on is
        // matched by one note-off, and the first ending at 1 s cut nothing.
        assert_eq!(*calls.lock(), ["on 60", "off 60", "on 60"]);
        secs(&mut c, 1.0);
        assert_eq!(*calls.lock(), ["on 60", "off 60", "on 60", "off 60"]);
    }

    /// Review M6: playback ending a note must not cut the same key the player is
    /// holding, and the player letting go must not cut playback's note.
    #[test]
    fn playback_and_the_player_do_not_cut_each_other() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::NoteOn {
            key: 60,
            velocity: 90,
        });
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.0, 0.5), long(0, 62, 0.0, 2.0)],
                controls: Vec::new(),
                duration: 3.0,
            },
            from: 0.0,
        });
        secs(&mut c, 1.0);
        let count = |e: &str| calls.lock().iter().filter(|x| *x == e).count();
        // Playback's strike ended the player's voice first (one voice per key);
        // playback's own end at 0.5 s did not cut the key the player still holds.
        assert_eq!(count("off 60"), 1, "{:?}", calls.lock());
        c.apply(Command::NoteOff { key: 60 });
        assert_eq!(calls.lock().last().map(String::as_str), Some("off 60"));
        assert_eq!(count("on 60"), count("off 60"), "balanced");

        // The other way round: the player lets go while playback still sounds it.
        calls.lock().clear();
        c.apply(Command::NoteOn {
            key: 62,
            velocity: 90,
        });
        c.apply(Command::NoteOff { key: 62 });
        // The press re-struck playback's voice (off, on); letting go kept it.
        assert_eq!(*calls.lock(), ["off 62", "on 62"]);
        secs(&mut c, 1.5);
        assert_eq!(*calls.lock(), ["off 62", "on 62", "off 62"]);
    }

    /// Review: many identical starts on one key in one block share one voice, so
    /// they send one note-on (not an off/on pair each, which would overflow a
    /// VST2 plugin's 512-event batch) and one note-off when the last one ends.
    #[test]
    fn identical_starts_in_a_block_share_one_voice() {
        let (mut c, calls) = recorder_core();
        let notes: Vec<TimedNote> = (0..300)
            .map(|i| long(0, 60, 0.0, 0.5 + i as f64 * 0.001))
            .collect();
        c.apply(Command::Play {
            timeline: Timeline {
                notes,
                controls: Vec::new(),
                duration: 2.0,
            },
            from: 0.0,
        });
        secs(&mut c, 0.1);
        assert_eq!(*calls.lock(), ["on 60"]);
        assert_eq!(c.active.len(), 300, "every note is tracked");
        secs(&mut c, 1.5);
        assert_eq!(*calls.lock(), ["on 60", "off 60"]);
    }

    /// Review: after AllNotesOff, a silenced playback note no longer owns its key,
    /// so the player pressing and releasing that key does end it.
    #[test]
    fn all_notes_off_clears_playback_ownership() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.0, 5.0)],
                controls: Vec::new(),
                duration: 6.0,
            },
            from: 0.0,
        });
        secs(&mut c, 0.5);
        c.apply(Command::AllNotesOff);
        calls.lock().clear();
        c.apply(Command::NoteOn {
            key: 60,
            velocity: 90,
        });
        c.apply(Command::NoteOff { key: 60 });
        assert_eq!(*calls.lock(), ["on 60", "off 60"]);
    }

    /// Review M4: looping back to the start, seeking or pausing must not drop the
    /// sustain pedal or a key the player holds.
    #[test]
    fn transport_moves_keep_the_players_pedal_and_keys() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::SetLoop(true));
        c.apply(Command::Sustain(127));
        c.apply(Command::NoteOn {
            key: 50,
            velocity: 90,
        });
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![long(0, 72, 0.0, 0.2)],
                controls: Vec::new(),
                duration: 0.5,
            },
            from: 0.0,
        });
        secs(&mut c, 1.2); // wraps twice
        c.apply(Command::Seek(0.1));
        c.apply(Command::Pause);
        let calls = calls.lock().clone();
        assert!(
            !calls
                .iter()
                .any(|e| e == "all off" || e == "pedal false" || e == "off 50"),
            "{calls:?}"
        );
        assert!(c.sustain(), "pedal still down");
        assert!(c.held[50].is_some(), "key still held");
        assert!(
            calls.iter().filter(|e| *e == "on 72").count() >= 2,
            "playback looped: {calls:?}"
        );
    }

    /// Review: the hardware pedal and Musical Typing's are held together; the
    /// instrument's pedal lifts only once both are up, whichever goes first.
    #[test]
    fn hardware_and_typing_pedals_combine() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::TypingSustain(true));
        c.apply(Command::Sustain(127));
        c.apply(Command::TypingSustain(false));
        assert_eq!(*calls.lock(), ["pedal true"], "Tab up kept the pedal");
        c.apply(Command::Sustain(0));
        assert_eq!(*calls.lock(), ["pedal true", "pedal false"]);
        calls.lock().clear();
        c.apply(Command::Sustain(127));
        c.apply(Command::TypingSustain(true));
        c.apply(Command::Sustain(0));
        assert_eq!(*calls.lock(), ["pedal true"], "pedal up kept Tab's");
        c.apply(Command::TypingSustain(false));
        assert_eq!(*calls.lock(), ["pedal true", "pedal false"]);
    }

    /// Review: stopping around a take keeps the pedals held then, by the
    /// engine's own state: a pedal-up queued just before is not undone.
    #[test]
    fn stop_keeping_pedals_uses_the_engines_pedals() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::TypingSustain(true));
        c.apply(Command::StopKeepingPedals);
        assert!(c.sustain(), "Tab still held");
        assert_eq!(
            *calls.lock(),
            ["pedal true", "all off", "pedal true"],
            "the instrument's pedal is put back"
        );
        calls.lock().clear();
        c.apply(Command::TypingSustain(false));
        c.apply(Command::Sustain(127));
        c.apply(Command::Sustain(0));
        c.apply(Command::StopKeepingPedals);
        assert!(!c.sustain(), "released before the stop: stays up");
        assert!(!calls.lock().iter().skip(3).any(|e| e == "pedal true"));
    }

    /// Review: a pedal held while the input's instrument is replaced (a project
    /// reopened, a plugin reloaded) holds the new instrument too.
    #[test]
    fn a_held_pedal_reaches_a_replaced_instrument() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::Sustain(127));
        let fresh: Calls = Default::default();
        c.apply(Command::SetSlot {
            slot: 1,
            instrument: Some(Box::new(Recorder(fresh.clone()))),
            ack: None,
        });
        assert_eq!(*fresh.lock(), ["pedal true"]);
        assert!(
            calls.lock().contains(&"all off".to_string()),
            "old one silenced"
        );
        // Routes that move the input to another channel take the pedal along.
        fresh.lock().clear();
        c.apply(Command::SetRoutes(vec![Route {
            slot: 1,
            channel: 3,
        }]));
        assert_eq!(*fresh.lock(), ["pedal false", "pedal true"]);
    }

    /// Review: deleting an earlier track shifts both the routes and the input
    /// index. Applied together, the instrument the input stays on keeps its
    /// pedal: no up-down blip that would release a sustained note.
    #[test]
    fn routes_and_input_move_together() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::SetRoutes(vec![
            Route {
                slot: 0,
                channel: 0,
            },
            Route {
                slot: 1,
                channel: 0,
            },
        ]));
        c.apply(Command::SetInput(1));
        c.apply(Command::Sustain(127));
        calls.lock().clear();
        // Track 0 deleted: track 1 (slot 1) is now index 0.
        c.apply(Command::SetRoutesAndInput {
            routes: vec![Route {
                slot: 1,
                channel: 0,
            }],
            input: 0,
        });
        assert!(calls.lock().is_empty(), "{:?}", calls.lock());
    }

    /// Stop still resets everything, pedal included.
    #[test]
    fn stop_resets_the_pedal() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::Sustain(127));
        c.apply(Command::Stop);
        assert!(!c.sustain());
        assert!(calls.lock().contains(&"all off".to_string()));
    }

    /// Review M3: the queue is bounded, but a full one never drops or blocks.
    /// Overflow keeps each sender's order, and later sends follow the overflow
    /// until the audio thread has caught up.
    #[test]
    fn a_full_command_queue_keeps_every_command_in_order() {
        let (tx, mut rx) = command_channel(2);
        for v in 0..6 {
            tx.send(Command::SetVolume(v as f32 / 10.0)).unwrap();
        }
        // The audio thread takes one; the next send must still queue behind the
        // overflow, not jump ahead into the freed bounded slot.
        let first = rx.try_recv();
        tx.send(Command::SetVolume(0.6)).unwrap();
        let mut got: Vec<f32> = first
            .into_iter()
            .chain(std::iter::from_fn(|| rx.try_recv()))
            .map(|c| match c {
                Command::SetVolume(v) => v,
                _ => unreachable!(),
            })
            .collect();
        got.iter_mut().for_each(|v| *v = (*v * 10.0).round());
        assert_eq!(got, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert!(rx.is_empty());
        // Caught up: the bounded queue is used again.
        tx.send(Command::Pause).unwrap();
        assert_eq!(tx.pending.load(Ordering::Acquire), 0);
        assert!(rx.fast.len() == 1);
    }

    /// Review: the receiver pauses right after finding the bounded queue empty.
    /// Meanwhile a sender puts a NoteOn in the bounded queue, fills it, and the
    /// matching NoteOff goes to overflow. The NoteOn must still come out first.
    #[test]
    fn a_receiver_paused_between_queues_keeps_order() {
        let (tx, mut rx) = command_channel(2);
        rx.pull_fast(); // empty: the receiver pauses here
        tx.send(Command::NoteOn {
            key: 60,
            velocity: 90,
        })
        .unwrap();
        tx.send(Command::SetVolume(0.5)).unwrap();
        tx.send(Command::NoteOff { key: 60 }).unwrap(); // full: overflow
        let order: Vec<&str> = std::iter::from_fn(|| rx.try_recv())
            .map(|c| match c {
                Command::NoteOn { .. } => "on",
                Command::SetVolume(_) => "volume",
                Command::NoteOff { .. } => "off",
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(order, ["on", "volume", "off"]);
        assert!(rx.is_empty());
        assert_eq!(rx.pending.load(Ordering::Acquire), 0);
    }

    /// Review: a note-off sent while the queue is full is not lost, so a held key
    /// does not stay stuck once the device calls back again.
    #[test]
    fn a_release_sent_into_a_full_queue_still_arrives() {
        let (mut c, calls) = recorder_core();
        let (tx, mut rx) = command_channel(1);
        tx.send(Command::NoteOn {
            key: 60,
            velocity: 90,
        })
        .unwrap();
        for _ in 0..10 {
            tx.send(Command::SetVolume(0.5)).unwrap();
        }
        tx.send(Command::NoteOff { key: 60 }).unwrap();
        c.drain(&mut rx);
        assert_eq!(*calls.lock(), ["on 60", "off 60"]);
        assert!(c.held[60].is_none());
    }

    /// Shortening a sounding note ends it at its new end, not the old one.
    #[test]
    fn a_shortened_note_ends_on_time() {
        let (mut c, log) = probe_core();
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.0, 2.0)],
                controls: Vec::new(),
                duration: 2.0,
            },
            from: 0.0,
        });
        c.render(4800); // 0.1 s
        c.apply(Command::Update {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.0, 0.2)],
                controls: Vec::new(),
                duration: 2.0,
            },
        });
        assert!(
            log.lock().iter().all(|e| e.2),
            "still sounding after the edit"
        );
        c.render(9600); // to 0.3 s
        assert_eq!(log.lock().last(), Some(&(0, 60, false)), "ended near 0.2 s");
    }

    /// While paused an update just takes effect for Resume.
    #[test]
    fn an_update_while_paused_plays_on_resume() {
        let (mut c, log) = probe_core();
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.5, 0.6)],
                controls: Vec::new(),
                duration: 1.0,
            },
            from: 0.0,
        });
        c.render(4800);
        c.apply(Command::Pause);
        c.apply(Command::Update {
            timeline: Timeline {
                notes: vec![long(0, 72, 0.5, 0.6)],
                controls: Vec::new(),
                duration: 1.0,
            },
        });
        c.apply(Command::Resume);
        run(&mut c, 48_000);
        let ons: Vec<u8> = log.lock().iter().filter(|e| e.2).map(|e| e.1).collect();
        assert_eq!(ons, vec![72]);
    }

    /// Review: deleting a track shifts the others' indices. Their sounding
    /// notes must keep sounding, since they're matched by stable id.
    #[test]
    fn deleting_a_track_keeps_the_others_sounding() {
        let (mut c, log) = probe_core();
        // Track 0 (id 100) is empty; track 1 (id 101) holds a chord.
        let a = long(1, 60, 0.0, 1.0);
        let b = long(1, 64, 0.0, 1.0);
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![a, b],
                controls: Vec::new(),
                duration: 1.0,
            },
            from: 0.0,
        });
        run(&mut c, 4800);
        log.lock().clear();
        // Delete track 0: track 1 becomes index 0, same id.
        let shift = |mut n: TimedNote| {
            n.track = 0;
            n
        };
        c.apply(Command::SetRoutes(vec![Route {
            slot: 1,
            channel: 1,
        }]));
        c.apply(Command::Update {
            timeline: Timeline {
                notes: vec![shift(a), shift(b)],
                controls: Vec::new(),
                duration: 1.0,
            },
        });
        assert!(log.lock().is_empty(), "no note-offs: {:?}", log.lock());
    }

    /// Review: a note dragged back under the playhead sounds again, and a
    /// note drawn under it starts right away.
    #[test]
    fn a_note_moved_under_the_playhead_starts_sounding() {
        let (mut c, log) = probe_core();
        let held = long(0, 60, 0.0, 1.0);
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![held],
                controls: Vec::new(),
                duration: 2.0,
            },
            from: 0.0,
        });
        run(&mut c, 4800); // 0.1 s
        // Drag it ahead, off the playhead: it stops.
        c.apply(Command::Update {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.5, 1.5)],
                controls: Vec::new(),
                duration: 2.0,
            },
        });
        assert_eq!(log.lock().last(), Some(&(0, 60, false)));
        log.lock().clear();
        // Drag it back under the playhead: it sounds again, once.
        c.apply(Command::Update {
            timeline: Timeline {
                notes: vec![held],
                controls: Vec::new(),
                duration: 2.0,
            },
        });
        assert_eq!(*log.lock(), vec![(0, 60, true)]);
        // Another update with nothing changed doesn't retrigger it.
        c.apply(Command::Update {
            timeline: Timeline {
                notes: vec![held],
                controls: Vec::new(),
                duration: 2.0,
            },
        });
        assert_eq!(log.lock().len(), 1, "no retrigger: {:?}", log.lock());
    }

    /// Review: with the UI not draining, replaced timelines are held, not
    /// freed on the audio thread; they go out once the channel has room.
    #[test]
    fn replaced_timelines_wait_when_the_channel_is_full() {
        let shared = Arc::new(Shared {
            position_frames: AtomicU64::new(0),
            duration_frames: AtomicU64::new(0),
            playing: AtomicBool::new(false),
            peak: AtomicU32::new(0),
            slot_peaks: std::array::from_fn(|_| AtomicU32::new(0)),
            sample_rate: AtomicU32::new(48_000),
            glitches: AtomicU32::new(0),
            transport_done: AtomicU64::new(0),
        });
        let (trash, ui) = crossbeam_channel::bounded::<Retired>(2);
        let mut c = Core::new(48_000, shared, trash);
        let tl = || Timeline {
            notes: vec![long(0, 60, 0.0, 1.0)],
            controls: Vec::new(),
            duration: 1.0,
        };
        c.apply(Command::Play {
            timeline: tl(),
            from: 0.0,
        });
        for _ in 0..5 {
            c.apply(Command::Update { timeline: tl() });
        }
        assert_eq!(ui.len(), 2, "channel full");
        assert_eq!(c.retired.len(), 3, "the rest held, not freed");
        while ui.try_recv().is_ok() {}
        c.apply(Command::Update { timeline: tl() });
        assert_eq!(ui.len(), 2, "held ones go out once there's room");
        assert_eq!(c.retired.len(), 2);
    }

    /// Review: with the trash channel and the reserve both full, a command that
    /// would retire a payload waits in the queue instead of freeing it in the
    /// callback, and commands behind it keep their order.
    #[test]
    fn retiring_commands_wait_when_retirement_is_full() {
        let shared = Arc::new(Shared {
            position_frames: AtomicU64::new(0),
            duration_frames: AtomicU64::new(0),
            playing: AtomicBool::new(false),
            peak: AtomicU32::new(0),
            slot_peaks: std::array::from_fn(|_| AtomicU32::new(0)),
            sample_rate: AtomicU32::new(48_000),
            glitches: AtomicU32::new(0),
            transport_done: AtomicU64::new(0),
        });
        let (trash, ui) = crossbeam_channel::bounded::<Retired>(2);
        let mut c = Core::new(48_000, shared, trash);
        let (tx, mut rx) = command_channel(COMMAND_CAP);
        let tl = || Timeline {
            notes: vec![long(0, 60, 0.0, 1.0)],
            controls: Vec::new(),
            duration: 1.0,
        };
        let total = 2 + RETIRED_CAP + 5;
        for _ in 0..total {
            tx.send(Command::Update { timeline: tl() }).unwrap();
        }
        tx.send(Command::SetVolume(0.25)).unwrap();
        c.drain(&mut rx);
        assert_eq!(ui.len(), 2);
        assert_eq!(
            c.retired.len(),
            RETIRED_CAP,
            "the reserve fills, nothing is dropped"
        );
        assert!(c.deferred.is_some(), "the next retiring command waits");
        assert_eq!(c.volume, 0.9, "commands behind it wait too");
        // The UI drains; everything goes through in order and nothing was freed here.
        // Count only what the UI received: the core keeps nothing once it is idle.
        let mut received = 0;
        for _ in 0..total + RETIRED_CAP {
            while ui.try_recv().is_ok() {
                received += 1;
            }
            c.drain(&mut rx);
        }
        assert!(c.deferred.is_none());
        assert_eq!(c.volume, 0.25);
        assert!(c.retired.is_empty(), "idle drains flush the reserve");
        // Every replaced timeline came back: one per update but the live one.
        assert_eq!(received, total - 1);
    }

    /// Review: a burst that fills retirement, then `Stop` and nothing else sent.
    /// With the UI only freeing what comes back (as `status` does every frame),
    /// the held updates and the `Stop` behind them all go through.
    #[test]
    fn stop_after_a_burst_goes_through_without_more_sends() {
        let shared = Arc::new(Shared {
            position_frames: AtomicU64::new(0),
            duration_frames: AtomicU64::new(0),
            playing: AtomicBool::new(false),
            peak: AtomicU32::new(0),
            slot_peaks: std::array::from_fn(|_| AtomicU32::new(0)),
            sample_rate: AtomicU32::new(48_000),
            glitches: AtomicU32::new(0),
            transport_done: AtomicU64::new(0),
        });
        let (trash, ui) = crossbeam_channel::bounded::<Retired>(2);
        let mut c = Core::new(48_000, shared, trash);
        let (tx, mut rx) = command_channel(COMMAND_CAP);
        let tl = || Timeline {
            notes: vec![long(0, 60, 0.0, 1.0)],
            controls: Vec::new(),
            duration: 1.0,
        };
        tx.send(Command::Play {
            timeline: tl(),
            from: 0.0,
        })
        .unwrap();
        for _ in 0..2 + RETIRED_CAP + 20 {
            tx.send(Command::Update { timeline: tl() }).unwrap();
        }
        tx.send(Command::Stop).unwrap();
        c.drain(&mut rx);
        assert!(c.playing, "Stop is still queued behind the held update");
        // Callback blocks and UI frames alternate; the UI sends nothing more.
        for _ in 0..200 {
            while ui.try_recv().is_ok() {}
            c.drain(&mut rx);
            run(&mut c, 256);
            if !c.playing && c.deferred.is_none() && rx.is_empty() {
                break;
            }
        }
        assert!(c.deferred.is_none() && rx.is_empty(), "everything applied");
        assert!(!c.playing, "Stop went through");
    }

    /// Review: the device callback path, without a device. A buffer larger than
    /// MAX_BLOCK with a partial last piece fills every frame, the position moves by
    /// the whole buffer, and the meters keep the loudest piece.
    #[test]
    fn large_device_buffers_fill_every_frame() {
        for channels in [1usize, 2, 4] {
            let (mut c, _log) = probe_core();
            c.apply(Command::Play {
                timeline: Timeline {
                    notes: Vec::new(),
                    controls: Vec::new(),
                    duration: 10.0,
                },
                from: 0.0,
            });
            let frames = MAX_BLOCK * 2 + 100;
            let mut data = vec![f32::NAN; frames * channels];
            c.fill_output(&mut data, channels);
            // Probe writes 0.5 to both channels; at volume 0.9 that is 0.45.
            assert!(
                data.iter().all(|s| (s - 0.45).abs() < 1e-6),
                "{channels} channels: every sample written"
            );
            assert_eq!(c.pos_frames, frames as u64);
            let peak = f32::from_bits(c.shared.peak.load(Ordering::Relaxed));
            assert!((peak - 0.45).abs() < 1e-6);
        }
    }

    /// Sound only in its first `left` frames, then silence.
    struct Burst {
        left: usize,
    }

    impl Instrument for Burst {
        fn note_on(&mut self, _: u8, _: u8, _: u8) {}
        fn note_off(&mut self, _: u8, _: u8) {}
        fn all_notes_off(&mut self) {}
        fn set_sustain(&mut self, _: u8, _: bool) {}
        fn process(&mut self, out: &mut [f32], frames: usize) {
            let loud = frames.min(self.left);
            out[..loud * 2].fill(0.5);
            out[loud * 2..frames * 2].fill(0.0);
            self.left -= loud;
        }
        fn name(&self) -> &str {
            "burst"
        }
    }

    /// Review: a loud first piece followed by a silent tail must still show on the
    /// meters; publishing per piece would leave only the silent last one.
    #[test]
    fn meters_keep_the_loudest_piece_of_a_large_buffer() {
        let mut c = core();
        c.apply(Command::SetSlot {
            slot: 0,
            instrument: Some(Box::new(Burst { left: MAX_BLOCK })),
            ack: None,
        });
        let mut data = vec![0.0; (MAX_BLOCK * 2 + 100) * 2];
        c.fill_output(&mut data, 2);
        assert!(data[..MAX_BLOCK * 2].iter().all(|s| *s > 0.0));
        assert!(data[MAX_BLOCK * 2..].iter().all(|s| *s == 0.0));
        let peak = f32::from_bits(c.shared.peak.load(Ordering::Relaxed));
        let slot = f32::from_bits(c.shared.slot_peaks[0].load(Ordering::Relaxed));
        assert!((peak - 0.45).abs() < 1e-6, "master peak {peak}");
        assert!((slot - 0.5).abs() < 1e-6, "slot peak {slot}");
    }

    /// Review: a replaced route list is a `Vec`, and a big one is freed with `munmap`.
    /// It must go back to the UI thread, not be dropped inside the callback.
    #[test]
    fn replaced_routes_are_freed_off_the_audio_thread() {
        let shared = Arc::new(Shared {
            position_frames: AtomicU64::new(0),
            duration_frames: AtomicU64::new(0),
            playing: AtomicBool::new(false),
            peak: AtomicU32::new(0),
            slot_peaks: std::array::from_fn(|_| AtomicU32::new(0)),
            sample_rate: AtomicU32::new(48_000),
            glitches: AtomicU32::new(0),
            transport_done: AtomicU64::new(0),
        });
        let (trash, ui) = crossbeam_channel::bounded::<Retired>(8);
        let mut c = Core::new(48_000, shared, trash);
        let routes = || {
            vec![
                Route {
                    slot: 0,
                    channel: 0
                };
                256
            ]
        };
        c.apply(Command::SetRoutes(routes()));
        c.apply(Command::SetRoutes(routes()));
        // The first apply retires the initial empty list, the second the first full one.
        let mut retired = Vec::new();
        while let Ok(item) = ui.try_recv() {
            retired.push(item);
        }
        assert!(
            retired
                .iter()
                .any(|r| matches!(r, Retired::Routes(v) if v.len() == 256)),
            "the replaced route list should come back to the UI thread"
        );
        assert_eq!(c.routes.len(), 256, "the live list stays in the core");
    }

    /// Review: `update` must not allocate in the callback. The list it
    /// tracks notes in keeps its reserved capacity, and nothing else grows.
    #[test]
    fn update_keeps_the_note_list_within_its_reserve() {
        let (mut c, _log) = probe_core();
        let cap = c.active.capacity();
        // Far more notes under the playhead than the list can hold.
        let crowd: Vec<TimedNote> = (0..cap + 50)
            .map(|i| {
                let mut n = long((i % 2) as u16, (i % 128) as u8, 0.0, 1.0);
                n.track_id = 1000 + (i / 128) as u64;
                n
            })
            .collect();
        c.apply(Command::Play {
            timeline: Timeline {
                notes: Vec::new(),
                controls: Vec::new(),
                duration: 1.0,
            },
            from: 0.0,
        });
        run(&mut c, 4800);
        c.apply(Command::Update {
            timeline: Timeline {
                notes: crowd.clone(),
                controls: Vec::new(),
                duration: 1.0,
            },
        });
        c.apply(Command::Update {
            timeline: Timeline {
                notes: crowd,
                controls: Vec::new(),
                duration: 1.0,
            },
        });
        assert_eq!(c.active.capacity(), cap, "never grew");
        assert!(c.active.len() <= cap);
    }

    /// Review: every note-on gets tracked, so it gets its note-off. Past
    /// the cap, notes are not started at all.
    #[test]
    fn notes_past_the_cap_are_not_started_untracked() {
        let (mut c, log) = probe_core();
        let cap = c.active.capacity();
        // 2 tracks x 128 keys = 256 distinct voices; pad with a third track.
        let mut notes = Vec::new();
        for t in 0..((cap / 128) + 1) as u16 {
            for k in 0..128u8 {
                let mut n = long(t % 2, k, 0.0, 1.0);
                n.track_id = 500 + t as u64;
                notes.push(n);
            }
        }
        assert!(notes.len() > cap);
        c.apply(Command::Play {
            timeline: Timeline {
                notes: Vec::new(),
                controls: Vec::new(),
                duration: 1.0,
            },
            from: 0.0,
        });
        run(&mut c, 4800);
        log.lock().clear();
        c.apply(Command::Update {
            timeline: Timeline {
                notes,
                controls: Vec::new(),
                duration: 1.0,
            },
        });
        let ons = log.lock().iter().filter(|e| e.2).count();
        assert_eq!(c.active.len(), cap, "tracked up to the cap, no further");
        // Notes on one key and route share a voice: one note-on per voice.
        let mut voices: Vec<(u8, u8)> = c.active.iter().map(|a| (a.route.channel, a.key)).collect();
        voices.sort_unstable();
        voices.dedup();
        assert_eq!(ons, voices.len(), "one note-on per tracked voice");
        // Play to the end: every one of them is released.
        run(&mut c, 48_000);
        let offs = log.lock().iter().filter(|e| !e.2).count();
        assert_eq!(offs, ons, "no stuck notes");
    }

    /// Controllable backend for testing device loss, silent fallback, and
    /// automatic recovery without touching OS audio devices.
    struct FakeState {
        initial: Result<(String, u32), String>,
        reopen_rate: Option<u32>,
        reopen_name: String,
        reopen_error: Option<String>,
        probe_calls: usize,
        reopen_rates: Vec<u32>,
        dropped_streams: usize,
        current_alive: Option<Arc<AtomicBool>>,
        current_sink: Option<Arc<EventSink>>,
    }

    struct FakeStream {
        stop_tx: crossbeam_channel::Sender<()>,
        handle: Option<JoinHandle<()>>,
        state: Arc<Mutex<FakeState>>,
    }

    impl Drop for FakeStream {
        fn drop(&mut self) {
            let _ = self.stop_tx.try_send(());
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
            self.state.lock().dropped_streams += 1;
        }
    }

    impl ActiveStream for FakeStream {}

    struct FakeBackend {
        state: Arc<Mutex<FakeState>>,
    }

    impl FakeBackend {
        fn with_initial(name: &str, rate: u32) -> Arc<Self> {
            Arc::new(Self {
                state: Arc::new(Mutex::new(FakeState {
                    initial: Ok((name.to_string(), rate)),
                    reopen_rate: None,
                    reopen_name: name.to_string(),
                    reopen_error: None,
                    probe_calls: 0,
                    reopen_rates: Vec::new(),
                    dropped_streams: 0,
                    current_alive: None,
                    current_sink: None,
                })),
            })
        }

        fn silent_start() -> Arc<Self> {
            Arc::new(Self {
                state: Arc::new(Mutex::new(FakeState {
                    initial: Err("no device".to_string()),
                    reopen_rate: None,
                    reopen_name: String::new(),
                    reopen_error: None,
                    probe_calls: 0,
                    reopen_rates: Vec::new(),
                    dropped_streams: 0,
                    current_alive: None,
                    current_sink: None,
                })),
            })
        }

        fn spawn_stream(&self, driver: Arc<Mutex<Driver>>, sink: EventSink) -> FakeStream {
            let alive = Arc::new(AtomicBool::new(true));
            let sink = Arc::new(sink);
            {
                let mut st = self.state.lock();
                st.current_alive = Some(alive.clone());
                st.current_sink = Some(sink);
            }
            let (stop_tx, stop_rx) = crossbeam_channel::bounded::<()>(1);
            let handle = thread::Builder::new()
                .name("fake-audio-stream".into())
                .spawn(move || {
                    let mut buf = [0.0f32; 128 * 2];
                    loop {
                        if alive.load(Ordering::Acquire)
                            && let Some(mut d) = driver.try_lock()
                        {
                            let Driver { core, rx } = &mut *d;
                            core.drain(rx);
                            core.fill_output(&mut buf, 2);
                        }
                        match stop_rx.recv_timeout(Duration::from_millis(2)) {
                            Ok(()) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                                break;
                            }
                            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
                        }
                    }
                })
                .expect("spawn fake stream");
            FakeStream {
                stop_tx,
                handle: Some(handle),
                state: self.state.clone(),
            }
        }

        /// Simulate the active output device disappearing: callbacks stop and
        /// `OutputEvent::Lost` is reported. Returns the old stream's sink so
        /// callers can also test late/stale events after drop.
        fn lose_current(&self) -> Arc<EventSink> {
            let (alive, sink) = {
                let st = self.state.lock();
                (
                    st.current_alive.clone().expect("active stream"),
                    st.current_sink.clone().expect("active sink"),
                )
            };
            alive.store(false, Ordering::Release);
            sink.emit(OutputEvent::Lost);
            sink
        }

        fn set_available(&self, name: &str, rate: u32) {
            let mut st = self.state.lock();
            st.reopen_name = name.to_string();
            st.reopen_rate = Some(rate);
            st.reopen_error = None;
        }

        fn set_mismatch(&self, name: &str, device_rate: u32) {
            let mut st = self.state.lock();
            st.reopen_name = name.to_string();
            st.reopen_rate = Some(device_rate);
            st.reopen_error = None;
        }

        fn set_reopen_error(&self, name: &str, rate: u32, message: &str) {
            let mut st = self.state.lock();
            st.reopen_name = name.to_string();
            st.reopen_rate = Some(rate);
            st.reopen_error = Some(message.to_string());
        }
    }

    impl OutputBackend for FakeBackend {
        fn open_initial(
            &self,
            driver: Arc<Mutex<Driver>>,
            sink: EventSink,
        ) -> Result<OpenedStream> {
            let (name, sample_rate) = self
                .state
                .lock()
                .initial
                .clone()
                .map_err(anyhow::Error::msg)?;
            driver.lock().core.sample_rate = sample_rate as f64;
            let stream = self.spawn_stream(driver, sink);
            Ok(OpenedStream {
                stream: Box::new(stream),
                sample_rate,
                name,
            })
        }

        fn probe(&self, sample_rate: u32) -> ProbeOutcome {
            let mut st = self.state.lock();
            st.probe_calls += 1;
            match st.reopen_rate {
                None => ProbeOutcome::Unavailable,
                Some(r) if r == sample_rate => ProbeOutcome::Ready,
                Some(r) => ProbeOutcome::SampleRateMismatch {
                    device: st.reopen_name.clone(),
                    default_rate: r,
                },
            }
        }

        fn open_at_rate(
            &self,
            sample_rate: u32,
            driver: Arc<Mutex<Driver>>,
            sink: EventSink,
        ) -> ReopenResult {
            let (reopen_rate, name, err) = {
                let mut st = self.state.lock();
                st.reopen_rates.push(sample_rate);
                (
                    st.reopen_rate,
                    st.reopen_name.clone(),
                    st.reopen_error.clone(),
                )
            };
            if let Some(msg) = err {
                return ReopenResult::Failed(msg);
            }
            match reopen_rate {
                None => ReopenResult::Unavailable,
                Some(r) if r == sample_rate => {
                    let stream = self.spawn_stream(driver, sink);
                    ReopenResult::Opened(OpenedStream {
                        stream: Box::new(stream),
                        sample_rate,
                        name,
                    })
                }
                Some(r) => ReopenResult::SampleRateMismatch {
                    device: name,
                    default_rate: r,
                },
            }
        }
    }

    fn wait_for_event(
        engine: &mut AudioEngine,
        timeout: Duration,
        mut pred: impl FnMut(&OutputEvent) -> bool,
    ) -> Option<OutputEvent> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            for ev in engine.drain_output_events() {
                if pred(&ev) {
                    return Some(ev);
                }
            }
            thread::sleep(Duration::from_millis(5));
        }
        None
    }

    /// Review (M5): when the output device disappears mid-playback, the engine
    /// pauses in place, drops the dead stream, falls back to the silent clock
    /// so `set_slot` does not stall 750 ms, and automatically reopens at the
    /// original sample rate (staying paused) when a matching device returns.
    #[test]
    fn device_loss_falls_back_to_silent_and_recovers_at_same_rate() {
        let backend = FakeBackend::with_initial("Built-in", 48_000);
        let mut engine = AudioEngine::with_backend(backend.clone(), Duration::from_millis(20));
        let log: Log = Default::default();
        engine.set_slot(0, Some(Box::new(Probe(log.clone()))));
        engine.play(
            Timeline {
                notes: vec![long(0, 60, 0.0, 5.0)],
                controls: Vec::new(),
                duration: 10.0,
            },
            1.0,
        );
        // Wait for the fake stream to start playback and advance past 1.0 s.
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline && !engine.status().playing {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(engine.status().playing);

        let old_sink = backend.lose_current();
        let events = engine.drain_output_events();
        assert_eq!(events, vec![OutputEvent::Lost]);
        assert!(engine.is_silent());
        let st = engine.status();
        assert!(!st.sample_accurate);
        assert!(!st.playing, "playback pauses on device loss");
        assert!(st.position >= 1.0, "playhead stays where it paused");
        assert_eq!(st.output, NO_OUTPUT_LABEL);
        assert_eq!(backend.state.lock().dropped_streams, 1);

        // `set_slot` while silent must be drained by NullClock quickly (not 750 ms).
        let t0 = Instant::now();
        let log2: Log = Default::default();
        engine.set_slot(0, Some(Box::new(Probe(log2.clone()))));
        assert!(
            t0.elapsed() < Duration::from_millis(250),
            "set_slot stalled: {:?}",
            t0.elapsed()
        );

        // Bring a matching 48 kHz device back.
        backend.set_available("USB DAC", 48_000);
        let recovered = wait_for_event(&mut engine, Duration::from_secs(1), |ev| {
            matches!(ev, OutputEvent::Recovered { .. })
        });
        assert_eq!(
            recovered,
            Some(OutputEvent::Recovered {
                device: "USB DAC".to_string()
            })
        );
        assert!(!engine.is_silent());
        let st = engine.status();
        assert!(st.sample_accurate);
        assert_eq!(st.output, "USB DAC");
        assert!(!st.playing, "recovery must not auto-resume playback");
        assert_eq!(backend.state.lock().reopen_rates, vec![48_000]);

        // Stale events from the previously dropped stream must be ignored.
        old_sink.emit(OutputEvent::Lost);
        old_sink.emit(OutputEvent::Error("stale".into()));
        assert!(engine.drain_output_events().is_empty());
        assert!(!engine.is_silent());

        // Existing slot instrument is still intact and driven by the new stream.
        engine.note_on(64, 100);
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline && log2.lock().is_empty() {
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(*log2.lock(), vec![(0, 64, true)]);
    }

    /// Review (M5): if `set_slot` is called after the device died but before the
    /// UI frame calls `drain_output_events`, `set_slot` hands off to NullClock
    /// instead of waiting 750 ms, and `OutputEvent::Lost` is still delivered once.
    #[test]
    fn set_slot_does_not_stall_when_device_dies_before_drain() {
        let backend = FakeBackend::with_initial("Speakers", 48_000);
        let mut engine = AudioEngine::with_backend(backend.clone(), Duration::from_secs(60));
        let _ = backend.lose_current();

        let t0 = Instant::now();
        engine.set_slot(0, Some(Box::new(Probe(Default::default()))));
        assert!(
            t0.elapsed() < Duration::from_millis(250),
            "set_slot stalled: {:?}",
            t0.elapsed()
        );
        assert!(engine.is_silent());
        assert_eq!(engine.drain_output_events(), vec![OutputEvent::Lost]);
        assert!(engine.drain_output_events().is_empty());
    }

    /// Review (M5): when a returning device only supports a different sample
    /// rate, Mujica stays silent, reports `SampleRateMismatch` once (no spam),
    /// and recovers automatically once a matching device appears.
    #[test]
    fn sample_rate_mismatch_stays_silent_reports_once_and_recovers_later() {
        let backend = FakeBackend::with_initial("Studio 48k", 48_000);
        let mut engine = AudioEngine::with_backend(backend.clone(), Duration::from_millis(20));
        let _ = backend.lose_current();
        assert_eq!(engine.drain_output_events(), vec![OutputEvent::Lost]);

        backend.set_mismatch("Headset 44.1k", 44_100);
        let ev = wait_for_event(&mut engine, Duration::from_secs(1), |e| {
            matches!(e, OutputEvent::SampleRateMismatch { .. })
        });
        assert_eq!(
            ev,
            Some(OutputEvent::SampleRateMismatch {
                device: "Headset 44.1k".to_string(),
                device_rate: 44_100,
                engine_rate: 48_000,
            })
        );
        assert!(engine.is_silent());
        assert!(!engine.status().sample_accurate);
        assert_eq!(engine.status().output, SILENT_MISMATCH_LABEL);

        // Wait for several additional probes: mismatch must not spam.
        let calls_before = backend.state.lock().probe_calls;
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline && backend.state.lock().probe_calls < calls_before + 3 {
            assert!(
                engine.drain_output_events().is_empty(),
                "mismatch should not repeat for the same device and rate"
            );
            thread::sleep(Duration::from_millis(10));
        }

        // Switching to a 48 kHz device recovers cleanly.
        backend.set_available("Studio 48k", 48_000);
        let recovered = wait_for_event(&mut engine, Duration::from_secs(1), |e| {
            matches!(e, OutputEvent::Recovered { .. })
        });
        assert_eq!(
            recovered,
            Some(OutputEvent::Recovered {
                device: "Studio 48k".to_string()
            })
        );
        assert!(!engine.is_silent());
        assert!(engine.status().sample_accurate);
    }

    /// Review (M5): starting with no audio device runs the silent clock and
    /// recovers automatically when a matching device becomes available.
    #[test]
    fn silent_start_recovers_when_device_appears() {
        let backend = FakeBackend::silent_start();
        let mut engine = AudioEngine::with_backend(backend.clone(), Duration::from_millis(20));
        assert!(engine.is_silent());
        assert_eq!(engine.sample_rate(), 48_000);
        assert_eq!(engine.status().output, SILENT_NO_DEVICE_LABEL);

        backend.set_available("Monitor Speakers", 48_000);
        let recovered = wait_for_event(&mut engine, Duration::from_secs(1), |e| {
            matches!(e, OutputEvent::Recovered { .. })
        });
        assert_eq!(
            recovered,
            Some(OutputEvent::Recovered {
                device: "Monitor Speakers".to_string()
            })
        );
        assert!(!engine.is_silent());
        assert!(engine.status().sample_accurate);
        assert_eq!(engine.status().output, "Monitor Speakers");
    }

    /// Review (M5): if reopening a returning device fails transiently (e.g.
    /// exclusive-mode busy), the silent clock keeps running, the error is
    /// reported once rather than spammed, and a later attempt still recovers.
    #[test]
    fn transient_reopen_failure_keeps_silent_clock_and_retries() {
        let backend = FakeBackend::with_initial("DAC", 48_000);
        let mut engine = AudioEngine::with_backend(backend.clone(), Duration::from_millis(20));
        let _ = backend.lose_current();
        assert_eq!(engine.drain_output_events(), vec![OutputEvent::Lost]);

        backend.set_reopen_error("DAC", 48_000, "device busy");
        let err = wait_for_event(&mut engine, Duration::from_secs(1), |e| {
            matches!(e, OutputEvent::Error(_))
        });
        assert_eq!(err, Some(OutputEvent::Error("device busy".to_string())));
        assert!(engine.is_silent());

        // Silent clock must still be alive so `set_slot` does not stall.
        let t0 = Instant::now();
        engine.set_slot(0, Some(Box::new(Probe(Default::default()))));
        assert!(t0.elapsed() < Duration::from_millis(250));

        // Same error must not spam on subsequent probes.
        let calls_before = backend.state.lock().probe_calls;
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline && backend.state.lock().probe_calls < calls_before + 3 {
            assert!(engine.drain_output_events().is_empty());
            thread::sleep(Duration::from_millis(10));
        }

        // Once the device is free, recovery succeeds.
        backend.set_available("DAC", 48_000);
        let recovered = wait_for_event(&mut engine, Duration::from_secs(1), |e| {
            matches!(e, OutputEvent::Recovered { .. })
        });
        assert_eq!(
            recovered,
            Some(OutputEvent::Recovered {
                device: "DAC".to_string()
            })
        );
        assert!(!engine.is_silent());
    }

    /// Review (M5): a burst of timeline updates that fills retirement storage
    /// followed by a transport command before device loss must still be fully
    /// drained before `core.pause()`, so `NullClock` does not restart playback.
    #[test]
    fn loss_drains_deferred_retiring_commands_before_pausing() {
        let backend = FakeBackend::with_initial("DAC", 48_000);
        let mut engine = AudioEngine::with_backend(backend.clone(), Duration::from_secs(60));
        let timeline = Timeline {
            notes: vec![],
            controls: Vec::new(),
            duration: 5.0,
        };
        // Seed an initial timeline and then burst more updates than trash (8) +
        // RETIRED_CAP (64) can hold, followed by Play, all before device loss.
        engine.play(timeline.clone(), 0.0);
        for _ in 0..(8 + RETIRED_CAP + 8) {
            engine.update(timeline.clone());
        }
        engine.play(timeline, 1.0);

        let _ = backend.lose_current();
        assert_eq!(engine.drain_output_events(), vec![OutputEvent::Lost]);
        assert!(!engine.status().playing);

        // Give NullClock several ticks to drain anything that might have been
        // left behind; playback must stay paused.
        thread::sleep(Duration::from_millis(60));
        assert!(!engine.status().playing);
        assert!((engine.status().position - 1.0).abs() < 0.05);
    }

    /// Review (M5): when a compatible device replaces a mismatched device and
    /// fails to open, the stale mismatch label is cleared instead of lingering.
    #[test]
    fn reopen_failure_clears_stale_mismatch_label() {
        let backend = FakeBackend::with_initial("Studio 48k", 48_000);
        let mut engine = AudioEngine::with_backend(backend.clone(), Duration::from_millis(20));
        let _ = backend.lose_current();
        assert_eq!(engine.drain_output_events(), vec![OutputEvent::Lost]);

        backend.set_mismatch("Headset 44.1k", 44_100);
        let mismatch = wait_for_event(&mut engine, Duration::from_secs(1), |e| {
            matches!(e, OutputEvent::SampleRateMismatch { .. })
        });
        assert!(matches!(
            mismatch,
            Some(OutputEvent::SampleRateMismatch { .. })
        ));
        assert_eq!(engine.status().output, SILENT_MISMATCH_LABEL);

        backend.set_reopen_error("Studio 48k", 48_000, "device busy");
        let err = wait_for_event(&mut engine, Duration::from_secs(1), |e| {
            matches!(e, OutputEvent::Error(_))
        });
        assert_eq!(err, Some(OutputEvent::Error("device busy".to_string())));
        assert_eq!(engine.status().output, NO_OUTPUT_LABEL);
    }

    fn ctrl(track: u16, value: u8, time: f64) -> mujica_core::song::TimedControl {
        mujica_core::song::TimedControl {
            controller: CC_SUSTAIN,
            value,
            channel: 0,
            track,
            track_id: 100 + track as u64,
            time,
        }
    }

    #[test]
    fn playback_sustain_orders_repedal_and_chases_on_seek_pause_and_live_edit() {
        let (mut c, calls) = recorder_core();
        let timeline = Timeline {
            notes: vec![long(0, 60, 0.0, 0.5), long(0, 64, 0.5, 1.5)],
            controls: vec![
                ctrl(0, 127, 0.0),
                ctrl(0, 0, 0.5),
                ctrl(0, 127, 0.5),
                ctrl(0, 64, 1.0), // half-pedal
                ctrl(0, 0, 1.5),
            ],
            duration: 2.0,
        };

        // Start at 0: pedal down precedes note-on 60; at 0.5s note-off 60,
        // pedal up, pedal down, then note-on 64; at 1.0s half-pedal CC 64=64.
        c.apply(Command::Play {
            timeline: timeline.clone(),
            from: 0.0,
        });
        secs(&mut c, 1.1);
        assert_eq!(
            *calls.lock(),
            [
                "pedal true",
                "on 60",
                "off 60",
                "pedal false",
                "pedal true",
                "on 64",
                "cc 64=64",
            ]
        );

        // Pausing lifts playback sustain cleanly; resuming chases half-pedal
        // state back on.
        calls.lock().clear();
        c.apply(Command::Pause);
        assert_eq!(*calls.lock(), ["off 64", "pedal false"]);
        calls.lock().clear();
        c.apply(Command::Resume);
        assert_eq!(*calls.lock(), ["cc 64=64"]);

        // Seeking into the middle of a full-pedal span while playing chases
        // pedal=true immediately.
        calls.lock().clear();
        c.apply(Command::Seek(0.25));
        assert_eq!(*calls.lock(), ["pedal false", "pedal true"]);

        // Live edit removing the pedal while playing lifts it immediately
        // (note 60 also covers 0.25s so `Update` starts it under the playhead).
        calls.lock().clear();
        c.apply(Command::Update {
            timeline: Timeline {
                notes: timeline.notes.clone(),
                controls: Vec::new(),
                duration: 2.0,
            },
        });
        assert_eq!(*calls.lock(), ["on 60", "pedal false"]);
    }

    #[test]
    fn playback_sustain_does_not_clobber_live_pedal() {
        let (mut c, calls) = recorder_core();
        // Player holds the live pedal down.
        c.apply(Command::Sustain(127));
        assert_eq!(*calls.lock(), ["pedal true"]);
        calls.lock().clear();

        // Playback presses and releases sustain on the same route, then pauses.
        c.apply(Command::Play {
            timeline: Timeline {
                notes: Vec::new(),
                controls: vec![ctrl(0, 127, 0.0), ctrl(0, 0, 0.2)],
                duration: 0.5,
            },
            from: 0.0,
        });
        secs(&mut c, 0.3);
        c.apply(Command::Pause);
        // Live pedal stayed held the entire time, so no spurious pedal-off!
        assert!(calls.lock().is_empty(), "got {:?}", *calls.lock());

        // Releasing live pedal finally lifts sustain.
        c.apply(Command::Sustain(0));
        assert_eq!(*calls.lock(), ["pedal false"]);
    }

    #[test]
    fn block_events_fire_in_chronological_order() {
        let (mut c, calls) = recorder_core();
        // At 44100 Hz with 64-frame blocks, block [128, 192) contains both
        // pedal-down at frame 140 and note-off at frame 160.
        let sr = c.sample_rate;
        let t_pedal = 140.0 / sr;
        let t_off = 160.0 / sr;
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.0, t_off)],
                controls: vec![ctrl(0, 127, t_pedal)],
                duration: 0.1,
            },
            from: 0.0,
        });
        secs(&mut c, 0.01);
        let seen = calls.lock().clone();
        let pos_pedal = seen.iter().position(|e| e == "pedal true").unwrap();
        let pos_off = seen.iter().position(|e| e == "off 60").unwrap();
        assert!(
            pos_pedal < pos_off,
            "pedal-down at frame 140 must precede note-off at frame 160: {seen:?}"
        );
    }

    #[test]
    fn hardware_half_pedal_passes_raw_value_and_combines_with_typing() {
        let (mut c, calls) = recorder_core();
        c.apply(Command::Sustain(48));
        c.apply(Command::TypingSustain(true));
        c.apply(Command::TypingSustain(false));
        c.apply(Command::Sustain(0));
        assert_eq!(
            *calls.lock(),
            ["cc 64=48", "pedal true", "cc 64=48", "pedal false"]
        );
    }

    #[test]
    fn set_routes_and_timeline_keeps_surviving_track_pedal_on_track_delete() {
        let mut c = core();
        let (slot1, slot2): (Calls, Calls) = Default::default();
        c.apply(Command::SetSlot {
            slot: 1,
            instrument: Some(Box::new(Recorder(slot1.clone()))),
            ack: None,
        });
        c.apply(Command::SetSlot {
            slot: 2,
            instrument: Some(Box::new(Recorder(slot2.clone()))),
            ack: None,
        });
        c.apply(Command::SetRoutes(vec![
            Route {
                slot: 1,
                channel: 0,
            },
            Route {
                slot: 2,
                channel: 0,
            },
        ]));
        let note_on_track1 = TimedNote {
            key: 60,
            velocity: 90,
            channel: 0,
            track: 1,
            track_id: 20,
            start: 0.0,
            end: 0.2,
            hand: None,
            voice: 0,
        };
        let pedal_on_track1 = mujica_core::song::TimedControl {
            controller: CC_SUSTAIN,
            value: 127,
            channel: 0,
            track: 1,
            track_id: 20,
            time: 0.0,
        };
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![note_on_track1],
                controls: vec![pedal_on_track1],
                duration: 2.0,
            },
            from: 0.0,
        });
        secs(&mut c, 0.05);
        slot2.lock().clear();

        // Delete track 0: surviving track (slot 2) shifts from track index 1 -> 0.
        let mut shifted_note = note_on_track1;
        shifted_note.track = 0;
        let mut shifted_pedal = pedal_on_track1;
        shifted_pedal.track = 0;
        c.apply(Command::SetRoutesAndTimeline {
            routes: vec![Route {
                slot: 2,
                channel: 0,
            }],
            input: 0,
            timeline: Timeline {
                notes: vec![shifted_note],
                controls: vec![shifted_pedal],
                duration: 2.0,
            },
        });
        assert!(
            slot2.lock().is_empty(),
            "surviving track must not blip pedal off on track delete: {:?}",
            *slot2.lock()
        );
    }

    #[test]
    fn micro_note_releases_before_later_same_block_pedal_down() {
        let (mut c, calls) = recorder_core();
        let sr = c.sample_rate;
        // Micro-note occupies frames [0, 16), pedal-down arrives at frame 32 in the same 64-frame block.
        c.apply(Command::Play {
            timeline: Timeline {
                notes: vec![long(0, 60, 0.0, 16.0 / sr)],
                controls: vec![ctrl(0, 127, 32.0 / sr)],
                duration: 0.1,
            },
            from: 0.0,
        });
        run(&mut c, 64);
        let seen = calls.lock().clone();
        assert_eq!(
            seen,
            vec!["on 60", "off 60", "pedal true"],
            "micro-note must end before later same-block pedal-down: {seen:?}"
        );
    }
}
