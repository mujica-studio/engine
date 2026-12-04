//! Musical data model: notes and tempo map.
//!
//! Times are stored in ticks so that the file can be exported losslessly and
//! playback stays correct across tempo changes.  Seconds are derived through
//! [`Song::tick_to_sec`] / [`Song::sec_to_tick`], which integrate the tempo map.

use std::collections::BTreeMap;
use std::path::PathBuf;

pub const DEFAULT_PPQ: u16 = 480;
/// A0, the lowest key of a standard 88-key piano.
pub const FIRST_KEY: u8 = 21;
/// C8, the highest key of a standard 88-key piano.
pub const LAST_KEY: u8 = 108;
pub const KEY_COUNT: usize = (LAST_KEY - FIRST_KEY + 1) as usize;
pub const DRUM_CHANNEL: u8 = 9;
/// MIDI CC 64: damper / sustain pedal (`>= 64` down, `1..=63` half-pedal, `0` up).
pub const CC_SUSTAIN: u8 = 64;

/// Lowest BPM accepted by tempo-curve editing controls.
pub const MIN_BPM: f64 = 20.0;
/// Highest BPM accepted by tempo-curve editing controls.
pub const MAX_BPM: f64 = 300.0;
/// Default MIDI pitch dividing left hand (`key < DEFAULT_HAND_SPLIT_KEY`) from
/// right hand (`key >= DEFAULT_HAND_SPLIT_KEY`): Middle C (C4 in scientific
/// pitch, C3 in DAW octave numbering).
pub const DEFAULT_HAND_SPLIT_KEY: u8 = 60;
/// Highest polyphonic voice number (`0` = unassigned, `1..=4` = Voice 1..4).
pub const MAX_VOICE: u8 = 4;

/// Which hand plays a piano track or note. Shared by Piano Roll coloring,
/// Perform falling notes, and future visual/score engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Hand {
    Left,
    Right,
}

impl Hand {
    pub fn label(self) -> &'static str {
        match self {
            Hand::Left => "LH",
            Hand::Right => "RH",
        }
    }

    /// Default split at Middle C (`DEFAULT_HAND_SPLIT_KEY`, MIDI 60).
    pub fn for_key(key: u8) -> Self {
        Self::for_key_at(key, DEFAULT_HAND_SPLIT_KEY)
    }

    pub fn for_key_at(key: u8, split_key: u8) -> Self {
        if key < split_key {
            Hand::Left
        } else {
            Hand::Right
        }
    }
}

/// How tempo transitions from a [`Tempo`] point to the next point.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum TempoCurve {
    /// Hold this BPM until the next tempo point.
    #[default]
    Step,
    /// Smoothly ramp BPM linearly in tick space to the next tempo point.
    Ramp,
}

impl TempoCurve {
    pub fn is_step(&self) -> bool {
        *self == TempoCurve::Step
    }
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Tempo {
    pub tick: u64,
    /// Quarter notes per minute.
    pub bpm: f64,
    /// Transition to the following tempo point (`Step` by default).
    #[serde(default, skip_serializing_if = "TempoCurve::is_step")]
    pub curve: TempoCurve,
}

impl Tempo {
    pub fn step(tick: u64, bpm: f64) -> Self {
        Self {
            tick,
            bpm,
            curve: TempoCurve::Step,
        }
    }

    pub fn ramp(tick: u64, bpm: f64) -> Self {
        Self {
            tick,
            bpm,
            curve: TempoCurve::Ramp,
        }
    }
}

/// Sort, deduplicate (keeping the last event at each tick), sanitize BPMs, and
/// ensure a tempo point exists at tick 0.
pub fn normalize_tempos(tempos: &mut Vec<Tempo>) {
    for t in tempos.iter_mut() {
        t.bpm = sanitize_bpm(t.bpm);
    }
    tempos.sort_by_key(|t| t.tick);
    let mut deduped: Vec<Tempo> = Vec::with_capacity(tempos.len().max(1));
    for t in tempos.drain(..) {
        match deduped.last_mut() {
            Some(last) if last.tick == t.tick => *last = t,
            _ => deduped.push(t),
        }
    }
    if deduped.first().is_none_or(|t| t.tick != 0) {
        deduped.insert(0, Tempo::step(0, 120.0));
    }
    *tempos = deduped;
}

#[derive(Clone, Debug, PartialEq)]
pub struct Note {
    pub key: u8,
    pub velocity: u8,
    pub channel: u8,
    pub start_tick: u64,
    pub duration_ticks: u64,
}

impl Note {
    pub fn end_tick(&self) -> u64 {
        self.start_tick + self.duration_ticks
    }
}

/// A note flattened onto the wall-clock timeline, ready for audio/visuals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimedNote {
    pub key: u8,
    pub velocity: u8,
    pub channel: u8,
    /// Index of the project track it plays on, which picks its instrument.
    /// 0 for a plain song.
    pub track: u16,
    /// The track's stable id (`project::Id.0`), which survives tracks being
    /// added or removed around it. The engine matches sounding notes across
    /// an edit by this, not by `track`. 0 for a plain song.
    pub track_id: u64,
    /// Resolved piano hand (`note.hand.or(track.hand)`), or `None` if untagged.
    pub hand: Option<Hand>,
    /// Polyphonic voice (`0` = unassigned, `1..=4` = Voice 1..4).
    pub voice: u8,
    pub start: f64,
    pub end: f64,
}

impl TimedNote {
    pub fn duration(&self) -> f64 {
        (self.end - self.start).max(0.0)
    }

    pub fn is_active(&self, t: f64) -> bool {
        t >= self.start && t < self.end
    }
}

/// A MIDI control-change event in song ticks (e.g. CC 64 sustain pedal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlChange {
    pub controller: u8,
    pub value: u8,
    pub channel: u8,
    pub tick: u64,
}

/// A control-change event flattened onto the wall-clock timeline, ready for
/// playback and offline rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimedControl {
    pub controller: u8,
    pub value: u8,
    pub channel: u8,
    /// Index of the project track it plays on, which picks its instrument.
    /// 0 for a plain song.
    pub track: u16,
    /// The track's stable id (`project::Id.0`), or 0 for a plain song.
    pub track_id: u64,
    pub time: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timeline {
    pub notes: Vec<TimedNote>,
    pub controls: Vec<TimedControl>,
    pub duration: f64,
}

impl Timeline {
    pub fn active_at(&self, t: f64) -> impl Iterator<Item = &TimedNote> {
        self.notes.iter().filter(move |n| n.is_active(t))
    }

    /// Notes sounding at `t`: physically held notes (`[start, end)`) plus
    /// released notes kept ringing by an uninterrupted CC 64 sustain
    /// (`value >= 64`) on the same `(track_id, track, channel)` scope.
    ///
    /// Tie-breaking matches the audio engine (`NoteOff < Control < NoteOn`): a
    /// pedal pressed at `n.end` does not catch `n`, and a pedal release at
    /// `n.end` (including a same-tick repedal `0` then `127`) releases `n`.
    pub fn sounding_at(&self, t: f64) -> Vec<&TimedNote> {
        let mut down_since: Vec<((u64, u16, u8), Option<f64>)> = Vec::new();
        let ctrl_end = self.controls.partition_point(|c| c.time <= t);
        for c in &self.controls[..ctrl_end] {
            if c.controller != CC_SUSTAIN {
                continue;
            }
            let scope = (c.track_id, c.track, c.channel);
            let slot = match down_since.iter_mut().find(|(s, _)| *s == scope) {
                Some((_, state)) => state,
                None => {
                    down_since.push((scope, None));
                    &mut down_since.last_mut().unwrap().1
                }
            };
            if c.value >= 64 {
                if slot.is_none() {
                    *slot = Some(c.time);
                }
            } else {
                *slot = None;
            }
        }
        self.notes
            .iter()
            .filter(|n| {
                if n.is_active(t) {
                    return true;
                }
                if n.end <= n.start || n.end > t {
                    return false;
                }
                let scope = (n.track_id, n.track, n.channel);
                down_since
                    .iter()
                    .find(|(s, _)| *s == scope)
                    .and_then(|(_, since)| *since)
                    .is_some_and(|since| since < n.end)
            })
            .collect()
    }

    /// Notes whose start time falls in `[from, to)`.
    pub fn starting_in(&self, from: f64, to: f64) -> impl Iterator<Item = &TimedNote> {
        self.notes
            .iter()
            .filter(move |n| n.start >= from && n.start < to)
    }
}

/// A note captured from live input.  Times are seconds relative to the start
/// of the recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecordedNote {
    pub key: u8,
    pub velocity: u8,
    pub start: f64,
    pub end: f64,
}

/// A MIDI control-change event captured from live input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecordedControl {
    pub controller: u8,
    pub value: u8,
    pub time: f64,
}

/// Everything captured during one live recording pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecordedTake {
    pub notes: Vec<RecordedNote>,
    pub controls: Vec<RecordedControl>,
}

#[derive(Clone, Debug)]
pub struct Song {
    pub name: String,
    pub ppq: u16,
    /// Sorted by tick, always contains an entry at tick 0.
    pub tempos: Vec<Tempo>,
    pub time_signature: (u8, u8),
    pub notes: Vec<Note>,
    /// MIDI control-change events (such as CC 64 sustain pedal), sorted by tick.
    pub controls: Vec<ControlChange>,
    /// Initial MIDI `(bank_msb, program)` per MIDI channel (`0..=15`), from
    /// Standard MIDI File Bank Select (CC 0) + Program Change events.
    pub channel_programs: BTreeMap<u8, (u8, u8)>,
    pub source_path: Option<PathBuf>,
}

impl Default for Song {
    fn default() -> Self {
        Self::empty()
    }
}

impl Song {
    pub fn empty() -> Self {
        Self {
            name: "Untitled".to_string(),
            ppq: DEFAULT_PPQ,
            tempos: vec![Tempo::step(0, 120.0)],
            time_signature: (4, 4),
            notes: Vec::new(),
            controls: Vec::new(),
            channel_programs: BTreeMap::new(),
            source_path: None,
        }
    }

    pub fn from_recorded(name: impl Into<String>, recorded: &[RecordedNote]) -> Self {
        Self::from_recorded_take(
            name,
            &RecordedTake {
                notes: recorded.to_vec(),
                controls: Vec::new(),
            },
        )
    }

    pub fn from_recorded_take(name: impl Into<String>, take: &RecordedTake) -> Self {
        let mut song = Self::empty();
        song.name = name.into();
        let mut notes = Vec::with_capacity(take.notes.len());
        for r in &take.notes {
            if r.end <= r.start {
                continue;
            }
            notes.push(Note {
                key: r.key,
                velocity: r.velocity,
                channel: 0,
                start_tick: song.sec_to_tick(r.start),
                duration_ticks: (song.sec_to_tick(r.end) - song.sec_to_tick(r.start)).max(1),
            });
        }
        notes.sort_by_key(|n| n.start_tick);
        song.notes = notes;
        let mut controls: Vec<ControlChange> = take
            .controls
            .iter()
            .map(|c| ControlChange {
                controller: c.controller.min(127),
                value: c.value.min(127),
                channel: 0,
                tick: song.sec_to_tick(c.time.max(0.0)),
            })
            .collect();
        controls.sort_by_key(|c| c.tick);
        song.controls = controls;
        song
    }

    /// Build a new song from a timeline at a fixed tempo.
    pub fn from_timeline(name: impl Into<String>, timeline: &Timeline, bpm: f64) -> Self {
        let mut song = Self::empty();
        song.name = name.into();
        song.tempos = vec![Tempo::step(0, bpm.max(1.0))];
        song.notes = timeline
            .notes
            .iter()
            .filter(|n| n.end > n.start)
            .map(|n| Note {
                key: n.key,
                velocity: n.velocity,
                channel: n.channel,
                start_tick: song.sec_to_tick(n.start),
                duration_ticks: (song.sec_to_tick(n.end) - song.sec_to_tick(n.start)).max(1),
            })
            .collect();
        song.controls = timeline
            .controls
            .iter()
            .map(|c| ControlChange {
                controller: c.controller.min(127),
                value: c.value.min(127),
                channel: c.channel.min(15),
                tick: song.sec_to_tick(c.time.max(0.0)),
            })
            .collect();
        song.controls.sort_by_key(|c| c.tick);
        song
    }

    /// A short, hand-written demo so the visualizer has something to show
    /// before the user opens a file.
    pub fn demo() -> Self {
        let mut song = Self::empty();
        song.name = "Mujica Demo".to_string();
        song.tempos = vec![Tempo::step(0, 92.0)];
        let beat = 480u64;
        // Am – F – C – G, one bar each.
        let chords: [[u8; 3]; 4] = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]];
        let melody = [
            76u8, 74, 72, 71, 69, 67, 65, 64, 67, 69, 72, 74, 76, 79, 76, 72,
        ];

        for (bar, chord) in chords.iter().enumerate() {
            let bar_tick = bar as u64 * 4 * beat;
            song.notes.push(Note {
                key: chord[0].saturating_sub(12),
                velocity: 78,
                channel: 0,
                start_tick: bar_tick,
                duration_ticks: 4 * beat - 30,
            });
            for step in 0..8 {
                song.notes.push(Note {
                    key: chord[step % 3],
                    velocity: 82 + (step as u8 % 3) * 12,
                    channel: 0,
                    start_tick: bar_tick + step as u64 * beat / 2,
                    duration_ticks: beat / 2 - 25,
                });
            }
            song.notes.push(Note {
                key: melody[bar * 4],
                velocity: 100,
                channel: 0,
                start_tick: bar_tick + beat / 2,
                duration_ticks: beat,
            });
            song.notes.push(Note {
                key: melody[bar * 4 + 2],
                velocity: 92,
                channel: 0,
                start_tick: bar_tick + 2 * beat + beat / 2,
                duration_ticks: beat,
            });
        }
        song.notes.sort_by_key(|n| n.start_tick);
        song
    }

    pub fn is_empty(&self) -> bool {
        self.notes.is_empty()
    }

    pub fn note_count(&self) -> usize {
        self.notes.len()
    }

    pub fn duration_ticks(&self) -> u64 {
        self.notes
            .iter()
            .map(Note::end_tick)
            .chain(self.controls.iter().map(|c| c.tick))
            .max()
            .unwrap_or(0)
    }

    pub fn duration_secs(&self) -> f64 {
        self.tick_to_sec(self.duration_ticks())
    }

    /// Instantaneous tempo (BPM) at `tick`, interpolating linear ramps.
    pub fn bpm_at_tick(&self, tick: u64) -> f64 {
        let mut prev_tick = 0u64;
        let mut prev_bpm = 120.0;
        let mut prev_curve = TempoCurve::Step;
        for tempo in &self.tempos {
            let next_bpm = sanitize_bpm(tempo.bpm);
            if tempo.tick > tick {
                if prev_curve == TempoCurve::Ramp && tempo.tick > prev_tick {
                    let frac =
                        (tick.saturating_sub(prev_tick)) as f64 / (tempo.tick - prev_tick) as f64;
                    return prev_bpm + (next_bpm - prev_bpm) * frac;
                }
                return prev_bpm;
            }
            prev_tick = tempo.tick;
            prev_bpm = next_bpm;
            prev_curve = tempo.curve;
        }
        prev_bpm
    }

    /// Instantaneous tempo (BPM) at fractional `tick`, interpolating linear ramps.
    pub fn bpm_at_tick_f64(&self, tick: f64) -> f64 {
        let tick = if tick.is_finite() { tick.max(0.0) } else { 0.0 };
        let mut prev_tick = 0.0f64;
        let mut prev_bpm = 120.0;
        let mut prev_curve = TempoCurve::Step;
        for tempo in &self.tempos {
            let next_tick = tempo.tick as f64;
            let next_bpm = sanitize_bpm(tempo.bpm);
            if next_tick > tick {
                if prev_curve == TempoCurve::Ramp && next_tick > prev_tick {
                    let frac = ((tick - prev_tick) / (next_tick - prev_tick)).clamp(0.0, 1.0);
                    return prev_bpm + (next_bpm - prev_bpm) * frac;
                }
                return prev_bpm;
            }
            prev_tick = next_tick;
            prev_bpm = next_bpm;
            prev_curve = tempo.curve;
        }
        prev_bpm
    }

    /// Instantaneous tempo (BPM) at wall-clock time `sec`.
    pub fn bpm_at_sec(&self, sec: f64) -> f64 {
        self.bpm_at_tick_f64(self.sec_to_tick_f64(sec))
    }

    /// Convert a tick to wall-clock seconds, integrating every step and ramp
    /// tempo segment analytically.
    pub fn tick_to_sec(&self, tick: u64) -> f64 {
        let mut secs = 0.0;
        let mut prev_tick = 0u64;
        let mut prev_bpm = 120.0;
        let mut prev_curve = TempoCurve::Step;
        for tempo in &self.tempos {
            let next_bpm = sanitize_bpm(tempo.bpm);
            if tempo.tick > tick {
                let total = tempo.tick.saturating_sub(prev_tick);
                let dt = tick.saturating_sub(prev_tick);
                if prev_curve == TempoCurve::Ramp && total > 0 && dt > 0 {
                    let bpm_end = prev_bpm + (next_bpm - prev_bpm) * (dt as f64 / total as f64);
                    return secs + segment_secs(dt, self.ppq, prev_bpm, bpm_end, TempoCurve::Ramp);
                }
                return secs + segment_secs(dt, self.ppq, prev_bpm, prev_bpm, TempoCurve::Step);
            }
            let seg_ticks = tempo.tick.saturating_sub(prev_tick);
            secs += segment_secs(seg_ticks, self.ppq, prev_bpm, next_bpm, prev_curve);
            prev_tick = tempo.tick;
            prev_bpm = next_bpm;
            prev_curve = tempo.curve;
        }
        secs + segment_secs(
            tick.saturating_sub(prev_tick),
            self.ppq,
            prev_bpm,
            prev_bpm,
            TempoCurve::Step,
        )
    }

    /// Continuous inverse of [`Self::tick_to_sec`], returning fractional ticks.
    pub fn sec_to_tick_f64(&self, sec: f64) -> f64 {
        if !sec.is_finite() || sec <= 0.0 {
            return 0.0;
        }
        let mut elapsed = 0.0;
        let mut prev_tick = 0u64;
        let mut prev_bpm = 120.0;
        let mut prev_curve = TempoCurve::Step;
        for tempo in &self.tempos {
            let next_bpm = sanitize_bpm(tempo.bpm);
            let seg_ticks = tempo.tick.saturating_sub(prev_tick);
            let seg_secs = segment_secs(seg_ticks, self.ppq, prev_bpm, next_bpm, prev_curve);
            // Accumulate segment-end times in the same left-to-right order as
            // `tick_to_sec` so exact tempo boundaries never drift into the
            // previous segment from repeated subtraction.
            let next_elapsed = elapsed + seg_secs;
            if sec < next_elapsed {
                let dt = secs_to_ticks_in_segment(
                    (sec - elapsed).max(0.0),
                    seg_ticks,
                    self.ppq,
                    prev_bpm,
                    next_bpm,
                    prev_curve,
                );
                return prev_tick as f64 + dt;
            }
            elapsed = next_elapsed;
            prev_tick = tempo.tick;
            prev_bpm = next_bpm;
            prev_curve = tempo.curve;
        }
        prev_tick as f64 + secs_to_ticks_const((sec - elapsed).max(0.0), self.ppq, prev_bpm)
    }

    /// Inverse of [`Self::tick_to_sec`].
    pub fn sec_to_tick(&self, sec: f64) -> u64 {
        let t = self.sec_to_tick_f64(sec);
        if !t.is_finite() || t <= 0.0 {
            0
        } else if t >= u64::MAX as f64 {
            u64::MAX
        } else {
            t.round() as u64
        }
    }

    pub fn timeline(&self) -> Timeline {
        let mut notes: Vec<TimedNote> = self
            .notes
            .iter()
            .map(|n| TimedNote {
                key: n.key,
                velocity: n.velocity,
                channel: n.channel,
                track: 0,
                track_id: 0,
                hand: None,
                voice: 0,
                start: self.tick_to_sec(n.start_tick),
                end: self.tick_to_sec(n.end_tick()),
            })
            .collect();
        notes.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.key.cmp(&b.key)));
        let mut controls: Vec<TimedControl> = self
            .controls
            .iter()
            .map(|c| TimedControl {
                controller: c.controller,
                value: c.value,
                channel: c.channel,
                track: 0,
                track_id: 0,
                time: self.tick_to_sec(c.tick),
            })
            .collect();
        controls.sort_by(|a, b| a.time.total_cmp(&b.time));
        let duration = notes
            .iter()
            .map(|n| n.end)
            .chain(controls.iter().map(|c| c.time))
            .fold(0.0, f64::max);
        Timeline {
            notes,
            controls,
            duration,
        }
    }
}

fn sanitize_bpm(bpm: f64) -> f64 {
    if bpm.is_finite() { bpm.max(1.0) } else { 120.0 }
}

fn segment_secs(ticks: u64, ppq: u16, bpm0: f64, bpm1: f64, curve: TempoCurve) -> f64 {
    if ticks == 0 {
        return 0.0;
    }
    let ppq = ppq.max(1) as f64;
    let b0 = sanitize_bpm(bpm0);
    let b1 = sanitize_bpm(bpm1);
    if curve == TempoCurve::Step || (b1 - b0).abs() < 1e-6 {
        ticks as f64 / ppq * 60.0 / b0
    } else {
        // Exact integral of dt / bpm(t) for linear bpm(t) from b0 to b1 over `ticks`.
        (60.0 / ppq) * (ticks as f64 / (b1 - b0)) * (b1 / b0).ln()
    }
}

fn secs_to_ticks_const(secs: f64, ppq: u16, bpm: f64) -> f64 {
    (secs * sanitize_bpm(bpm) / 60.0 * ppq.max(1) as f64).max(0.0)
}

fn secs_to_ticks_in_segment(
    secs: f64,
    total_ticks: u64,
    ppq: u16,
    bpm0: f64,
    bpm1: f64,
    curve: TempoCurve,
) -> f64 {
    if secs <= 0.0 || total_ticks == 0 {
        return 0.0;
    }
    let ppq_f = ppq.max(1) as f64;
    let b0 = sanitize_bpm(bpm0);
    let b1 = sanitize_bpm(bpm1);
    if curve == TempoCurve::Step || (b1 - b0).abs() < 1e-6 {
        secs_to_ticks_const(secs, ppq, b0).min(total_ticks as f64)
    } else {
        let total = total_ticks as f64;
        let x = secs * ppq_f * (b1 - b0) / (60.0 * total);
        (total * b0 * x.exp_m1() / (b1 - b0)).clamp(0.0, total)
    }
}

pub fn key_name(key: u8) -> String {
    const NAMES: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let name = NAMES[(key % 12) as usize];
    let octave = key as i32 / 12 - 1;
    format!("{name}{octave}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tempo_map_roundtrips() {
        let mut song = Song::empty();
        song.tempos = vec![Tempo::step(0, 120.0), Tempo::step(960, 60.0)];
        // First beat at 120 BPM is 0.5s, second beat also 0.5s.
        assert!((song.tick_to_sec(480) - 0.5).abs() < 1e-9);
        assert!((song.tick_to_sec(960) - 1.0).abs() < 1e-9);
        // After the tempo change one beat takes a full second.
        assert!((song.tick_to_sec(1440) - 2.0).abs() < 1e-9);
        for sec in [0.0, 0.25, 0.5, 1.0, 2.0, 3.7] {
            let tick = song.sec_to_tick(sec);
            assert!((song.tick_to_sec(tick) - sec).abs() < 0.01, "sec={sec}");
        }
    }

    #[test]
    fn tempo_ramp_integrates_and_inverts_accurately() {
        let mut song = Song::empty();
        // Ritardando from 120 -> 60 BPM over 2 beats (960 ticks), then
        // accelerando 60 -> 180 BPM over 2 beats, then step at 180 BPM.
        song.tempos = vec![
            Tempo::ramp(0, 120.0),
            Tempo::ramp(960, 60.0),
            Tempo::step(1920, 180.0),
        ];
        // Analytic duration of 120 -> 60 over 2 beats:
        // (60/480) * (960 / -60) * ln(0.5) = 2 * ln(2) ≈ 1.3862943611 s
        let t_960 = song.tick_to_sec(960);
        let expected_960 = 2.0 * 2.0_f64.ln();
        assert!((t_960 - expected_960).abs() < 1e-9, "got {t_960}");
        // Midpoint of first ramp has BPM = 90.
        assert!((song.bpm_at_tick(480) - 90.0).abs() < 1e-9);
        assert!((song.bpm_at_tick(1440) - 120.0).abs() < 1e-9);
        assert!((song.bpm_at_tick(2400) - 180.0).abs() < 1e-9);
        // Continuous inverse matches across both ramps and trailing step.
        for tick in [0u64, 120, 480, 960, 1200, 1440, 1920, 2400] {
            let sec = song.tick_to_sec(tick);
            let back = song.sec_to_tick_f64(sec);
            assert!(
                (back - tick as f64).abs() < 1e-6,
                "tick={tick} sec={sec} back={back}"
            );
            assert_eq!(song.sec_to_tick(sec), tick);
        }
    }

    #[test]
    fn normalize_tempos_sorts_dedups_and_inserts_zero() {
        let mut tempos = vec![
            Tempo::step(960, 80.0),
            Tempo::ramp(480, f64::NAN),
            Tempo::step(960, 1200.0),
            Tempo::step(1440, -10.0),
        ];
        normalize_tempos(&mut tempos);
        assert_eq!(tempos.len(), 4);
        assert_eq!(tempos[0], Tempo::step(0, 120.0));
        assert_eq!(tempos[1], Tempo::ramp(480, 120.0));
        // Valid imported tempos above 1000 BPM (e.g. SMF 50,000 us/quarter = 1200 BPM)
        // must not be clamped down during normalization.
        assert_eq!(tempos[2], Tempo::step(960, 1200.0));
        assert_eq!(tempos[3], Tempo::step(1440, 1.0));
    }

    #[test]
    fn bpm_at_sec_uses_fractional_tick_for_ramps_and_steps() {
        // 60 -> 180 BPM ramp over 24 ticks at PPQ 24: fractional tick 6.25 is at
        // 0.209629215 s and has instantaneous tempo 60 + 120 * (6.25 / 24) = 91.25 BPM.
        let mut ramp_song = Song::empty();
        ramp_song.ppq = 24;
        ramp_song.tempos = vec![Tempo::ramp(0, 60.0), Tempo::step(24, 180.0)];
        let sec = (60.0 / 24.0) * (24.0 / 120.0) * (91.25f64 / 60.0).ln();
        assert!(
            (ramp_song.bpm_at_sec(sec) - 91.25).abs() < 1e-4,
            "expected 91.25 BPM at fractional tick 6.25, got {}",
            ramp_song.bpm_at_sec(sec)
        );

        // Step change at tick 24 (0.5 s at 120 BPM, PPQ 24): just before 0.5 s
        // (tick 23.75, which would round up to 24), bpm_at_sec must still report 120 BPM.
        let mut step_song = Song::empty();
        step_song.ppq = 24;
        step_song.tempos = vec![Tempo::step(0, 120.0), Tempo::step(24, 180.0)];
        let just_before = 23.75 / 24.0 * 0.5;
        assert_eq!(step_song.bpm_at_sec(just_before), 120.0);
        assert_eq!(step_song.bpm_at_sec(0.5), 180.0);

        // Multi-segment boundary round-trip: accumulating segment-end times
        // must match `tick_to_sec` exactly at every boundary without 1-ULP
        // drift into the previous segment.
        let mut multi = Song::empty();
        multi.ppq = 480;
        multi.tempos = vec![
            Tempo::step(0, 60.0),
            Tempo::step(1920, 88.0),
            Tempo::step(3840, 60.0),
            Tempo::ramp(5760, 93.0),
            Tempo::step(7680, 137.0),
        ];
        for pt in &multi.tempos {
            let sec = multi.tick_to_sec(pt.tick);
            assert_eq!(
                multi.sec_to_tick_f64(sec),
                pt.tick as f64,
                "boundary tick {} drifted",
                pt.tick
            );
            assert_eq!(
                multi.bpm_at_sec(sec),
                pt.bpm,
                "boundary tick {} reported wrong BPM",
                pt.tick
            );
        }
    }

    #[test]
    fn hand_default_split_is_middle_c() {
        assert_eq!(Hand::for_key(59), Hand::Left);
        assert_eq!(Hand::for_key(60), Hand::Right);
        assert_eq!(Hand::Left.label(), "LH");
        assert_eq!(Hand::Right.label(), "RH");
    }

    #[test]
    fn recorded_notes_become_ticks() {
        let recorded = [
            RecordedNote {
                key: 60,
                velocity: 100,
                start: 0.0,
                end: 0.5,
            },
            RecordedNote {
                key: 62,
                velocity: 90,
                start: 0.25,
                end: 0.75,
            },
        ];
        let song = Song::from_recorded("take", &recorded);
        assert_eq!(song.notes.len(), 2);
        assert_eq!(song.notes[0].start_tick, 0);
        assert!((song.timeline().notes[1].start - 0.25).abs() < 0.01);
    }

    #[test]
    fn key_names_are_scientific_pitch() {
        assert_eq!(key_name(21), "A0");
        assert_eq!(key_name(60), "C4");
        assert_eq!(key_name(108), "C8");
    }

    #[test]
    fn song_conversions_preserve_simultaneous_control_order() {
        let take = RecordedTake {
            notes: vec![],
            controls: vec![
                RecordedControl {
                    controller: CC_SUSTAIN,
                    value: 127,
                    time: 0.5,
                },
                RecordedControl {
                    controller: CC_SUSTAIN,
                    value: 0,
                    time: 0.5,
                },
            ],
        };
        let from_take = Song::from_recorded_take("take", &take);
        let vals: Vec<u8> = from_take.controls.iter().map(|c| c.value).collect();
        assert_eq!(vals, vec![127, 0]);

        let tl = from_take.timeline();
        let tl_vals: Vec<u8> = tl.controls.iter().map(|c| c.value).collect();
        assert_eq!(tl_vals, vec![127, 0]);

        let from_tl = Song::from_timeline("rt", &tl, 120.0);
        let rt_vals: Vec<u8> = from_tl.controls.iter().map(|c| c.value).collect();
        assert_eq!(rt_vals, vec![127, 0]);
    }

    #[test]
    fn sounding_at_includes_sustained_notes_and_respects_threshold_and_repedal() {
        let tl = Timeline {
            notes: vec![
                TimedNote {
                    key: 60,
                    velocity: 100,
                    channel: 0,
                    track: 0,
                    track_id: 1,
                    hand: None,
                    voice: 0,
                    start: 0.0,
                    end: 0.1,
                },
                TimedNote {
                    key: 64,
                    velocity: 100,
                    channel: 0,
                    track: 0,
                    track_id: 1,
                    hand: None,
                    voice: 0,
                    start: 0.5,
                    end: 0.6,
                },
                // Different track must not be sustained by track 1's pedal.
                TimedNote {
                    key: 67,
                    velocity: 100,
                    channel: 0,
                    track: 1,
                    track_id: 2,
                    hand: None,
                    voice: 0,
                    start: 0.0,
                    end: 0.1,
                },
            ],
            controls: vec![
                TimedControl {
                    controller: CC_SUSTAIN,
                    value: 127,
                    channel: 0,
                    track: 0,
                    track_id: 1,
                    time: 0.0,
                },
                // Same-tick repedal at 0.5 releases key 60 and catches key 64.
                TimedControl {
                    controller: CC_SUSTAIN,
                    value: 0,
                    channel: 0,
                    track: 0,
                    track_id: 1,
                    time: 0.5,
                },
                TimedControl {
                    controller: CC_SUSTAIN,
                    value: 127,
                    channel: 0,
                    track: 0,
                    track_id: 1,
                    time: 0.5,
                },
                // Half-pedal drop below 64 releases key 64.
                TimedControl {
                    controller: CC_SUSTAIN,
                    value: 48,
                    channel: 0,
                    track: 0,
                    track_id: 1,
                    time: 0.8,
                },
            ],
            duration: 1.0,
        };

        let keys = |t: f64| -> Vec<u8> { tl.sounding_at(t).into_iter().map(|n| n.key).collect() };
        assert_eq!(keys(0.05), vec![60, 67], "both notes held at 0.05 s");
        assert_eq!(
            keys(0.3),
            vec![60],
            "only track 1 key 60 sustained at 0.3 s"
        );
        assert_eq!(
            keys(0.55),
            vec![64],
            "repedal at 0.5 s releases key 60 while key 64 is held"
        );
        assert_eq!(keys(0.7), vec![64], "key 64 sustained after release");
        assert!(
            keys(0.8).is_empty(),
            "CC 64 dropping below 64 releases sustained key 64"
        );
    }
}
