//! The multi-track project: tracks, regions and notes, in ticks.
//!
//! This is what the editors show and what [`crate::edit`] changes. [`Song`]
//! stays the MIDI-file interchange format: [`Project::from_song`] splits one
//! into tracks, and [`Project::to_song`] / [`Project::timeline`] flatten it
//! back for export and playback.
//!
//! Note positions are relative to their region, so moving a region moves its
//! notes. Every object has a stable id so selection and undo survive edits.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::gm;
use crate::song::{
    self, CC_SUSTAIN, ControlChange, Hand, MAX_VOICE, Song, Tempo, TimedControl, TimedNote,
    Timeline, normalize_tempos,
};
use crate::visual::VisualConfig;

fn is_zero(v: &u8) -> bool {
    *v == 0
}

/// Stable identity of a track, region, note or control event within a project.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Id(pub u64);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Note {
    pub id: Id,
    pub key: u8,
    pub velocity: u8,
    /// Ticks from the region start.
    pub start: u64,
    pub len: u64,
    /// Optional piano hand override (`None` inherits the track's [`Track::hand`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand: Option<Hand>,
    /// Polyphonic voice (`0` = unassigned, `1..=4` = Voice 1..4).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub voice: u8,
}

impl Note {
    pub fn end(&self) -> u64 {
        self.start + self.len
    }

    /// Resolve this note's effective hand given its track's default hand.
    pub fn effective_hand(&self, track_hand: Option<Hand>) -> Option<Hand> {
        self.hand.or(track_hand)
    }

    /// Resolve a concrete hand (`Left`/`Right`), falling back to Middle-C split.
    pub fn resolved_hand(&self, track_hand: Option<Hand>) -> Hand {
        self.effective_hand(track_hand)
            .unwrap_or_else(|| Hand::for_key(self.key))
    }
}

/// A MIDI control-change event (such as CC 64 sustain pedal) inside a region.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlEvent {
    pub id: Id,
    pub controller: u8,
    /// Ticks from the region start.
    pub tick: u64,
    /// MIDI controller value (`0..=127`).
    pub value: u8,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Region {
    pub id: Id,
    pub name: String,
    /// Ticks from the project start.
    pub start: u64,
    pub len: u64,
    /// Sorted by start, then key.
    pub notes: Vec<Note>,
    /// Control-change events (e.g. CC 64 sustain pedal), sorted by tick.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub controls: Vec<ControlEvent>,
}

impl Region {
    pub fn end(&self) -> u64 {
        self.start + self.len
    }

    pub fn note(&self, id: Id) -> Option<&Note> {
        self.notes.iter().find(|n| n.id == id)
    }

    pub fn control(&self, id: Id) -> Option<&ControlEvent> {
        self.controls.iter().find(|c| c.id == id)
    }

    pub(crate) fn sort_notes(&mut self) {
        self.notes.sort_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then(a.key.cmp(&b.key))
                .then(a.id.cmp(&b.id))
        });
    }

    pub(crate) fn sort_controls(&mut self) {
        self.controls.sort_by_key(|c| c.tick);
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub id: Id,
    pub name: String,
    /// Index into the theme's track palette.
    pub color: usize,
    /// MIDI channel 0..=15 the track plays on. Tracks that share a plugin
    /// instance (Kontakt) are told apart by channel.
    pub channel: u8,
    pub mute: bool,
    pub solo: bool,
    /// Linear gain, 0.0..=1.5.
    pub volume: f32,
    /// The plugin or SoundFont the track plays (`.vst3`, VST2, or `.sf2` path),
    /// or `None` for the default GM SoundFont / built-in piano. Tracks naming
    /// the same plugin share one instance and are told apart by [`Track::channel`].
    #[serde(default)]
    pub instrument: Option<PathBuf>,
    /// General MIDI / SoundFont bank MSB (`0..=127`, default `0`).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bank: u8,
    /// General MIDI / SoundFont program number (`0..=127`, default `0` = Acoustic Grand Piano).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub program: u8,
    /// Optional default piano hand for notes on this track.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hand: Option<Hand>,
    pub regions: Vec<Region>,
}

impl Track {
    pub fn region(&self, id: Id) -> Option<&Region> {
        self.regions.iter().find(|r| r.id == id)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub name: String,
    pub ppq: u16,
    pub tempos: Vec<Tempo>,
    pub time_signature: (u8, u8),
    pub tracks: Vec<Track>,
    #[serde(default, skip_serializing_if = "VisualConfig::is_default")]
    pub visual: VisualConfig,
    next_id: u64,
}

impl Project {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ppq: song::DEFAULT_PPQ,
            tempos: vec![Tempo::step(0, 120.0)],
            time_signature: (4, 4),
            tracks: Vec::new(),
            visual: VisualConfig::default(),
            next_id: 1,
        }
    }

    /// A fresh project with one empty track on MIDI channel 1.
    pub fn empty() -> Self {
        let mut p = Self::new("Untitled");
        let id = p.alloc();
        p.tracks.push(Track {
            id,
            name: "Inst 1".into(),
            color: 0,
            channel: 0,
            mute: false,
            solo: false,
            volume: 1.0,
            instrument: None,
            bank: 0,
            program: 0,
            hand: None,
            regions: Vec::new(),
        });
        p
    }

    /// Make a project read from a file safe to edit: ids allocate past
    /// every id in use, fields are in range, notes and regions are sorted.
    pub fn repair(&mut self) {
        let mut max = 0;
        for t in &mut self.tracks {
            max = max.max(t.id.0);
            t.channel = t.channel.min(15);
            t.bank &= 127;
            t.program &= 127;
            t.volume = t.volume.clamp(0.0, 1.5);
            for r in &mut t.regions {
                max = max.max(r.id.0);
                r.len = r.len.max(1);
                for n in &mut r.notes {
                    max = max.max(n.id.0);
                    n.key = n.key.min(127);
                    n.velocity = n.velocity.clamp(1, 127);
                    n.len = n.len.max(1);
                    n.voice = n.voice.min(MAX_VOICE);
                }
                r.sort_notes();
                for c in &mut r.controls {
                    max = max.max(c.id.0);
                    c.controller = c.controller.min(127);
                    c.value = c.value.min(127);
                }
                r.sort_controls();
            }
            t.regions.sort_by_key(|r| r.start);
        }
        self.next_id = self.next_id.max(max + 1);
        normalize_tempos(&mut self.tempos);
        self.ppq = self.ppq.max(1);
        self.visual.repair();
    }

    /// A fresh id, unique within this project.
    pub fn alloc(&mut self) -> Id {
        let id = Id(self.next_id);
        self.next_id += 1;
        id
    }

    pub fn ticks_per_beat(&self) -> u64 {
        self.ppq.max(1) as u64
    }

    pub fn ticks_per_bar(&self) -> u64 {
        let (num, den) = self.time_signature;
        // A bar is `num` beats of 1/`den`; the PPQ counts quarter notes.
        self.ticks_per_beat() * num.max(1) as u64 * 4 / den.max(1) as u64
    }

    /// Split a MIDI song into one track per MIDI channel, each with a single
    /// region covering the song, rounded up to whole bars.
    pub fn from_song(song: &Song) -> Self {
        let mut p = Project::new(song.name.clone());
        p.ppq = song.ppq;
        p.tempos = song.tempos.clone();
        normalize_tempos(&mut p.tempos);
        p.time_signature = song.time_signature;
        let bar = p.ticks_per_bar().max(1);
        // Non-zero CC 64 events strictly at `r.len` are clipped out by
        // `region_controls`, so extend past any final non-zero sustain event.
        let ctrl_end = song
            .controls
            .iter()
            .map(|c| {
                if c.controller == CC_SUSTAIN && c.value > 0 {
                    c.tick + 1
                } else {
                    c.tick
                }
            })
            .max()
            .unwrap_or(0);
        let len = song.duration_ticks().max(ctrl_end).div_ceil(bar).max(1) * bar;

        let mut by_channel: BTreeMap<u8, (Vec<&song::Note>, Vec<&ControlChange>)> = BTreeMap::new();
        for n in &song.notes {
            by_channel.entry(n.channel).or_default().0.push(n);
        }
        for c in &song.controls {
            by_channel.entry(c.channel).or_default().1.push(c);
        }
        if by_channel.is_empty() {
            by_channel.insert(0, (Vec::new(), Vec::new()));
        }
        let several = by_channel.len() > 1;
        for (index, (channel, (notes, controls))) in by_channel.into_iter().enumerate() {
            let notes = notes
                .into_iter()
                .map(|n| Note {
                    id: p.alloc(),
                    key: n.key,
                    velocity: n.velocity,
                    start: n.start_tick,
                    len: n.duration_ticks.max(1),
                    hand: None,
                    voice: 0,
                })
                .collect();
            let controls = controls
                .into_iter()
                .map(|c| ControlEvent {
                    id: p.alloc(),
                    controller: c.controller.min(127),
                    tick: c.tick,
                    value: c.value.min(127),
                })
                .collect();
            let name = if several {
                format!("{} · Ch {}", song.name, channel + 1)
            } else {
                song.name.clone()
            };
            let mut region = Region {
                id: p.alloc(),
                name: name.clone(),
                start: 0,
                len,
                notes,
                controls,
            };
            region.sort_notes();
            region.sort_controls();
            let id = p.alloc();
            let explicit_program = song.channel_programs.get(&channel).copied();
            let (bank, program) = explicit_program
                .map(|(b, prog)| (b & 127, prog & 127))
                .unwrap_or((0, 0));
            p.tracks.push(Track {
                id,
                name: track_name(channel, explicit_program.map(|(_, prog)| prog), several),
                color: index,
                channel,
                mute: false,
                solo: false,
                volume: 1.0,
                instrument: None,
                bank,
                program,
                hand: None,
                regions: vec![region],
            });
        }
        p
    }

    /// Flatten to a MIDI song: every note and control event, at its absolute
    /// tick, on its track's channel. Notes past their region's end are not
    /// part of it; control events up to and including the region end are kept
    /// so a pedal-up on the boundary fires cleanly.
    ///
    /// When multiple active tracks target the same MIDI channel with different
    /// `(bank, program)` patches, melodic tracks are automatically remapped to
    /// an unused (or matching-patch) melodic channel so instrument assignments
    /// are preserved across export.
    pub fn to_song(&self) -> Song {
        self.to_song_with_warnings().0
    }

    /// Like [`Project::to_song`], also returning descriptions of any track
    /// patch conflicts that MIDI's 16-channel model cannot resolve (for example
    /// two distinct drum kits on channel 10 or more than 15 distinct melodic
    /// patches).
    pub fn to_song_with_warnings(&self) -> (Song, Vec<String>) {
        let mut s = Song::empty();
        s.name = self.name.clone();
        s.ppq = self.ppq;
        s.tempos = self.tempos.clone();
        s.time_signature = self.time_signature;

        let active_tracks: Vec<(usize, u8, (u8, u8))> = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(idx, t)| {
                let has_note = t
                    .regions
                    .iter()
                    .any(|r| r.notes.iter().any(|n| n.start < r.len));
                let has_ctrl = !track_controls(t).is_empty();
                (has_note || has_ctrl).then_some((
                    idx,
                    t.channel.min(15),
                    (t.bank & 127, t.program & 127),
                ))
            })
            .collect();

        let mut assigned: [Option<(u8, u8)>; 16] = [None; 16];
        let mut export_channel: Vec<Option<u8>> = vec![None; self.tracks.len()];
        let mut warnings: Vec<String> = Vec::new();

        // Pass 1: preserve each active track's preferred channel whenever it is
        // free or already assigned the exact same `(bank, program)` patch.
        for &(idx, preferred, patch) in &active_tracks {
            match assigned[preferred as usize] {
                None => {
                    assigned[preferred as usize] = Some(patch);
                    export_channel[idx] = Some(preferred);
                }
                Some(existing) if existing == patch => {
                    export_channel[idx] = Some(preferred);
                }
                Some(_) => {}
            }
        }

        // Pass 2: remap colliding melodic tracks to a matching or unused
        // melodic channel; report conflicts that MIDI cannot represent.
        for &(idx, preferred, patch) in &active_tracks {
            if export_channel[idx].is_some() {
                continue;
            }
            if preferred == song::DRUM_CHANNEL {
                warnings.push(format!(
                    "{} (Ch 10 drum kit conflict)",
                    self.tracks[idx].name
                ));
                export_channel[idx] = Some(song::DRUM_CHANNEL);
                continue;
            }
            let target = (0..16u8)
                .find(|&c| c != song::DRUM_CHANNEL && assigned[c as usize] == Some(patch))
                .or_else(|| {
                    (0..16u8).find(|&c| c != song::DRUM_CHANNEL && assigned[c as usize].is_none())
                });
            if let Some(ch) = target {
                assigned[ch as usize] = Some(patch);
                export_channel[idx] = Some(ch);
            } else {
                warnings.push(format!(
                    "{} (no free melodic MIDI channel)",
                    self.tracks[idx].name
                ));
                export_channel[idx] = Some(preferred);
            }
        }

        for &(idx, _, _) in &active_tracks {
            let t = &self.tracks[idx];
            let ch = export_channel[idx].unwrap_or_else(|| t.channel.min(15));
            for r in &t.regions {
                for n in &r.notes {
                    if n.start >= r.len {
                        continue;
                    }
                    s.notes.push(song::Note {
                        key: n.key,
                        velocity: n.velocity,
                        channel: ch,
                        start_tick: r.start + n.start,
                        duration_ticks: n.len.min(r.len - n.start).max(1),
                    });
                }
            }
            for (tick, controller, value) in track_controls(t) {
                s.controls.push(ControlChange {
                    controller,
                    value,
                    channel: ch,
                    tick,
                });
            }
        }

        for (ch, patch) in assigned.iter().enumerate() {
            if let Some(patch) = *patch {
                s.channel_programs.insert(ch as u8, patch);
            }
        }
        s.notes.sort_by_key(|n| (n.start_tick, n.key));
        s.controls.sort_by_key(|c| c.tick);
        (s, warnings)
    }

    /// Whether a track should sound, given mute and solo across tracks.
    pub fn audible(&self, track: &Track) -> bool {
        if self.tracks.iter().any(|t| t.solo) {
            track.solo
        } else {
            !track.mute
        }
    }

    /// What the engine plays: audible tracks only, in seconds. Each note and
    /// control event carries its track's index and channel, which route it to
    /// the track's instrument; track volume is the engine's gain stage, not
    /// part of this.
    pub fn timeline(&self) -> Timeline {
        let notes = self
            .placed_notes()
            .filter(|(i, _)| self.audible(&self.tracks[*i]))
            .map(|(_, n)| n)
            .collect();
        let controls = self
            .placed_controls()
            .filter(|(i, _)| self.audible(&self.tracks[*i]))
            .map(|(_, c)| c)
            .collect();
        // The song ends where its last region ends, even if that bar is silent.
        let mut tl = Timeline {
            notes,
            controls,
            duration: self.tick_to_sec(self.end()),
        };
        tl.notes
            .sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| a.key.cmp(&b.key)));
        tl.controls.sort_by(|a, b| a.time.total_cmp(&b.time));
        tl.duration = tl
            .notes
            .iter()
            .map(|n| n.end)
            .chain(tl.controls.iter().map(|c| c.time))
            .fold(tl.duration, f64::max);
        tl
    }

    /// Every note at its absolute position, with its track. For drawing.
    pub fn timed_notes(&self) -> Vec<(Id, TimedNote)> {
        let mut out: Vec<(Id, TimedNote)> = self
            .placed_notes()
            .map(|(i, n)| (self.tracks[i].id, n))
            .collect();
        out.sort_by(|a, b| a.1.start.total_cmp(&b.1.start));
        out
    }

    /// Notes inside their regions, in seconds, with their track index.
    fn placed_notes(&self) -> impl Iterator<Item = (usize, TimedNote)> + '_ {
        let tempo = self.to_song_tempo();
        self.tracks.iter().enumerate().flat_map(move |(i, t)| {
            let tempo = tempo.clone();
            t.regions.iter().flat_map(move |r| {
                let tempo = tempo.clone();
                r.notes.iter().filter(|n| n.start < r.len).map(move |n| {
                    let start = r.start + n.start;
                    let end = start + n.len.min(r.len - n.start).max(1);
                    (
                        i,
                        TimedNote {
                            key: n.key,
                            velocity: n.velocity,
                            channel: t.channel,
                            track: i as u16,
                            track_id: t.id.0,
                            hand: n.effective_hand(t.hand),
                            voice: n.voice,
                            start: tempo.tick_to_sec(start),
                            end: tempo.tick_to_sec(end),
                        },
                    )
                })
            })
        })
    }

    /// Control events inside their regions, in seconds, with their track index.
    /// An active sustain pedal at a region's end receives a synthetic release
    /// at `r.start + r.len` so trimmed or split regions never stick down,
    /// unless an adjacent region immediately sets sustain at its start.
    fn placed_controls(&self) -> impl Iterator<Item = (usize, TimedControl)> + '_ {
        let tempo = self.to_song_tempo();
        self.tracks.iter().enumerate().flat_map(move |(i, t)| {
            let tempo = tempo.clone();
            track_controls(t)
                .into_iter()
                .map(move |(tick, controller, value)| {
                    (
                        i,
                        TimedControl {
                            controller,
                            value,
                            channel: t.channel,
                            track: i as u16,
                            track_id: t.id.0,
                            time: tempo.tick_to_sec(tick),
                        },
                    )
                })
        })
    }

    /// Last region end, in ticks.
    pub fn end(&self) -> u64 {
        self.tracks
            .iter()
            .flat_map(|t| t.regions.iter().map(Region::end))
            .max()
            .unwrap_or(0)
    }

    pub fn tick_to_sec(&self, tick: u64) -> f64 {
        self.to_song_tempo().tick_to_sec(tick)
    }

    pub fn sec_to_tick(&self, sec: f64) -> u64 {
        self.to_song_tempo().sec_to_tick(sec)
    }

    pub fn sec_to_tick_f64(&self, sec: f64) -> f64 {
        self.to_song_tempo().sec_to_tick_f64(sec)
    }

    pub fn bpm_at_tick(&self, tick: u64) -> f64 {
        self.to_song_tempo().bpm_at_tick(tick)
    }

    pub fn bpm_at_sec(&self, sec: f64) -> f64 {
        self.to_song_tempo().bpm_at_sec(sec)
    }

    fn to_song_tempo(&self) -> Song {
        let mut s = Song::empty();
        s.ppq = self.ppq;
        s.tempos = self.tempos.clone();
        s
    }

    pub fn track(&self, id: Id) -> Option<&Track> {
        self.tracks.iter().find(|t| t.id == id)
    }

    pub(crate) fn track_mut(&mut self, id: Id) -> Option<&mut Track> {
        self.tracks.iter_mut().find(|t| t.id == id)
    }

    /// The region with `id`, and the track that holds it.
    pub fn find_region(&self, id: Id) -> Option<(&Track, &Region)> {
        self.tracks
            .iter()
            .find_map(|t| t.region(id).map(|r| (t, r)))
    }

    pub(crate) fn region_mut(&mut self, id: Id) -> Option<&mut Region> {
        self.tracks
            .iter_mut()
            .find_map(|t| t.regions.iter_mut().find(|r| r.id == id))
    }

    /// Where a region sits: (track index, region index).
    pub(crate) fn region_index(&self, id: Id) -> Option<(usize, usize)> {
        self.tracks
            .iter()
            .enumerate()
            .find_map(|(ti, t)| t.regions.iter().position(|r| r.id == id).map(|ri| (ti, ri)))
    }
}

fn track_name(channel: u8, explicit_program: Option<u8>, several: bool) -> String {
    if channel == song::DRUM_CHANNEL {
        match explicit_program {
            Some(prog) if prog != 0 => gm::drum_kit_name(prog).to_string(),
            _ => "Drums".to_string(),
        }
    } else if let Some(prog) = explicit_program {
        gm::instrument_name(prog).to_string()
    } else if several {
        format!("Channel {}", channel + 1)
    } else {
        "Grand Piano".to_string()
    }
}

/// In-range control events of a region, sorted stably by region-relative tick.
/// Non-zero sustain events strictly at `r.len` are skipped (matching note clipping).
pub(crate) fn clipped_region_controls(r: &Region) -> Vec<&ControlEvent> {
    let mut in_range: Vec<&ControlEvent> = r
        .controls
        .iter()
        .filter(|c| {
            c.tick < r.len || (c.tick == r.len && (c.controller != CC_SUSTAIN || c.value == 0))
        })
        .collect();
    in_range.sort_by_key(|c| c.tick);
    in_range
}

/// Control events across all regions of a track at absolute ticks.
///
/// Regions are walked chronologically in playback order `(start, end)`.
/// Non-zero sustain events strictly at `r.len` are skipped (matching note
/// clipping). When a region that still held sustain ends at tick `T`, a
/// synthetic CC 64 = 0 is emitted at `T` unless track sustain is already 0,
/// another still-active overlapping region holds sustain, or a real CC 64
/// event occurs at `T`.
pub(crate) fn track_controls(t: &Track) -> Vec<(u64, u8, u8)> {
    let mut regions: Vec<&Region> = t.regions.iter().collect();
    regions.sort_by_key(|r| (r.start, r.end()));
    let n = regions.len();
    if n == 0 {
        return Vec::new();
    }

    let mut events: Vec<(u64, usize, u8, u8)> = Vec::new();
    let mut ends: Vec<(u64, usize)> = Vec::with_capacity(n);
    for (ri, r) in regions.iter().enumerate() {
        ends.push((r.end(), ri));
        for c in clipped_region_controls(r) {
            events.push((
                r.start + c.tick,
                ri,
                c.controller.min(127),
                c.value.min(127),
            ));
        }
    }
    events.sort_by_key(|&(tick, ri, _, _)| (tick, ri));
    ends.sort_by_key(|&(tick, ri)| (tick, ri));

    let mut out = Vec::with_capacity(events.len() + n);
    let mut region_sustain = vec![0u8; n];
    let mut track_sustain = 0u8;
    let mut ei = 0usize;
    let mut di = 0usize;

    while ei < events.len() || di < ends.len() {
        let next_e = events.get(ei).map_or(u64::MAX, |e| e.0);
        let next_d = ends.get(di).map_or(u64::MAX, |d| d.0);
        let t_now = next_e.min(next_d);

        let mut any_ending_held = false;
        while di < ends.len() && ends[di].0 == t_now {
            let ri = ends[di].1;
            if region_sustain[ri] > 0 {
                any_ending_held = true;
            }
            region_sustain[ri] = 0;
            di += 1;
        }

        let e_start = ei;
        while ei < events.len() && events[ei].0 == t_now {
            ei += 1;
        }
        let events_here = &events[e_start..ei];

        if any_ending_held && track_sustain > 0 {
            let other_active_holds = (0..n).any(|j| {
                region_sustain[j] > 0 && regions[j].start <= t_now && t_now < regions[j].end()
            });
            let has_real_sustain_here = events_here.iter().any(|e| e.2 == CC_SUSTAIN);
            if !other_active_holds && !has_real_sustain_here {
                out.push((t_now, CC_SUSTAIN, 0));
                track_sustain = 0;
            }
        }

        for &(tick, ri, controller, value) in events_here {
            if controller == CC_SUSTAIN {
                track_sustain = value;
                if tick < regions[ri].end() {
                    region_sustain[ri] = value;
                }
            }
            out.push((tick, controller, value));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review M15: a hand-edited file with tempos out of order must not underflow
    /// in tick/second conversion, and `repair` puts the map back in order.
    #[test]
    fn repair_sorts_an_out_of_order_tempo_map() {
        let mut p = Project::empty();
        p.tempos = vec![Tempo::step(1920, 60.0), Tempo::step(0, 120.0)];
        // Before repair: must not panic. Past both entries, the second (tick 0)
        // came after 1920 and the subtraction underflowed in debug builds.
        let _ = p.tick_to_sec(3000);
        p.repair();
        assert_eq!(
            p.tempos.iter().map(|t| t.tick).collect::<Vec<_>>(),
            vec![0, 1920]
        );
        // One bar at 120 BPM is 2 s, then a beat at 60 BPM is 1 s.
        let beat = p.ticks_per_beat();
        assert!((p.tick_to_sec(1920) - 2.0).abs() < 1e-9);
        assert!((p.tick_to_sec(1920 + beat) - 3.0).abs() < 1e-9);
    }

    fn two_channel_song() -> Song {
        let mut s = Song::empty();
        s.name = "Duet".into();
        s.notes = vec![
            song::Note {
                key: 60,
                velocity: 100,
                channel: 0,
                start_tick: 0,
                duration_ticks: 480,
            },
            song::Note {
                key: 64,
                velocity: 90,
                channel: 0,
                start_tick: 480,
                duration_ticks: 480,
            },
            song::Note {
                key: 40,
                velocity: 80,
                channel: 1,
                start_tick: 0,
                duration_ticks: 1920,
            },
        ];
        s
    }

    #[test]
    fn song_splits_into_one_track_per_channel() {
        let p = Project::from_song(&two_channel_song());
        assert_eq!(p.tracks.len(), 2);
        assert_eq!(p.tracks[0].channel, 0);
        assert_eq!(p.tracks[0].regions[0].notes.len(), 2);
        assert_eq!(p.tracks[1].regions[0].notes.len(), 1);
        // Regions round up to whole bars (4/4 at 480 PPQ = 1920 ticks).
        assert_eq!(p.tracks[0].regions[0].len, 1920);
    }

    #[test]
    fn to_song_round_trips_notes_and_channels() {
        let song = two_channel_song();
        let back = Project::from_song(&song).to_song();
        let mut want: Vec<_> = song
            .notes
            .iter()
            .map(|n| (n.start_tick, n.key, n.channel, n.duration_ticks))
            .collect();
        let mut got: Vec<_> = back
            .notes
            .iter()
            .map(|n| (n.start_tick, n.key, n.channel, n.duration_ticks))
            .collect();
        want.sort();
        got.sort();
        assert_eq!(got, want);
    }

    #[test]
    fn ids_are_unique() {
        let p = Project::from_song(&two_channel_song());
        let mut ids: Vec<Id> = p
            .tracks
            .iter()
            .flat_map(|t| {
                std::iter::once(t.id).chain(
                    t.regions
                        .iter()
                        .flat_map(|r| std::iter::once(r.id).chain(r.notes.iter().map(|n| n.id))),
                )
            })
            .collect();
        let n = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), n);
    }

    #[test]
    fn solo_and_mute_decide_what_plays() {
        let mut p = Project::from_song(&two_channel_song());
        assert_eq!(p.timeline().notes.len(), 3);
        p.tracks[1].mute = true;
        assert_eq!(p.timeline().notes.len(), 2);
        p.tracks[1].mute = false;
        p.tracks[1].solo = true;
        let tl = p.timeline();
        assert_eq!(tl.notes.len(), 1);
        assert_eq!(tl.notes[0].key, 40);
    }

    #[test]
    fn timeline_notes_know_their_track() {
        let mut p = Project::from_song(&two_channel_song());
        // Volume is the engine's gain stage; it leaves velocities alone.
        p.tracks[0].volume = 0.5;
        let tl = p.timeline();
        let by_track = |t: u16| {
            tl.notes
                .iter()
                .filter(|n| n.track == t)
                .map(|n| (n.key, n.velocity, n.channel))
                .collect::<Vec<_>>()
        };
        assert_eq!(by_track(0), vec![(60, 100, 0), (64, 90, 0)]);
        assert_eq!(by_track(1), vec![(40, 80, 1)]);
        // A muted track drops out but the others keep their index.
        p.tracks[0].mute = true;
        assert!(p.timeline().notes.iter().all(|n| n.track == 1));
    }

    #[test]
    fn notes_past_the_region_end_are_cut() {
        let mut p = Project::from_song(&two_channel_song());
        p.tracks[0].regions[0].len = 480;
        let s = p.to_song();
        let keys: Vec<u8> = s
            .notes
            .iter()
            .filter(|n| n.channel == 0)
            .map(|n| n.key)
            .collect();
        assert_eq!(keys, vec![60]);
    }

    #[test]
    fn trimmed_or_unclosed_sustain_closes_at_region_end() {
        let mut p = Project::from_song(&two_channel_song());
        let id1 = p.alloc();
        let id2 = p.alloc();
        let r = &mut p.tracks[0].regions[0];
        r.len = 960;
        r.controls = vec![
            ControlEvent {
                id: id1,
                controller: CC_SUSTAIN,
                value: 127,
                tick: 240,
            },
            // Past the trimmed region end — filtered out.
            ControlEvent {
                id: id2,
                controller: CC_SUSTAIN,
                value: 0,
                tick: 1440,
            },
        ];

        let song = p.to_song();
        let song_cc: Vec<(u64, u8, u8)> = song
            .controls
            .iter()
            .map(|c| (c.tick, c.controller, c.value))
            .collect();
        assert_eq!(song_cc, vec![(240, CC_SUSTAIN, 127), (960, CC_SUSTAIN, 0)]);

        let tl = p.timeline();
        let tl_cc: Vec<(u64, u8, u8)> = tl
            .controls
            .iter()
            .map(|c| (p.sec_to_tick(c.time), c.controller, c.value))
            .collect();
        assert_eq!(tl_cc, vec![(240, CC_SUSTAIN, 127), (960, CC_SUSTAIN, 0)]);

        // A second region starting right at 960 with pedal-down at tick 0
        // continues sustain continuously without an artificial dip to 0.
        let r2_id = p.alloc();
        let c3 = p.alloc();
        let c4 = p.alloc();
        p.tracks[0].regions.push(Region {
            id: r2_id,
            name: "Part 2".to_string(),
            start: 960,
            len: 480,
            notes: Vec::new(),
            controls: vec![
                ControlEvent {
                    id: c3,
                    controller: CC_SUSTAIN,
                    value: 127,
                    tick: 0,
                },
                ControlEvent {
                    id: c4,
                    controller: CC_SUSTAIN,
                    value: 0,
                    tick: 480,
                },
            ],
        });
        let song2_cc: Vec<(u64, u8, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.controller, c.value))
            .collect();
        assert_eq!(
            song2_cc,
            vec![
                (240, CC_SUSTAIN, 127),
                (960, CC_SUSTAIN, 127),
                (1440, CC_SUSTAIN, 0),
            ],
            "adjacent region starting with CC 64 continues sustain without an artificial 0 dip"
        );

        // Moving the second region later opens a gap, so the first region closes
        // sustain cleanly at 960.
        p.tracks[0].regions[1].start = 1440;
        let song3_cc: Vec<(u64, u8, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.controller, c.value))
            .collect();
        assert_eq!(
            song3_cc,
            vec![
                (240, CC_SUSTAIN, 127),
                (960, CC_SUSTAIN, 0),
                (1440, CC_SUSTAIN, 127),
                (1920, CC_SUSTAIN, 0),
            ]
        );
    }

    #[test]
    fn from_song_imports_control_only_channel_and_preserves_equal_tick_order() {
        let mut s = Song::empty();
        s.notes.push(song::Note {
            key: 60,
            velocity: 100,
            channel: 0,
            start_tick: 0,
            duration_ticks: 480,
        });
        // Channel 1 has only controls, including an explicit [127, 0] pair at
        // the same tick whose source order must not be reversed.
        s.controls.push(ControlChange {
            controller: CC_SUSTAIN,
            value: 127,
            channel: 1,
            tick: 240,
        });
        s.controls.push(ControlChange {
            controller: CC_SUSTAIN,
            value: 0,
            channel: 1,
            tick: 240,
        });
        let p = Project::from_song(&s);
        assert_eq!(
            p.tracks.len(),
            2,
            "control-only channel must become a track"
        );
        assert_eq!(p.tracks[1].channel, 1);
        let vals: Vec<u8> = p.tracks[1].regions[0]
            .controls
            .iter()
            .map(|c| c.value)
            .collect();
        assert_eq!(vals, vec![127, 0], "equal-tick source order preserved");
        let rt_vals: Vec<u8> = p.to_song().controls.iter().map(|c| c.value).collect();
        assert_eq!(rt_vals, vec![127, 0]);
        let tl_vals: Vec<u8> = p.timeline().controls.iter().map(|c| c.value).collect();
        assert_eq!(tl_vals, vec![127, 0]);
    }

    #[test]
    fn nonzero_sustain_strictly_at_region_end_is_skipped() {
        let mut p = Project::from_song(&two_channel_song());
        let id = p.alloc();
        let r = &mut p.tracks[0].regions[0];
        r.len = 480;
        r.controls = vec![ControlEvent {
            id,
            controller: CC_SUSTAIN,
            value: 127,
            tick: 480,
        }];
        assert!(p.to_song().controls.is_empty());
        assert!(p.timeline().controls.is_empty());
    }

    #[test]
    fn from_song_retains_final_nonzero_sustain_at_bar_boundary() {
        let mut s = Song::empty();
        s.notes.push(song::Note {
            key: 60,
            velocity: 90,
            channel: 0,
            start_tick: 0,
            duration_ticks: 480,
        });
        s.controls.push(ControlChange {
            controller: CC_SUSTAIN,
            value: 127,
            channel: 0,
            tick: 1920, // exact 1-bar boundary at 4/4, 480 PPQ
        });
        let p = Project::from_song(&s);
        assert_eq!(p.tracks[0].regions[0].len, 3840);
        assert_eq!(
            p.to_song()
                .controls
                .iter()
                .map(|c| (c.tick, c.value))
                .collect::<Vec<_>>(),
            vec![(1920, 127), (3840, 0)]
        );

        // A pedal-up (0) at the bar end must not pad an extra empty bar.
        let mut closed = Song::empty();
        closed.notes.push(song::Note {
            key: 60,
            velocity: 90,
            channel: 0,
            start_tick: 0,
            duration_ticks: 1920,
        });
        closed.controls.push(ControlChange {
            controller: CC_SUSTAIN,
            value: 127,
            channel: 0,
            tick: 0,
        });
        closed.controls.push(ControlChange {
            controller: CC_SUSTAIN,
            value: 0,
            channel: 0,
            tick: 1920,
        });
        let p_closed = Project::from_song(&closed);
        assert_eq!(p_closed.tracks[0].regions[0].len, 1920);
    }

    #[test]
    fn overlapping_regions_keep_sustain_alive_while_later_region_holds_it() {
        let mut p = Project::new("overlap");
        let tid = p.alloc();
        let r1 = p.alloc();
        let r2 = p.alloc();
        let c1 = p.alloc();
        let c2 = p.alloc();
        p.tracks.push(Track {
            id: tid,
            name: "Piano".to_string(),
            color: 0,
            channel: 0,
            volume: 1.0,
            mute: false,
            solo: false,
            instrument: None,
            bank: 0,
            program: 0,
            hand: None,
            regions: vec![
                Region {
                    id: r1,
                    name: "A".to_string(),
                    start: 0,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: c1,
                        controller: CC_SUSTAIN,
                        value: 127,
                        tick: 0,
                    }],
                },
                Region {
                    id: r2,
                    name: "B".to_string(),
                    start: 480,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: c2,
                        controller: CC_SUSTAIN,
                        value: 127,
                        tick: 0,
                    }],
                },
            ],
        });
        let cc: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(
            cc,
            vec![(0, 127), (480, 127), (1440, 0)],
            "region A ending at 960 must not emit a synthetic 0 while region B holds sustain"
        );

        // If region B released sustain at 480 instead of holding it, region A
        // ending at 960 must not emit a redundant release.
        p.tracks[0].regions[1].controls[0].value = 0;
        let cc_rel: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(cc_rel, vec![(0, 127), (480, 0)]);

        // If region B has no sustain events at all, region A still releases at 960.
        p.tracks[0].regions[1].controls.clear();
        let cc_none: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(cc_none, vec![(0, 127), (960, 0)]);
    }

    #[test]
    fn to_song_remaps_conflicting_melodic_patches_and_reports_drum_conflict() {
        let mut p = Project::empty();
        // Track 0: Piano (0, 0) on channel 0.
        p.tracks[0].name = "Piano".to_string();
        p.tracks[0].channel = 0;
        p.tracks[0].bank = 0;
        p.tracks[0].program = 0;
        let r0 = p.alloc();
        let n0 = p.alloc();
        p.tracks[0].regions.push(Region {
            id: r0,
            name: "Piano".to_string(),
            start: 0,
            len: 960,
            notes: vec![Note {
                id: n0,
                key: 60,
                velocity: 90,
                start: 0,
                len: 480,
                hand: None,
                voice: 0,
            }],
            controls: Vec::new(),
        });

        // Track 1: Violin (0, 40) ALSO on channel 0 — must remap instead of
        // overwriting Piano (0, 0).
        let t1 = p.alloc();
        let r1 = p.alloc();
        let n1 = p.alloc();
        p.tracks.push(Track {
            id: t1,
            name: "Violin".to_string(),
            color: 1,
            channel: 0,
            mute: false,
            solo: false,
            volume: 1.0,
            instrument: None,
            bank: 0,
            program: 40,
            hand: None,
            regions: vec![Region {
                id: r1,
                name: "Violin".to_string(),
                start: 0,
                len: 960,
                notes: vec![Note {
                    id: n1,
                    key: 67,
                    velocity: 85,
                    start: 0,
                    len: 480,
                    hand: None,
                    voice: 0,
                }],
                controls: Vec::new(),
            }],
        });

        let (song, warnings) = p.to_song_with_warnings();
        assert!(warnings.is_empty(), "melodic conflict should remap cleanly");
        assert_eq!(song.channel_programs.get(&0), Some(&(0, 0)));
        assert_eq!(song.channel_programs.get(&1), Some(&(0, 40)));
        let piano_ch = song.notes.iter().find(|n| n.key == 60).unwrap().channel;
        let violin_ch = song.notes.iter().find(|n| n.key == 67).unwrap().channel;
        assert_eq!(piano_ch, 0);
        assert_eq!(violin_ch, 1);

        // Two distinct drum kits on channel 9 cannot be remapped off channel 9;
        // export must surface a conflict warning.
        let t2 = p.alloc();
        let r2 = p.alloc();
        let n2 = p.alloc();
        p.tracks.push(Track {
            id: t2,
            name: "Standard Drums".to_string(),
            color: 2,
            channel: song::DRUM_CHANNEL,
            mute: false,
            solo: false,
            volume: 1.0,
            instrument: None,
            bank: 0,
            program: 0,
            hand: None,
            regions: vec![Region {
                id: r2,
                name: "D1".to_string(),
                start: 0,
                len: 960,
                notes: vec![Note {
                    id: n2,
                    key: 36,
                    velocity: 100,
                    start: 0,
                    len: 240,
                    hand: None,
                    voice: 0,
                }],
                controls: Vec::new(),
            }],
        });
        let t3 = p.alloc();
        let r3 = p.alloc();
        let n3 = p.alloc();
        p.tracks.push(Track {
            id: t3,
            name: "Jazz Drums".to_string(),
            color: 3,
            channel: song::DRUM_CHANNEL,
            mute: false,
            solo: false,
            volume: 1.0,
            instrument: None,
            bank: 0,
            program: 32,
            hand: None,
            regions: vec![Region {
                id: r3,
                name: "D2".to_string(),
                start: 0,
                len: 960,
                notes: vec![Note {
                    id: n3,
                    key: 38,
                    velocity: 100,
                    start: 0,
                    len: 240,
                    hand: None,
                    voice: 0,
                }],
                controls: Vec::new(),
            }],
        });
        let (_, drum_warnings) = p.to_song_with_warnings();
        assert_eq!(drum_warnings.len(), 1);
        assert!(drum_warnings[0].contains("Jazz Drums"));
    }
}
