//! Every change to a [`Project`], as an invertible command.
//!
//! [`Edit::apply`] makes the change and returns the edit that undoes it, so
//! [`History`] only stores what each step needs to reverse, not snapshots.
//! A drag commits once: the view applies its preview through
//! [`History::preview`], which replaces the previous preview step instead of
//! stacking a new one, and [`History::commit`] seals it on pointer-up.

use crate::project::{ControlEvent, Id, Note, Project, Region, Track};
use crate::song::{CC_SUSTAIN, Hand, MAX_VOICE, Tempo, normalize_tempos};
use crate::visual::VisualConfig;

#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    /// Move notes of one region by (ticks, semitones). Notes stop at the
    /// region start and at the edges of the MIDI key range.
    MoveNotes {
        region: Id,
        notes: Vec<Id>,
        ticks: i64,
        keys: i32,
    },
    /// Change note lengths by `ticks`. A note is not shortened below `min`, or
    /// below its own length if that is already shorter: resizing never makes a
    /// short note longer than it was by itself.
    ResizeNotes {
        region: Id,
        notes: Vec<Id>,
        ticks: i64,
        min: u64,
    },
    /// Set note velocities (one entry per note).
    SetVelocity {
        region: Id,
        velocities: Vec<(Id, u8)>,
    },
    /// Set per-note piano hand overrides (`None` inherits the track hand).
    SetNoteHand {
        region: Id,
        hands: Vec<(Id, Option<Hand>)>,
    },
    /// Set per-note polyphonic voice (`0` = unassigned, `1..=4` = Voice 1..4).
    SetNoteVoice {
        region: Id,
        voices: Vec<(Id, u8)>,
    },
    /// Insert notes as given (ids already allocated).
    AddNotes {
        region: Id,
        notes: Vec<Note>,
    },
    DeleteNotes {
        region: Id,
        notes: Vec<Id>,
    },
    /// Snap note starts to a grid of `grid` ticks with `strength` 0..=1.
    Quantize {
        region: Id,
        notes: Vec<Id>,
        grid: u64,
        strength: f32,
    },
    /// Put notes back exactly (inverse of edits that change several fields).
    RestoreNotes {
        region: Id,
        notes: Vec<Note>,
    },

    /// Insert control-change events (e.g. CC 64 sustain pedal) with ids already allocated.
    AddControls {
        region: Id,
        controls: Vec<ControlEvent>,
    },
    DeleteControls {
        region: Id,
        controls: Vec<Id>,
    },
    /// Move control events horizontally by `ticks` and vertically by `value_delta`
    /// (clamped to `0..=127` and tick `>= 0`).
    MoveControls {
        region: Id,
        controls: Vec<Id>,
        ticks: i64,
        value_delta: i32,
    },
    /// Set explicit `(tick, value)` pairs for control events.
    SetControls {
        region: Id,
        updates: Vec<(Id, u64, u8)>,
    },
    /// Restore a region's full control list in exact order (inverse of control
    /// edits so equal-tick ordering survives undo and redo).
    RestoreControls {
        region: Id,
        controls: Vec<ControlEvent>,
    },

    /// Move regions by `ticks` and `tracks` positions down (negative = up).
    MoveRegions {
        regions: Vec<Id>,
        ticks: i64,
        tracks: i32,
    },
    /// Change a region's length (its notes stay where they are).
    ResizeRegion {
        region: Id,
        len: u64,
    },
    /// Cut a region in two at an absolute tick. `new_region` is the id the
    /// right half gets; `new_notes` and `new_controls` are the ids for notes
    /// and control events that move into it.
    SplitRegion {
        region: Id,
        at: u64,
        new_region: Id,
        new_notes: Vec<Id>,
        new_controls: Vec<Id>,
    },
    /// Merge regions on one track into the first, which spans them all.
    /// `new_controls` supplies fresh ids for any boundary sustain releases
    /// materialized when an unclosed sustain ends before a gap or another
    /// region (see [`join_control_count`]).
    JoinRegions {
        regions: Vec<Id>,
        new_controls: Vec<Id>,
    },
    /// Put a removed region back on a track at an index.
    InsertRegion {
        track: Id,
        index: usize,
        region: Region,
    },
    RemoveRegion {
        region: Id,
    },

    AddTrack {
        index: usize,
        track: Track,
    },
    RemoveTrack {
        track: Id,
    },
    SetTrack {
        track: Id,
        field: TrackField,
    },
    /// Replace the project's global tempo map (normalized on apply).
    SetTempos {
        tempos: Vec<Tempo>,
    },
    /// Replace the project's visual stage / video export configuration (repaired on apply).
    SetVisual {
        config: VisualConfig,
    },

    /// Several edits as one undo step.
    Batch(Vec<Edit>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum TrackField {
    Name(String),
    Mute(bool),
    Solo(bool),
    Volume(f32),
    Channel(u8),
    /// The plugin or SoundFont the track plays; None is the default GM SoundFont / piano.
    Instrument(Option<std::path::PathBuf>),
    /// General MIDI / SoundFont `(bank, program)` preset (`0..=127` each).
    Program {
        bank: u8,
        program: u8,
    },
    /// Optional default piano hand for notes on this track.
    Hand(Option<Hand>),
}

impl Edit {
    /// Apply to `p` and return the inverse. Edits naming objects that no
    /// longer exist do nothing and return an empty batch.
    pub fn apply(&self, p: &mut Project) -> Edit {
        match self {
            Edit::MoveNotes {
                region,
                notes,
                ticks,
                keys,
            } => {
                let before = snapshot(p, *region, notes);
                if let Some(r) = p.region_mut(*region) {
                    for n in r.notes.iter_mut().filter(|n| notes.contains(&n.id)) {
                        n.start = (n.start as i64 + ticks).max(0) as u64;
                        n.key = (n.key as i32 + keys).clamp(0, 127) as u8;
                    }
                    r.sort_notes();
                }
                Edit::RestoreNotes {
                    region: *region,
                    notes: before,
                }
            }
            Edit::ResizeNotes {
                region,
                notes,
                ticks,
                min,
            } => {
                let before = snapshot(p, *region, notes);
                if let Some(r) = p.region_mut(*region) {
                    for n in r.notes.iter_mut().filter(|n| notes.contains(&n.id)) {
                        let floor = (*min).min(n.len).max(1) as i64;
                        n.len = (n.len as i64 + ticks).max(floor) as u64;
                    }
                }
                Edit::RestoreNotes {
                    region: *region,
                    notes: before,
                }
            }
            Edit::SetVelocity { region, velocities } => {
                let ids: Vec<Id> = velocities.iter().map(|(id, _)| *id).collect();
                let before = snapshot(p, *region, &ids);
                if let Some(r) = p.region_mut(*region) {
                    for (id, v) in velocities {
                        if let Some(n) = r.notes.iter_mut().find(|n| n.id == *id) {
                            n.velocity = (*v).clamp(1, 127);
                        }
                    }
                }
                Edit::RestoreNotes {
                    region: *region,
                    notes: before,
                }
            }
            Edit::SetNoteHand { region, hands } => {
                let ids: Vec<Id> = hands.iter().map(|(id, _)| *id).collect();
                let before = snapshot(p, *region, &ids);
                if let Some(r) = p.region_mut(*region) {
                    for (id, hand) in hands {
                        if let Some(n) = r.notes.iter_mut().find(|n| n.id == *id) {
                            n.hand = *hand;
                        }
                    }
                }
                Edit::RestoreNotes {
                    region: *region,
                    notes: before,
                }
            }
            Edit::SetNoteVoice { region, voices } => {
                let ids: Vec<Id> = voices.iter().map(|(id, _)| *id).collect();
                let before = snapshot(p, *region, &ids);
                if let Some(r) = p.region_mut(*region) {
                    for (id, voice) in voices {
                        if let Some(n) = r.notes.iter_mut().find(|n| n.id == *id) {
                            n.voice = (*voice).min(MAX_VOICE);
                        }
                    }
                }
                Edit::RestoreNotes {
                    region: *region,
                    notes: before,
                }
            }
            Edit::AddNotes { region, notes } => {
                if let Some(r) = p.region_mut(*region) {
                    r.notes.extend(notes.iter().cloned());
                    r.sort_notes();
                }
                Edit::DeleteNotes {
                    region: *region,
                    notes: notes.iter().map(|n| n.id).collect(),
                }
            }
            Edit::DeleteNotes { region, notes } => {
                let removed = snapshot(p, *region, notes);
                if let Some(r) = p.region_mut(*region) {
                    r.notes.retain(|n| !notes.contains(&n.id));
                }
                Edit::AddNotes {
                    region: *region,
                    notes: removed,
                }
            }
            Edit::Quantize {
                region,
                notes,
                grid,
                strength,
            } => {
                let before = snapshot(p, *region, notes);
                let grid = (*grid).max(1) as f64;
                if let Some(r) = p.region_mut(*region) {
                    for n in r.notes.iter_mut().filter(|n| notes.contains(&n.id)) {
                        let target = (n.start as f64 / grid).round() * grid;
                        n.start = (n.start as f64 + (target - n.start as f64) * *strength as f64)
                            .round()
                            .max(0.0) as u64;
                    }
                    r.sort_notes();
                }
                Edit::RestoreNotes {
                    region: *region,
                    notes: before,
                }
            }
            Edit::RestoreNotes { region, notes } => {
                let ids: Vec<Id> = notes.iter().map(|n| n.id).collect();
                let before = snapshot(p, *region, &ids);
                if let Some(r) = p.region_mut(*region) {
                    for saved in notes {
                        if let Some(n) = r.notes.iter_mut().find(|n| n.id == saved.id) {
                            *n = saved.clone();
                        }
                    }
                    r.sort_notes();
                }
                Edit::RestoreNotes {
                    region: *region,
                    notes: before,
                }
            }

            Edit::AddControls { region, controls } => {
                let before = snapshot_all_controls(p, *region);
                if let Some(r) = p.region_mut(*region) {
                    r.controls.extend(controls.iter().cloned());
                    r.sort_controls();
                }
                Edit::RestoreControls {
                    region: *region,
                    controls: before,
                }
            }
            Edit::DeleteControls { region, controls } => {
                let before = snapshot_all_controls(p, *region);
                if let Some(r) = p.region_mut(*region) {
                    r.controls.retain(|c| !controls.contains(&c.id));
                }
                Edit::RestoreControls {
                    region: *region,
                    controls: before,
                }
            }
            Edit::MoveControls {
                region,
                controls,
                ticks,
                value_delta,
            } => {
                let before = snapshot_all_controls(p, *region);
                if let Some(r) = p.region_mut(*region) {
                    for c in r.controls.iter_mut().filter(|c| controls.contains(&c.id)) {
                        c.tick = (c.tick as i64 + ticks).max(0) as u64;
                        c.value = (c.value as i32 + value_delta).clamp(0, 127) as u8;
                    }
                    r.sort_controls();
                }
                Edit::RestoreControls {
                    region: *region,
                    controls: before,
                }
            }
            Edit::SetControls { region, updates } => {
                let before = snapshot_all_controls(p, *region);
                if let Some(r) = p.region_mut(*region) {
                    for (id, tick, value) in updates {
                        if let Some(c) = r.controls.iter_mut().find(|c| c.id == *id) {
                            c.tick = *tick;
                            c.value = (*value).min(127);
                        }
                    }
                    r.sort_controls();
                }
                Edit::RestoreControls {
                    region: *region,
                    controls: before,
                }
            }
            Edit::RestoreControls { region, controls } => {
                let before = snapshot_all_controls(p, *region);
                if let Some(r) = p.region_mut(*region) {
                    r.controls = controls.clone();
                }
                Edit::RestoreControls {
                    region: *region,
                    controls: before,
                }
            }

            Edit::MoveRegions {
                regions,
                ticks,
                tracks,
            } => {
                // Undo with the opposite offset is exact only if no region
                // was clamped at bar 0 or the first/last track, so record
                // where each region really was instead.
                // One (remove moved, reinsert original) pair per region. Each
                // `index` was taken after the earlier regions were removed, so the
                // pairs must be undone last-first, like `Batch`.
                let mut undo = Vec::new();
                let n_tracks = p.tracks.len() as i32;
                for id in regions {
                    let Some((ti, ri)) = p.region_index(*id) else {
                        continue;
                    };
                    let region = p.tracks[ti].regions.remove(ri);
                    let target = (ti as i32 + tracks).clamp(0, n_tracks - 1) as usize;
                    let mut moved = region.clone();
                    moved.start = (region.start as i64 + ticks).max(0) as u64;
                    p.tracks[target].regions.push(moved);
                    sort_regions(&mut p.tracks[target]);
                    undo.push([
                        Edit::RemoveRegion { region: *id },
                        Edit::InsertRegion {
                            track: p.tracks[ti].id,
                            index: ri,
                            region,
                        },
                    ]);
                }
                undo.reverse();
                Edit::Batch(undo.into_iter().flatten().collect())
            }
            Edit::ResizeRegion { region, len } => {
                let Some(r) = p.region_mut(*region) else {
                    return Edit::Batch(vec![]);
                };
                let old = r.len;
                r.len = (*len).max(1);
                Edit::ResizeRegion {
                    region: *region,
                    len: old,
                }
            }
            Edit::SplitRegion {
                region,
                at,
                new_region,
                new_notes,
                new_controls,
            } => {
                let Some((ti, ri)) = p.region_index(*region) else {
                    return Edit::Batch(vec![]);
                };
                let original = p.tracks[ti].regions[ri].clone();
                if *at <= original.start
                    || *at >= original.end()
                    || !split_preserves_controls(&p.tracks[ti], ri, *at)
                {
                    return Edit::Batch(vec![]);
                }
                let cut = at - original.start;
                let (left, right): (Vec<Note>, Vec<Note>) =
                    original.notes.iter().cloned().partition(|n| n.start < cut);
                let right_notes = right
                    .into_iter()
                    .zip(new_notes.iter())
                    .map(|(mut n, id)| {
                        n.id = *id;
                        n.start -= cut;
                        n
                    })
                    .collect();
                let (left_controls, right_raw): (Vec<ControlEvent>, Vec<ControlEvent>) = original
                    .controls
                    .iter()
                    .cloned()
                    .partition(|c| c.tick < cut);
                let carry_sustain = split_carry_sustain(&p.tracks[ti], &original, cut);
                let mut control_ids = new_controls.iter().copied();
                let mut right_controls =
                    Vec::with_capacity(right_raw.len() + usize::from(carry_sustain.is_some()));
                if let Some(value) = carry_sustain
                    && new_controls.len() > right_raw.len()
                    && let Some(id) = control_ids.next()
                {
                    right_controls.push(ControlEvent {
                        id,
                        controller: CC_SUSTAIN,
                        value,
                        tick: 0,
                    });
                }
                for (mut c, id) in right_raw.into_iter().zip(control_ids) {
                    c.id = id;
                    c.tick -= cut;
                    right_controls.push(c);
                }
                let r = &mut p.tracks[ti].regions[ri];
                r.notes = left;
                r.controls = left_controls;
                r.len = cut;
                let mut right = Region {
                    id: *new_region,
                    name: original.name.clone(),
                    start: *at,
                    len: original.len - cut,
                    notes: right_notes,
                    controls: right_controls,
                };
                right.sort_controls();
                p.tracks[ti].regions.insert(ri + 1, right);
                Edit::Batch(vec![
                    Edit::RemoveRegion { region: *region },
                    Edit::RemoveRegion {
                        region: *new_region,
                    },
                    Edit::InsertRegion {
                        track: p.tracks[ti].id,
                        index: ri,
                        region: original,
                    },
                ])
            }
            Edit::JoinRegions {
                regions,
                new_controls,
            } => {
                let mut found: Vec<(usize, usize)> = regions
                    .iter()
                    .filter_map(|id| p.region_index(*id))
                    .collect();
                if found.len() < 2 || found.iter().any(|(ti, _)| *ti != found[0].0) {
                    return Edit::Batch(vec![]);
                }
                let ti = found[0].0;
                found.sort_by_key(|(_, ri)| p.tracks[ti].regions[*ri].start);
                let originals: Vec<(usize, Region)> = found
                    .iter()
                    .map(|(_, ri)| (*ri, p.tracks[ti].regions[*ri].clone()))
                    .collect();
                let start = originals.iter().map(|(_, r)| r.start).min().unwrap_or(0);
                let end = originals.iter().map(|(_, r)| r.end()).max().unwrap_or(0);
                let ids: Vec<Id> = originals.iter().map(|(_, r)| r.id).collect();
                let first_id = originals[0].1.id;
                if join_inverts_unselected_controls(&p.tracks[ti], &ids, first_id, start, end) {
                    return Edit::Batch(vec![]);
                }
                let mut notes = Vec::new();
                for (_, r) in &originals {
                    for n in r.notes.iter().filter(|n| n.start < r.len) {
                        let mut n = n.clone();
                        n.start += r.start - start;
                        notes.push(n);
                    }
                }
                let mut fresh_ids = new_controls.iter().copied();
                let mut controls = Vec::new();
                for item in plan_join_controls(&p.tracks[ti], &ids, start, end) {
                    match item {
                        JoinedControl::Existing(c) => controls.push(c),
                        JoinedControl::SyntheticRelease { tick } => {
                            if let Some(id) = fresh_ids.next() {
                                controls.push(ControlEvent {
                                    id,
                                    controller: CC_SUSTAIN,
                                    value: 0,
                                    tick,
                                });
                            }
                        }
                    }
                }
                let first = originals[0].1.clone();
                let track_id = p.tracks[ti].id;
                p.tracks[ti].regions.retain(|r| !ids.contains(&r.id));
                let mut joined = Region {
                    id: first.id,
                    name: first.name,
                    start,
                    len: end - start,
                    notes,
                    controls,
                };
                joined.sort_notes();
                joined.sort_controls();
                p.tracks[ti].regions.push(joined);
                sort_regions(&mut p.tracks[ti]);
                let mut undo = vec![Edit::RemoveRegion { region: first.id }];
                let mut by_index = originals;
                by_index.sort_by_key(|(ri, _)| *ri);
                for (ri, region) in by_index {
                    undo.push(Edit::InsertRegion {
                        track: track_id,
                        index: ri,
                        region,
                    });
                }
                Edit::Batch(undo)
            }
            Edit::InsertRegion {
                track,
                index,
                region,
            } => {
                if let Some(t) = p.track_mut(*track) {
                    let i = (*index).min(t.regions.len());
                    t.regions.insert(i, region.clone());
                }
                Edit::RemoveRegion { region: region.id }
            }
            Edit::RemoveRegion { region } => {
                let Some((ti, ri)) = p.region_index(*region) else {
                    return Edit::Batch(vec![]);
                };
                let removed = p.tracks[ti].regions.remove(ri);
                Edit::InsertRegion {
                    track: p.tracks[ti].id,
                    index: ri,
                    region: removed,
                }
            }

            Edit::AddTrack { index, track } => {
                let i = (*index).min(p.tracks.len());
                p.tracks.insert(i, track.clone());
                Edit::RemoveTrack { track: track.id }
            }
            Edit::RemoveTrack { track } => {
                let Some(i) = p.tracks.iter().position(|t| t.id == *track) else {
                    return Edit::Batch(vec![]);
                };
                let removed = p.tracks.remove(i);
                Edit::AddTrack {
                    index: i,
                    track: removed,
                }
            }
            Edit::SetTrack { track, field } => {
                let Some(t) = p.track_mut(*track) else {
                    return Edit::Batch(vec![]);
                };
                let old = match field {
                    TrackField::Name(v) => {
                        TrackField::Name(std::mem::replace(&mut t.name, v.clone()))
                    }
                    TrackField::Mute(v) => TrackField::Mute(std::mem::replace(&mut t.mute, *v)),
                    TrackField::Solo(v) => TrackField::Solo(std::mem::replace(&mut t.solo, *v)),
                    TrackField::Volume(v) => {
                        TrackField::Volume(std::mem::replace(&mut t.volume, v.clamp(0.0, 1.5)))
                    }
                    TrackField::Channel(v) => {
                        TrackField::Channel(std::mem::replace(&mut t.channel, (*v).min(15)))
                    }
                    TrackField::Instrument(v) => {
                        TrackField::Instrument(std::mem::replace(&mut t.instrument, v.clone()))
                    }
                    TrackField::Program { bank, program } => {
                        let old_bank = std::mem::replace(&mut t.bank, *bank & 127);
                        let old_program = std::mem::replace(&mut t.program, *program & 127);
                        TrackField::Program {
                            bank: old_bank,
                            program: old_program,
                        }
                    }
                    TrackField::Hand(v) => TrackField::Hand(std::mem::replace(&mut t.hand, *v)),
                };
                Edit::SetTrack {
                    track: *track,
                    field: old,
                }
            }
            Edit::SetTempos { tempos } => {
                let mut next = tempos.clone();
                normalize_tempos(&mut next);
                let before = std::mem::replace(&mut p.tempos, next);
                Edit::SetTempos { tempos: before }
            }
            Edit::SetVisual { config } => {
                let mut next = config.clone();
                next.repair();
                let before = std::mem::replace(&mut p.visual, next);
                Edit::SetVisual { config: before }
            }

            Edit::Batch(edits) => {
                let mut undo: Vec<Edit> = edits.iter().map(|e| e.apply(p)).collect();
                undo.reverse();
                Edit::Batch(undo)
            }
        }
    }
}

fn snapshot(p: &Project, region: Id, notes: &[Id]) -> Vec<Note> {
    p.find_region(region)
        .map(|(_, r)| {
            r.notes
                .iter()
                .filter(|n| notes.contains(&n.id))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

fn snapshot_all_controls(p: &Project, region: Id) -> Vec<ControlEvent> {
    p.find_region(region)
        .map(|(_, r)| r.controls.clone())
        .unwrap_or_default()
}

/// Effective controls within a region's visible bounds, matching playback and
/// MIDI export (`Project::region_controls`): excludes controls past `r.len` and
/// excludes non-zero CC 64 presses strictly at `r.len`.
enum JoinedControl {
    Existing(ControlEvent),
    SyntheticRelease { tick: u64 },
}

/// Plan the joined region's controls by sweeping the full track in playback
/// order `(start, end)`. Accounting for unselected regions keeps boundary
/// releases identical before and after joining, while preserving playback
/// order for same-start and overlapping regions.
fn plan_join_controls(
    track: &Track,
    selected: &[Id],
    joined_start: u64,
    joined_end: u64,
) -> Vec<JoinedControl> {
    let mut regions: Vec<&Region> = track.regions.iter().collect();
    regions.sort_by_key(|r| (r.start, r.end()));
    let n = regions.len();
    if n == 0 {
        return Vec::new();
    }
    let is_selected: Vec<bool> = regions.iter().map(|r| selected.contains(&r.id)).collect();

    let mut events: Vec<(u64, usize, &ControlEvent)> = Vec::new();
    let mut ends: Vec<(u64, usize)> = Vec::with_capacity(n);
    for (ri, r) in regions.iter().enumerate() {
        ends.push((r.end(), ri));
        for c in crate::project::clipped_region_controls(r) {
            events.push((r.start + c.tick, ri, c));
        }
    }
    events.sort_by_key(|&(tick, ri, _)| (tick, ri));
    ends.sort_by_key(|&(tick, ri)| (tick, ri));

    let mut out = Vec::new();
    let mut region_sustain = vec![0u8; n];
    let mut track_sustain = 0u8;
    let mut joined_sustain = 0u8;
    let mut ei = 0usize;
    let mut di = 0usize;

    while ei < events.len() || di < ends.len() {
        let next_e = events.get(ei).map_or(u64::MAX, |e| e.0);
        let next_d = ends.get(di).map_or(u64::MAX, |d| d.0);
        let t_now = next_e.min(next_d);

        let mut any_ending_held = false;
        let mut any_selected_ending_held = false;
        while di < ends.len() && ends[di].0 == t_now {
            let ri = ends[di].1;
            if region_sustain[ri] > 0 {
                any_ending_held = true;
                if is_selected[ri] {
                    any_selected_ending_held = true;
                }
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
            let has_real_sustain_here = events_here
                .iter()
                .any(|e| e.2.controller.min(127) == CC_SUSTAIN);
            if !other_active_holds && !has_real_sustain_here {
                if t_now >= joined_start
                    && t_now < joined_end
                    && (any_selected_ending_held || joined_sustain > 0)
                {
                    out.push(JoinedControl::SyntheticRelease {
                        tick: t_now - joined_start,
                    });
                    joined_sustain = 0;
                }
                track_sustain = 0;
            }
        }

        let prior_sustain = track_sustain;
        let prior_joined_sustain = joined_sustain;
        let mut saw_sustain_here = false;
        for &(tick, ri, c) in events_here {
            let controller = c.controller.min(127);
            let value = c.value.min(127);
            let is_sustain = controller == CC_SUSTAIN;
            let skip_seam_dup = is_selected[ri]
                && any_selected_ending_held
                && !saw_sustain_here
                && is_sustain
                && c.tick == 0
                && prior_joined_sustain > 0
                && value == prior_joined_sustain
                && value == prior_sustain;
            if is_selected[ri] && !skip_seam_dup {
                let mut moved = c.clone();
                moved.tick = tick - joined_start;
                out.push(JoinedControl::Existing(moved));
            }
            if is_sustain {
                saw_sustain_here = true;
                track_sustain = value;
                if is_selected[ri] {
                    joined_sustain = value;
                }
                if tick < regions[ri].end() {
                    region_sustain[ri] = value;
                }
            }
        }
    }
    out
}

/// Whether replacing `selected` with a joined region `(first_id, joined_start..joined_end)`
/// would flip simultaneous same-controller control ordering against an unselected
/// region on the same track.
fn join_inverts_unselected_controls(
    track: &Track,
    selected: &[Id],
    first_id: Id,
    joined_start: u64,
    joined_end: u64,
) -> bool {
    let j_key = (joined_start, joined_end);
    for (ui, u) in track.regions.iter().enumerate() {
        if selected.contains(&u.id) {
            continue;
        }
        let u_key = (u.start, u.end());
        let after_u_first = (u_key, u.id) < (j_key, first_id);
        let u_controls = crate::project::clipped_region_controls(u);
        if u_controls.is_empty() {
            continue;
        }
        for (si, s) in track.regions.iter().enumerate() {
            if !selected.contains(&s.id) {
                continue;
            }
            let s_key = (s.start, s.end());
            let before_u_first = (u_key, ui) < (s_key, si);
            if before_u_first == after_u_first {
                continue;
            }
            for sc in crate::project::clipped_region_controls(s) {
                let s_tick = s.start + sc.tick;
                let s_ctrl = sc.controller.min(127);
                let s_val = sc.value.min(127);
                if u_controls.iter().any(|uc| {
                    u.start + uc.tick == s_tick
                        && uc.controller.min(127) == s_ctrl
                        && uc.value.min(127) != s_val
                }) {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether `regions` can be joined without inverting simultaneous control events
/// relative to unselected regions on the same track.
pub fn can_join_regions(p: &Project, regions: &[Id]) -> bool {
    let mut found: Vec<(usize, usize)> = regions
        .iter()
        .filter_map(|id| p.region_index(*id))
        .collect();
    if found.len() < 2 || found.iter().any(|(ti, _)| *ti != found[0].0) {
        return false;
    }
    let ti = found[0].0;
    found.sort_by_key(|(_, ri)| p.tracks[ti].regions[*ri].start);
    let start = found
        .iter()
        .map(|(_, ri)| p.tracks[ti].regions[*ri].start)
        .min()
        .unwrap_or(0);
    let end = found
        .iter()
        .map(|(_, ri)| p.tracks[ti].regions[*ri].end())
        .max()
        .unwrap_or(0);
    let first_id = p.tracks[ti].regions[found[0].1].id;
    let ids: Vec<Id> = found
        .iter()
        .map(|(_, ri)| p.tracks[ti].regions[*ri].id)
        .collect();
    !join_inverts_unselected_controls(&p.tracks[ti], &ids, first_id, start, end)
}

/// How many fresh control IDs `Edit::JoinRegions` needs in `new_controls` to
/// materialize synthetic boundary sustain releases when joining `regions`.
pub fn join_control_count(p: &Project, regions: &[Id]) -> usize {
    if !can_join_regions(p, regions) {
        return 0;
    }
    let found: Vec<(usize, usize)> = regions
        .iter()
        .filter_map(|id| p.region_index(*id))
        .collect();
    let ti = found[0].0;
    let start = found
        .iter()
        .map(|(_, ri)| p.tracks[ti].regions[*ri].start)
        .min()
        .unwrap_or(0);
    let end = found
        .iter()
        .map(|(_, ri)| p.tracks[ti].regions[*ri].end())
        .max()
        .unwrap_or(0);
    let ids: Vec<Id> = found
        .iter()
        .map(|(_, ri)| p.tracks[ti].regions[*ri].id)
        .collect();
    plan_join_controls(&p.tracks[ti], &ids, start, end)
        .into_iter()
        .filter(|c| matches!(c, JoinedControl::SyntheticRelease { .. }))
        .count()
}

/// Sustain value to carry into the right half of a split, accounting for the
/// effective track sustain (including overlapping regions) at the cut tick.
fn split_carry_sustain(track: &Track, region: &Region, cut: u64) -> Option<u8> {
    if active_sustain_before(&region.controls, cut) == 0 {
        return None;
    }
    let has_at_cut = region
        .controls
        .iter()
        .any(|c| c.tick == cut && c.controller == CC_SUSTAIN);
    if has_at_cut {
        return None;
    }
    let abs_cut = region.start + cut;
    let effective = crate::project::track_controls(track)
        .into_iter()
        .take_while(|&(tick, _, _)| tick <= abs_cut)
        .filter(|&(_, controller, _)| controller == CC_SUSTAIN)
        .map(|(_, _, value)| value)
        .last()
        .unwrap_or(0);
    (effective > 0).then_some(effective)
}

/// True when splitting `track.regions[ri]` at absolute tick `at` preserves
/// effective track-level control playback across any overlapping regions.
fn split_preserves_controls(track: &Track, ri: usize, at: u64) -> bool {
    let region = &track.regions[ri];
    if at <= region.start || at >= region.end() {
        return false;
    }
    let overlaps_other = track
        .regions
        .iter()
        .enumerate()
        .any(|(j, other)| j != ri && other.start < region.end() && other.end() > region.start);
    if !overlaps_other {
        return true;
    }

    let cut = at - region.start;
    let before = crate::project::track_controls(track);
    let carry = split_carry_sustain(track, region, cut);

    let (left_controls, right_raw): (Vec<ControlEvent>, Vec<ControlEvent>) =
        region.controls.iter().cloned().partition(|c| c.tick < cut);
    let mut right_controls = Vec::with_capacity(right_raw.len() + usize::from(carry.is_some()));
    if let Some(value) = carry {
        right_controls.push(ControlEvent {
            id: Id(0),
            controller: CC_SUSTAIN,
            value,
            tick: 0,
        });
    }
    for mut c in right_raw {
        c.tick -= cut;
        right_controls.push(c);
    }

    let mut sim = track.clone();
    sim.regions[ri].controls = left_controls;
    sim.regions[ri].len = cut;
    let mut right = Region {
        id: Id(0),
        name: region.name.clone(),
        start: at,
        len: region.len - cut,
        notes: Vec::new(),
        controls: right_controls,
    };
    right.sort_controls();
    sim.regions.insert(ri + 1, right);

    let after = crate::project::track_controls(&sim);
    match carry {
        None => before == after,
        Some(v) => {
            if after.len() != before.len() + 1 {
                return false;
            }
            let mut prev_sustain = 0u8;
            for (i, &(tick, ctrl, val)) in after.iter().enumerate() {
                if tick == at && ctrl == CC_SUSTAIN && val == v && prev_sustain == v {
                    let matches = after[..i].iter().chain(&after[i + 1..]).eq(before.iter());
                    if matches {
                        return true;
                    }
                }
                if ctrl == CC_SUSTAIN {
                    prev_sustain = val;
                }
            }
            false
        }
    }
}

/// True when `region` can be split at absolute tick `at` without changing
/// track-level control playback across overlapping regions.
pub fn can_split_region(p: &Project, region: Id, at: u64) -> bool {
    let Some((ti, ri)) = p.region_index(region) else {
        return false;
    };
    split_preserves_controls(&p.tracks[ti], ri, at)
}

/// How many control IDs `Edit::SplitRegion` needs in `new_controls` when
/// splitting `region` on `track` at region-relative tick `cut` (moved controls
/// plus one synthetic re-engage CC 64 when sustain is effectively held across
/// the cut).
pub fn split_control_count(track: &Track, region: &Region, cut: u64) -> usize {
    let moving = region.controls.iter().filter(|c| c.tick >= cut).count();
    moving + usize::from(split_carry_sustain(track, region, cut).is_some())
}

fn active_sustain_before(controls: &[ControlEvent], cut: u64) -> u8 {
    let mut before: Vec<&ControlEvent> = controls.iter().filter(|c| c.tick < cut).collect();
    before.sort_by_key(|c| c.tick);
    let mut active = 0u8;
    for c in before {
        if c.controller == CC_SUSTAIN {
            active = c.value.min(127);
        }
    }
    active
}

fn sort_regions(t: &mut Track) {
    t.regions
        .sort_by(|a, b| a.start.cmp(&b.start).then(a.id.cmp(&b.id)));
}

struct Step {
    label: String,
    undo: Edit,
    redo: Edit,
    serial: u64,
}

/// Undo / redo stacks of labelled steps.
#[derive(Default)]
pub struct History {
    past: Vec<Step>,
    future: Vec<Step>,
    /// The step currently being previewed by a drag, if any.
    open: bool,
    limit: usize,
    /// Serial of the next step pushed. Steps keep theirs through undo and
    /// redo, so the top of `past` says which state the project is in.
    next_serial: u64,
    /// The top step when the project was last saved (None: saved empty).
    saved: Option<u64>,
}

impl History {
    pub fn new() -> Self {
        Self {
            limit: 500,
            ..Default::default()
        }
    }

    /// Changes since the last [`mark_saved`](Self::mark_saved): false right
    /// after a save, true after any edit, and false again if undo walks back
    /// to the saved step.
    pub fn is_dirty(&self) -> bool {
        self.past.last().map(|s| s.serial) != self.saved
    }

    /// Serial of the current top step (`None` when at the initial state).
    pub fn current_serial(&self) -> Option<u64> {
        self.past.last().map(|s| s.serial)
    }

    pub fn mark_saved(&mut self) {
        self.commit();
        self.saved = self.current_serial();
    }

    /// Record that the state captured at `serial` was saved (for asynchronous
    /// saves that finish after newer edits may have landed).
    pub fn mark_saved_at(&mut self, serial: Option<u64>) {
        self.saved = serial;
    }

    /// Apply an edit as one undo step.
    pub fn apply(&mut self, p: &mut Project, label: impl Into<String>, edit: Edit) {
        self.commit();
        let undo = edit.apply(p);
        self.push(label.into(), undo, edit);
    }

    /// Apply `edit` as the live preview of a drag. Each call first undoes the
    /// previous preview, so the drag ends up as a single step with the
    /// latest offsets. Call [`commit`](Self::commit) when the drag ends.
    pub fn preview(&mut self, p: &mut Project, label: impl Into<String>, edit: Edit) {
        if self.open
            && let Some(step) = self.past.pop()
        {
            step.undo.apply(p);
        }
        let undo = edit.apply(p);
        self.push(label.into(), undo, edit);
        self.open = true;
    }

    /// Seal the current drag, if any.
    pub fn commit(&mut self) {
        self.open = false;
    }

    /// Throw away the current drag and restore the state before it.
    pub fn cancel(&mut self, p: &mut Project) {
        if self.open
            && let Some(step) = self.past.pop()
        {
            step.undo.apply(p);
        }
        self.open = false;
    }

    pub fn undo(&mut self, p: &mut Project) -> Option<String> {
        self.commit();
        let step = self.past.pop()?;
        let redo = step.undo.apply(p);
        let label = step.label.clone();
        self.future.push(Step {
            label: step.label,
            undo: step.redo,
            redo,
            serial: step.serial,
        });
        Some(label)
    }

    pub fn redo(&mut self, p: &mut Project) -> Option<String> {
        self.commit();
        let step = self.future.pop()?;
        let undo = step.redo.apply(p);
        let label = step.label.clone();
        self.past.push(Step {
            label: step.label,
            undo,
            redo: step.undo,
            serial: step.serial,
        });
        Some(label)
    }

    /// The step that [`undo`](Self::undo) would revert.
    pub fn undo_label(&self) -> Option<&str> {
        self.past.last().map(|s| s.label.as_str())
    }

    pub fn redo_label(&self) -> Option<&str> {
        self.future.last().map(|s| s.label.as_str())
    }

    /// Forget every step. The current state counts as saved, as when a
    /// file has just been opened.
    pub fn clear(&mut self) {
        self.past.clear();
        self.future.clear();
        self.open = false;
        self.saved = None;
    }

    fn push(&mut self, label: String, undo: Edit, redo: Edit) {
        self.next_serial += 1;
        self.past.push(Step {
            label,
            undo,
            redo,
            serial: self.next_serial,
        });
        if self.past.len() > self.limit.max(1) {
            self.past.remove(0);
        }
        self.future.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review M22: a note shorter than the resize minimum is not stretched up to
    /// it by a resize that does not lengthen it.
    #[test]
    fn resizing_keeps_a_short_note_short() {
        let mut p = crate::project::Project::from_song(&crate::song::Song::demo());
        let region = p.tracks[0].regions[0].id;
        let id = p.tracks[0].regions[0].notes[0].id;
        p.region_mut(region).unwrap().notes[0].len = 60;
        let resize = |p: &mut crate::project::Project, ticks| {
            Edit::ResizeNotes {
                region,
                notes: vec![id],
                ticks,
                min: 120,
            }
            .apply(p);
            p.find_region(region).unwrap().1.note(id).unwrap().len
        };
        assert_eq!(resize(&mut p, 0), 60, "no change: stays 60");
        assert_eq!(resize(&mut p, -120), 60, "not below its own length");
        assert_eq!(resize(&mut p, 120), 180, "grows by the drag");
        assert_eq!(resize(&mut p, -480), 120, "a longer note stops at min");
    }
    use crate::song::{self, Song};

    fn project() -> Project {
        let mut s = Song::empty();
        s.name = "T".into();
        for (i, key) in [60u8, 62, 64, 65].iter().enumerate() {
            s.notes.push(song::Note {
                key: *key,
                velocity: 90,
                channel: 0,
                start_tick: i as u64 * 480 + 7,
                duration_ticks: 400,
            });
        }
        s.notes.push(song::Note {
            key: 40,
            velocity: 70,
            channel: 1,
            start_tick: 0,
            duration_ticks: 1920,
        });
        Project::from_song(&s)
    }

    fn region(p: &Project, track: usize) -> Id {
        p.tracks[track].regions[0].id
    }

    fn notes(p: &Project, track: usize) -> Vec<Id> {
        p.tracks[track].regions[0]
            .notes
            .iter()
            .map(|n| n.id)
            .collect()
    }

    /// Every edit, applied then undone, must leave the project exactly as it was.
    fn round_trips(edit: Edit) {
        let mut p = project();
        let before = p.clone();
        let undo = edit.apply(&mut p);
        assert_ne!(p, before, "edit changed nothing: {edit:?}");
        undo.apply(&mut p);
        assert_eq!(p, before, "undo of {edit:?}");
    }

    #[test]
    fn note_edits_undo_exactly() {
        let p = project();
        let r = region(&p, 0);
        let ns = notes(&p, 0);
        round_trips(Edit::MoveNotes {
            region: r,
            notes: ns.clone(),
            ticks: 240,
            keys: 2,
        });
        // Clamped at tick 0 and key 127: the undo must still restore originals.
        round_trips(Edit::MoveNotes {
            region: r,
            notes: ns.clone(),
            ticks: -10_000,
            keys: 200,
        });
        round_trips(Edit::ResizeNotes {
            region: r,
            notes: ns.clone(),
            ticks: -10_000,
            min: 120,
        });
        round_trips(Edit::SetVelocity {
            region: r,
            velocities: ns.iter().map(|id| (*id, 127)).collect(),
        });
        round_trips(Edit::DeleteNotes {
            region: r,
            notes: ns[1..3].to_vec(),
        });
        round_trips(Edit::Quantize {
            region: r,
            notes: ns.clone(),
            grid: 120,
            strength: 1.0,
        });
        round_trips(Edit::SetNoteHand {
            region: r,
            hands: ns.iter().map(|id| (*id, Some(Hand::Right))).collect(),
        });
        round_trips(Edit::SetNoteVoice {
            region: r,
            voices: ns.iter().map(|id| (*id, 2)).collect(),
        });
        round_trips(Edit::AddNotes {
            region: r,
            notes: vec![Note {
                id: Id(9_999),
                key: 72,
                velocity: 64,
                start: 100,
                len: 50,
                hand: Some(Hand::Right),
                voice: 1,
            }],
        });
    }

    /// Review M14: two regions on one track, moved together far enough that the
    /// first passes the second, then undone, come back in their original order.
    #[test]
    fn moving_regions_on_one_track_undoes_in_order() {
        let mut p = project();
        let mut second = p.tracks[0].regions[0].clone();
        second.id = Id(30_000);
        second.start = 3840;
        p.tracks[0].regions.push(second);
        let before = p.clone();
        let ids: Vec<Id> = p.tracks[0].regions.iter().map(|r| r.id).collect();
        let undo = Edit::MoveRegions {
            regions: ids.clone(),
            // Past the second region's start, so the first lands after it.
            ticks: 4000,
            tracks: 0,
        }
        .apply(&mut p);
        assert_ne!(p, before);
        undo.apply(&mut p);
        let after: Vec<Id> = p.tracks[0].regions.iter().map(|r| r.id).collect();
        assert_eq!(after, ids);
        assert_eq!(p, before);
    }

    #[test]
    fn region_and_track_edits_undo_exactly() {
        let p = project();
        let (r0, r1) = (region(&p, 0), region(&p, 1));
        round_trips(Edit::MoveRegions {
            regions: vec![r0],
            ticks: 1920,
            tracks: 1,
        });
        round_trips(Edit::MoveRegions {
            regions: vec![r0, r1],
            ticks: -99_999,
            tracks: -5,
        });
        round_trips(Edit::ResizeRegion {
            region: r0,
            len: 960,
        });
        let ids: Vec<Id> = (0..4).map(|i| Id(10_000 + i)).collect();
        round_trips(Edit::SplitRegion {
            region: r0,
            at: 960,
            new_region: Id(20_000),
            new_notes: ids,
            new_controls: Vec::new(),
        });
        round_trips(Edit::RemoveRegion { region: r1 });
        round_trips(Edit::RemoveTrack {
            track: p.tracks[0].id,
        });
        round_trips(Edit::SetTrack {
            track: p.tracks[1].id,
            field: TrackField::Mute(true),
        });
        round_trips(Edit::SetTrack {
            track: p.tracks[1].id,
            field: TrackField::Volume(0.3),
        });
        round_trips(Edit::SetTrack {
            track: p.tracks[0].id,
            field: TrackField::Instrument(Some("/plugins/Kontakt 8.vst3".into())),
        });
        round_trips(Edit::SetTrack {
            track: p.tracks[0].id,
            field: TrackField::Program {
                bank: 1,
                program: 40,
            },
        });
        round_trips(Edit::SetTrack {
            track: p.tracks[0].id,
            field: TrackField::Hand(Some(Hand::Left)),
        });
        round_trips(Edit::SetTempos {
            tempos: vec![Tempo::ramp(0, 100.0), Tempo::step(960, 72.0)],
        });
        round_trips(Edit::SetVisual {
            config: VisualConfig {
                aspect: crate::visual::AspectPreset::Portrait9x16,
                resolution: crate::visual::VideoResolution::Uhd4k,
                theme: crate::visual::VisualTheme::Aurora,
                color_mode: crate::visual::VisualColorMode::ByVelocity,
                fps: 30,
                ..VisualConfig::default()
            },
        });
    }

    #[test]
    fn split_then_join_restores_the_notes() {
        let mut p = project();
        let r = region(&p, 0);
        let c1 = p.alloc();
        let c2 = p.alloc();
        Edit::AddControls {
            region: r,
            controls: vec![
                ControlEvent {
                    id: c1,
                    controller: song::CC_SUSTAIN,
                    tick: 240,
                    value: 127,
                },
                ControlEvent {
                    id: c2,
                    controller: song::CC_SUSTAIN,
                    tick: 1200,
                    value: 0,
                },
            ],
        }
        .apply(&mut p);
        let before: Vec<(u64, u8)> = p.tracks[0].regions[0]
            .notes
            .iter()
            .map(|n| (n.start, n.key))
            .collect();
        let before_controls: Vec<(u64, u8, u8)> = p.tracks[0].regions[0]
            .controls
            .iter()
            .map(|c| (c.tick, c.controller, c.value))
            .collect();
        let ids: Vec<Id> = (0..4).map(|i| Id(10_000 + i)).collect();
        let ctrl_count = split_control_count(&p.tracks[0], &p.tracks[0].regions[0], 960);
        assert_eq!(ctrl_count, 2, "moved pedal-up plus carried pedal-down");
        let ctrl_ids: Vec<Id> = (0..ctrl_count as u64).map(|i| Id(15_000 + i)).collect();
        Edit::SplitRegion {
            region: r,
            at: 960,
            new_region: Id(20_000),
            new_notes: ids,
            new_controls: ctrl_ids,
        }
        .apply(&mut p);
        assert_eq!(p.tracks[0].regions.len(), 2);
        assert_eq!(p.tracks[0].regions[1].start, 960);
        assert_eq!(
            p.tracks[0].regions[1].notes[0].start, 7,
            "right half is relative to its own start"
        );
        assert_eq!(p.tracks[0].regions[0].controls.len(), 1);
        assert_eq!(p.tracks[0].regions[0].controls[0].tick, 240);
        let right_cc: Vec<(u64, u8)> = p.tracks[0].regions[1]
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(
            right_cc,
            vec![(0, 127), (240, 0)],
            "right half preserves active sustain at tick 0"
        );
        // Flattening the split pair must not insert a synthetic pedal-up dip at 960.
        let split_song_cc: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(split_song_cc, vec![(240, 127), (960, 127), (1200, 0)]);
        Edit::JoinRegions {
            regions: vec![r, Id(20_000)],
            new_controls: Vec::new(),
        }
        .apply(&mut p);
        assert_eq!(p.tracks[0].regions.len(), 1);
        let after: Vec<(u64, u8)> = p.tracks[0].regions[0]
            .notes
            .iter()
            .map(|n| (n.start, n.key))
            .collect();
        let after_controls: Vec<(u64, u8, u8)> = p.tracks[0].regions[0]
            .controls
            .iter()
            .map(|c| (c.tick, c.controller, c.value))
            .collect();
        assert_eq!(after, before);
        assert_eq!(after_controls, before_controls);
    }

    #[test]
    fn control_edits_undo_exactly() {
        let mut p = project();
        let r = region(&p, 0);
        let c1 = p.alloc();
        let c2 = p.alloc();
        Edit::AddControls {
            region: r,
            controls: vec![
                ControlEvent {
                    id: c1,
                    controller: song::CC_SUSTAIN,
                    tick: 120,
                    value: 127,
                },
                ControlEvent {
                    id: c2,
                    controller: song::CC_SUSTAIN,
                    tick: 600,
                    value: 0,
                },
            ],
        }
        .apply(&mut p);
        for edit in [
            Edit::MoveControls {
                region: r,
                controls: vec![c1, c2],
                ticks: -500,
                value_delta: -200,
            },
            Edit::SetControls {
                region: r,
                updates: vec![(c1, 480, 64), (c2, 960, 0)],
            },
            Edit::DeleteControls {
                region: r,
                controls: vec![c1],
            },
            Edit::AddControls {
                region: r,
                controls: vec![ControlEvent {
                    id: Id(9_998),
                    controller: song::CC_SUSTAIN,
                    tick: 960,
                    value: 80,
                }],
            },
        ] {
            let before = p.clone();
            let undo = edit.apply(&mut p);
            assert_ne!(p, before, "edit changed nothing: {edit:?}");
            undo.apply(&mut p);
            assert_eq!(p, before, "undo of {edit:?}");
        }
    }

    #[test]
    fn quantize_strength_moves_part_way() {
        let mut p = project();
        let r = region(&p, 0);
        let ns = notes(&p, 0);
        Edit::Quantize {
            region: r,
            notes: ns,
            grid: 480,
            strength: 0.5,
        }
        .apply(&mut p);
        // 7 -> 3.5 -> rounds to 4; 487 -> 483.5 -> 484
        let starts: Vec<u64> = p.tracks[0].regions[0]
            .notes
            .iter()
            .map(|n| n.start)
            .collect();
        assert_eq!(starts, vec![4, 484, 964, 1444]);
    }

    #[test]
    fn history_undo_redo_and_labels() {
        let mut p = project();
        let original = p.clone();
        let mut h = History::new();
        let r = region(&p, 0);
        let ns = notes(&p, 0);
        h.apply(
            &mut p,
            "Move Notes",
            Edit::MoveNotes {
                region: r,
                notes: ns.clone(),
                ticks: 480,
                keys: 0,
            },
        );
        h.apply(
            &mut p,
            "Delete Notes",
            Edit::DeleteNotes {
                region: r,
                notes: ns[..1].to_vec(),
            },
        );
        let after = p.clone();
        assert_eq!(h.undo_label(), Some("Delete Notes"));
        assert_eq!(h.undo(&mut p).as_deref(), Some("Delete Notes"));
        assert_eq!(h.undo(&mut p).as_deref(), Some("Move Notes"));
        assert_eq!(p, original);
        assert!(h.undo(&mut p).is_none());
        assert_eq!(h.redo(&mut p).as_deref(), Some("Move Notes"));
        assert_eq!(h.redo(&mut p).as_deref(), Some("Delete Notes"));
        assert_eq!(p, after);
        // A new edit clears the redo stack.
        h.undo(&mut p);
        h.apply(
            &mut p,
            "Quantize",
            Edit::Quantize {
                region: r,
                notes: ns,
                grid: 120,
                strength: 1.0,
            },
        );
        assert!(h.redo_label().is_none());
    }

    #[test]
    fn a_drag_is_one_undo_step() {
        let mut p = project();
        let original = p.clone();
        let mut h = History::new();
        let r = region(&p, 0);
        let ns = notes(&p, 0);
        for step in 1..=10 {
            h.preview(
                &mut p,
                "Move Notes",
                Edit::MoveNotes {
                    region: r,
                    notes: ns.clone(),
                    ticks: step * 48,
                    keys: 0,
                },
            );
        }
        h.commit();
        assert_eq!(
            p.tracks[0].regions[0].notes[0].start,
            7 + 480,
            "the last preview stands"
        );
        h.undo(&mut p);
        assert_eq!(p, original, "one undo removes the whole drag");
        assert!(h.undo_label().is_none());
    }

    #[test]
    fn cancelling_a_drag_restores_the_start() {
        let mut p = project();
        let original = p.clone();
        let mut h = History::new();
        let r = region(&p, 0);
        h.preview(
            &mut p,
            "Move",
            Edit::MoveRegions {
                regions: vec![r],
                ticks: 1920,
                tracks: 1,
            },
        );
        h.cancel(&mut p);
        assert_eq!(p, original);
        assert!(h.undo_label().is_none());
    }

    #[test]
    fn dirty_follows_the_saved_step_through_undo_and_redo() {
        let mut p = Project::from_song(&crate::song::Song::demo());
        let t = p.tracks[0].id;
        let mute = |on| Edit::SetTrack {
            track: t,
            field: TrackField::Mute(on),
        };
        let mut h = History::new();
        assert!(!h.is_dirty());
        h.apply(&mut p, "Mute", mute(true));
        assert!(h.is_dirty());
        h.mark_saved();
        assert!(!h.is_dirty());
        h.undo(&mut p);
        assert!(h.is_dirty(), "undo past the save");
        h.redo(&mut p);
        assert!(!h.is_dirty(), "redo back to it");
        h.undo(&mut p);
        h.apply(&mut p, "Mute", mute(false));
        assert!(h.is_dirty(), "a different branch");
        h.clear();
        assert!(!h.is_dirty());
    }

    #[test]
    fn mark_saved_at_preserves_edits_made_during_an_async_save() {
        let mut p = Project::from_song(&crate::song::Song::demo());
        let t = p.tracks[0].id;
        let mute = |on| Edit::SetTrack {
            track: t,
            field: TrackField::Mute(on),
        };
        let mut h = History::new();
        h.apply(&mut p, "Mute", mute(true));
        let snapshot = h.current_serial();
        // Another edit lands before the async save finishes.
        h.apply(&mut p, "Unmute", mute(false));
        h.mark_saved_at(snapshot);
        assert!(h.is_dirty(), "edit after snapshot is still unsaved");
        h.undo(&mut p);
        assert!(!h.is_dirty(), "undoing back to snapshot is clean");
    }

    #[test]
    fn control_edit_undo_preserves_equal_tick_order() {
        let mut p = project();
        let r = region(&p, 0);
        let c1 = p.alloc();
        let c2 = p.alloc();
        Edit::AddControls {
            region: r,
            controls: vec![
                ControlEvent {
                    id: c1,
                    controller: song::CC_SUSTAIN,
                    tick: 480,
                    value: 127,
                },
                ControlEvent {
                    id: c2,
                    controller: song::CC_SUSTAIN,
                    tick: 480,
                    value: 0,
                },
            ],
        }
        .apply(&mut p);
        let expected: Vec<(Id, u64, u8)> = vec![(c1, 480, 127), (c2, 480, 0)];
        for edit in [
            Edit::DeleteControls {
                region: r,
                controls: vec![c1],
            },
            Edit::MoveControls {
                region: r,
                controls: vec![c1],
                ticks: 480,
                value_delta: 0,
            },
            Edit::SetControls {
                region: r,
                updates: vec![(c1, 960, 64)],
            },
        ] {
            let undo = edit.apply(&mut p);
            undo.apply(&mut p);
            let actual: Vec<(Id, u64, u8)> = p.tracks[0].regions[0]
                .controls
                .iter()
                .map(|c| (c.id, c.tick, c.value))
                .collect();
            assert_eq!(
                actual, expected,
                "undo reversed equal-tick order for {edit:?}"
            );
        }
    }

    #[test]
    fn join_regions_preserves_repedal_seam_and_materializes_boundary_releases() {
        // Case 1: contiguous seam with explicit [0, 127] repedal must keep both.
        let mut p = Project::new("repedal");
        let tid = p.alloc();
        let r1 = p.alloc();
        let r2 = p.alloc();
        let c1 = p.alloc();
        let c2 = p.alloc();
        let c3 = p.alloc();
        let c4 = p.alloc();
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
                        controller: song::CC_SUSTAIN,
                        tick: 240,
                        value: 127,
                    }],
                },
                Region {
                    id: r2,
                    name: "B".to_string(),
                    start: 960,
                    len: 480,
                    notes: vec![],
                    controls: vec![
                        ControlEvent {
                            id: c2,
                            controller: song::CC_SUSTAIN,
                            tick: 0,
                            value: 0,
                        },
                        ControlEvent {
                            id: c3,
                            controller: song::CC_SUSTAIN,
                            tick: 0,
                            value: 127,
                        },
                        ControlEvent {
                            id: c4,
                            controller: song::CC_SUSTAIN,
                            tick: 480,
                            value: 0,
                        },
                    ],
                },
            ],
        });
        assert_eq!(join_control_count(&p, &[r1, r2]), 0);
        Edit::JoinRegions {
            regions: vec![r1, r2],
            new_controls: vec![],
        }
        .apply(&mut p);
        let joined_cc: Vec<(u64, u8)> = p.tracks[0].regions[0]
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(joined_cc, vec![(240, 127), (960, 0), (960, 127), (1440, 0)]);

        // Case 2: unclosed sustain before a gap + excluded nonzero at source end.
        let mut p2 = Project::new("gap");
        let tid = p2.alloc();
        let a = p2.alloc();
        let b = p2.alloc();
        let a1 = p2.alloc();
        let a_end = p2.alloc();
        let b1 = p2.alloc();
        p2.tracks.push(Track {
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
                    id: a,
                    name: "A".to_string(),
                    start: 0,
                    len: 960,
                    notes: vec![],
                    controls: vec![
                        ControlEvent {
                            id: a1,
                            controller: song::CC_SUSTAIN,
                            tick: 240,
                            value: 127,
                        },
                        ControlEvent {
                            id: a_end,
                            controller: song::CC_SUSTAIN,
                            tick: 960, // excluded by region_controls
                            value: 127,
                        },
                    ],
                },
                Region {
                    id: b,
                    name: "B".to_string(),
                    start: 1440,
                    len: 480,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: b1,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
            ],
        });
        let needed = join_control_count(&p2, &[a, b]);
        assert_eq!(needed, 1);
        let fresh = p2.alloc();
        Edit::JoinRegions {
            regions: vec![a, b],
            new_controls: vec![fresh],
        }
        .apply(&mut p2);
        let gap_cc: Vec<(u64, u8)> = p2.tracks[0].regions[0]
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(gap_cc, vec![(240, 127), (960, 0), (1440, 127)]);
    }

    #[test]
    fn join_regions_preserves_same_start_playback_order_and_unselected_neighbors() {
        // Case 1: same-start regions [0..1920] (127 @ 0) and [0..960] (0 @ 0).
        // Playback order is (start, end) -> [0, 127], while surviving region ID
        // stays the first by start (matching editing::join selection).
        let mut p = Project::new("same-start");
        let tid = p.alloc();
        let long_r = p.alloc();
        let short_r = p.alloc();
        let c_long = p.alloc();
        let c_short = p.alloc();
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
                    id: long_r,
                    name: "Long".to_string(),
                    start: 0,
                    len: 1920,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: c_long,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
                Region {
                    id: short_r,
                    name: "Short".to_string(),
                    start: 0,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: c_short,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 0,
                    }],
                },
            ],
        });
        let before_playback: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(before_playback, vec![(0, 0), (0, 127), (1920, 0)]);
        assert_eq!(join_control_count(&p, &[long_r, short_r]), 0);
        Edit::JoinRegions {
            regions: vec![long_r, short_r],
            new_controls: vec![],
        }
        .apply(&mut p);
        assert_eq!(p.tracks[0].regions[0].id, long_r);
        let after_playback: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(after_playback, before_playback);

        // Case 2: unselected neighbor B [960..1440] bridges sustain between
        // selected A [0..960] and C [1440..1920]; joining A and C must NOT
        // insert a synthetic release at 960.
        let mut p2 = Project::new("unselected-bridge");
        let tid = p2.alloc();
        let a = p2.alloc();
        let b = p2.alloc();
        let c = p2.alloc();
        let ca = p2.alloc();
        let cb = p2.alloc();
        let cc = p2.alloc();
        p2.tracks.push(Track {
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
                    id: a,
                    name: "A".to_string(),
                    start: 0,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: ca,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
                Region {
                    id: b,
                    name: "B".to_string(),
                    start: 960,
                    len: 480,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cb,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
                Region {
                    id: c,
                    name: "C".to_string(),
                    start: 1440,
                    len: 480,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cc,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
            ],
        });
        let before_bridge: Vec<(u64, u8)> = p2
            .to_song()
            .controls
            .iter()
            .map(|ev| (ev.tick, ev.value))
            .collect();
        assert_eq!(
            before_bridge,
            vec![(0, 127), (960, 127), (1440, 127), (1920, 0)]
        );
        assert_eq!(join_control_count(&p2, &[a, c]), 0);
        Edit::JoinRegions {
            regions: vec![a, c],
            new_controls: vec![],
        }
        .apply(&mut p2);
        let after_bridge: Vec<(u64, u8)> = p2
            .to_song()
            .controls
            .iter()
            .map(|ev| (ev.tick, ev.value))
            .collect();
        assert_eq!(after_bridge, before_bridge);
    }

    #[test]
    fn split_region_respects_overlapping_track_sustain() {
        // A [0..1920] holds CC 64 = 127 at 0, while overlapping B [480..1440]
        // releases sustain at 480. Splitting A at 960 must NOT inject a carry
        // 127 that re-engages sustain.
        let mut p = Project::new("split-overlap");
        let tid = p.alloc();
        let a = p.alloc();
        let b = p.alloc();
        let ca = p.alloc();
        let cb = p.alloc();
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
                    id: a,
                    name: "A".to_string(),
                    start: 0,
                    len: 1920,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: ca,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
                Region {
                    id: b,
                    name: "B".to_string(),
                    start: 480,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cb,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 0,
                    }],
                },
            ],
        });
        let before: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(before, vec![(0, 127), (480, 0)]);
        assert_eq!(
            split_control_count(&p.tracks[0], &p.tracks[0].regions[0], 960),
            0
        );
        let new_r = p.alloc();
        Edit::SplitRegion {
            region: a,
            at: 960,
            new_region: new_r,
            new_notes: vec![],
            new_controls: vec![],
        }
        .apply(&mut p);
        let after: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|c| (c.tick, c.value))
            .collect();
        assert_eq!(after, before);
    }

    #[test]
    fn join_regions_keeps_selected_press_and_rejects_inverted_unselected_controls() {
        // Case 1: selected A [0..960] (no controls), unselected B [480..1440]
        // (127 @ 480), selected C [960..1920] (127 @ 960). Joining A + C must
        // keep C's own press so sustain holds until 1920 (and survives if B is removed).
        let mut p = Project::new("unselected-seam");
        let tid = p.alloc();
        let a = p.alloc();
        let b = p.alloc();
        let c = p.alloc();
        let cb = p.alloc();
        let cc = p.alloc();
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
                    id: a,
                    name: "A".to_string(),
                    start: 0,
                    len: 960,
                    notes: vec![],
                    controls: vec![],
                },
                Region {
                    id: b,
                    name: "B".to_string(),
                    start: 480,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cb,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
                Region {
                    id: c,
                    name: "C".to_string(),
                    start: 960,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cc,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
            ],
        });
        assert!(can_join_regions(&p, &[a, c]));
        assert_eq!(join_control_count(&p, &[a, c]), 0);
        Edit::JoinRegions {
            regions: vec![a, c],
            new_controls: vec![],
        }
        .apply(&mut p);
        let joined = p.tracks[0].regions.iter().find(|r| r.id == a).unwrap();
        assert_eq!(
            joined
                .controls
                .iter()
                .map(|ev| (ev.tick, ev.value))
                .collect::<Vec<_>>(),
            vec![(960, 127)],
            "C's own sustain press must not be dropped because of unselected B"
        );
        let after_playback: Vec<(u64, u8)> = p
            .to_song()
            .controls
            .iter()
            .map(|ev| (ev.tick, ev.value))
            .collect();
        assert_eq!(after_playback, vec![(480, 127), (960, 127), (1920, 0)]);

        // Case 2: selected A [0..480) + C [960..1440) (127 @ 960), unselected
        // B [480..1920) (0 @ 960). Joining A + C would sort J before B and flip
        // [0, 127] to [127, 0], so the join must be rejected.
        let mut p2 = Project::new("invert-unselected");
        let tid = p2.alloc();
        let a2 = p2.alloc();
        let b2 = p2.alloc();
        let c2 = p2.alloc();
        let cb2 = p2.alloc();
        let cc2 = p2.alloc();
        p2.tracks.push(Track {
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
                    id: a2,
                    name: "A".to_string(),
                    start: 0,
                    len: 480,
                    notes: vec![],
                    controls: vec![],
                },
                Region {
                    id: b2,
                    name: "B".to_string(),
                    start: 480,
                    len: 1440,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cb2,
                        controller: song::CC_SUSTAIN,
                        tick: 480,
                        value: 0,
                    }],
                },
                Region {
                    id: c2,
                    name: "C".to_string(),
                    start: 960,
                    len: 480,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cc2,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
            ],
        });
        let snapshot = p2.clone();
        assert!(!can_join_regions(&p2, &[a2, c2]));
        assert_eq!(join_control_count(&p2, &[a2, c2]), 0);
        Edit::JoinRegions {
            regions: vec![a2, c2],
            new_controls: vec![],
        }
        .apply(&mut p2);
        assert_eq!(
            p2, snapshot,
            "unpreservable interleaving join must be a no-op"
        );
    }

    #[test]
    fn split_region_refuses_overlapping_control_regressions() {
        // Case 1: A [0..1920] presses 127 at 0, B [480..1440] releases 0 at 480,
        // C [1200..1500] presses 127 at 1200. Splitting A at 960 without carry
        // would drop A's hold and move the release from 1920 to 1500.
        let mut p1 = Project::new("split-early-release");
        let tid = p1.alloc();
        let a = p1.alloc();
        let b = p1.alloc();
        let c = p1.alloc();
        let ca = p1.alloc();
        let cb = p1.alloc();
        let cc = p1.alloc();
        p1.tracks.push(Track {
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
                    id: a,
                    name: "A".to_string(),
                    start: 0,
                    len: 1920,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: ca,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
                Region {
                    id: b,
                    name: "B".to_string(),
                    start: 480,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cb,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 0,
                    }],
                },
                Region {
                    id: c,
                    name: "C".to_string(),
                    start: 1200,
                    len: 300,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cc,
                        controller: song::CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    }],
                },
            ],
        });
        let snap1 = p1.clone();
        assert!(!can_split_region(&p1, a, 960));
        let new_r = p1.alloc();
        Edit::SplitRegion {
            region: a,
            at: 960,
            new_region: new_r,
            new_notes: vec![],
            new_controls: vec![],
        }
        .apply(&mut p1);
        assert_eq!(
            p1.tracks[0].regions, snap1.tracks[0].regions,
            "split that moves a later release earlier must be rejected"
        );

        // Case 2: A [0..1920] has CC 64=127 at 960, B [480..1440] has CC 64=0
        // at absolute tick 960 (rel 480). Splitting A at 960 would sort B before
        // A's right half and reverse [127, 0] into [0, 127].
        let mut p2 = Project::new("split-reverse-simultaneous");
        let tid2 = p2.alloc();
        let a2 = p2.alloc();
        let b2 = p2.alloc();
        let ca2 = p2.alloc();
        let cb2 = p2.alloc();
        p2.tracks.push(Track {
            id: tid2,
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
                    id: a2,
                    name: "A".to_string(),
                    start: 0,
                    len: 1920,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: ca2,
                        controller: song::CC_SUSTAIN,
                        tick: 960,
                        value: 127,
                    }],
                },
                Region {
                    id: b2,
                    name: "B".to_string(),
                    start: 480,
                    len: 960,
                    notes: vec![],
                    controls: vec![ControlEvent {
                        id: cb2,
                        controller: song::CC_SUSTAIN,
                        tick: 480,
                        value: 0,
                    }],
                },
            ],
        });
        let snap2 = p2.clone();
        assert!(!can_split_region(&p2, a2, 960));
        let new_r2 = p2.alloc();
        let new_c2 = p2.alloc();
        Edit::SplitRegion {
            region: a2,
            at: 960,
            new_region: new_r2,
            new_notes: vec![],
            new_controls: vec![new_c2],
        }
        .apply(&mut p2);
        assert_eq!(
            p2.tracks[0].regions, snap2.tracks[0].regions,
            "split that reverses simultaneous overlapping controls must be rejected"
        );
    }

    #[test]
    fn split_and_join_preserve_note_hand_and_voice() {
        let mut p = project();
        let r = region(&p, 0);
        let ns = notes(&p, 0);
        Edit::SetNoteHand {
            region: r,
            hands: vec![
                (ns[0], Some(Hand::Left)),
                (ns[1], Some(Hand::Right)),
                (ns[2], Some(Hand::Left)),
                (ns[3], Some(Hand::Right)),
            ],
        }
        .apply(&mut p);
        Edit::SetNoteVoice {
            region: r,
            voices: vec![(ns[0], 1), (ns[2], 3)],
        }
        .apply(&mut p);
        let before: Vec<(u8, Option<Hand>, u8)> = p.tracks[0].regions[0]
            .notes
            .iter()
            .map(|n| (n.key, n.hand, n.voice))
            .collect();
        let new_r = p.alloc();
        let new_ids = vec![p.alloc(), p.alloc(), p.alloc(), p.alloc()];
        Edit::SplitRegion {
            region: r,
            at: 960,
            new_region: new_r,
            new_notes: new_ids,
            new_controls: vec![],
        }
        .apply(&mut p);
        assert_eq!(p.tracks[0].regions[1].notes[0].hand, Some(Hand::Left));
        assert_eq!(p.tracks[0].regions[1].notes[0].voice, 3);
        Edit::JoinRegions {
            regions: vec![r, new_r],
            new_controls: vec![],
        }
        .apply(&mut p);
        let after: Vec<(u8, Option<Hand>, u8)> = p.tracks[0].regions[0]
            .notes
            .iter()
            .map(|n| (n.key, n.hand, n.voice))
            .collect();
        assert_eq!(after, before);
    }
}
