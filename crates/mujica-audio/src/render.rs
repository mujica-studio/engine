//! Offline rendering of a timeline to a WAV file.

use std::path::Path;

use anyhow::{Context, Result};

use super::Instrument;
use super::synth::Synth;
use mujica_core::song::{CC_SUSTAIN, Song, Timeline};

#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub sample_rate: u32,
    pub tail_secs: f64,
    pub gain: f32,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            tail_secs: 2.5,
            gain: 0.9,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct RenderStats {
    pub frames: u64,
    pub duration: f64,
    pub peak: f32,
    pub path: String,
}

pub fn render_song_to_wav(
    song: &Song,
    path: impl AsRef<Path>,
    options: &RenderOptions,
) -> Result<RenderStats> {
    render_timeline_to_wav(&song.timeline(), path, options)
}

pub fn render_timeline_to_wav(
    timeline: &Timeline,
    path: impl AsRef<Path>,
    options: &RenderOptions,
) -> Result<RenderStats> {
    let mut synth = Synth::new(options.sample_rate as f32);
    synth.set_master_gain(options.gain);
    render_with_instrument(timeline, &mut synth, path, options)
}

/// Render a timeline through any instrument.  The instrument is consumed by the
/// render loop and must be silent before the first call (a fresh instance).
pub fn render_with_instrument(
    timeline: &Timeline,
    instrument: &mut dyn Instrument,
    path: impl AsRef<Path>,
    options: &RenderOptions,
) -> Result<RenderStats> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).ok();
    }
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: options.sample_rate,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("could not create {}", path.display()))?;

    let sample_rate = options.sample_rate as f64;
    let tail = options.tail_secs.max(0.0);
    // A plugin that reports latency delays every sample; render that much extra
    // and discard the leading silence so the exported file stays in sync.
    let latency = instrument.latency_samples() as u64;
    let song_end = (timeline.duration.max(0.0) * sample_rate).ceil() as u64;
    let content_frames = ((timeline.duration + tail) * sample_rate).ceil() as u64;
    let total_frames = content_frames + latency;
    let mut next_note = 0usize;
    let mut next_control = 0usize;
    let mut active: Vec<(u8, u8, u64, u64)> = Vec::new();
    let mut sustain = [0u8; 16];
    let mut tail_released = false;
    let mut pos = 0u64;
    // 64 frames matches the VST3 host block size used by the live engine, so
    // the same code path works for the built-in synth and for Kontakt.
    let mut block = vec![0.0f32; 64 * 2];
    let mut peak = 0.0f32;
    let mut written = 0u64;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum NextKind {
        NoteOff(usize),
        Control,
        NoteOn,
    }

    while pos < total_frames {
        let mut limit = pos + (block.len() / 2).min((total_frames - pos) as usize) as u64;

        // Dispatch NoteOff, Control, and NoteOn in chronological frame order
        // within `[pos, limit)`. At equal frames: NoteOff (0) < Control (1) < NoteOn (2).
        // If a note struck inside this block also ends before `limit`, shorten
        // the sub-block to `note_end` so the note renders audibly and its
        // note-off fires before any later control or note-on.
        loop {
            while next_note < timeline.notes.len()
                && ((timeline.notes[next_note].start.max(0.0) * sample_rate) as u64) < pos
            {
                next_note += 1;
            }

            let mut best: Option<(u64, u8, NextKind)> = None;
            for (idx, &(_, _, note_end, struck_at)) in active.iter().enumerate() {
                if note_end <= limit && struck_at < pos {
                    let cand = (note_end, 0u8, NextKind::NoteOff(idx));
                    if best.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
                        best = Some(cand);
                    }
                }
            }
            if let Some(control) = timeline.controls.get(next_control) {
                let at = (control.time.max(0.0) * sample_rate) as u64;
                if at < limit {
                    let cand = (at, 1u8, NextKind::Control);
                    if best.is_none_or(|b| (cand.0, cand.1) < (b.0, b.1)) {
                        best = Some(cand);
                    }
                }
            }
            if let Some(note) = timeline.notes.get(next_note) {
                let start = (note.start.max(0.0) * sample_rate) as u64;
                if start < limit {
                    let cand = (start, 2u8, NextKind::NoteOn);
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
                    let (channel, key, _, _) = active.remove(idx);
                    instrument.note_off(channel, key);
                }
                NextKind::Control => {
                    let control = timeline.controls[next_control];
                    next_control += 1;
                    let val = control.value.min(127);
                    if control.controller == CC_SUSTAIN {
                        sustain[(control.channel & 15) as usize] = val;
                        match val {
                            0 => instrument.set_sustain(control.channel, false),
                            127 => instrument.set_sustain(control.channel, true),
                            v => instrument.control_change(control.channel, CC_SUSTAIN, v),
                        }
                    } else {
                        instrument.control_change(
                            control.channel,
                            control.controller.min(127),
                            val,
                        );
                    }
                }
                NextKind::NoteOn => {
                    let note = timeline.notes[next_note];
                    next_note += 1;
                    let start = (note.start.max(0.0) * sample_rate) as u64;
                    let note_end = ((note.end * sample_rate) as u64).max(start + 1);
                    if note_end < limit {
                        limit = note_end;
                    }
                    instrument.note_on(note.channel, note.key, note.velocity);
                    active.push((note.channel, note.key, note_end, start));
                }
            }
        }

        let end = limit;
        let chunk = (end - pos) as usize;

        // Once past the content boundary, lift any pedal still held so the
        // release tail captures natural damper decay instead of hanging notes.
        if !tail_released && end > song_end {
            tail_released = true;
            for (ch, depth) in sustain.iter_mut().enumerate() {
                if *depth != 0 {
                    *depth = 0;
                    instrument.set_sustain(ch as u8, false);
                }
            }
        }

        instrument.process(&mut block[..chunk * 2], chunk);
        for frame in 0..chunk {
            let absolute = pos + frame as u64;
            if absolute < latency {
                continue;
            }
            let l = (block[frame * 2].clamp(-1.0, 1.0) * 8_388_607.0) as i32;
            let r = (block[frame * 2 + 1].clamp(-1.0, 1.0) * 8_388_607.0) as i32;
            peak = peak.max((l as f32 / 8_388_607.0).abs());
            writer.write_sample(l)?;
            writer.write_sample(r)?;
            written += 1;
        }
        pos = end;
    }

    instrument.all_notes_off();
    writer.finalize()?;
    Ok(RenderStats {
        frames: written,
        duration: written as f64 / sample_rate,
        peak,
        path: path.display().to_string(),
    })
}

/// Mix rendered stems into one file: each stem scaled by its gain, the sum
/// by `master`. Stems may differ in length; the mix is as long as the longest.
/// All stems must share `sample_rate` and be 24-bit stereo, as
/// [`render_with_instrument`] writes them.
pub fn mix_stems(
    stems: &[(std::path::PathBuf, f32)],
    path: impl AsRef<Path>,
    sample_rate: u32,
    master: f32,
) -> Result<RenderStats> {
    const FULL: f32 = 8_388_607.0;
    let mut mix: Vec<f32> = Vec::new();
    for (stem, gain) in stems {
        let mut reader = hound::WavReader::open(stem)
            .with_context(|| format!("could not read stem {}", stem.display()))?;
        let spec = reader.spec();
        if spec.channels != 2 || spec.sample_rate != sample_rate {
            anyhow::bail!("stem {} is not {sample_rate} Hz stereo", stem.display());
        }
        for (i, sample) in reader.samples::<i32>().enumerate() {
            let v = sample? as f32 / FULL * gain;
            if i >= mix.len() {
                mix.push(v);
            } else {
                mix[i] += v;
            }
        }
    }
    let path = path.as_ref();
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("could not create {}", path.display()))?;
    let mut peak = 0.0f32;
    for v in &mix {
        let v = (v * master).clamp(-1.0, 1.0);
        peak = peak.max(v.abs());
        writer.write_sample((v * FULL) as i32)?;
    }
    writer.finalize()?;
    let frames = (mix.len() / 2) as u64;
    Ok(RenderStats {
        frames,
        duration: frames as f64 / sample_rate.max(1) as f64,
        peak,
        path: path.display().to_string(),
    })
}

#[derive(Clone, Debug)]
pub struct StemTrackSpec {
    pub track_index: u16,
    pub name: String,
    pub bank: u8,
    pub program: u8,
    pub gain: f32,
}

#[derive(Clone, Debug)]
pub struct StemExportItem {
    pub track_index: Option<u16>,
    pub name: String,
    pub path: String,
    pub frames: u64,
    pub duration: f64,
    pub peak: f32,
    pub is_master: bool,
}

#[derive(Clone, Debug)]
pub struct StemExportReport {
    pub dir: String,
    pub sample_rate: u32,
    pub stems: Vec<StemExportItem>,
}

fn sanitize_stem_name(raw: &str, fallback_idx: usize) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if ch.is_whitespace() && !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        format!("track-{}", fallback_idx + 1)
    } else {
        trimmed
    }
}

/// Render each track in `specs` to its own 24-bit stereo WAV stem inside `dir`,
/// plus an optional `00-Master.wav` mixdown. Uses `sf2_path` (SoundFont2) when
/// available and falls back cleanly to the built-in physical piano `Synth`.
pub fn render_stems_to_wav(
    timeline: &Timeline,
    dir: impl AsRef<Path>,
    specs: &[StemTrackSpec],
    include_master: bool,
    sf2_path: Option<&Path>,
    options: &RenderOptions,
) -> Result<StemExportReport> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir)
        .with_context(|| format!("could not create stems directory {}", dir.display()))?;

    let sf2_bank = sf2_path.and_then(|p| super::soundfont::SoundFontBank::load(p).ok());

    // If caller omitted explicit specs, auto-discover distinct track indices in timeline.
    let auto_specs: Vec<StemTrackSpec> = if specs.is_empty() {
        let mut ids: Vec<u16> = timeline.notes.iter().map(|n| n.track).collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() {
            ids.push(0);
        }
        ids.into_iter()
            .map(|t| StemTrackSpec {
                track_index: t,
                name: format!("Track-{}", t + 1),
                bank: 0,
                program: 0,
                gain: 1.0,
            })
            .collect()
    } else {
        specs.to_vec()
    };

    let mut exported = Vec::new();
    let mut mix_inputs: Vec<(std::path::PathBuf, f32)> = Vec::new();

    for (idx, spec) in auto_specs.iter().enumerate() {
        let notes: Vec<_> = timeline
            .notes
            .iter()
            .copied()
            .filter(|n| n.track == spec.track_index)
            .collect();
        let controls: Vec<_> = timeline
            .controls
            .iter()
            .copied()
            .filter(|c| c.track == spec.track_index)
            .collect();
        let stem_tl = Timeline {
            notes,
            controls,
            duration: timeline.duration,
        };
        let safe = sanitize_stem_name(&spec.name, idx);
        let stem_path = dir.join(format!("{:02}-{safe}.wav", idx + 1));

        let stats = if let Some(ref bank) = sf2_bank {
            let mut inst = bank.instantiate(options.sample_rate)?;
            inst.select_preset(0, spec.bank.min(127), spec.program.min(127));
            for ch in 0..16u8 {
                if ch != 9 {
                    inst.program_change(ch, spec.bank.min(127), spec.program.min(127));
                }
            }
            render_with_instrument(&stem_tl, &mut inst, &stem_path, options)?
        } else {
            let mut synth = Synth::new(options.sample_rate as f32);
            synth.set_master_gain(options.gain);
            render_with_instrument(&stem_tl, &mut synth, &stem_path, options)?
        };

        mix_inputs.push((stem_path.clone(), spec.gain.clamp(0.0, 2.0)));
        exported.push(StemExportItem {
            track_index: Some(spec.track_index),
            name: spec.name.clone(),
            path: stats.path,
            frames: stats.frames,
            duration: stats.duration,
            peak: stats.peak,
            is_master: false,
        });
    }

    if include_master && !mix_inputs.is_empty() {
        let master_path = dir.join("00-Master.wav");
        let master_stats = mix_stems(&mix_inputs, &master_path, options.sample_rate, options.gain)?;
        exported.insert(
            0,
            StemExportItem {
                track_index: None,
                name: "Master".to_string(),
                path: master_stats.path,
                frames: master_stats.frames,
                duration: master_stats.duration,
                peak: master_stats.peak,
                is_master: true,
            },
        );
    }

    Ok(StemExportReport {
        dir: dir.display().to_string(),
        sample_rate: options.sample_rate,
        stems: exported,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mujica_core::song::{Note, Song};

    #[test]
    fn writes_non_silent_wav() {
        let mut song = Song::empty();
        song.notes = vec![
            Note {
                key: 60,
                velocity: 100,
                channel: 0,
                start_tick: 0,
                duration_ticks: 480,
            },
            Note {
                key: 67,
                velocity: 90,
                channel: 0,
                start_tick: 480,
                duration_ticks: 960,
            },
        ];
        let path = std::env::temp_dir().join(format!(
            "mujica-test-{}-{}.wav",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let stats = render_song_to_wav(
            &song,
            &path,
            &RenderOptions {
                tail_secs: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(stats.frames > 48_000);
        assert!(stats.peak > 0.001, "peak={}", stats.peak);
        let reader = hound::WavReader::open(&path).unwrap();
        assert_eq!(reader.spec().channels, 2);
        assert_eq!(reader.spec().bits_per_sample, 24);

        // Two copies at half gain mix back to the original level.
        let mixed = path.with_extension("mix.wav");
        let half = mix_stems(
            &[(path.clone(), 0.5), (path.clone(), 0.5)],
            &mixed,
            48_000,
            1.0,
        )
        .unwrap();
        assert_eq!(half.frames, stats.frames);
        assert!(
            (half.peak - stats.peak).abs() < 1e-3,
            "{} vs {}",
            half.peak,
            stats.peak
        );
        std::fs::remove_file(mixed).ok();
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn offline_render_honors_timed_cc64_sustain() {
        use mujica_core::song::ControlChange;

        let mut dry = Song::empty();
        dry.notes = vec![Note {
            key: 60,
            velocity: 100,
            channel: 0,
            start_tick: 0,
            duration_ticks: 96, // 0.1 s at 120 BPM
        }];
        let mut pedaled = dry.clone();
        pedaled.controls = vec![
            ControlChange {
                controller: CC_SUSTAIN,
                value: 127,
                channel: 0,
                tick: 0,
            },
            ControlChange {
                controller: CC_SUSTAIN,
                value: 0,
                channel: 0,
                tick: 1920, // 2.0 s
            },
        ];

        let dir = std::env::temp_dir();
        let dry_path = dir.join(format!("mujica-dry-{}.wav", std::process::id()));
        let ped_path = dir.join(format!("mujica-ped-{}.wav", std::process::id()));
        let opts = RenderOptions {
            sample_rate: 48_000,
            tail_secs: 2.2,
            gain: 0.9,
        };
        render_song_to_wav(&dry, &dry_path, &opts).unwrap();
        render_song_to_wav(&pedaled, &ped_path, &opts).unwrap();

        let energy_around_1_5s = |p: &Path| {
            let mut r = hound::WavReader::open(p).unwrap();
            let samples: Vec<i32> = r.samples::<i32>().map(Result::unwrap).collect();
            let start = (1.4 * 48_000.0) as usize * 2;
            let end = (1.6 * 48_000.0) as usize * 2;
            samples[start..end]
                .iter()
                .map(|s| (*s as f64 / 8_388_607.0).abs())
                .fold(0.0f64, f64::max)
        };
        let dry_e = energy_around_1_5s(&dry_path);
        let ped_e = energy_around_1_5s(&ped_path);
        assert!(dry_e < 0.005, "dry note should be silent at 1.5s: {dry_e}");
        assert!(
            ped_e > 0.05,
            "sustained note should still ring at 1.5s: {ped_e}"
        );
        std::fs::remove_file(dry_path).ok();
        std::fs::remove_file(ped_path).ok();
    }

    #[test]
    fn render_orders_events_chronologically_and_releases_sustain_before_tail() {
        use std::sync::{Arc, Mutex};
        use mujica_core::song::{TimedControl, TimedNote};

        struct Spy(Arc<Mutex<Vec<String>>>);
        impl Instrument for Spy {
            fn name(&self) -> &str {
                "spy"
            }
            fn note_on(&mut self, _ch: u8, key: u8, _vel: u8) {
                self.0.lock().unwrap().push(format!("on {key}"));
            }
            fn note_off(&mut self, _ch: u8, key: u8) {
                self.0.lock().unwrap().push(format!("off {key}"));
            }
            fn set_sustain(&mut self, _ch: u8, down: bool) {
                self.0.lock().unwrap().push(format!("pedal {down}"));
            }
            fn control_change(&mut self, _ch: u8, cc: u8, value: u8) {
                self.0.lock().unwrap().push(format!("cc {cc}={value}"));
            }
            fn all_notes_off(&mut self) {
                self.0.lock().unwrap().push("all off".to_string());
            }
            fn process(&mut self, out: &mut [f32], frames: usize) {
                out[..frames * 2].fill(0.0);
            }
        }

        let sr = 48_000.0;
        let timeline = Timeline {
            notes: vec![TimedNote {
                key: 60,
                velocity: 100,
                channel: 0,
                track: 0,
                track_id: 1,
                start: 0.0,
                end: 160.0 / sr, // frame 160
                hand: None,
                voice: 0,
            }],
            controls: vec![TimedControl {
                controller: CC_SUSTAIN,
                value: 127,
                channel: 0,
                track: 0,
                track_id: 1,
                time: 140.0 / sr, // frame 140, same [128, 192) block before note-off
            }],
            duration: 0.02,
        };
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut spy = Spy(Arc::clone(&log));
        let path = std::env::temp_dir().join(format!("mujica-spy-{}.wav", std::process::id()));
        render_with_instrument(
            &timeline,
            &mut spy,
            &path,
            &RenderOptions {
                sample_rate: sr as u32,
                tail_secs: 0.05,
                gain: 1.0,
            },
        )
        .unwrap();
        std::fs::remove_file(path).ok();

        let events = log.lock().unwrap().clone();
        assert_eq!(
            events,
            vec!["on 60", "pedal true", "off 60", "pedal false", "all off"],
            "pedal-down must precede same-block note-off and lift before the tail ends"
        );
    }

    #[test]
    fn render_releases_micro_note_before_later_same_block_pedal_down() {
        use std::sync::{Arc, Mutex};
        use mujica_core::song::{TimedControl, TimedNote};

        struct Spy(Arc<Mutex<Vec<String>>>);
        impl Instrument for Spy {
            fn name(&self) -> &str {
                "spy"
            }
            fn note_on(&mut self, _ch: u8, key: u8, _vel: u8) {
                self.0.lock().unwrap().push(format!("on {key}"));
            }
            fn note_off(&mut self, _ch: u8, key: u8) {
                self.0.lock().unwrap().push(format!("off {key}"));
            }
            fn set_sustain(&mut self, _ch: u8, down: bool) {
                self.0.lock().unwrap().push(format!("pedal {down}"));
            }
            fn all_notes_off(&mut self) {
                self.0.lock().unwrap().push("all off".to_string());
            }
            fn process(&mut self, out: &mut [f32], frames: usize) {
                self.0.lock().unwrap().push(format!("proc {frames}"));
                out[..frames * 2].fill(0.0);
            }
        }

        let sr = 48_000.0;
        let timeline = Timeline {
            notes: vec![TimedNote {
                key: 60,
                velocity: 100,
                channel: 0,
                track: 0,
                track_id: 1,
                start: 0.0,
                end: 16.0 / sr,
                hand: None,
                voice: 0,
            }],
            controls: vec![TimedControl {
                controller: CC_SUSTAIN,
                value: 127,
                channel: 0,
                track: 0,
                track_id: 1,
                time: 32.0 / sr,
            }],
            duration: 64.0 / sr,
        };
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut spy = Spy(Arc::clone(&log));
        let path = std::env::temp_dir().join(format!("mujica-micro-{}.wav", std::process::id()));
        render_with_instrument(
            &timeline,
            &mut spy,
            &path,
            &RenderOptions {
                sample_rate: sr as u32,
                tail_secs: 0.0,
                gain: 1.0,
            },
        )
        .unwrap();
        std::fs::remove_file(path).ok();

        let events = log.lock().unwrap().clone();
        assert_eq!(
            &events[..4],
            &["on 60", "proc 16", "off 60", "pedal true"],
            "micro-note must render its 16 frames and release before same-block pedal-down: {events:?}"
        );
    }
}
