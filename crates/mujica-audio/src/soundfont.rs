//! SoundFont 2 (`.sf2`) sampled instrument playback and discovery.
//!
//! Powered by `rustysynth` (pure Rust, MIT). A [`SoundFontBank`] parses an SF2
//! file once and shares its immutable sample PCM behind an [`Arc`]; each track
//! or offline render stem constructs its own lightweight [`SoundFontInstrument`]
//! with independent voice state and pre-allocated render scratch buffers so
//! `Instrument::process` never allocates on the real-time audio thread.

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use rustysynth::{SoundFont, Synthesizer, SynthesizerSettings};
use sha2::{Digest, Sha256};
use mujica_core::song::{CC_SUSTAIN, DRUM_CHANNEL};

use crate::Instrument;

/// File extension for SoundFont 2 banks (case-insensitive).
pub const EXTENSION: &str = "sf2";

/// Extra SoundFont directories (OS path-list syntax: `;` on Windows, `:` on Unix).
pub const EXTRA_DIRS_ENV: &str = "MUJICA_SOUNDFONT_DIRS";

/// Explicit default sampled piano `.sf2` path, or `"builtin"` / `"synth"` /
/// `"none"` / `"off"` to force the built-in additive synthesizer.
pub const DEFAULT_SOUNDFONT_ENV: &str = "MUJICA_DEFAULT_SOUNDFONT";

/// Set to `"0"` / `"false"` / `"off"` / `"no"` to disable automatic on-demand
/// download of [`DEFAULT_GM_SOUNDFONT`] when no local SoundFont is installed.
pub const AUTO_DOWNLOAD_ENV: &str = "MUJICA_AUTO_DOWNLOAD_SOUNDFONT";

/// Metadata for Mujica's default on-demand General MIDI SoundFont (`A320U.sf2`),
/// the same SoundFont used by [ryohey/signal](https://github.com/ryohey/signal).
///
/// `A320U.sf2` is licensed under GNU GPL v2 (Copyright 2005 Milton Paredes), so
/// Mujica never bundles or commits the binary into the MIT/Apache-2.0 repository;
/// instead it downloads the file on demand into the user's local SoundFonts
/// directory and verifies its SHA-256 digest before use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefaultSoundFontSpec {
    pub filename: &'static str,
    pub display_name: &'static str,
    pub url: &'static str,
    pub license_url: &'static str,
    pub license_name: &'static str,
    pub sha256: &'static str,
    pub expected_bytes: u64,
}

/// Default General MIDI SoundFont specification (`A320U.sf2`, 9.25 MiB,
/// 128 GM instruments + drum kits).
pub const DEFAULT_GM_SOUNDFONT: DefaultSoundFontSpec = DefaultSoundFontSpec {
    filename: "A320U.sf2",
    display_name: "A320U (General MIDI)",
    url: "https://cdn.jsdelivr.net/gh/ryohey/signal@4569a31/public/A320U.sf2",
    license_url: "https://cdn.jsdelivr.net/gh/ryohey/signal@4569a31/public/A320U-license.txt",
    license_name: "GNU GPL v2 (Milton Paredes, via ryohey/signal)",
    sha256: "c3455f5ce7425e5ec737b4c6e8dd2ea2bd4ad407908853413ce7c44480bf89c8",
    expected_bytes: 9_698_968,
};

/// Streaming download progress reported by [`download_default_soundfont`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

/// Maximum depth when scanning directories for `.sf2` files.
const MAX_SCAN_DEPTH: usize = 3;

/// Valid sample-rate bounds enforced by `rustysynth::SynthesizerSettings`.
const MIN_SAMPLE_RATE: i32 = 16_000;
const MAX_SAMPLE_RATE: i32 = 192_000;

/// Pre-allocated per-channel scratch length for real-time rendering.
const SCRATCH_FRAMES: usize = 512;

/// Polyphony headroom for sustained stereo piano passages.
const MAX_POLYPHONY: usize = 128;

/// Base master volume for `rustysynth` (matches SF2 headroom conventions so
/// dense sustained chords do not clip before track/master gain stages).
const BASE_MASTER_VOLUME: f32 = 0.5;

/// MIDI CC numbers tracked across sample-rate rebuilds.
const CC_BANK_SELECT_MSB: u8 = 0;
const CC_VOLUME: u8 = 7;

/// Does `path` have a `.sf2` extension (case-insensitive)?
pub fn is_soundfont_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(EXTENSION))
}

/// Metadata for a SoundFont discovered on disk (no sample data read yet).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoundFontEntry {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
}

/// Summary of one preset inside a loaded [`SoundFontBank`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresetInfo {
    pub bank: i32,
    pub program: i32,
    pub name: String,
}

/// A parsed SoundFont 2 bank whose sample PCM is shared across instances.
#[derive(Clone)]
pub struct SoundFontBank {
    name: String,
    bank_name: String,
    path: Option<PathBuf>,
    font: Arc<SoundFont>,
    default_preset: PresetInfo,
    presets: Vec<PresetInfo>,
    has_percussion_bank: bool,
}

impl std::fmt::Debug for SoundFontBank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SoundFontBank")
            .field("name", &self.name)
            .field("bank_name", &self.bank_name)
            .field("path", &self.path)
            .field("default_preset", &self.default_preset)
            .field("preset_count", &self.presets.len())
            .finish()
    }
}

impl SoundFontBank {
    /// Load and parse a `.sf2` file from disk.
    ///
    /// Reading large SoundFonts (tens or hundreds of MB) can take noticeably
    /// long; callers on a UI thread should invoke this on a background worker.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("could not open SoundFont {}", path.display()))?;
        let mut reader = BufReader::new(file);
        let name = display_name_for_path(path);
        let font = SoundFont::new(&mut reader)
            .map_err(|e| anyhow::anyhow!("invalid SoundFont {}: {e}", path.display()))?;
        Self::from_soundfont(name, Some(path.to_path_buf()), font)
    }

    /// Parse a SoundFont 2 bank from in-memory bytes.
    pub fn from_bytes(name: impl Into<String>, bytes: &[u8]) -> Result<Self> {
        let name = name.into();
        let mut cursor = Cursor::new(bytes);
        let font = SoundFont::new(&mut cursor)
            .map_err(|e| anyhow::anyhow!("invalid SoundFont {name}: {e}"))?;
        Self::from_soundfont(name, None, font)
    }

    fn from_soundfont(name: String, path: Option<PathBuf>, font: SoundFont) -> Result<Self> {
        let mut presets: Vec<PresetInfo> = font
            .get_presets()
            .iter()
            .map(|p| PresetInfo {
                bank: p.get_bank_number(),
                program: p.get_patch_number(),
                name: p.get_name().trim().to_string(),
            })
            .collect();
        if presets.is_empty() {
            bail!("SoundFont {name} contains no presets");
        }
        presets.sort_by_key(|p| (p.bank, p.program));
        let default_preset = choose_default_preset(&presets);
        let has_percussion_bank = presets.iter().any(|p| p.bank >= 128);
        let bank_name = font.get_info().get_bank_name().trim().to_string();

        Ok(Self {
            name,
            bank_name,
            path,
            font: Arc::new(font),
            default_preset,
            presets,
            has_percussion_bank,
        })
    }

    /// Display name (file stem for disk banks, or caller-supplied name).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Internal `INAM` bank name from the SoundFont header (may be empty).
    pub fn bank_name(&self) -> &str {
        &self.bank_name
    }

    /// Source file path if loaded from disk.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Preset selected by default when constructing a [`SoundFontInstrument`].
    pub fn default_preset(&self) -> &PresetInfo {
        &self.default_preset
    }

    /// All presets contained in this bank, sorted by `(bank, program)`.
    pub fn presets(&self) -> &[PresetInfo] {
        &self.presets
    }

    /// Whether this SoundFont includes a GM percussion bank (bank >= 128).
    pub fn has_percussion_bank(&self) -> bool {
        self.has_percussion_bank
    }

    /// Whether this SoundFont provides a General MIDI instrument set (at least
    /// 100 distinct Bank-0 melodic programs plus at least one Bank-128
    /// percussion kit), as opposed to a single-instrument bank such as a solo
    /// piano SoundFont.
    pub fn is_gm_bank(&self) -> bool {
        if !self.has_percussion_bank {
            return false;
        }
        let mut seen = [false; 128];
        let mut count = 0usize;
        for p in &self.presets {
            if p.bank == 0 && (0..128).contains(&p.program) && !seen[p.program as usize] {
                seen[p.program as usize] = true;
                count += 1;
            }
        }
        count >= 100
    }

    /// Look up the preset name that `rustysynth` selects for `(channel, bank, program)`.
    ///
    /// On MIDI drum channel 9 (0-based), returns `None` if the SoundFont has no
    /// percussion bank; otherwise `rustysynth` offsets the bank by +128 with
    /// fallback to `(128, program)` and `(128, 0)`. On melodic channels it
    /// matches `(bank, program)` with fallback to `(0, program)`.
    pub fn preset_name(&self, channel: u8, bank: u8, program: u8) -> Option<&str> {
        let bank = (bank & 127) as i32;
        let program = (program & 127) as i32;
        let found = if channel == DRUM_CHANNEL {
            if !self.has_percussion_bank {
                return None;
            }
            self.presets
                .iter()
                .find(|p| p.bank == 128 + bank && p.program == program)
                .or_else(|| {
                    self.presets
                        .iter()
                        .find(|p| p.bank == 128 && p.program == program)
                })
                .or_else(|| {
                    self.presets
                        .iter()
                        .find(|p| p.bank == 128 && p.program == 0)
                })
        } else {
            self.presets
                .iter()
                .find(|p| p.bank == bank && p.program == program)
                .or_else(|| {
                    self.presets
                        .iter()
                        .find(|p| p.bank == 0 && p.program == program)
                })
        };
        found
            .map(|p| p.name.as_str())
            .filter(|name| !name.is_empty())
    }

    /// Whether `self` and `other` share the exact same parsed SoundFont buffer.
    pub fn shares_font_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.font, &other.font)
    }

    /// Create an instrument instance sharing this bank's sample memory.
    pub fn instantiate(&self, sample_rate: u32) -> Result<SoundFontInstrument> {
        SoundFontInstrument::new(self.clone(), sample_rate)
    }
}

/// Whether `sample_rate` is inside the range supported by the SoundFont
/// synthesizer (`16_000..=192_000` Hz).
pub fn is_supported_sample_rate(sample_rate: u32) -> bool {
    (MIN_SAMPLE_RATE as u32..=MAX_SAMPLE_RATE as u32).contains(&sample_rate)
}

fn choose_default_preset(presets: &[PresetInfo]) -> PresetInfo {
    if let Some(p) = presets.iter().find(|p| p.bank == 0 && p.program == 0) {
        return p.clone();
    }
    if let Some(p) = presets.iter().find(|p| p.bank < 128) {
        return p.clone();
    }
    presets[0].clone()
}

/// Real-time and offline SoundFont 2 [`Instrument`].
pub struct SoundFontInstrument {
    bank: SoundFontBank,
    synth: Synthesizer,
    sample_rate: i32,
    sample_rate_supported: bool,
    master_gain: f32,
    channel_bank: [u8; 16],
    channel_program: [u8; 16],
    channel_volume: [u8; 16],
    sustain: [bool; 16],
    left: Vec<f32>,
    right: Vec<f32>,
}

impl SoundFontInstrument {
    /// Construct a new SoundFont instrument sharing `bank`'s sample PCM.
    ///
    /// Returns an error when `sample_rate` is outside the SoundFont engine's
    /// supported range (`16_000..=192_000` Hz) rather than clamping and playing
    /// pitch-shifted audio.
    pub fn new(bank: SoundFontBank, sample_rate: u32) -> Result<Self> {
        let sr = validate_sample_rate(sample_rate as f32)?;
        let default_bank = bank.default_preset.bank.clamp(0, 127) as u8;
        let default_program = bank.default_preset.program.clamp(0, 127) as u8;
        let mut channel_bank = [default_bank; 16];
        let mut channel_program = [default_program; 16];
        if bank.has_percussion_bank {
            let perc_program = bank
                .presets
                .iter()
                .find(|p| p.bank == 128 && p.program == 0)
                .or_else(|| bank.presets.iter().find(|p| p.bank == 128))
                .map(|p| p.program.clamp(0, 127) as u8)
                .unwrap_or(0);
            channel_bank[Synthesizer::PERCUSSION_CHANNEL] = 0;
            channel_program[Synthesizer::PERCUSSION_CHANNEL] = perc_program;
        }
        let mut inst = Self {
            synth: build_synth(&bank.font, sr, 1.0)?,
            bank,
            sample_rate: sr,
            sample_rate_supported: true,
            master_gain: 1.0,
            channel_bank,
            channel_program,
            channel_volume: [100; 16],
            sustain: [false; 16],
            left: vec![0.0; SCRATCH_FRAMES],
            right: vec![0.0; SCRATCH_FRAMES],
        };
        inst.apply_channel_state();
        Ok(inst)
    }

    /// Adjust the overall output level multiplier (default `1.0`).
    pub fn set_master_gain(&mut self, gain: f32) {
        self.master_gain = gain.clamp(0.0, 4.0);
        self.synth
            .set_master_volume(BASE_MASTER_VOLUME * self.master_gain);
    }

    /// Select a SoundFont bank and program on `channel` (0..=15).
    pub fn select_preset(&mut self, channel: u8, bank: u8, program: u8) {
        let ch = (channel & 15) as usize;
        let bank = bank & 127;
        let program = program & 127;
        self.channel_bank[ch] = bank;
        self.channel_program[ch] = program;
        self.synth
            .process_midi_message(ch as i32, 0xB0, CC_BANK_SELECT_MSB as i32, bank as i32);
        self.synth
            .process_midi_message(ch as i32, 0xC0, program as i32, 0);
    }

    /// The shared SoundFont bank backing this instrument.
    pub fn bank(&self) -> &SoundFontBank {
        &self.bank
    }

    fn apply_channel_state(&mut self) {
        self.synth
            .set_master_volume(BASE_MASTER_VOLUME * self.master_gain);
        for ch in 0..16 {
            // On channel 9 (`PERCUSSION_CHANNEL`), `rustysynth` internally adds
            // 128 to `CC_BANK_SELECT_MSB`, so sending `(channel_bank[9], channel_program[9])`
            // selects bank 128 + bank, drum kit `program` when a percussion bank
            // exists, and gracefully falls back to the default melodic preset when
            // the SoundFont has no bank 128.
            self.synth.process_midi_message(
                ch as i32,
                0xB0,
                CC_BANK_SELECT_MSB as i32,
                self.channel_bank[ch] as i32,
            );
            self.synth
                .process_midi_message(ch as i32, 0xC0, self.channel_program[ch] as i32, 0);
            self.synth.process_midi_message(
                ch as i32,
                0xB0,
                CC_VOLUME as i32,
                self.channel_volume[ch] as i32,
            );
            self.synth.process_midi_message(
                ch as i32,
                0xB0,
                CC_SUSTAIN as i32,
                if self.sustain[ch] { 127 } else { 0 },
            );
        }
    }
}

impl Instrument for SoundFontInstrument {
    fn note_on(&mut self, channel: u8, key: u8, velocity: u8) {
        self.synth.note_on(
            (channel & 15) as i32,
            (key & 127) as i32,
            (velocity & 127) as i32,
        );
    }

    fn note_off(&mut self, channel: u8, key: u8) {
        self.synth
            .note_off((channel & 15) as i32, (key & 127) as i32);
    }

    fn all_notes_off(&mut self) {
        // Clear CC 64 hold pedal on every channel before releasing voices so
        // sustained notes cannot hang after transport stop/seek.
        for ch in 0..16 {
            self.sustain[ch] = false;
            self.synth
                .process_midi_message(ch as i32, 0xB0, CC_SUSTAIN as i32, 0);
        }
        self.synth.note_off_all(false);
    }

    fn set_sustain(&mut self, channel: u8, down: bool) {
        self.control_change(channel, CC_SUSTAIN, if down { 127 } else { 0 });
    }

    fn control_change(&mut self, channel: u8, controller: u8, value: u8) {
        let ch = (channel & 15) as usize;
        let cc = controller & 127;
        let val = value & 127;
        match cc {
            CC_BANK_SELECT_MSB => self.channel_bank[ch] = val,
            CC_VOLUME => self.channel_volume[ch] = val,
            CC_SUSTAIN => self.sustain[ch] = val >= 64,
            _ => {}
        }
        self.synth
            .process_midi_message(ch as i32, 0xB0, cc as i32, val as i32);
    }

    fn program_change(&mut self, channel: u8, bank: u8, program: u8) {
        self.select_preset(channel, bank, program);
    }

    fn process(&mut self, out: &mut [f32], frames: usize) {
        let total = frames.min(out.len() / 2);
        if !self.sample_rate_supported {
            out[..total * 2].fill(0.0);
            return;
        }
        let mut done = 0;
        while done < total {
            let chunk = (total - done).min(SCRATCH_FRAMES);
            let left = &mut self.left[..chunk];
            let right = &mut self.right[..chunk];
            self.synth.render(left, right);
            let dst = &mut out[done * 2..(done + chunk) * 2];
            for i in 0..chunk {
                let l = left[i];
                let r = right[i];
                dst[i * 2] = if l.is_finite() { l } else { 0.0 };
                dst[i * 2 + 1] = if r.is_finite() { r } else { 0.0 };
            }
            done += chunk;
        }
    }

    fn latency_samples(&self) -> u32 {
        0
    }

    fn set_sample_rate(&mut self, sample_rate: f32) {
        match validate_sample_rate(sample_rate) {
            Ok(sr) => {
                if self.sample_rate_supported && sr == self.sample_rate {
                    return;
                }
                if let Ok(synth) = build_synth(&self.bank.font, sr, self.master_gain) {
                    self.synth = synth;
                    self.sample_rate = sr;
                    self.sample_rate_supported = true;
                    self.apply_channel_state();
                } else {
                    self.sample_rate_supported = false;
                }
            }
            Err(_) => {
                // Never synthesize at a clamped rate (which plays out-of-tune
                // and time-warped); silence output until a supported rate is set.
                self.synth.note_off_all(true);
                self.sample_rate_supported = false;
            }
        }
    }

    fn name(&self) -> &str {
        self.bank.name()
    }
}

fn validate_sample_rate(sample_rate: f32) -> Result<i32> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        bail!("invalid SoundFont sample rate {sample_rate} Hz");
    }
    let rounded = sample_rate.round();
    if rounded < MIN_SAMPLE_RATE as f32 || rounded > MAX_SAMPLE_RATE as f32 {
        bail!(
            "unsupported SoundFont sample rate {rounded:.0} Hz (supported range: {MIN_SAMPLE_RATE}–{MAX_SAMPLE_RATE} Hz)"
        );
    }
    Ok(rounded as i32)
}

fn build_synth(font: &Arc<SoundFont>, sample_rate: i32, master_gain: f32) -> Result<Synthesizer> {
    let mut settings = SynthesizerSettings::new(sample_rate);
    settings.maximum_polyphony = MAX_POLYPHONY;
    settings.enable_reverb_and_chorus = true;
    let mut synth = Synthesizer::new(font, &settings)
        .map_err(|e| anyhow::anyhow!("could not initialize SoundFont synth: {e}"))?;
    synth.set_master_volume(BASE_MASTER_VOLUME * master_gain);
    Ok(synth)
}

/// Ordered list of Mujica's own and user-configured SoundFont directories.
fn dedicated_soundfont_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |p: PathBuf| {
        let key = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(key) {
            dirs.push(p);
        }
    };

    if let Some(extra) = std::env::var_os(EXTRA_DIRS_ENV) {
        for path in std::env::split_paths(&extra) {
            if !path.as_os_str().is_empty() {
                push(path);
            }
        }
    }

    push(mujica_platform::soundfonts_dir());

    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        push(parent.join("soundfonts"));
    }

    if let Ok(cwd) = std::env::current_dir() {
        push(cwd.join("assets").join("soundfonts"));
    }

    dirs
}

/// Ordered list of directories Mujica searches for `.sf2` SoundFonts.
pub fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |p: PathBuf| {
        let key = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(key) {
            dirs.push(p);
        }
    };

    for dir in dedicated_soundfont_dirs() {
        push(dir);
    }
    for dir in platform_soundfont_dirs() {
        push(dir);
    }

    dirs
}

fn platform_soundfont_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = std::env::var_os("HOME") {
            dirs.push(PathBuf::from(home).join("Library/Audio/Sounds/Banks"));
        }
        dirs.push(PathBuf::from("/Library/Audio/Sounds/Banks"));
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            let base = PathBuf::from(xdg);
            dirs.push(base.join("sounds/sf2"));
            dirs.push(base.join("soundfonts"));
        } else if let Some(home) = std::env::var_os("HOME") {
            let base = PathBuf::from(home).join(".local/share");
            dirs.push(base.join("sounds/sf2"));
            dirs.push(base.join("soundfonts"));
        }
        dirs.push(PathBuf::from("/usr/local/share/sounds/sf2"));
        dirs.push(PathBuf::from("/usr/local/share/soundfonts"));
        dirs.push(PathBuf::from("/usr/share/sounds/sf2"));
        dirs.push(PathBuf::from("/usr/share/soundfonts"));
    }
    #[cfg(windows)]
    {
        if let Some(common) = std::env::var_os("COMMONPROGRAMFILES").filter(|v| !v.is_empty()) {
            dirs.push(PathBuf::from(common).join("SoundFonts"));
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
            dirs.push(PathBuf::from(local).join("Programs\\Common\\SoundFonts"));
        }
        dirs.push(PathBuf::from(r"C:\SoundFonts"));
    }
    dirs
}

/// Walk all standard SoundFont directories and return discovered `.sf2` files.
pub fn scan_soundfonts() -> Vec<SoundFontEntry> {
    scan_dirs(&search_dirs())
}

/// Walk a single directory for `.sf2` files (up to [`MAX_SCAN_DEPTH`] deep).
pub fn scan_folder(dir: &Path) -> Vec<SoundFontEntry> {
    scan_dirs(&[dir.to_path_buf()])
}

/// Walk the given directories for `.sf2` files, deduplicated by canonical path.
pub fn scan_dirs(dirs: &[PathBuf]) -> Vec<SoundFontEntry> {
    let mut entries = Vec::new();
    let mut seen_files = HashSet::new();
    for dir in dirs {
        // Track visited directories per root so an overlapping ancestor root
        // hitting MAX_SCAN_DEPTH cannot prevent a deeper standard root from
        // walking its own full depth, while canonical path dedupe still guards
        // against symlink cycles and duplicate files across roots.
        let mut seen_dirs = HashSet::new();
        walk_dir(dir, 0, &mut seen_dirs, &mut seen_files, &mut entries);
    }
    entries.sort_by(|a, b| {
        a.name
            .to_ascii_lowercase()
            .cmp(&b.name.to_ascii_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    entries
}

fn walk_dir(
    dir: &Path,
    depth: usize,
    seen_dirs: &mut HashSet<PathBuf>,
    seen_files: &mut HashSet<PathBuf>,
    out: &mut Vec<SoundFontEntry>,
) {
    if depth > MAX_SCAN_DEPTH || !dir.is_dir() {
        return;
    }
    let dir_key = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    if !seen_dirs.insert(dir_key) {
        return;
    }
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read.flatten() {
        let path = entry.path();
        // Follow symlinks so linked `.sf2` files and sample folders are
        // discovered; `seen_dirs` / `seen_files` canonical keys prevent cycles
        // and duplicates.
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            walk_dir(&path, depth + 1, seen_dirs, seen_files, out);
        } else if meta.is_file() && is_soundfont_path(&path) {
            let abs = std::path::absolute(&path).unwrap_or(path);
            let file_key = std::fs::canonicalize(&abs).unwrap_or_else(|_| abs.clone());
            if seen_files.insert(file_key) {
                out.push(SoundFontEntry {
                    name: display_name_for_path(&abs),
                    size_bytes: meta.len(),
                    path: abs,
                });
            }
        }
    }
}

/// Pick the default sampled piano `.sf2` path, respecting [`DEFAULT_SOUNDFONT_ENV`].
///
/// Only auto-adopts piano-named banks or banks explicitly placed in Mujica's
/// dedicated directories (`MUJICA_SOUNDFONT_DIRS`, `soundfonts_dir()`, bundled
/// `soundfonts/`), in search-root priority order, so unrelated system banks
/// (such as drum kits or general MIDI soundbanks) are never silently adopted.
/// Returns `None` when the user opted out via `MUJICA_DEFAULT_SOUNDFONT=builtin`
/// (or `synth` / `none` / `off`), or when no qualifying SoundFont is installed.
pub fn default_soundfont_path(scanned: &[SoundFontEntry]) -> Option<PathBuf> {
    let env_override = std::env::var(DEFAULT_SOUNDFONT_ENV).ok();
    let dedicated = dedicated_soundfont_dirs();
    let platform = platform_soundfont_dirs();
    default_soundfont_path_in_roots(&dedicated, &platform, scanned, env_override.as_deref())
}

/// Target local path where Mujica caches [`DEFAULT_GM_SOUNDFONT`] (`A320U.sf2`).
pub fn default_gm_soundfont_target_path() -> PathBuf {
    mujica_platform::soundfonts_dir().join(DEFAULT_GM_SOUNDFONT.filename)
}

/// Whether Mujica may automatically download [`DEFAULT_GM_SOUNDFONT`] when no
/// local SoundFont is installed.
///
/// Disabled when `MUJICA_DEFAULT_SOUNDFONT` is set (whether to `"builtin"` or a
/// custom path) or when `MUJICA_AUTO_DOWNLOAD_SOUNDFONT` is `"0"` / `"false"` /
/// `"off"` / `"no"`.
pub fn auto_download_enabled() -> bool {
    if std::env::var_os(DEFAULT_SOUNDFONT_ENV).is_some() {
        return false;
    }
    if let Ok(raw) = std::env::var(AUTO_DOWNLOAD_ENV) {
        let v = raw.trim();
        if v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no")
        {
            return false;
        }
    }
    true
}

/// Download [`DEFAULT_GM_SOUNDFONT`] (`A320U.sf2`) into Mujica's local SoundFonts
/// directory, verifying its SHA-256 digest before installing atomically.
///
/// If the target file already exists and matches the expected SHA-256 digest,
/// returns immediately without making a network request.
pub fn download_default_soundfont<F>(cancel: Option<&AtomicBool>, on_progress: F) -> Result<PathBuf>
where
    F: FnMut(DownloadProgress),
{
    let dest = default_gm_soundfont_target_path();
    download_soundfont_verified(
        DEFAULT_GM_SOUNDFONT.url,
        &dest,
        DEFAULT_GM_SOUNDFONT.sha256,
        Some(DEFAULT_GM_SOUNDFONT.expected_bytes),
        cancel,
        on_progress,
    )?;
    Ok(dest)
}

/// Download a SoundFont from `url` to `dest`, streaming to a sibling temp file,
/// verifying `expected_sha256` (hex, case-insensitive), and atomically renaming
/// into place.
pub fn download_soundfont_verified<F>(
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    expected_bytes_hint: Option<u64>,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<()>
where
    F: FnMut(DownloadProgress),
{
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        bail!("SoundFont download cancelled");
    }

    if dest.is_file()
        && let Ok((actual_hash, file_len)) = file_sha256_hex(dest)
        && actual_hash.eq_ignore_ascii_case(expected_sha256)
    {
        on_progress(DownloadProgress {
            downloaded_bytes: file_len,
            total_bytes: Some(file_len),
        });
        return Ok(());
    }

    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("could not create SoundFont directory {}", parent.display()))?;

    // Avoid a short global or total-body timeout so slow links can finish
    // downloading the 9.25 MiB SoundFont; use per-phase timeouts and a
    // per-read stall timeout to catch dead connections instead.
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build();
    let agent = ureq::Agent::new_with_config(config);

    let response = agent
        .get(url)
        .call()
        .with_context(|| format!("failed to download SoundFont from {url}"))?;
    let total_bytes = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .or(expected_bytes_hint);
    let max_bytes = expected_bytes_hint
        .map(|n| n.saturating_add(1024 * 1024))
        .unwrap_or(64 * 1024 * 1024);

    let (part_path, mut part_file) = create_download_part_beside(dest)?;
    struct TempPartGuard(Option<PathBuf>);
    impl Drop for TempPartGuard {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = std::fs::remove_file(path);
            }
        }
    }
    let mut guard = TempPartGuard(Some(part_path.clone()));

    let mut reader = response.into_body().into_reader();
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 32 * 1024];
    let mut downloaded = 0u64;
    let mut last_reported = 0u64;

    on_progress(DownloadProgress {
        downloaded_bytes: 0,
        total_bytes,
    });

    loop {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            bail!("SoundFont download cancelled");
        }
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("error reading SoundFont stream from {url}"))?;
        if n == 0 {
            break;
        }
        downloaded = downloaded.saturating_add(n as u64);
        if downloaded > max_bytes {
            bail!("SoundFont download exceeded safety limit ({downloaded} > {max_bytes} bytes)");
        }
        hasher.update(&buf[..n]);
        part_file
            .write_all(&buf[..n])
            .with_context(|| format!("could not write {}", part_path.display()))?;
        if downloaded.saturating_sub(last_reported) >= 64 * 1024 {
            last_reported = downloaded;
            on_progress(DownloadProgress {
                downloaded_bytes: downloaded,
                total_bytes,
            });
        }
    }

    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        bail!("SoundFont download cancelled");
    }

    let actual_hash = format_hex_lower(&hasher.finalize());
    if !actual_hash.eq_ignore_ascii_case(expected_sha256) {
        bail!(
            "SoundFont SHA-256 mismatch for {}: expected {}, got {}",
            dest.display(),
            expected_sha256,
            actual_hash
        );
    }

    part_file
        .sync_all()
        .with_context(|| format!("could not flush {}", part_path.display()))?;
    drop(part_file);

    std::fs::rename(&part_path, dest)
        .with_context(|| format!("could not install SoundFont to {}", dest.display()))?;
    guard.0 = None;

    on_progress(DownloadProgress {
        downloaded_bytes: downloaded,
        total_bytes: Some(downloaded),
    });
    Ok(())
}

fn create_download_part_beside(dest: &Path) -> Result<(PathBuf, File)> {
    static NEXT_PART: AtomicU64 = AtomicU64::new(0);
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("soundfont.sf2");
    let pid = std::process::id();
    for _ in 0..64 {
        let nonce = NEXT_PART.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}.download-{pid}-{nonce}.part"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("could not create {}", candidate.display()));
            }
        }
    }
    bail!(
        "could not allocate temporary download file beside {}",
        dest.display()
    )
}

fn file_sha256_hex(path: &Path) -> Result<(String, u64)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        hasher.update(&buf[..n]);
    }
    Ok((format_hex_lower(&hasher.finalize()), total))
}

fn format_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn is_default_gm_filename(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case(DEFAULT_GM_SOUNDFONT.filename))
}

fn is_piano_hint_name(name: &str) -> bool {
    const PIANO_HINTS: &[&str] = &[
        "piano",
        "grand",
        "upright",
        "salamander",
        "steinway",
        "yamaha",
        "kawai",
        "bosendorfer",
    ];
    let lower = name.to_ascii_lowercase();
    PIANO_HINTS.iter().any(|hint| lower.contains(hint))
}

fn entry_in_root(entry_path: &Path, root: &Path) -> bool {
    let root_abs = std::path::absolute(root).unwrap_or_else(|_| root.to_path_buf());
    if entry_path.starts_with(&root_abs) || entry_path.starts_with(root) {
        return true;
    }
    if let (Ok(root_canon), Some(parent)) = (std::fs::canonicalize(root), entry_path.parent())
        && let Ok(parent_canon) = std::fs::canonicalize(parent)
        && parent_canon.starts_with(&root_canon)
    {
        return true;
    }
    false
}

fn default_soundfont_path_in_roots(
    dedicated_roots: &[PathBuf],
    platform_roots: &[PathBuf],
    scanned: &[SoundFontEntry],
    env_override: Option<&str>,
) -> Option<PathBuf> {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("builtin")
            || trimmed.eq_ignore_ascii_case("synth")
            || trimmed.eq_ignore_ascii_case("none")
            || trimmed.eq_ignore_ascii_case("off")
        {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }

    // 1. Default General MIDI bank (`A320U.sf2`) in Mujica's dedicated dirs.
    for root in dedicated_roots {
        if let Some(entry) = scanned
            .iter()
            .find(|e| entry_in_root(&e.path, root) && is_default_gm_filename(&e.path))
        {
            return Some(entry.path.clone());
        }
    }

    // 2. Piano-named bank in Mujica's dedicated dirs (in priority order).
    for root in dedicated_roots {
        if let Some(entry) = scanned
            .iter()
            .find(|e| entry_in_root(&e.path, root) && is_piano_hint_name(&e.name))
        {
            return Some(entry.path.clone());
        }
    }

    // 3. Any bank explicitly placed in Mujica's dedicated dirs (in priority order).
    for root in dedicated_roots {
        if let Some(entry) = scanned.iter().find(|e| entry_in_root(&e.path, root)) {
            return Some(entry.path.clone());
        }
    }

    // 4. Default GM bank in OS shared/system SoundFont dirs, then piano-named
    //    banks there.
    for root in platform_roots {
        if let Some(entry) = scanned
            .iter()
            .find(|e| entry_in_root(&e.path, root) && is_default_gm_filename(&e.path))
        {
            return Some(entry.path.clone());
        }
    }
    for root in platform_roots {
        if let Some(entry) = scanned
            .iter()
            .find(|e| entry_in_root(&e.path, root) && is_piano_hint_name(&e.name))
        {
            return Some(entry.path.clone());
        }
    }

    // 5. Default GM bank from any other scanned location, then piano-named
    //    banks (never adopt an arbitrary non-piano bank such as a drum kit).
    if let Some(entry) = scanned.iter().find(|e| is_default_gm_filename(&e.path)) {
        return Some(entry.path.clone());
    }
    scanned
        .iter()
        .find(|e| is_piano_hint_name(&e.name))
        .map(|e| e.path.clone())
}

fn display_name_for_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| path.display().to_string())
}

/// Construct a minimal spec-compliant SoundFont 2.01 file in memory containing
/// a looped 440 Hz sine wave (root key 69 / A4) under Bank 0 Program 0.
///
/// Used by unit tests, integration tests, and `--self-check` so CI verifies
/// real `rustysynth` loading, sustain pedal handling, and offline WAV export
/// without committing multi-megabyte binary SoundFonts to Git.
#[doc(hidden)]
pub fn synthetic_test_sf2() -> Vec<u8> {
    synthetic_sf2_with_presets("Mujica Test Piano", &[(0, 0, "Test Piano")])
}

/// Construct a multi-preset SoundFont 2.01 file in memory with melodic GM
/// presets (`0:0 Test Piano`, `0:40 Test Violin`) and percussion presets
/// (`128:0 Test Standard Kit`, `128:32 Test Jazz Kit`).
#[doc(hidden)]
pub fn synthetic_gm_test_sf2() -> Vec<u8> {
    synthetic_sf2_with_presets(
        "Mujica Test GM",
        &[
            (0, 0, "Test Piano"),
            (0, 40, "Test Violin"),
            (128, 0, "Test Standard Kit"),
            (128, 32, "Test Jazz Kit"),
        ],
    )
}

fn synthetic_sf2_with_presets(bank_name: &str, preset_specs: &[(u16, u16, &str)]) -> Vec<u8> {
    fn push_chunk(dst: &mut Vec<u8>, id: &[u8; 4], payload: &[u8]) {
        dst.extend_from_slice(id);
        dst.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        dst.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            dst.push(0);
        }
    }

    fn push_list(dst: &mut Vec<u8>, form: &[u8; 4], body: &[u8]) {
        let mut payload = Vec::with_capacity(4 + body.len());
        payload.extend_from_slice(form);
        payload.extend_from_slice(body);
        push_chunk(dst, b"LIST", &payload);
    }

    fn fixed20(s: &str) -> [u8; 20] {
        let mut out = [0u8; 20];
        let bytes = s.as_bytes();
        let n = bytes.len().min(19);
        out[..n].copy_from_slice(&bytes[..n]);
        out
    }

    fn push_gen(dst: &mut Vec<u8>, oper: u16, amount: i16) {
        dst.extend_from_slice(&oper.to_le_bytes());
        dst.extend_from_slice(&amount.to_le_bytes());
    }

    // 1. INFO list
    let mut info = Vec::new();
    push_chunk(&mut info, b"ifil", &[2, 0, 1, 0]); // SF2 version 2.01
    push_chunk(&mut info, b"isng", b"EMU8000\0");
    let mut inam = bank_name.as_bytes().to_vec();
    inam.push(0);
    if inam.len() % 2 == 1 {
        inam.push(0);
    }
    push_chunk(&mut info, b"INAM", &inam);

    // 2. sdta list: 109-sample single cycle (~440.37 Hz at 48 kHz) repeated for
    // clean interpolation plus 46 trailing zero samples per SF2 spec.
    const SAMPLE_RATE: u32 = 48_000;
    const CYCLE: usize = 109;
    const LOOP_START: u32 = 8;
    const LOOP_END: u32 = (8 + CYCLE) as u32;
    const DATA_END: u32 = (16 + CYCLE * 2) as u32;
    const TOTAL_SAMPLES: usize = DATA_END as usize + 46;

    let mut smpl = Vec::with_capacity(TOTAL_SAMPLES * 2);
    for i in 0..TOTAL_SAMPLES {
        let s = if (i as u32) < DATA_END {
            let phase = (i as f64 / CYCLE as f64) * std::f64::consts::TAU;
            (phase.sin() * 24_000.0).round() as i16
        } else {
            0i16
        };
        smpl.extend_from_slice(&s.to_le_bytes());
    }
    let mut sdta = Vec::new();
    push_chunk(&mut sdta, b"smpl", &smpl);

    // 3. pdta list
    let mut pdta = Vec::new();

    // phdr: N presets + terminal EOP (38 bytes each)
    let count = preset_specs.len() as u16;
    let mut phdr = Vec::with_capacity(38 * (preset_specs.len() + 1));
    for (idx, &(bank, program, name)) in preset_specs.iter().enumerate() {
        phdr.extend_from_slice(&fixed20(name));
        phdr.extend_from_slice(&program.to_le_bytes());
        phdr.extend_from_slice(&bank.to_le_bytes());
        phdr.extend_from_slice(&(idx as u16).to_le_bytes()); // preset_bag_ndx
        phdr.extend_from_slice(&0u32.to_le_bytes()); // library
        phdr.extend_from_slice(&0u32.to_le_bytes()); // genre
        phdr.extend_from_slice(&0u32.to_le_bytes()); // morphology
    }
    // Terminal EOP
    phdr.extend_from_slice(&fixed20("EOP"));
    phdr.extend_from_slice(&0u16.to_le_bytes());
    phdr.extend_from_slice(&0u16.to_le_bytes());
    phdr.extend_from_slice(&count.to_le_bytes()); // preset_bag_ndx
    phdr.extend_from_slice(&0u32.to_le_bytes());
    phdr.extend_from_slice(&0u32.to_le_bytes());
    phdr.extend_from_slice(&0u32.to_le_bytes());
    push_chunk(&mut pdta, b"phdr", &phdr);

    // pbag: N zones + terminal (4 bytes each)
    let mut pbag = Vec::with_capacity(4 * (preset_specs.len() + 1));
    for idx in 0..=preset_specs.len() {
        pbag.extend_from_slice(&(idx as u16).to_le_bytes()); // gen_ndx
        pbag.extend_from_slice(&0u16.to_le_bytes()); // mod_ndx
    }
    push_chunk(&mut pdta, b"pbag", &pbag);

    // pmod: terminal only (10 zero bytes)
    push_chunk(&mut pdta, b"pmod", &[0u8; 10]);

    // pgen: N instrument-0 generators + terminal (4 bytes each)
    let mut pgen = Vec::with_capacity(4 * (preset_specs.len() + 1));
    for _ in 0..preset_specs.len() {
        push_gen(&mut pgen, 41, 0); // oper 41 = instrument 0
    }
    push_gen(&mut pgen, 0, 0); // terminal
    push_chunk(&mut pdta, b"pgen", &pgen);

    // inst: 1 instrument + terminal EOI (22 bytes each)
    let mut inst = Vec::with_capacity(44);
    inst.extend_from_slice(&fixed20("Test Piano Inst"));
    inst.extend_from_slice(&0u16.to_le_bytes()); // inst_bag_ndx = 0
    inst.extend_from_slice(&fixed20("EOI"));
    inst.extend_from_slice(&1u16.to_le_bytes()); // terminal inst_bag_ndx = 1
    push_chunk(&mut pdta, b"inst", &inst);

    // ibag: 1 zone + terminal (4 bytes each)
    let mut ibag = Vec::with_capacity(8);
    ibag.extend_from_slice(&0u16.to_le_bytes()); // gen_ndx = 0
    ibag.extend_from_slice(&0u16.to_le_bytes()); // mod_ndx = 0
    ibag.extend_from_slice(&3u16.to_le_bytes()); // terminal gen_ndx = 3
    ibag.extend_from_slice(&0u16.to_le_bytes());
    push_chunk(&mut pdta, b"ibag", &ibag);

    // imod: terminal only (10 zero bytes)
    push_chunk(&mut pdta, b"imod", &[0u8; 10]);

    // igen: releaseVolEnv (~60ms = -4800 timecents), sampleModes = 1 (loop),
    // sampleID = 0, plus terminal (4 bytes each)
    let mut igen = Vec::with_capacity(16);
    push_gen(&mut igen, 38, -4800); // oper 38 = releaseVolEnv (~62 ms)
    push_gen(&mut igen, 54, 1); // oper 54 = sampleModes (1 = loop continuously)
    push_gen(&mut igen, 53, 0); // oper 53 = sampleID = 0 (must be last in zone)
    push_gen(&mut igen, 0, 0); // terminal
    push_chunk(&mut pdta, b"igen", &igen);

    // shdr: 1 sample + terminal EOS (46 bytes each)
    let mut shdr = Vec::with_capacity(92);
    shdr.extend_from_slice(&fixed20("SineA4"));
    shdr.extend_from_slice(&0u32.to_le_bytes()); // start
    shdr.extend_from_slice(&DATA_END.to_le_bytes()); // end
    shdr.extend_from_slice(&LOOP_START.to_le_bytes()); // start_loop
    shdr.extend_from_slice(&LOOP_END.to_le_bytes()); // end_loop
    shdr.extend_from_slice(&SAMPLE_RATE.to_le_bytes()); // sample_rate
    shdr.push(69); // original_pitch = A4
    shdr.push(0); // pitch_correction
    shdr.extend_from_slice(&0u16.to_le_bytes()); // sample_link
    shdr.extend_from_slice(&1u16.to_le_bytes()); // sample_type = monoSample
    // Terminal EOS
    shdr.extend_from_slice(&fixed20("EOS"));
    shdr.extend_from_slice(&[0u8; 26]);
    push_chunk(&mut pdta, b"shdr", &shdr);

    // Assemble RIFF sfbk
    let mut body = Vec::new();
    body.extend_from_slice(b"sfbk");
    push_list(&mut body, b"INFO", &info);
    push_list(&mut body, b"sdta", &sdta);
    push_list(&mut body, b"pdta", &pdta);

    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::{RenderOptions, render_with_instrument};
    use mujica_core::song::{TimedControl, TimedNote, Timeline};

    fn test_bank() -> SoundFontBank {
        SoundFontBank::from_bytes("Test Piano", &synthetic_test_sf2())
            .expect("synthetic SF2 should parse")
    }

    fn rms(buf: &[f32]) -> f32 {
        if buf.is_empty() {
            return 0.0;
        }
        let sum: f32 = buf.iter().map(|s| s * s).sum();
        (sum / buf.len() as f32).sqrt()
    }

    #[test]
    fn parses_synthetic_sf2_and_renders_audio() {
        let bank = test_bank();
        assert_eq!(bank.name(), "Test Piano");
        assert_eq!(bank.bank_name(), "Mujica Test Piano");
        assert_eq!(bank.default_preset().bank, 0);
        assert_eq!(bank.default_preset().program, 0);
        assert_eq!(bank.presets().len(), 1);

        let mut inst = bank.instantiate(48_000).unwrap();
        inst.note_on(0, 60, 100);
        let mut buf = vec![0.0f32; 4800 * 2];
        inst.process(&mut buf, 4800);
        assert!(rms(&buf) > 1e-3, "expected audible SoundFont output");
        assert!(buf.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn sustain_pedal_holds_released_note_until_pedal_up() {
        let mut inst = test_bank().instantiate(48_000).unwrap();
        let mut buf = vec![0.0f32; 4800 * 2];

        inst.set_sustain(0, true);
        inst.note_on(0, 64, 100);
        inst.process(&mut buf, 1200);
        inst.note_off(0, 64);

        // Wait 400 ms (well beyond the 62 ms release time) with pedal held.
        for _ in 0..4 {
            inst.process(&mut buf, 4800);
        }
        assert!(
            rms(&buf) > 1e-3,
            "note should keep sustaining while CC 64 is held"
        );

        // Lift pedal and wait for release + reverb tail to fade.
        inst.set_sustain(0, false);
        let mut quiet = vec![0.0f32; 4800 * 2];
        for _ in 0..15 {
            inst.process(&mut quiet, 4800);
        }
        assert!(
            rms(&quiet) < 1e-3,
            "note should decay after CC 64 pedal lifts (rms={})",
            rms(&quiet)
        );
    }

    #[test]
    fn all_notes_off_releases_sustained_voices() {
        let mut inst = test_bank().instantiate(48_000).unwrap();
        let mut buf = vec![0.0f32; 4800 * 2];

        inst.set_sustain(0, true);
        inst.note_on(0, 60, 100);
        inst.process(&mut buf, 1200);
        inst.note_off(0, 60);
        inst.all_notes_off();

        for _ in 0..15 {
            inst.process(&mut buf, 4800);
        }
        assert!(
            rms(&buf) < 1e-3,
            "all_notes_off must clear sustain and release voices (rms={})",
            rms(&buf)
        );
    }

    #[test]
    fn sample_rate_change_preserves_state_and_renders() {
        let mut inst = test_bank().instantiate(48_000).unwrap();
        inst.control_change(0, CC_VOLUME, 120);
        inst.set_sample_rate(44_100.0);
        inst.note_on(0, 69, 100);
        let mut buf = vec![0.0f32; 4410 * 2];
        inst.process(&mut buf, 4410);
        assert!(rms(&buf) > 1e-3);
    }

    #[test]
    fn invalid_sf2_bytes_return_error() {
        let err = SoundFontBank::from_bytes("broken", b"not a riff file").unwrap_err();
        assert!(err.to_string().contains("invalid SoundFont"));
    }

    #[test]
    fn offline_wav_render_with_soundfont_and_sustain() {
        let mut inst = test_bank().instantiate(48_000).unwrap();
        let timeline = Timeline {
            notes: vec![TimedNote {
                key: 60,
                velocity: 100,
                start: 0.0,
                end: 0.1,
                track: 0,
                track_id: 1,
                channel: 0,
                hand: None,
                voice: 0,
            }],
            controls: vec![
                TimedControl {
                    time: 0.0,
                    controller: CC_SUSTAIN,
                    value: 127,
                    track: 0,
                    track_id: 1,
                    channel: 0,
                },
                TimedControl {
                    time: 0.5,
                    controller: CC_SUSTAIN,
                    value: 0,
                    track: 0,
                    track_id: 1,
                    channel: 0,
                },
            ],
            duration: 0.6,
        };
        let path =
            std::env::temp_dir().join(format!("mujica-sf2-render-test-{}.wav", std::process::id()));
        let stats = render_with_instrument(
            &timeline,
            &mut inst,
            &path,
            &RenderOptions {
                sample_rate: 48_000,
                tail_secs: 0.4,
                gain: 1.0,
            },
        )
        .unwrap();
        assert!(stats.peak > 0.01);
        assert!(stats.frames >= 48_000);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn scan_and_default_selection_prefers_piano_names() {
        let root = std::env::temp_dir().join(format!("mujica-sf2-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let sub = root.join("pianos");
        std::fs::create_dir_all(&sub).unwrap();
        let bytes = synthetic_test_sf2();
        let strings_sf2 = root.join("AcousticStrings.sf2");
        let piano_sf2 = sub.join("UprightPianoKW.SF2");
        let ignored = root.join("readme.txt");
        std::fs::write(&strings_sf2, &bytes).unwrap();
        std::fs::write(&piano_sf2, &bytes).unwrap();
        std::fs::write(&ignored, b"hello").unwrap();

        let scanned = scan_folder(&root);
        assert_eq!(scanned.len(), 2);
        assert_eq!(scanned[0].name, "AcousticStrings");
        assert_eq!(scanned[1].name, "UprightPianoKW");

        let chosen =
            default_soundfont_path_in_roots(&[], std::slice::from_ref(&root), &scanned, None)
                .unwrap();
        assert_eq!(chosen, piano_sf2);
        assert!(
            default_soundfont_path_in_roots(
                &[],
                std::slice::from_ref(&root),
                &scanned,
                Some("builtin"),
            )
            .is_none()
        );
        assert_eq!(
            default_soundfont_path_in_roots(
                &[],
                std::slice::from_ref(&root),
                &scanned,
                Some("/custom/grand.sf2"),
            ),
            Some(PathBuf::from("/custom/grand.sf2"))
        );

        let loaded = SoundFontBank::load(&piano_sf2).unwrap();
        assert_eq!(loaded.name(), "UprightPianoKW");
        assert_eq!(loaded.path(), Some(piano_sf2.as_path()));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn default_selection_respects_root_priority_and_skips_non_piano_system_banks() {
        let root = std::env::temp_dir().join(format!("mujica-sf2-prio-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dedicated = root.join("mujica-soundfonts");
        let system = root.join("system-sf2");
        std::fs::create_dir_all(&dedicated).unwrap();
        std::fs::create_dir_all(&system).unwrap();
        let bytes = synthetic_test_sf2();

        // System-only non-piano banks (e.g. drum kits / FluidR3_GM) must never
        // be silently adopted as Mujica Piano.
        let drum_sf2 = system.join("808Kit.sf2");
        let gm_sf2 = system.join("FluidR3_GM.sf2");
        std::fs::write(&drum_sf2, &bytes).unwrap();
        std::fs::write(&gm_sf2, &bytes).unwrap();
        let sys_only = scan_dirs(&[dedicated.clone(), system.clone()]);
        assert_eq!(
            default_soundfont_path_in_roots(
                std::slice::from_ref(&dedicated),
                std::slice::from_ref(&system),
                &sys_only,
                None,
            ),
            None
        );

        // A piano in Mujica's dedicated folder must beat an alphabetically
        // earlier piano in a system folder.
        let sys_piano = system.join("AcousticPiano.sf2");
        let user_piano = dedicated.join("UprightPianoKW.sf2");
        std::fs::write(&sys_piano, &bytes).unwrap();
        std::fs::write(&user_piano, &bytes).unwrap();
        let both = scan_dirs(&[dedicated.clone(), system.clone()]);
        assert_eq!(
            default_soundfont_path_in_roots(
                std::slice::from_ref(&dedicated),
                std::slice::from_ref(&system),
                &both,
                None,
            ),
            Some(user_piano)
        );

        // Removing the dedicated piano falls back to the system piano (not 808Kit).
        std::fs::remove_file(dedicated.join("UprightPianoKW.sf2")).unwrap();
        let sys_with_piano = scan_dirs(&[dedicated.clone(), system.clone()]);
        assert_eq!(
            default_soundfont_path_in_roots(
                std::slice::from_ref(&dedicated),
                std::slice::from_ref(&system),
                &sys_with_piano,
                None,
            ),
            Some(sys_piano)
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_dirs_overlapping_roots_preserve_per_root_depth_limit() {
        let root = std::env::temp_dir().join(format!("mujica-sf2-overlap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let sub_root = root.join("a").join("b");
        let deep = sub_root.join("c").join("d");
        std::fs::create_dir_all(&deep).unwrap();
        let deep_sf2 = deep.join("DeepPiano.sf2");
        std::fs::write(&deep_sf2, synthetic_test_sf2()).unwrap();

        // Depth from `root` to `deep` is 4 (> MAX_SCAN_DEPTH=3), while depth
        // from `sub_root` to `deep` is 2 (<= MAX_SCAN_DEPTH). Scanning `root`
        // first must not block `sub_root` from reaching `deep_sf2`.
        let entries = scan_dirs(&[root.clone(), sub_root]);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].path, deep_sf2);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn scan_dirs_follows_symlinked_files_and_dirs_without_cycling() {
        use std::os::unix::fs::symlink;

        let root = std::env::temp_dir().join(format!("mujica-sf2-symlink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let real_dir = root.join("real");
        let linked_dir_target = root.join("linked-target");
        let scan_root = root.join("scan");
        std::fs::create_dir_all(&real_dir).unwrap();
        std::fs::create_dir_all(&linked_dir_target).unwrap();
        std::fs::create_dir_all(&scan_root).unwrap();

        let bytes = synthetic_test_sf2();
        let real_sf2 = real_dir.join("LinkedGrand.sf2");
        let target_sf2 = linked_dir_target.join("DirUpright.sf2");
        std::fs::write(&real_sf2, &bytes).unwrap();
        std::fs::write(&target_sf2, &bytes).unwrap();

        symlink(&real_sf2, scan_root.join("LinkedGrand.sf2")).unwrap();
        symlink(&linked_dir_target, scan_root.join("more")).unwrap();
        // Self-cycle back to scan_root must terminate cleanly.
        symlink(&scan_root, linked_dir_target.join("loop")).unwrap();

        let entries = scan_folder(&scan_root);
        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["DirUpright", "LinkedGrand"]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_unsupported_sample_rates_and_silences_out_of_range_reroute() {
        let bank = test_bank();
        assert!(!is_supported_sample_rate(8_000));
        assert!(is_supported_sample_rate(16_000));
        assert!(is_supported_sample_rate(48_000));
        assert!(is_supported_sample_rate(192_000));
        assert!(!is_supported_sample_rate(384_000));

        assert!(bank.instantiate(8_000).is_err());
        assert!(bank.instantiate(384_000).is_err());

        let mut inst = bank.instantiate(48_000).unwrap();
        inst.set_sample_rate(384_000.0);
        inst.note_on(0, 60, 100);
        let mut buf = vec![1.0f32; 4800 * 2];
        inst.process(&mut buf, 4800);
        assert_eq!(
            rms(&buf),
            0.0,
            "out-of-range sample rate must silence rather than play pitch-shifted audio"
        );

        // Restoring a supported sample rate resumes normal synthesis.
        inst.set_sample_rate(48_000.0);
        inst.note_on(0, 60, 100);
        inst.process(&mut buf, 4800);
        assert!(rms(&buf) > 1e-3);
    }

    #[test]
    fn search_dirs_includes_platform_soundfont_roots() {
        let dirs = search_dirs();
        assert!(dirs.contains(&mujica_platform::soundfonts_dir()));
        #[cfg(target_os = "macos")]
        assert!(dirs.contains(&PathBuf::from("/Library/Audio/Sounds/Banks")));
        #[cfg(all(unix, not(target_os = "macos")))]
        assert!(dirs.contains(&PathBuf::from("/usr/share/sounds/sf2")));
        #[cfg(windows)]
        assert!(dirs.contains(&PathBuf::from(r"C:\SoundFonts")));
    }

    #[test]
    fn gm_bank_resolves_melodic_and_drum_presets_and_survives_sample_rate_change() {
        let bank = SoundFontBank::from_bytes("Test GM", &synthetic_gm_test_sf2()).unwrap();
        assert!(bank.has_percussion_bank());
        assert_eq!(bank.presets().len(), 4);
        assert_eq!(bank.preset_name(0, 0, 0), Some("Test Piano"));
        assert_eq!(bank.preset_name(0, 0, 40), Some("Test Violin"));
        assert_eq!(
            bank.preset_name(DRUM_CHANNEL, 0, 0),
            Some("Test Standard Kit")
        );
        assert_eq!(bank.preset_name(DRUM_CHANNEL, 0, 32), Some("Test Jazz Kit"));
        // Missing kit on drum channel falls back to bank 128 program 0.
        assert_eq!(
            bank.preset_name(DRUM_CHANNEL, 0, 99),
            Some("Test Standard Kit")
        );

        let mut inst = bank.instantiate(48_000).unwrap();
        inst.program_change(1, 0, 40);
        inst.program_change(DRUM_CHANNEL, 0, 32);
        assert_eq!(inst.channel_program[1], 40);
        assert_eq!(inst.channel_program[DRUM_CHANNEL as usize], 32);

        inst.set_sample_rate(44_100.0);
        assert_eq!(inst.channel_program[1], 40);
        assert_eq!(inst.channel_program[DRUM_CHANNEL as usize], 32);

        inst.note_on(1, 69, 100);
        inst.note_on(DRUM_CHANNEL, 36, 100);
        let mut buf = vec![0.0f32; 4410 * 2];
        inst.process(&mut buf, 4410);
        assert!(rms(&buf) > 1e-3);
    }

    #[test]
    fn default_selection_prefers_a320u_over_other_dedicated_banks() {
        let root = std::env::temp_dir().join(format!("mujica-sf2-a320u-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dedicated = root.join("soundfonts");
        std::fs::create_dir_all(&dedicated).unwrap();
        let bytes = synthetic_test_sf2();
        let piano = dedicated.join("AcousticPiano.sf2");
        let a320u = dedicated.join("A320U.sf2");
        std::fs::write(&piano, &bytes).unwrap();
        std::fs::write(&a320u, &bytes).unwrap();

        let scanned = scan_dirs(std::slice::from_ref(&dedicated));
        let chosen =
            default_soundfont_path_in_roots(std::slice::from_ref(&dedicated), &[], &scanned, None);
        assert_eq!(chosen, Some(a320u));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn download_soundfont_verified_succeeds_caches_rejects_bad_hash_and_cancels() {
        use std::net::TcpListener;

        let payload = synthetic_gm_test_sf2();
        let expected_hash = format_hex_lower(&Sha256::digest(&payload));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_payload = payload.clone();
        let server = std::thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req_buf = [0u8; 1024];
                let _ = stream.read(&mut req_buf);
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    server_payload.len()
                );
                let _ = stream.write_all(header.as_bytes());
                let _ = stream.write_all(&server_payload);
            }
        });

        let root = std::env::temp_dir().join(format!("mujica-sf2-dl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dest = root.join("A320U.sf2");
        let url = format!("http://{addr}/A320U.sf2");

        // 1. Pre-cancelled download fails without creating the file.
        let cancelled = AtomicBool::new(true);
        assert!(
            download_soundfont_verified(
                &url,
                &dest,
                &expected_hash,
                Some(payload.len() as u64),
                Some(&cancelled),
                |_| {},
            )
            .is_err()
        );
        assert!(!dest.exists());

        // 2. Bad SHA-256 fails and cleans up its temp `.part` file.
        let err = download_soundfont_verified(
            &url,
            &dest,
            "0000000000000000000000000000000000000000000000000000000000000000",
            Some(payload.len() as u64),
            None,
            |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");
        assert!(!dest.exists());
        let leftovers: Vec<_> = std::fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(leftovers.is_empty(), "temp .part file should be cleaned up");

        // 3. Valid SHA-256 succeeds and installs a parseable SF2.
        let mut last = DownloadProgress {
            downloaded_bytes: 0,
            total_bytes: None,
        };
        download_soundfont_verified(
            &url,
            &dest,
            &expected_hash,
            Some(payload.len() as u64),
            None,
            |p| last = p,
        )
        .unwrap();
        assert_eq!(last.downloaded_bytes, payload.len() as u64);
        assert_eq!(last.total_bytes, Some(payload.len() as u64));
        let loaded = SoundFontBank::load(&dest).unwrap();
        assert_eq!(loaded.presets().len(), 4);

        // 4. Subsequent call hits the verified local cache (no 3rd request needed).
        download_soundfont_verified(
            "http://127.0.0.1:1/unreachable",
            &dest,
            &expected_hash,
            Some(payload.len() as u64),
            None,
            |_| {},
        )
        .unwrap();

        server.join().unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn is_gm_bank_distinguishes_solo_piano_from_full_gm_bank() {
        let solo = test_bank();
        assert!(!solo.has_percussion_bank());
        assert!(!solo.is_gm_bank());
        // A solo piano bank must not report its piano preset for MIDI channel 10.
        assert_eq!(solo.preset_name(DRUM_CHANNEL, 0, 0), None);
        assert_eq!(solo.preset_name(0, 0, 40), None);

        let partial_gm = SoundFontBank::from_bytes("Partial GM", &synthetic_gm_test_sf2()).unwrap();
        assert!(partial_gm.has_percussion_bank());
        assert!(
            !partial_gm.is_gm_bank(),
            "a 4-preset bank should not be mistaken for a full GM bank"
        );

        let mut specs: Vec<(u16, u16, &str)> = (0..128).map(|p| (0, p, "GM Voice")).collect();
        specs.push((128, 0, "Standard Kit"));
        let full_bytes = synthetic_sf2_with_presets("Full GM", &specs);
        let full_gm = SoundFontBank::from_bytes("Full GM", &full_bytes).unwrap();
        assert!(full_gm.is_gm_bank());
    }
}
