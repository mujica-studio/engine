//! Pure-data visual rendering & video export presets persisted with a project.
//!
//! Kept free of GPU/windowing dependencies so `.mujica` project files can store
//! the creator's preferred SeeMusic-style stage look (`16:9` / `9:16`, theme,
//! color mode, glow, particles, bloom, frame rate) cleanly across platforms.

use serde::{Deserialize, Serialize};

/// Output aspect ratio preset for stage rendering and offline MP4 export.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AspectPreset {
    /// Standard horizontal 16:9 widescreen (YouTube, Bilibili, desktop).
    #[default]
    Landscape16x9,
    /// Vertical 9:16 short-form canvas (Shorts, Reels, TikTok, Xiaohongshu).
    Portrait9x16,
}

impl AspectPreset {
    pub const ALL: [Self; 2] = [Self::Landscape16x9, Self::Portrait9x16];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Landscape16x9 => "16:9",
            Self::Portrait9x16 => "9:16",
        }
    }
}

/// Output resolution tier; paired with [`AspectPreset`] to derive `(width, height)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoResolution {
    Hd720,
    #[default]
    Fhd1080,
    Uhd4k,
}

impl VideoResolution {
    pub const ALL: [Self; 3] = [Self::Hd720, Self::Fhd1080, Self::Uhd4k];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Hd720 => "720p",
            Self::Fhd1080 => "1080p",
            Self::Uhd4k => "4K",
        }
    }

    /// Pixel `(width, height)` for the given [`AspectPreset`] (both always even
    /// for H.264 `yuv420p` compatibility).
    pub const fn dimensions(self, aspect: AspectPreset) -> (u32, u32) {
        let (long, short) = match self {
            Self::Hd720 => (1280, 720),
            Self::Fhd1080 => (1920, 1080),
            Self::Uhd4k => (3840, 2160),
        };
        match aspect {
            AspectPreset::Landscape16x9 => (long, short),
            AspectPreset::Portrait9x16 => (short, long),
        }
    }
}

/// Stage lighting and palette preset for `mujica-visual`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualTheme {
    /// Deep obsidian stage with warm champagne gold (RH) and electric cobalt (LH).
    #[default]
    Obsidian,
    /// Midnight concert hall with luminous cyan and warm amber highlights.
    Concert,
    /// Warm crimson-bronze stage with fiery ember sparks and coral accents.
    Ember,
    /// Deep nocturnal violet-teal stage with aurora mint and amethyst glow.
    Aurora,
}

impl VisualTheme {
    pub const ALL: [Self; 4] = [Self::Obsidian, Self::Concert, Self::Ember, Self::Aurora];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Obsidian => "Obsidian",
            Self::Concert => "Concert",
            Self::Ember => "Ember",
            Self::Aurora => "Aurora",
        }
    }
}

/// How falling notes, key glow and emitted particles choose their accent color.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisualColorMode {
    /// Color by Left / Right hand assignment (Phase 4C).
    #[default]
    ByHand,
    /// Color by each track's project color index.
    ByTrack,
    /// Map MIDI velocity from cool twilight blue (`pp`) to blazing gold (`ff`).
    ByVelocity,
}

impl VisualColorMode {
    pub const ALL: [Self; 3] = [Self::ByHand, Self::ByTrack, Self::ByVelocity];

    pub const fn label(self) -> &'static str {
        match self {
            Self::ByHand => "Hand",
            Self::ByTrack => "Track",
            Self::ByVelocity => "Velocity",
        }
    }
}

fn default_fps() -> u32 {
    60
}
fn default_look_ahead() -> f32 {
    3.0
}
fn default_glow() -> f32 {
    1.0
}
fn default_particles() -> f32 {
    1.0
}
fn default_bloom() -> f32 {
    0.85
}
fn default_true() -> bool {
    true
}
fn default_split_key() -> u8 {
    60
}

/// Persisted visual rendering & video export configuration for a project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualConfig {
    #[serde(default)]
    pub aspect: AspectPreset,
    #[serde(default)]
    pub resolution: VideoResolution,
    #[serde(default)]
    pub theme: VisualTheme,
    #[serde(default)]
    pub color_mode: VisualColorMode,
    /// Export frame rate (default 60 fps, clamped to `24..=120`).
    #[serde(default = "default_fps")]
    pub fps: u32,
    /// Seconds of upcoming notes visible above the keyboard (default 3.0 s).
    #[serde(default = "default_look_ahead")]
    pub look_ahead_secs: f32,
    /// Key impact glow & hit-line energy multiplier (`0.0..=2.0`).
    #[serde(default = "default_glow")]
    pub glow_intensity: f32,
    /// Spark/ember particle emission multiplier (`0.0..=2.0`).
    #[serde(default = "default_particles")]
    pub particle_density: f32,
    /// Post-process bloom strength (`0.0..=1.5`).
    #[serde(default = "default_bloom")]
    pub bloom_strength: f32,
    /// Highlight keys held by CC 64 sustain pedal and show pedal aura.
    #[serde(default = "default_true")]
    pub show_sustain_glow: bool,
    /// Draw variable-tempo-aware bar and beat lines falling with the notes.
    #[serde(default = "default_true")]
    pub show_beat_grid: bool,
    /// Fallback split MIDI key when coloring untagged notes by hand (`21..=108`).
    #[serde(default = "default_split_key")]
    pub hand_split_key: u8,
}

impl Default for VisualConfig {
    fn default() -> Self {
        Self {
            aspect: AspectPreset::default(),
            resolution: VideoResolution::default(),
            theme: VisualTheme::default(),
            color_mode: VisualColorMode::default(),
            fps: default_fps(),
            look_ahead_secs: default_look_ahead(),
            glow_intensity: default_glow(),
            particle_density: default_particles(),
            bloom_strength: default_bloom(),
            show_sustain_glow: true,
            show_beat_grid: true,
            hand_split_key: default_split_key(),
        }
    }
}

impl VisualConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn dimensions(&self) -> (u32, u32) {
        self.resolution.dimensions(self.aspect)
    }

    /// Clamp every numeric parameter into a safe rendering range.
    pub fn repair(&mut self) {
        self.fps = self.fps.clamp(24, 120);
        if !self.look_ahead_secs.is_finite() {
            self.look_ahead_secs = default_look_ahead();
        }
        self.look_ahead_secs = self.look_ahead_secs.clamp(1.0, 8.0);
        if !self.glow_intensity.is_finite() {
            self.glow_intensity = default_glow();
        }
        self.glow_intensity = self.glow_intensity.clamp(0.0, 2.0);
        if !self.particle_density.is_finite() {
            self.particle_density = default_particles();
        }
        self.particle_density = self.particle_density.clamp(0.0, 2.0);
        if !self.bloom_strength.is_finite() {
            self.bloom_strength = default_bloom();
        }
        self.bloom_strength = self.bloom_strength.clamp(0.0, 1.5);
        self.hand_split_key = self.hand_split_key.clamp(21, 108);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_and_resolution_dimensions_are_even() {
        for aspect in AspectPreset::ALL {
            for res in VideoResolution::ALL {
                let (w, h) = res.dimensions(aspect);
                assert_eq!(w % 2, 0);
                assert_eq!(h % 2, 0);
                match aspect {
                    AspectPreset::Landscape16x9 => assert!(w > h),
                    AspectPreset::Portrait9x16 => assert!(h > w),
                }
            }
        }
        assert_eq!(
            VideoResolution::Fhd1080.dimensions(AspectPreset::Landscape16x9),
            (1920, 1080)
        );
        assert_eq!(
            VideoResolution::Fhd1080.dimensions(AspectPreset::Portrait9x16),
            (1080, 1920)
        );
    }

    #[test]
    fn repair_clamps_out_of_range_and_non_finite_values() {
        let mut cfg = VisualConfig {
            fps: 5,
            look_ahead_secs: f32::NAN,
            glow_intensity: 9.0,
            particle_density: -2.0,
            bloom_strength: f32::INFINITY,
            hand_split_key: 10,
            ..VisualConfig::default()
        };
        cfg.repair();
        assert_eq!(cfg.fps, 24);
        assert_eq!(cfg.look_ahead_secs, 3.0);
        assert_eq!(cfg.glow_intensity, 2.0);
        assert_eq!(cfg.particle_density, 0.0);
        assert_eq!(cfg.bloom_strength, 0.85);
        assert_eq!(cfg.hand_split_key, 21);
    }

    #[test]
    fn serde_round_trip() {
        let cfg = VisualConfig {
            aspect: AspectPreset::Portrait9x16,
            resolution: VideoResolution::Uhd4k,
            theme: VisualTheme::Aurora,
            color_mode: VisualColorMode::ByVelocity,
            fps: 30,
            look_ahead_secs: 2.5,
            glow_intensity: 1.4,
            particle_density: 1.6,
            bloom_strength: 1.1,
            show_sustain_glow: false,
            show_beat_grid: false,
            hand_split_key: 64,
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let back: VisualConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, back);
    }
}
