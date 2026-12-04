//! SeeMusic-grade `wgpu` visual stage renderer and deterministic MP4 exporter.
//!
//! Built around a pure-data [`SceneFrame`] and shared deterministic particle
//! simulation ([`ParticleSystem`]) that drive both the multi-pass `wgpu` GPU
//! pipeline ([`GpuRenderer`]) and a matching CPU fallback ([`CpuRenderer`]).

pub mod cpu;
pub mod export;
pub mod gpu;
pub mod palette;
pub mod particles;
pub mod scene;

use std::path::Path;

use anyhow::Result;
use mujica_core::project::Project;
pub use mujica_core::visual::{
    AspectPreset, VideoResolution, VisualColorMode, VisualConfig, VisualTheme,
};

use crate::cpu::CpuRenderer;
use crate::gpu::GpuRenderer;
pub use crate::particles::{LiveParticleSystem, ParticleSystem};
pub use crate::scene::{
    LiveOverlay, LiveStageNote, SceneFrame, VisualTimeline, hit_test_key, keyboard_layout,
    stage_metrics,
};

/// Caller-selected renderer backend policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RendererBackend {
    /// Prefer `wgpu` (hardware GPU or software fallback adapter), falling back
    /// transparently to the shared-rule CPU renderer if no adapter exists.
    #[default]
    Auto,
    /// Require `wgpu` (`GpuRenderer`); fail if no adapter is available.
    Gpu,
    /// Force the deterministic CPU software renderer (`CpuRenderer`).
    Cpu,
}

/// Active renderer backend actually chosen by [`StageRenderer::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActiveBackend {
    Gpu { adapter_name: String },
    Cpu,
}

impl ActiveBackend {
    pub fn short_label(&self) -> &'static str {
        match self {
            Self::Gpu { .. } => "GPU",
            Self::Cpu => "CPU",
        }
    }
}

enum BackendImpl {
    Gpu(Box<GpuRenderer>),
    Cpu(CpuRenderer),
}

/// Unified concert-stage renderer supporting headless RGBA frames, PNG export,
/// deterministic MP4 streaming, and direct `wgpu::TextureView` presentation.
pub struct StageRenderer {
    inner: BackendImpl,
    active: ActiveBackend,
}

impl StageRenderer {
    pub fn new(width: u32, height: u32, backend: RendererBackend) -> Result<Self> {
        match backend {
            RendererBackend::Cpu => Ok(Self {
                inner: BackendImpl::Cpu(CpuRenderer::new(width, height)),
                active: ActiveBackend::Cpu,
            }),
            RendererBackend::Gpu => {
                let gpu = GpuRenderer::new(width, height)?;
                let adapter_name = gpu.adapter_name().to_string();
                Ok(Self {
                    inner: BackendImpl::Gpu(Box::new(gpu)),
                    active: ActiveBackend::Gpu { adapter_name },
                })
            }
            RendererBackend::Auto => match GpuRenderer::new(width, height) {
                Ok(gpu) => {
                    let adapter_name = gpu.adapter_name().to_string();
                    Ok(Self {
                        inner: BackendImpl::Gpu(Box::new(gpu)),
                        active: ActiveBackend::Gpu { adapter_name },
                    })
                }
                Err(_) => Ok(Self {
                    inner: BackendImpl::Cpu(CpuRenderer::new(width, height)),
                    active: ActiveBackend::Cpu,
                }),
            },
        }
    }

    pub fn backend(&self) -> &ActiveBackend {
        &self.active
    }

    pub fn dimensions(&self) -> (u32, u32) {
        match &self.inner {
            BackendImpl::Gpu(g) => g.dimensions(),
            BackendImpl::Cpu(c) => c.dimensions(),
        }
    }

    /// Resize the renderer's backing surfaces in place without recompiling
    /// GPU shaders or reinitializing the adapter.
    pub fn resize(&mut self, width: u32, height: u32) {
        match &mut self.inner {
            BackendImpl::Gpu(gpu) => gpu.resize(width, height),
            BackendImpl::Cpu(cpu) => cpu.resize(width, height),
        }
    }

    /// Access the underlying `gpu::GpuRenderer` when running on the GPU backend.
    pub fn gpu_mut(&mut self) -> Option<&mut gpu::GpuRenderer> {
        match &mut self.inner {
            BackendImpl::Gpu(gpu) => Some(gpu),
            BackendImpl::Cpu(_) => None,
        }
    }

    /// Render `scene` directly into a `wgpu::TextureView` when running on the
    /// GPU backend. Returns `false` if this renderer is using the CPU fallback.
    pub fn render_to_view(&mut self, scene: &SceneFrame, target: &wgpu::TextureView) -> bool {
        match &mut self.inner {
            BackendImpl::Gpu(gpu) => {
                gpu.render_to_view(scene, target);
                true
            }
            BackendImpl::Cpu(_) => false,
        }
    }

    /// Render `scene` into tightly packed RGBA8 bytes (`width * height * 4`).
    pub fn render_frame_rgba(&mut self, scene: &SceneFrame) -> Result<Vec<u8>> {
        match &mut self.inner {
            BackendImpl::Gpu(gpu) => gpu.render_frame_rgba(scene),
            BackendImpl::Cpu(cpu) => Ok(cpu.render_frame_rgba(scene)),
        }
    }

    /// Render `scene` into tightly packed BGRA8 bytes (`width * height * 4`)
    /// matching GPUI's `RenderImage` pixel layout.
    pub fn render_frame_bgra(&mut self, scene: &SceneFrame) -> Result<Vec<u8>> {
        let mut pixels = self.render_frame_rgba(scene)?;
        rgba_to_bgra_in_place(&mut pixels);
        Ok(pixels)
    }

    /// Render a single deterministic timestamp of `project` into RGBA8 bytes.
    pub fn render_project_frame(
        &mut self,
        project: &Project,
        time_secs: f64,
        config: &VisualConfig,
    ) -> Result<Vec<u8>> {
        let mut cfg = config.clone();
        cfg.repair();
        let (w, h) = self.dimensions();
        let timeline = VisualTimeline::from_project(project, &cfg);
        let (hit_y, _) = stage_metrics(w, h, cfg.aspect);
        let keys = keyboard_layout(w as f32);
        let mut particles = ParticleSystem::new();
        particles.advance_to(time_secs, &timeline, &cfg, w as f32, hit_y, &keys);
        let scene = SceneFrame::build(w, h, time_secs, &timeline, &cfg, particles.instances());
        self.render_frame_rgba(&scene)
    }

    /// Render a single deterministic timestamp of `project` and save it as PNG.
    pub fn export_snapshot_png(
        &mut self,
        project: &Project,
        config: &VisualConfig,
        time_secs: f64,
        path: &Path,
    ) -> Result<()> {
        let (w, h) = self.dimensions();
        let rgba = self.render_project_frame(project, time_secs, config)?;
        export::write_png(path, w, h, &rgba)
    }
}

/// Swizzle tightly packed RGBA8 pixels into BGRA8 in place (for GPUI `RenderImage`).
pub fn rgba_to_bgra_in_place(pixels: &mut [u8]) {
    let (chunks, _) = pixels.as_chunks_mut::<4>();
    for px in chunks {
        px.swap(0, 2);
    }
}

/// Convenience helper: render a single frame of `project` at `time_secs` using
/// `config.dimensions()` and write it as a PNG file, returning the active backend.
pub fn export_snapshot_png(
    project: &Project,
    time_secs: f64,
    mut config: VisualConfig,
    backend: RendererBackend,
    path: &Path,
) -> Result<ActiveBackend> {
    config.repair();
    let (w, h) = config.dimensions();
    let mut renderer = StageRenderer::new(w, h, backend)?;
    renderer.export_snapshot_png(project, &config, time_secs, path)?;
    Ok(renderer.backend().clone())
}

/// Convenience helper: render a single frame of `project` at `time_secs` at
/// `(width, height)` into RGBA8 pixels using `backend`.
pub fn render_project_frame(
    project: &Project,
    config: &VisualConfig,
    width: u32,
    height: u32,
    time_secs: f64,
    backend: RendererBackend,
) -> Result<(Vec<u8>, ActiveBackend)> {
    let mut cfg = config.clone();
    cfg.repair();
    let mut renderer = StageRenderer::new(width, height, backend)?;
    let timeline = VisualTimeline::from_project(project, &cfg);
    let (hit_y, _) = stage_metrics(width, height, cfg.aspect);
    let keys = keyboard_layout(width as f32);
    let mut particles = ParticleSystem::new();
    particles.advance_to(time_secs, &timeline, &cfg, width as f32, hit_y, &keys);
    let scene = SceneFrame::build(
        width,
        height,
        time_secs,
        &timeline,
        &cfg,
        particles.instances(),
    );
    let rgba = renderer.render_frame_rgba(&scene)?;
    Ok((rgba, renderer.backend().clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mujica_core::project::{ControlEvent, Note, Region};
    use mujica_core::song::{CC_SUSTAIN, Hand, Song, Tempo};

    fn demo_project() -> Project {
        let mut p = Project::from_song(&Song::demo());
        for n in &mut p.tracks[0].regions[0].notes {
            n.hand = Some(if n.key < 60 { Hand::Left } else { Hand::Right });
        }
        let cid_on = p.alloc();
        let cid_off = p.alloc();
        p.tracks[0].regions[0].controls.push(ControlEvent {
            id: cid_on,
            controller: CC_SUSTAIN,
            tick: 0,
            value: 127,
        });
        p.tracks[0].regions[0].controls.push(ControlEvent {
            id: cid_off,
            controller: CC_SUSTAIN,
            tick: 1920,
            value: 0,
        });
        p.tempos = vec![Tempo::ramp(0, 112.0), Tempo::step(1920, 128.0)];
        p.repair();
        p
    }

    fn avg_luma(rgba: &[u8]) -> f64 {
        let mut sum = 0.0f64;
        let pixels = (rgba.len() / 4).max(1) as f64;
        for px in rgba.as_chunks::<4>().0 {
            sum += 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
        }
        sum / pixels
    }

    #[test]
    fn particles_and_scene_are_deterministic_and_sustain_aware() {
        let p = demo_project();
        let cfg = VisualConfig::default();
        let tl = VisualTimeline::from_project(&p, &cfg);
        assert!(!tl.notes.is_empty());
        assert!(!tl.sustains.is_empty());
        assert!(!tl.beats.is_empty());

        let (hit_y, _) = stage_metrics(640, 360, cfg.aspect);
        let keys = keyboard_layout(640.0);

        let mut ps1 = ParticleSystem::new();
        let mut ps2 = ParticleSystem::new();
        ps1.advance_to(0.65, &tl, &cfg, 640.0, hit_y, &keys);
        ps2.advance_to(0.65, &tl, &cfg, 640.0, hit_y, &keys);
        let i1 = ps1.instances();
        let i2 = ps2.instances();
        assert!(!i1.is_empty(), "active demo notes should emit particles");
        assert_eq!(i1.len(), i2.len());
        for (a, b) in i1.iter().zip(i2.iter()) {
            assert_eq!(a.pos_size, b.pos_size);
            assert_eq!(a.color, b.color);
        }

        let scene = SceneFrame::build(640, 360, 0.65, &tl, &cfg, i1);
        assert!(!scene.notes.is_empty());
        assert!(scene.sustain_energy > 0.5);
        assert!(scene.hit_line_energy > 0.0);
        assert_eq!(scene.key_instances().len(), 88);
    }

    #[test]
    fn fresh_snapshot_particles_match_sequential_advancement() {
        // Place a note right at t = 0.0 (to test frame-0 onset capture) and a
        // later note at t = 1.8 s (to test replay beyond PREROLL_SECS).
        let mut p = Project::empty();
        let rid = p.alloc();
        let n0 = p.alloc();
        let n1 = p.alloc();
        p.tracks[0].regions.push(Region {
            id: rid,
            name: "Part".to_string(),
            start: 0,
            len: 3840,
            notes: vec![
                Note {
                    id: n0,
                    key: 60,
                    velocity: 112,
                    start: 0,
                    len: 240,
                    hand: None,
                    voice: 0,
                },
                Note {
                    id: n1,
                    key: 67,
                    velocity: 104,
                    start: 1728, // 1.8 s at 120 bpm, 480 tpb
                    len: 480,
                    hand: None,
                    voice: 0,
                },
            ],
            controls: Vec::new(),
        });
        let cfg = VisualConfig {
            fps: 60,
            ..VisualConfig::default()
        };
        let tl = VisualTimeline::from_project(&p, &cfg);
        let (hit_y, _) = stage_metrics(640, 360, cfg.aspect);
        let keys = keyboard_layout(640.0);

        let mut seq = ParticleSystem::new();
        for target_frame in [6u32, 156] {
            let start_frame = if target_frame == 6 { 0 } else { 7 };
            for f in start_frame..=target_frame {
                seq.advance_to(f as f64 / 60.0, &tl, &cfg, 640.0, hit_y, &keys);
            }
            let seq_inst = seq.instances();
            assert!(
                !seq_inst.is_empty(),
                "expected active particles at frame {target_frame}"
            );

            let mut fresh = ParticleSystem::new();
            fresh.advance_to(target_frame as f64 / 60.0, &tl, &cfg, 640.0, hit_y, &keys);
            let fresh_inst = fresh.instances();
            assert_eq!(
                fresh_inst.len(),
                seq_inst.len(),
                "particle count mismatch at frame {target_frame}"
            );
            for (a, b) in fresh_inst.iter().zip(seq_inst.iter()) {
                assert_eq!(a.pos_size, b.pos_size);
                assert_eq!(a.color, b.color);
                assert_eq!(a.params, b.params);
            }
        }
    }

    #[test]
    fn sustain_grouping_isolates_independent_instruments_and_shares_plugin_channels() {
        let mut p = Project::empty();
        // Track 0: built-in piano, ch 0, with CC 64 sustain held 0..1920
        let r0 = p.alloc();
        let n0 = p.alloc();
        let c0 = p.alloc();
        let c1 = p.alloc();
        p.tracks[0].channel = 0;
        p.tracks[0].instrument = None;
        p.tracks[0].regions.push(Region {
            id: r0,
            name: "Piano A".to_string(),
            start: 0,
            len: 1920,
            notes: vec![Note {
                id: n0,
                key: 60,
                velocity: 96,
                start: 0,
                len: 240,
                hand: None,
                voice: 0,
            }],
            controls: vec![
                ControlEvent {
                    id: c0,
                    controller: CC_SUSTAIN,
                    tick: 0,
                    value: 127,
                },
                ControlEvent {
                    id: c1,
                    controller: CC_SUSTAIN,
                    tick: 1440,
                    value: 0,
                },
            ],
        });

        // Track 1: separate SoundFont track on the SAME ch 0, no pedal — must NOT inherit Track 0's sustain.
        let t1_id = p.alloc();
        let r1 = p.alloc();
        let n1 = p.alloc();
        p.tracks.push(mujica_core::project::Track {
            id: t1_id,
            name: "SF2 B".to_string(),
            channel: 0,
            bank: 0,
            program: 0,
            color: 1,
            instrument: Some(std::path::PathBuf::from("A320U.sf2")),
            hand: None,
            volume: 1.0,
            mute: false,
            solo: false,
            regions: vec![Region {
                id: r1,
                name: "SF2".to_string(),
                start: 0,
                len: 1920,
                notes: vec![Note {
                    id: n1,
                    key: 64,
                    velocity: 96,
                    start: 0,
                    len: 240,
                    hand: None,
                    voice: 0,
                }],
                controls: Vec::new(),
            }],
        });

        // Track 2 & Track 3: share one external VST plugin on ch 0 — Track 2's pedal MUST sustain Track 3.
        let vst_path = std::path::PathBuf::from("/Plugins/Kontakt.vst3");
        let t2_id = p.alloc();
        let r2 = p.alloc();
        let c2_on = p.alloc();
        let c2_off = p.alloc();
        p.tracks.push(mujica_core::project::Track {
            id: t2_id,
            name: "Kontakt Pedal".to_string(),
            channel: 0,
            bank: 0,
            program: 0,
            color: 2,
            instrument: Some(vst_path.clone()),
            hand: None,
            volume: 1.0,
            mute: false,
            solo: false,
            regions: vec![Region {
                id: r2,
                name: "Pedal".to_string(),
                start: 0,
                len: 1920,
                notes: Vec::new(),
                controls: vec![
                    ControlEvent {
                        id: c2_on,
                        controller: CC_SUSTAIN,
                        tick: 0,
                        value: 127,
                    },
                    ControlEvent {
                        id: c2_off,
                        controller: CC_SUSTAIN,
                        tick: 960,
                        value: 0,
                    },
                ],
            }],
        });
        let t3_id = p.alloc();
        let r3 = p.alloc();
        let n3 = p.alloc();
        p.tracks.push(mujica_core::project::Track {
            id: t3_id,
            name: "Kontakt Notes".to_string(),
            channel: 0,
            bank: 0,
            program: 0,
            color: 3,
            instrument: Some(vst_path),
            hand: None,
            volume: 1.0,
            mute: false,
            solo: false,
            regions: vec![Region {
                id: r3,
                name: "Notes".to_string(),
                start: 0,
                len: 1920,
                notes: vec![Note {
                    id: n3,
                    key: 67,
                    velocity: 96,
                    start: 0,
                    len: 240,
                    hand: None,
                    voice: 0,
                }],
                controls: Vec::new(),
            }],
        });

        let tl = VisualTimeline::from_project(&p, &VisualConfig::default());
        let piano_note = tl.notes.iter().find(|n| n.key == 60).unwrap();
        let sf2_note = tl.notes.iter().find(|n| n.key == 64).unwrap();
        let vst_note = tl.notes.iter().find(|n| n.key == 67).unwrap();

        assert!(
            tl.sustain_release_for(piano_note).is_some(),
            "piano note should be sustained by its own track's pedal"
        );
        assert!(
            tl.sustain_release_for(sf2_note).is_none(),
            "independent SF2 track on ch 0 must not inherit piano track's pedal"
        );
        assert!(
            tl.sustain_release_for(vst_note).is_some(),
            "tracks sharing one external plugin on the same channel must share sustain"
        );
        assert!(
            (tl.sustain_release_for(piano_note).unwrap()
                - tl.sustain_release_for(vst_note).unwrap())
            .abs()
                > 0.2,
            "piano pedal (1.5s) and Kontakt pedal (1.0s) must stay independent"
        );
    }

    #[test]
    fn bar_markers_respect_time_signature_denominator() {
        for (sig, expected_bar_ticks, expected_beat_ticks) in [
            ((6, 8), 1440u64, 240u64),
            ((3, 8), 720, 240),
            ((4, 4), 1920, 480),
        ] {
            let mut p = Project::empty();
            p.time_signature = sig;
            assert_eq!(p.ticks_per_bar(), expected_bar_ticks);

            let tl = VisualTimeline::from_project(&p, &VisualConfig::default());
            let bars: Vec<f64> = tl
                .beats
                .iter()
                .filter(|b| b.is_bar)
                .map(|b| b.time)
                .collect();
            assert!(bars.len() >= 3, "expected >=3 bar lines for {sig:?}");
            let expected_bar_sec = p.tick_to_sec(expected_bar_ticks);
            let expected_beat_sec = p.tick_to_sec(expected_beat_ticks);
            assert!(
                (bars[1] - expected_bar_sec).abs() < 1e-6,
                "sig={sig:?}: bar[1]={} expected={expected_bar_sec}",
                bars[1]
            );
            assert!(
                (bars[2] - 2.0 * expected_bar_sec).abs() < 1e-6,
                "sig={sig:?}: bar[2]={} expected={}",
                bars[2],
                2.0 * expected_bar_sec
            );
            assert!(
                (tl.beats[1].time - expected_beat_sec).abs() < 1e-6,
                "sig={sig:?}: beat[1]={} expected={expected_beat_sec}",
                tl.beats[1].time
            );
        }
    }

    #[test]
    fn note_released_at_pedal_down_tick_is_not_sustained() {
        let mut p = Project::empty();
        let rid = p.alloc();
        let n_before = p.alloc();
        let n_inside = p.alloc();
        let c_down = p.alloc();
        let c_up = p.alloc();
        p.tracks[0].regions.push(Region {
            id: rid,
            name: "Boundary".to_string(),
            start: 0,
            len: 1920,
            notes: vec![
                // Releases at exact tick 480 when CC 64 goes down: must NOT be sustained.
                Note {
                    id: n_before,
                    key: 60,
                    velocity: 96,
                    start: 0,
                    len: 480,
                    hand: None,
                    voice: 0,
                },
                // Releases at tick 720 strictly after CC 64 goes down at 480: MUST be sustained.
                Note {
                    id: n_inside,
                    key: 64,
                    velocity: 96,
                    start: 480,
                    len: 240,
                    hand: None,
                    voice: 0,
                },
            ],
            controls: vec![
                ControlEvent {
                    id: c_down,
                    controller: CC_SUSTAIN,
                    tick: 480,
                    value: 127,
                },
                ControlEvent {
                    id: c_up,
                    controller: CC_SUSTAIN,
                    tick: 1440,
                    value: 0,
                },
            ],
        });

        let tl = VisualTimeline::from_project(&p, &VisualConfig::default());
        let released_at_down = tl.notes.iter().find(|n| n.key == 60).unwrap();
        let released_under_pedal = tl.notes.iter().find(|n| n.key == 64).unwrap();
        assert!(
            tl.sustain_release_for(released_at_down).is_none(),
            "note released at exact pedal-down tick must not be sustained"
        );
        assert!(
            tl.sustain_release_for(released_under_pedal).is_some(),
            "note released strictly after pedal-down must be sustained"
        );
    }

    #[test]
    fn auto_and_cpu_backends_render_16x9_and_9x16_non_blank_frames() {
        let p = demo_project();
        for aspect in AspectPreset::ALL {
            let cfg = VisualConfig {
                aspect,
                theme: VisualTheme::Obsidian,
                ..VisualConfig::default()
            };
            let (w, h) = match aspect {
                AspectPreset::Landscape16x9 => (320, 180),
                AspectPreset::Portrait9x16 => (180, 320),
            };
            let (rgba_auto, backend) =
                render_project_frame(&p, &cfg, w, h, 0.65, RendererBackend::Auto).unwrap();
            assert_eq!(rgba_auto.len(), (w * h * 4) as usize);
            let luma = avg_luma(&rgba_auto);
            assert!(
                luma > 10.0 && luma < 245.0,
                "rendered frame ({aspect:?}, {backend:?}) looks blank or washed out: luma={luma:.2}"
            );

            // CPU fallback must also be deterministic bit-for-bit across runs.
            let (rgba_cpu_a, _) =
                render_project_frame(&p, &cfg, w, h, 0.65, RendererBackend::Cpu).unwrap();
            let (rgba_cpu_b, _) =
                render_project_frame(&p, &cfg, w, h, 0.65, RendererBackend::Cpu).unwrap();
            assert_eq!(rgba_cpu_a, rgba_cpu_b);
        }
    }

    #[test]
    fn png_snapshot_writes_valid_png_signature() {
        let p = demo_project();
        let cfg = VisualConfig::default();
        let dir = std::env::temp_dir().join(format!("mujica-visual-png-{}", std::process::id()));
        let out = dir.join("frame.png");
        let mut renderer = StageRenderer::new(320, 180, RendererBackend::Auto).unwrap();
        renderer.export_snapshot_png(&p, &cfg, 0.65, &out).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        assert!(bytes.len() > 64);
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");

        // Top-level convenience helper also succeeds across portrait aspect.
        let out2 = dir.join("portrait.png");
        let portrait_cfg = VisualConfig {
            aspect: AspectPreset::Portrait9x16,
            resolution: VideoResolution::Hd720,
            theme: VisualTheme::Aurora,
            ..VisualConfig::default()
        };
        export_snapshot_png(&p, 0.65, portrait_cfg, RendererBackend::Cpu, &out2).unwrap();
        let bytes2 = std::fs::read(&out2).unwrap();
        assert_eq!(&bytes2[0..8], b"\x89PNG\r\n\x1a\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gpu_render_to_view_and_cpu_luma_parity() {
        let p = demo_project();
        let cfg = VisualConfig {
            theme: VisualTheme::Ember,
            color_mode: VisualColorMode::ByVelocity,
            ..VisualConfig::default()
        };
        let (rgba_cpu, _) =
            render_project_frame(&p, &cfg, 320, 180, 0.65, RendererBackend::Cpu).unwrap();
        let cpu_luma = avg_luma(&rgba_cpu);

        let mut renderer = StageRenderer::new(320, 180, RendererBackend::Auto).unwrap();
        let tl = VisualTimeline::from_project(&p, &cfg);
        let (hit_y, _) = stage_metrics(320, 180, cfg.aspect);
        let keys = keyboard_layout(320.0);
        let mut particles = ParticleSystem::new();
        particles.advance_to(0.65, &tl, &cfg, 320.0, hit_y, &keys);
        let scene = SceneFrame::build(320, 180, 0.65, &tl, &cfg, particles.instances());

        if let Some(gpu) = renderer.gpu_mut() {
            let rgba_gpu = gpu.render_frame_rgba(&scene).unwrap();
            let gpu_luma = avg_luma(&rgba_gpu);
            assert!(
                (gpu_luma - cpu_luma).abs() < 25.0,
                "GPU ({gpu_luma:.1}) and CPU ({cpu_luma:.1}) diverged too far"
            );

            // Exercise the live-preview `render_to_view` entrypoint against a
            // real `wgpu::TextureView` on the same device.
            let target = gpu.device().create_texture(&wgpu::TextureDescriptor {
                label: Some("test-live-view"),
                size: wgpu::Extent3d {
                    width: 320,
                    height: 180,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = target.create_view(&wgpu::TextureViewDescriptor::default());
            gpu.render_to_view(&scene, &view);
        }
    }

    #[test]
    fn ffmpeg_args_configure_h264_yuv420p_aac_faststart() {
        let args: Vec<String> =
            export::ffmpeg_args(1920, 1080, 60, Path::new("mix.wav"), Path::new("out.mp4"))
                .into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
        assert!(args.contains(&"1920x1080".to_string()));
        assert!(args.contains(&"60".to_string()));
        assert!(args.contains(&"libx264".to_string()));
        assert!(args.contains(&"yuv420p".to_string()));
        assert!(args.contains(&"aac".to_string()));
        assert!(args.contains(&"+faststart".to_string()));
    }

    #[test]
    fn stage_renderer_resize_and_bgra_swizzle() {
        let p = demo_project();
        let cfg = VisualConfig::default();
        let tl = VisualTimeline::from_project(&p, &cfg);

        for backend in [RendererBackend::Auto, RendererBackend::Cpu] {
            let mut renderer = StageRenderer::new(320, 180, backend).unwrap();
            assert_eq!(renderer.dimensions(), (320, 180));

            // Resize to portrait and back to landscape without recreating the device.
            renderer.resize(180, 320);
            assert_eq!(renderer.dimensions(), (180, 320));
            let portrait_cfg = VisualConfig {
                aspect: AspectPreset::Portrait9x16,
                ..cfg.clone()
            };
            let scene_p = SceneFrame::build(180, 320, 0.65, &tl, &portrait_cfg, Vec::new());
            let rgba_p = renderer.render_frame_rgba(&scene_p).unwrap();
            let bgra_p = renderer.render_frame_bgra(&scene_p).unwrap();
            assert_eq!(rgba_p.len(), 180 * 320 * 4);
            assert_eq!(bgra_p.len(), rgba_p.len());
            let mut expected_bgra = rgba_p.clone();
            rgba_to_bgra_in_place(&mut expected_bgra);
            assert_eq!(bgra_p, expected_bgra);
            assert!(avg_luma(&rgba_p) > 10.0);

            renderer.resize(400, 226);
            assert_eq!(renderer.dimensions(), (400, 226));
            let scene_l = SceneFrame::build(400, 226, 0.65, &tl, &cfg, Vec::new());
            let rgba_l = renderer.render_frame_rgba(&scene_l).unwrap();
            assert_eq!(rgba_l.len(), 400 * 226 * 4);
            assert!(avg_luma(&rgba_l) > 10.0);
        }
    }

    #[test]
    fn live_overlay_and_live_particles_render_rising_notes_and_sparks() {
        let p = Project::empty();
        let cfg = VisualConfig::default();
        let tl = VisualTimeline::from_project(&p, &cfg);
        let (hit_y, _) = stage_metrics(640, 360, cfg.aspect);
        let keys = keyboard_layout(640.0);
        let live = LiveOverlay {
            notes: vec![LiveStageNote {
                id: 42,
                key: 60,
                velocity: 112,
                age_secs: 0.10,
                released_age_secs: None,
                hand: Hand::Right,
                track_color: 0,
            }],
            sustained_keys: vec![64],
            sustain_pedal: true,
            track_color: 0,
        };

        let mut live_particles = LiveParticleSystem::new();
        live_particles.step(1.0 / 60.0, &live, &cfg, 640.0, hit_y, &keys);
        let burst_count = live_particles.len();
        assert!(
            burst_count >= 6,
            "expected onset spark burst, got {burst_count}"
        );

        // Stepping again with the same onset ID and zero dt must not re-burst.
        live_particles.step(0.0, &live, &cfg, 640.0, hit_y, &keys);
        assert_eq!(live_particles.len(), burst_count);

        let scene = SceneFrame::build_with_live(
            640,
            360,
            0.0,
            &tl,
            &cfg,
            live_particles.instances(),
            Some(&live),
        );
        assert_eq!(scene.notes.len(), 1);
        assert!(scene.keys[(60 - scene::FIRST_KEY) as usize].pressed > 0.5);
        assert!(scene.keys[(64 - scene::FIRST_KEY) as usize].sustained > 0.4);
        assert!(scene.sustain_energy > 0.5);
        assert!(!scene.glows.is_empty());
        assert!(!scene.particles.is_empty());
    }

    #[test]
    fn hit_test_key_matches_white_and_black_keys() {
        let (w, h) = (1280.0f32, 720.0f32);
        let (hit_y, kb_h) = stage_metrics(w as u32, h as u32, AspectPreset::Landscape16x9);
        let keys = keyboard_layout(w);

        // Above the keyboard must return None.
        assert_eq!(
            hit_test_key(w, h, AspectPreset::Landscape16x9, w * 0.5, hit_y - 4.0),
            None
        );

        // Center of C#4 (key 61, black) in the upper half of the keyboard hits C#4.
        let cs4 = keys[(61 - scene::FIRST_KEY) as usize];
        assert_eq!(
            hit_test_key(
                w,
                h,
                AspectPreset::Landscape16x9,
                cs4.center_x(),
                hit_y + kb_h * 0.30
            ),
            Some(61)
        );
        // Same X near the bottom of the keyboard falls through to the white key below.
        let lower_hit = hit_test_key(
            w,
            h,
            AspectPreset::Landscape16x9,
            cs4.center_x(),
            hit_y + kb_h * 0.85,
        );
        assert!(matches!(lower_hit, Some(60) | Some(62)));

        // Center of middle C (key 60, white) near the bottom hits 60.
        let c4 = keys[(60 - scene::FIRST_KEY) as usize];
        assert_eq!(
            hit_test_key(
                w,
                h,
                AspectPreset::Landscape16x9,
                c4.center_x(),
                hit_y + kb_h * 0.85
            ),
            Some(60)
        );
    }
}
