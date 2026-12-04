//! Deterministic, plain-data particle simulation shared identically by the
//! `wgpu` GPU renderer and the CPU software fallback.
//!
//! Spawns two layers of SeeMusic-style particles at the keyboard hit line:
//! - Crisp velocity-weighted impact sparks on every note onset.
//! - Soft rising bokeh embers drifting upward with subtle curl while notes are
//!   actively held or sustained by CC 64 pedal.

use std::collections::HashSet;

use bytemuck::{Pod, Zeroable};
use mujica_core::visual::VisualConfig;

use crate::palette::{lerp3, note_color, palette};
use crate::scene::{FIRST_KEY, KEY_COUNT, KeyGeom, LAST_KEY, LiveOverlay, VisualTimeline};

const MAX_PARTICLES: usize = 6144;
/// Strictly greater than the longest possible particle lifetime (`2.35 s`) so
/// replaying `PREROLL_SECS` before any timestamp reproduces every still-live
/// particle identically to continuous sequential rendering.
const PREROLL_SECS: f64 = 2.6;

/// GPU/CPU shared particle instance (`48` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct ParticleInstance {
    /// `[x, y, radius_px, stretch]`
    pub pos_size: [f32; 4],
    /// `[r, g, b, alpha]`
    pub color: [f32; 4],
    /// `[kind (0=comet_spark, 1=bokeh_ring, 2=smoke_wisp), vx, vy, life_norm]`
    pub params: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
struct Particle {
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    radius: f32,
    age: f32,
    lifetime: f32,
    color: [f32; 3],
    /// `0` = blazing comet spark, `1` = dreamy hollow bokeh orb, `2` = luminous smoke wisp.
    kind: u8,
    phase: f32,
    curl: f32,
}

/// Deterministic fixed-step particle simulator.
#[derive(Clone, Debug, Default)]
pub struct ParticleSystem {
    particles: Vec<Particle>,
    last_frame: Option<u64>,
    last_time: Option<f64>,
    last_fps: u32,
}

impl ParticleSystem {
    pub fn new() -> Self {
        Self {
            particles: Vec::with_capacity(512),
            last_frame: None,
            last_time: None,
            last_fps: 0,
        }
    }

    pub fn reset(&mut self) {
        self.particles.clear();
        self.last_frame = None;
        self.last_time = None;
        self.last_fps = 0;
    }

    /// Advance the particle simulation deterministically to `time`.
    ///
    /// Both sequential frame export (`frame = 0, 1, 2, …`) and fresh single-frame
    /// snapshots / arbitrary seeks advance on the exact same absolute `1 / fps`
    /// frame grid and per-`(frame_idx, note.id)` deterministic seeds, including
    /// frame `0` (`(-1/fps, 0.0]`) so `t == 0.0` note onsets are never missed and
    /// snapshots match sequential video frames at the same timestamp.
    pub fn advance_to(
        &mut self,
        time: f64,
        timeline: &VisualTimeline,
        config: &VisualConfig,
        width: f32,
        hit_y: f32,
        keys: &[KeyGeom; KEY_COUNT],
    ) {
        let time = time.max(0.0);
        if config.particle_density <= 0.01 {
            self.particles.clear();
            self.last_frame = None;
            self.last_time = Some(time);
            self.last_fps = config.fps.clamp(24, 120);
            return;
        }
        let fps = config.fps.clamp(24, 120);
        let fps_f = fps as f64;
        let fixed_dt = 1.0 / fps_f;
        let preroll_frames = (PREROLL_SECS * fps_f).ceil() as u64;

        let nearest_frame = (time * fps_f).round() as u64;
        let on_grid = (time - nearest_frame as f64 * fixed_dt).abs() <= 1e-6;

        if on_grid {
            if self.last_fps == fps && self.last_frame == Some(nearest_frame) {
                return;
            }
            if self.last_fps == fps
                && let Some(prev_frame) = self.last_frame
                && nearest_frame > prev_frame
                && nearest_frame - prev_frame <= preroll_frames
            {
                for f in (prev_frame + 1)..=nearest_frame {
                    let t_prev = (f as f64 - 1.0) * fixed_dt;
                    let t_now = f as f64 * fixed_dt;
                    self.step_interval(f, t_prev, t_now, timeline, config, width, hit_y, keys);
                }
            } else {
                self.reset();
                let start_frame = nearest_frame.saturating_sub(preroll_frames);
                for f in start_frame..=nearest_frame {
                    let t_prev = (f as f64 - 1.0) * fixed_dt;
                    let t_now = f as f64 * fixed_dt;
                    self.step_interval(f, t_prev, t_now, timeline, config, width, hit_y, keys);
                }
            }
            self.last_frame = Some(nearest_frame);
            self.last_time = Some(nearest_frame as f64 * fixed_dt);
            self.last_fps = fps;
        } else {
            if self.last_fps == fps
                && let Some(prev) = self.last_time
                && (time - prev).abs() < 1e-9
            {
                return;
            }
            // Off-grid timestamp (e.g. arbitrary interactive scrub): replay the
            // exact canonical frame grid up to `floor_frame`, then one final
            // sub-frame step `(floor_frame / fps, time]`.
            let floor_frame = (time * fps_f).floor() as u64;
            let start_frame = floor_frame.saturating_sub(preroll_frames);
            self.reset();
            for f in start_frame..=floor_frame {
                let t_prev = (f as f64 - 1.0) * fixed_dt;
                let t_now = f as f64 * fixed_dt;
                self.step_interval(f, t_prev, t_now, timeline, config, width, hit_y, keys);
            }
            let grid_t = floor_frame as f64 * fixed_dt;
            if time > grid_t + 1e-9 {
                self.step_interval(
                    floor_frame + 1,
                    grid_t,
                    time,
                    timeline,
                    config,
                    width,
                    hit_y,
                    keys,
                );
            }
            self.last_frame = None;
            self.last_time = Some(time);
            self.last_fps = fps;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_interval(
        &mut self,
        frame_idx: u64,
        t_prev: f64,
        t_now: f64,
        timeline: &VisualTimeline,
        config: &VisualConfig,
        width: f32,
        hit_y: f32,
        keys: &[KeyGeom; KEY_COUNT],
    ) {
        let dt = (t_now - t_prev).max(1e-4) as f32;
        let density = config.particle_density.clamp(0.0, 2.0);
        let scale = (width.min(hit_y) / 900.0).clamp(0.45, 2.0);
        let pal = palette(config.theme);

        // 1. Integrate existing particles with soaring upward buoyancy, organic
        //    two-harmonic curl sway, and kind-specific aerodynamic drag.
        self.particles.retain_mut(|p| {
            p.age += dt;
            if p.age >= p.lifetime {
                return false;
            }
            let drag = match p.kind {
                0 => (-dt * 1.32).exp(),
                1 => (-dt * 0.72).exp(),
                _ => (-dt * 0.55).exp(),
            };
            p.vx *= drag;
            p.vy *= drag;
            let sway = (p.age * 3.1 + p.phase).sin() * p.curl
                + (p.age * 6.8 + p.phase * 1.7).cos() * (p.curl * 0.34);
            let lift = match p.kind {
                0 => 78.0,
                1 => 82.0,
                _ => 58.0,
            };
            p.vy -= lift * scale * dt;
            p.x += (p.vx + sway) * dt;
            p.y += p.vy * dt;
            p.y >= -60.0 && p.x >= -60.0 && p.x <= width + 60.0
        });

        // 2. Spawn impact bursts for notes whose onset falls inside `(t_prev, t_now]`,
        //    plus continuous soaring sparks & glowing smoke wisps for active/sustained notes.
        for n in &timeline.notes {
            if n.start > t_now {
                break;
            }
            let sustain_end = if config.show_sustain_glow {
                timeline.sustain_release_for(n).unwrap_or(n.end)
            } else {
                n.end
            };
            if sustain_end < t_prev {
                continue;
            }
            let idx = (n.key - FIRST_KEY) as usize;
            let geom = keys[idx];
            let base_col = note_color(n.hand, n.track_color, n.velocity, config.color_mode, &pal);
            let vel = (n.velocity as f32 / 127.0).clamp(0.15, 1.0);

            // Note onset fireworks burst!
            if n.start > t_prev && n.start <= t_now {
                let mut note_seed = splitmix64(
                    (n.id as u64)
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                        .wrapping_add((n.key as u64) << 16),
                );
                let spark_count = ((10.0 + 22.0 * vel) * density).round() as usize;
                let bokeh_count = ((3.0 + 6.0 * vel) * density).round() as usize;
                let wisp_count = ((2.0 + 4.0 * vel) * density).round() as usize;

                for _ in 0..spark_count {
                    if self.particles.len() >= MAX_PARTICLES {
                        break;
                    }
                    let rx = rand_f32(&mut note_seed) - 0.5;
                    let r_angle = (rand_f32(&mut note_seed) - 0.5) * 1.85;
                    let speed = (220.0 + 520.0 * vel * rand_f32(&mut note_seed)) * scale;
                    let hot = lerp3(
                        base_col,
                        [1.0, 0.98, 0.94],
                        0.06 + 0.22 * rand_f32(&mut note_seed),
                    );
                    self.particles.push(Particle {
                        x: geom.center_x() + rx * geom.w * 1.15,
                        y: hit_y - rand_f32(&mut note_seed) * 6.0 * scale,
                        vx: r_angle.sin() * speed * 0.72,
                        vy: -r_angle.cos().abs() * speed,
                        radius: (1.10 + 1.95 * vel * rand_f32(&mut note_seed)) * scale,
                        age: 0.0,
                        lifetime: 0.65 + 1.15 * rand_f32(&mut note_seed),
                        color: hot,
                        kind: 0,
                        phase: rand_f32(&mut note_seed) * std::f32::consts::TAU,
                        curl: (28.0 + 46.0 * rand_f32(&mut note_seed)) * scale,
                    });
                }

                for _ in 0..bokeh_count {
                    if self.particles.len() >= MAX_PARTICLES {
                        break;
                    }
                    let rx = rand_f32(&mut note_seed) - 0.5;
                    let speed = (95.0 + 210.0 * vel * rand_f32(&mut note_seed)) * scale;
                    self.particles.push(Particle {
                        x: geom.center_x() + rx * geom.w * 1.4,
                        y: hit_y - rand_f32(&mut note_seed) * 12.0 * scale,
                        vx: (rand_f32(&mut note_seed) - 0.5) * 85.0 * scale,
                        vy: -speed,
                        radius: (6.0 + 11.5 * vel * rand_f32(&mut note_seed)) * scale,
                        age: 0.0,
                        lifetime: 1.05 + 1.20 * rand_f32(&mut note_seed),
                        color: base_col,
                        kind: 1,
                        phase: rand_f32(&mut note_seed) * std::f32::consts::TAU,
                        curl: (28.0 + 44.0 * rand_f32(&mut note_seed)) * scale,
                    });
                }

                for _ in 0..wisp_count {
                    if self.particles.len() >= MAX_PARTICLES {
                        break;
                    }
                    let rx = rand_f32(&mut note_seed) - 0.5;
                    let speed = (70.0 + 145.0 * vel * rand_f32(&mut note_seed)) * scale;
                    self.particles.push(Particle {
                        x: geom.center_x() + rx * geom.w * 1.5,
                        y: hit_y - rand_f32(&mut note_seed) * 14.0 * scale,
                        vx: (rand_f32(&mut note_seed) - 0.5) * 56.0 * scale,
                        vy: -speed,
                        radius: (14.0 + 22.0 * vel * rand_f32(&mut note_seed)) * scale,
                        age: 0.0,
                        lifetime: 1.15 + 1.15 * rand_f32(&mut note_seed),
                        color: base_col,
                        kind: 2,
                        phase: rand_f32(&mut note_seed) * std::f32::consts::TAU,
                        curl: (24.0 + 38.0 * rand_f32(&mut note_seed)) * scale,
                    });
                }
            }

            // Continuous soaring sparks, bokeh, & glowing smoke wisps while sounding/sustained.
            // Seed deterministically from `(frame_idx, note.id, note.key)` so
            // replay/seek produces bit-identical emissions to sequential render.
            if t_now >= n.start && t_now < sustain_end && self.particles.len() < MAX_PARTICLES {
                let mut seed = splitmix64(
                    (frame_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (n.id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    .wrapping_add((n.key as u64) << 24),
                );
                let is_active = t_now < n.end;
                let rate = if is_active {
                    (16.0 + 24.0 * vel) * density
                } else {
                    (5.5 + 8.5 * vel) * density
                };
                let expected = (rate * dt).min(3.0);
                let whole = expected.floor() as usize;
                let frac = expected - whole as f32;
                let emit_n = whole + usize::from(rand_f32(&mut seed) < frac);
                for _ in 0..emit_n {
                    if self.particles.len() >= MAX_PARTICLES {
                        break;
                    }
                    let roll = rand_f32(&mut seed);
                    let kind = if roll < 0.54 {
                        0u8
                    } else if roll < 0.80 {
                        1u8
                    } else {
                        2u8
                    };
                    let speed = match kind {
                        0 => (125.0 + 275.0 * vel * rand_f32(&mut seed)) * scale,
                        1 => (80.0 + 165.0 * vel * rand_f32(&mut seed)) * scale,
                        _ => (65.0 + 130.0 * vel * rand_f32(&mut seed)) * scale,
                    };
                    let col = if kind == 0 {
                        lerp3(base_col, [1.0, 0.97, 0.92], 0.14)
                    } else {
                        base_col
                    };
                    let radius = match kind {
                        0 => (1.05 + 1.85 * rand_f32(&mut seed)) * scale,
                        1 => (4.5 + 8.5 * rand_f32(&mut seed)) * scale,
                        _ => (12.0 + 18.0 * rand_f32(&mut seed)) * scale,
                    };
                    let lifetime = match kind {
                        0 => 0.48 + 0.78 * rand_f32(&mut seed),
                        1 => 0.95 + 1.05 * rand_f32(&mut seed),
                        _ => 1.05 + 1.10 * rand_f32(&mut seed),
                    };
                    self.particles.push(Particle {
                        x: geom.center_x() + (rand_f32(&mut seed) - 0.5) * geom.w * 1.1,
                        y: hit_y - rand_f32(&mut seed) * 8.0 * scale,
                        vx: (rand_f32(&mut seed) - 0.5) * 68.0 * scale,
                        vy: -speed,
                        radius,
                        age: 0.0,
                        lifetime,
                        color: col,
                        kind,
                        phase: rand_f32(&mut seed) * std::f32::consts::TAU,
                        curl: (20.0 + 36.0 * rand_f32(&mut seed)) * scale,
                    });
                }
            }
        }
    }

    /// Snapshot live particles into GPU/CPU-shared [`ParticleInstance`] records.
    pub fn instances(&self) -> Vec<ParticleInstance> {
        particles_to_instances(&self.particles)
    }

    pub fn len(&self) -> usize {
        self.particles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }
}

fn particles_to_instances(particles: &[Particle]) -> Vec<ParticleInstance> {
    particles
        .iter()
        .map(|p| {
            let life = (p.age / p.lifetime).clamp(0.0, 1.0);
            let fade_in = (life / 0.07).min(1.0);
            let (alpha, radius, stretch) = match p.kind {
                0 => {
                    let fade_out = (1.0 - life).powf(1.35);
                    let speed = (p.vx * p.vx + p.vy * p.vy).sqrt();
                    let stretch = (1.20 + speed * 0.011).min(4.8);
                    (
                        fade_in * fade_out * 1.40,
                        p.radius * (1.0 - 0.35 * life),
                        stretch,
                    )
                }
                1 => {
                    let fade_out = (1.0 - life).powf(1.55);
                    (
                        fade_in * fade_out * 0.58,
                        p.radius * (0.85 + 0.35 * life),
                        1.0,
                    )
                }
                _ => {
                    // Rising smoke wisp expands gracefully as it ascends and dissipates.
                    let fade_out = (1.0 - life).powf(1.85);
                    (
                        fade_in * fade_out * 0.24,
                        p.radius * (0.75 + 1.35 * life),
                        1.0,
                    )
                }
            };
            ParticleInstance {
                pos_size: [p.x, p.y, radius.max(0.8), stretch],
                color: [p.color[0], p.color[1], p.color[2], alpha],
                params: [p.kind as f32, p.vx, p.vy, life],
            }
        })
        .collect()
}

/// Real-time particle emitter for interactive live MIDI / Musical Typing /
/// mouse input during `Perform` mode. Kept separate from [`ParticleSystem`]
/// so live sparks keep drifting smoothly even while song transport is paused.
#[derive(Clone, Debug, Default)]
pub struct LiveParticleSystem {
    particles: Vec<Particle>,
    seen_onsets: HashSet<u64>,
    step_counter: u64,
}

impl LiveParticleSystem {
    pub fn new() -> Self {
        Self {
            particles: Vec::with_capacity(256),
            seen_onsets: HashSet::new(),
            step_counter: 0,
        }
    }

    pub fn clear(&mut self) {
        self.particles.clear();
        self.seen_onsets.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }

    pub fn len(&self) -> usize {
        self.particles.len()
    }

    /// Advance live particles by `dt_secs`, bursting sparks for newly pressed
    /// live notes and emitting gentle embers while live notes are held.
    pub fn step(
        &mut self,
        dt_secs: f32,
        live: &LiveOverlay,
        config: &VisualConfig,
        width: f32,
        hit_y: f32,
        keys: &[KeyGeom; KEY_COUNT],
    ) {
        let density = config.particle_density.clamp(0.0, 2.0);
        if density <= 0.01 {
            self.particles.clear();
            self.seen_onsets
                .retain(|id| live.notes.iter().any(|n| n.id == *id));
            return;
        }
        let dt = dt_secs.clamp(0.0, 0.1);
        let scale = (width.min(hit_y) / 900.0).clamp(0.45, 2.0);
        let pal = palette(config.theme);
        self.step_counter = self.step_counter.wrapping_add(1);

        if dt > 0.0 {
            self.particles.retain_mut(|p| {
                p.age += dt;
                if p.age >= p.lifetime {
                    return false;
                }
                let drag = match p.kind {
                    0 => (-dt * 1.32).exp(),
                    1 => (-dt * 0.72).exp(),
                    _ => (-dt * 0.55).exp(),
                };
                p.vx *= drag;
                p.vy *= drag;
                let sway = (p.age * 3.1 + p.phase).sin() * p.curl
                    + (p.age * 6.8 + p.phase * 1.7).cos() * (p.curl * 0.34);
                let lift = match p.kind {
                    0 => 78.0,
                    1 => 82.0,
                    _ => 58.0,
                };
                p.vy -= lift * scale * dt;
                p.x += (p.vx + sway) * dt;
                p.y += p.vy * dt;
                p.y >= -60.0 && p.x >= -60.0 && p.x <= width + 60.0
            });
        }

        // Prune seen onset IDs that have aged out of `live.notes`.
        self.seen_onsets
            .retain(|id| live.notes.iter().any(|n| n.id == *id));

        for n in &live.notes {
            if n.key < FIRST_KEY || n.key > LAST_KEY {
                continue;
            }
            let idx = (n.key - FIRST_KEY) as usize;
            let geom = keys[idx];
            let base_col = lerp3(
                note_color(n.hand, n.track_color, n.velocity, config.color_mode, &pal),
                [1.0, 0.98, 0.94],
                0.08,
            );
            let vel = (n.velocity as f32 / 127.0).clamp(0.18, 1.0);

            // Burst once per newly seen live note onset.
            if self.seen_onsets.insert(n.id) && n.age_secs < 0.25 {
                let mut note_seed = splitmix64(
                    n.id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                        .wrapping_add((n.key as u64) << 16),
                );
                let spark_count = ((12.0 + 22.0 * vel) * density).round() as usize;
                let bokeh_count = ((4.0 + 6.0 * vel) * density).round() as usize;
                let wisp_count = ((2.0 + 3.0 * vel) * density).round() as usize;
                for _ in 0..spark_count {
                    if self.particles.len() >= MAX_PARTICLES / 2 {
                        break;
                    }
                    let rx = rand_f32(&mut note_seed) - 0.5;
                    let r_angle = (rand_f32(&mut note_seed) - 0.5) * 1.80;
                    let speed = (220.0 + 500.0 * vel * rand_f32(&mut note_seed)) * scale;
                    let hot = lerp3(
                        base_col,
                        [1.0, 0.98, 0.94],
                        0.08 + 0.24 * rand_f32(&mut note_seed),
                    );
                    self.particles.push(Particle {
                        x: geom.center_x() + rx * geom.w * 1.15,
                        y: hit_y - rand_f32(&mut note_seed) * 6.0 * scale,
                        vx: r_angle.sin() * speed * 0.72,
                        vy: -r_angle.cos().abs() * speed,
                        radius: (1.15 + 2.0 * vel * rand_f32(&mut note_seed)) * scale,
                        age: 0.0,
                        lifetime: 0.60 + 1.05 * rand_f32(&mut note_seed),
                        color: hot,
                        kind: 0,
                        phase: rand_f32(&mut note_seed) * std::f32::consts::TAU,
                        curl: (26.0 + 44.0 * rand_f32(&mut note_seed)) * scale,
                    });
                }
                for _ in 0..bokeh_count {
                    if self.particles.len() >= MAX_PARTICLES / 2 {
                        break;
                    }
                    let rx = rand_f32(&mut note_seed) - 0.5;
                    let speed = (95.0 + 200.0 * vel * rand_f32(&mut note_seed)) * scale;
                    self.particles.push(Particle {
                        x: geom.center_x() + rx * geom.w * 1.4,
                        y: hit_y - rand_f32(&mut note_seed) * 12.0 * scale,
                        vx: (rand_f32(&mut note_seed) - 0.5) * 85.0 * scale,
                        vy: -speed,
                        radius: (6.0 + 10.5 * vel * rand_f32(&mut note_seed)) * scale,
                        age: 0.0,
                        lifetime: 1.0 + 1.15 * rand_f32(&mut note_seed),
                        color: base_col,
                        kind: 1,
                        phase: rand_f32(&mut note_seed) * std::f32::consts::TAU,
                        curl: (28.0 + 42.0 * rand_f32(&mut note_seed)) * scale,
                    });
                }
                for _ in 0..wisp_count {
                    if self.particles.len() >= MAX_PARTICLES / 2 {
                        break;
                    }
                    let rx = rand_f32(&mut note_seed) - 0.5;
                    let speed = (70.0 + 140.0 * vel * rand_f32(&mut note_seed)) * scale;
                    self.particles.push(Particle {
                        x: geom.center_x() + rx * geom.w * 1.5,
                        y: hit_y - rand_f32(&mut note_seed) * 14.0 * scale,
                        vx: (rand_f32(&mut note_seed) - 0.5) * 54.0 * scale,
                        vy: -speed,
                        radius: (14.0 + 20.0 * vel * rand_f32(&mut note_seed)) * scale,
                        age: 0.0,
                        lifetime: 1.1 + 1.05 * rand_f32(&mut note_seed),
                        color: base_col,
                        kind: 2,
                        phase: rand_f32(&mut note_seed) * std::f32::consts::TAU,
                        curl: (24.0 + 36.0 * rand_f32(&mut note_seed)) * scale,
                    });
                }
            }

            // Continuous soaring sparks, bokeh, & wisps while held down.
            if n.released_age_secs.is_none() && dt > 0.0 && self.particles.len() < MAX_PARTICLES / 2
            {
                let mut seed = splitmix64(
                    (self.step_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ n.id.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    .wrapping_add((n.key as u64) << 24),
                );
                let expected = ((14.0 + 20.0 * vel) * density * dt).min(2.5);
                let whole = expected.floor() as usize;
                let frac = expected - whole as f32;
                let emit_n = whole + usize::from(rand_f32(&mut seed) < frac);
                for _ in 0..emit_n {
                    if self.particles.len() >= MAX_PARTICLES / 2 {
                        break;
                    }
                    let roll = rand_f32(&mut seed);
                    let kind = if roll < 0.55 {
                        0u8
                    } else if roll < 0.80 {
                        1u8
                    } else {
                        2u8
                    };
                    let speed = match kind {
                        0 => (125.0 + 260.0 * vel * rand_f32(&mut seed)) * scale,
                        1 => (80.0 + 160.0 * vel * rand_f32(&mut seed)) * scale,
                        _ => (65.0 + 125.0 * vel * rand_f32(&mut seed)) * scale,
                    };
                    self.particles.push(Particle {
                        x: geom.center_x() + (rand_f32(&mut seed) - 0.5) * geom.w * 1.1,
                        y: hit_y - rand_f32(&mut seed) * 8.0 * scale,
                        vx: (rand_f32(&mut seed) - 0.5) * 65.0 * scale,
                        vy: -speed,
                        radius: match kind {
                            0 => (1.5 + 2.5 * rand_f32(&mut seed)) * scale,
                            1 => (5.0 + 8.5 * rand_f32(&mut seed)) * scale,
                            _ => (12.0 + 18.0 * rand_f32(&mut seed)) * scale,
                        },
                        age: 0.0,
                        lifetime: match kind {
                            0 => 0.48 + 0.72 * rand_f32(&mut seed),
                            1 => 0.90 + 1.00 * rand_f32(&mut seed),
                            _ => 1.00 + 1.05 * rand_f32(&mut seed),
                        },
                        color: if kind == 0 {
                            lerp3(base_col, [1.0, 0.97, 0.90], 0.24)
                        } else {
                            base_col
                        },
                        kind,
                        phase: rand_f32(&mut seed) * std::f32::consts::TAU,
                        curl: (20.0 + 34.0 * rand_f32(&mut seed)) * scale,
                    });
                }
            }
        }
    }

    pub fn instances(&self) -> Vec<ParticleInstance> {
        particles_to_instances(&self.particles)
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn rand_f32(state: &mut u64) -> f32 {
    *state = splitmix64(*state);
    // 24 bits of mantissa precision in `[0.0, 1.0)`.
    ((*state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}
