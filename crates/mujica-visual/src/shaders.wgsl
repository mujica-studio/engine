// SeeMusic Pro / concert-film multi-pass piano shaders for `mujica-visual`.
//
// Pass 1 (HDR Rgba16Float):
//   - Living concert backdrop: deep velvet gradient, 4-octave FBM stage mist,
//     sweeping volumetric spotlights (god-rays), delicate C-octave harp lines,
//     ambient twinkling stardust, plasma hit-line & aurora sustain wave
//   - Delicate falling bar/beat lines
//   - 3D neon-crystal falling notes with outer neon aura, beveled luminous rims,
//     cylindrical glass specular & molten HDR impact tips
//   - 5-kind additive cinema impacts: saturated radial halos, tall volumetric
//     laser pillars, anamorphic horizontal lens flares, expanding shockwave
//     ripple rings & FBM illuminated stage-smoke plumes
//   - 3-kind additive particles: soaring velocity-stretched comet sparks with
//     star diffraction flares, photographic hollow bokeh rings & glowing wisps
// Pass 2 (HDR half-res): Bright-pass downsample + 2x separable Gaussian blur
// Pass 3 (HDR quarter-res): Downsample + 2x separable Gaussian blur
// Pass 4 (HDR eighth-res): Downsample + 2x separable Gaussian blur
// Pass 5 (output):
//   - 3-octave cinema bloom composite + vibrance-preserving ACES filmic tonemap
//   - 3D concert-grand 88-key keyboard with lacquer fallboard reflection,
//     real-time neighbor GI light spill & physical key-press illumination

struct StageUniforms {
    // [width, height, hit_y, keyboard_h]
    dims: vec4<f32>,
    // [glow_intensity, bloom_strength, sustain_energy, hit_line_energy]
    fx: vec4<f32>,
    // [time_secs, 0, 0, 0]
    anim: vec4<f32>,
    bg_top: vec4<f32>,
    bg_mid: vec4<f32>,
    bg_bottom: vec4<f32>,
    spotlight: vec4<f32>,
    hit_line_col: vec4<f32>,
    sustain_col: vec4<f32>,
    bar_col: vec4<f32>,
    beat_col: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> stage: StageUniforms;

struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) idx: u32) -> FullscreenOut {
    var out: FullscreenOut;
    let x = f32((idx << 1u) & 2u);
    let y = f32(idx & 2u);
    out.uv = vec2<f32>(x, y);
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return out;
}

fn px_to_ndc(p: vec2<f32>) -> vec4<f32> {
    let nx = (p.x / stage.dims.x) * 2.0 - 1.0;
    let ny = 1.0 - (p.y / stage.dims.y) * 2.0;
    return vec4<f32>(nx, ny, 0.0, 1.0);
}

fn quad_corner(vertex_index: u32) -> vec2<f32> {
    switch vertex_index {
        case 0u: { return vec2<f32>(0.0, 0.0); }
        case 1u: { return vec2<f32>(1.0, 0.0); }
        case 2u: { return vec2<f32>(0.0, 1.0); }
        case 3u: { return vec2<f32>(0.0, 1.0); }
        case 4u: { return vec2<f32>(1.0, 0.0); }
        default: { return vec2<f32>(1.0, 1.0); }
    }
}

fn hash21(p_in: vec2<f32>) -> f32 {
    var p = fract(p_in * vec2<f32>(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm4(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    for (var i = 0; i < 4; i++) {
        val += amp * value_noise(p);
        p = vec2<f32>(p.x * 1.62 - p.y * 1.18, p.x * 1.18 + p.y * 1.62) + vec2<f32>(11.7, 7.3);
        amp *= 0.5;
    }
    return val;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let v = max(x, vec3<f32>(0.0));
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((v * (a * v + b)) / (v * (c * v + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb_scalar(v: f32) -> f32 {
    let c = clamp(v, 0.0, 1.0);
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(col: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_scalar(col.r),
        linear_to_srgb_scalar(col.g),
        linear_to_srgb_scalar(col.b),
    );
}

fn rounded_box_sdf(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let r = min(radius, min(half_size.x, half_size.y));
    let q = abs(p) - (half_size - vec2<f32>(r));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

// ---------------------------------------------------------------------------
// Pass 1a: Living concert-hall stage backdrop
//   - Deep velvet gradient + animated volumetric FBM stage haze
//   - Sweeping overhead volumetric spotlights (god-rays)
//   - Delicate C-octave piano-harp filaments & floating concert stardust
//   - Razor plasma hit-line & sweeping CC 64 aurora sustain curtain
// ---------------------------------------------------------------------------
@fragment
fn fs_backdrop(in: FullscreenOut) -> @location(0) vec4<f32> {
    let px = in.uv * stage.dims.xy;
    let hit_y = max(stage.dims.z, 1.0);
    let t_y = clamp(px.y / hit_y, 0.0, 1.0);
    let time = stage.anim.x;
    let glow_mul = stage.fx.x;
    let hit_energy = stage.fx.w;
    let sustain_e = stage.fx.z;

    var col: vec3<f32>;
    if t_y < 0.58 {
        col = mix(stage.bg_top.rgb, stage.bg_mid.rgb, t_y / 0.58);
    } else {
        col = mix(stage.bg_mid.rgb, stage.bg_bottom.rgb, (t_y - 0.58) / 0.42);
    }

    // Animated swirling concert stage smoke / nebula mist drifting gently upward.
    let aspect = stage.dims.x / max(hit_y, 1.0);
    let mist_uv = vec2<f32>(in.uv.x * aspect * 2.1, t_y * 2.3 + time * 0.075);
    let warp = vec2<f32>(
        fbm4(mist_uv + vec2<f32>(time * 0.03, 0.0)),
        fbm4(mist_uv + vec2<f32>(4.2, -time * 0.04)),
    );
    let mist = fbm4(mist_uv * 1.15 + warp * 0.85);
    let mist_band = smoothstep(0.15, 0.96, t_y) * smoothstep(0.32, 0.84, mist);
    let energy_boost = 1.0 + 0.85 * hit_energy * glow_mul;
    col += mix(stage.spotlight.rgb, stage.hit_line_col.rgb, 0.25) * mist_band * 0.18 * energy_boost;

    // Three volumetric overhead concert spotlights (god-rays) fanning onto the keys.
    let ray_y = max(t_y, 0.02);
    let spread = 0.28 + ray_y * 0.72;
    let r1_x = (in.uv.x - (0.24 + 0.04 * sin(time * 0.28))) - (t_y - 0.25) * 0.14;
    let r2_x = (in.uv.x - (0.50 + 0.03 * cos(time * 0.21))) * 0.88;
    let r3_x = (in.uv.x - (0.76 - 0.04 * sin(time * 0.25 + 1.3))) + (t_y - 0.25) * 0.14;
    let ray1 = exp(-pow(r1_x / (0.13 * spread), 2.0)) * (0.35 + 0.65 * mist);
    let ray2 = exp(-pow(r2_x / (0.19 * spread), 2.0)) * (0.45 + 0.55 * mist);
    let ray3 = exp(-pow(r3_x / (0.13 * spread), 2.0)) * (0.35 + 0.65 * mist);
    let ray_fade = smoothstep(0.0, 0.22, t_y) * (1.0 - 0.18 * t_y);
    let god_rays = (ray1 * 0.42 + ray2 * 0.68 + ray3 * 0.42) * ray_fade;
    col += stage.spotlight.rgb * god_rays * (0.16 + 0.24 * hit_energy * glow_mul);

    // Subtle acoustic piano-string / C-octave vertical shimmer filaments.
    // 52 white keys across width; C keys sit at white-key indices 2, 9, 16, 23, 30, 37, 44, 51.
    let wk = in.uv.x * 52.0;
    let octave_pos = fract((wk - 2.0) / 7.0);
    let dist_c = min(octave_pos, 1.0 - octave_pos) * 7.0;
    let c_line = exp(-pow(dist_c * 16.0, 2.0));
    let sub_line = exp(-pow(min(fract(wk), 1.0 - fract(wk)) * 20.0, 2.0));
    let harp_fade = smoothstep(0.06, 0.55, t_y) * (1.0 - smoothstep(0.95, 1.0, t_y));
    col += stage.bar_col.rgb * (c_line * 0.032 + sub_line * 0.007) * harp_fade;

    // Floating concert-hall stardust motes in isotropic pixel space (perfectly
    // circular pinpoints on both 16:9 landscape and 9:16 portrait).
    if glow_mul > 0.05 && px.y < hit_y {
        let cell_px = max(min(stage.dims.x, hit_y) * 0.048, 22.0);
        // Layer 1: crisp pinpoint glitter drifting gently upward in spotlight beams.
        let p1 = vec2<f32>(px.x / cell_px, (px.y + time * 14.0) / cell_px);
        let c1 = floor(p1);
        let f1 = fract(p1);
        let r1 = hash21(c1);
        if r1 > 0.80 {
            let ctr = vec2<f32>(
                0.18 + 0.64 * hash21(c1 + vec2<f32>(13.1, 7.7)),
                0.18 + 0.64 * hash21(c1 + vec2<f32>(29.3, 41.9)),
            );
            let d = length(f1 - ctr);
            let twinkle = 0.35 + 0.65 * sin(time * (2.4 + r1 * 3.8) + r1 * 31.4);
            let mote = exp(-d * d * 520.0) * twinkle * (0.18 + 0.82 * god_rays + 0.35 * t_y);
            let mote_col = mix(stage.spotlight.rgb + vec3<f32>(0.42), stage.hit_line_col.rgb, 0.30);
            col += mote_col * mote * 0.48 * glow_mul;
        }
        // Layer 2: rarer soft foreground depth bokeh specks.
        let p2 = vec2<f32>((px.x + 17.0) / (cell_px * 1.75), (px.y + time * 24.0) / (cell_px * 1.75));
        let c2 = floor(p2);
        let f2 = fract(p2);
        let r2 = hash21(c2 + vec2<f32>(71.3, 19.7));
        if r2 > 0.89 {
            let ctr = vec2<f32>(
                0.22 + 0.56 * hash21(c2 + vec2<f32>(5.9, 31.1)),
                0.22 + 0.56 * hash21(c2 + vec2<f32>(47.2, 11.3)),
            );
            let d = length(f2 - ctr);
            let twinkle = 0.40 + 0.60 * cos(time * (1.5 + r2 * 2.1) + r2 * 19.0);
            let orb = exp(-d * d * 140.0) * twinkle * (0.20 + 0.70 * god_rays + 0.45 * t_y);
            let orb_col = mix(stage.spotlight.rgb + vec3<f32>(0.25), stage.hit_line_col.rgb, 0.45);
            col += orb_col * orb * 0.24 * glow_mul;
        }
    }

    // Soft cinema vignette framing the stage edges.
    let vx = (in.uv.x - 0.5) * 2.0;
    let vignette = clamp(1.0 - 0.30 * vx * vx - 0.22 * (1.0 - t_y) * (1.0 - t_y), 0.42, 1.0);
    col *= vignette;

    // Razor neon plasma hit-line beam right above the piano fallboard.
    let dist_hit = abs(px.y - hit_y);
    let wave = 0.85 + 0.15 * sin(in.uv.x * 18.0 - time * 3.4);
    let beam_wide = exp(-dist_hit * 0.045) * (0.14 + 0.45 * hit_energy) * glow_mul;
    let beam_core = exp(-dist_hit * 0.85) * (0.45 + 1.05 * hit_energy) * max(glow_mul, 0.40) * wave;
    let edge_fade = 0.48 + 0.52 * (1.0 - pow(abs(in.uv.x - 0.5) * 2.0, 2.0));
    col += stage.hit_line_col.rgb * (beam_wide + beam_core) * edge_fade;

    // Sweeping CC 64 sustain pedal aurora curtain when pedal is depressed.
    if sustain_e > 0.01 && px.y <= hit_y {
        let aurora = 0.65 + 0.35 * sin(in.uv.x * 10.0 + time * 1.9 + mist * 3.5);
        let sust_band = exp(-dist_hit * 0.022) * sustain_e * 0.36 * glow_mul * aurora;
        let sust_edge = exp(-dist_hit * 0.22) * sustain_e * 0.45 * glow_mul;
        col += stage.sustain_col.rgb * (sust_band + sust_edge) * edge_fade;
    }

    return vec4<f32>(col, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 1b: Delicate falling bar / beat grid lines
// ---------------------------------------------------------------------------
struct BeatOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv_x: f32,
}

@vertex
fn vs_beat(
    @builtin(vertex_index) v_idx: u32,
    @location(0) line_info: vec4<f32>, // [y, thickness, is_bar, _]
) -> BeatOut {
    let corner = quad_corner(v_idx);
    let y = line_info.x;
    let h = line_info.y;
    let p = vec2<f32>(corner.x * stage.dims.x, y - h * 0.5 + corner.y * h);
    var out: BeatOut;
    out.pos = px_to_ndc(p);
    let c = select(stage.beat_col, stage.bar_col, line_info.z > 0.5);
    let top_fade = clamp(y / (stage.dims.z * 0.22), 0.0, 1.0);
    out.color = vec4<f32>(c.rgb, c.a * top_fade);
    out.uv_x = corner.x;
    return out;
}

@fragment
fn fs_beat(in: BeatOut) -> @location(0) vec4<f32> {
    let edge = 0.35 + 0.65 * (1.0 - pow(abs(in.uv_x - 0.5) * 2.0, 2.2));
    return vec4<f32>(in.color.rgb, in.color.a * edge);
}

// ---------------------------------------------------------------------------
// Pass 1c: Instanced 3D neon-crystal falling notes with soft outer aura
// ---------------------------------------------------------------------------
struct NoteOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) size_px: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>, // [vel_norm, active_hit, is_black, radius]
    @location(4) screen_y: f32,
}

@vertex
fn vs_note(
    @builtin(vertex_index) v_idx: u32,
    @location(0) rect: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
) -> NoteOut {
    let corner = quad_corner(v_idx);
    // 7px neon outer-aura halo margin around every crystal note pill.
    let pad = 7.0;
    let local = corner * (rect.zw + vec2<f32>(pad * 2.0)) - vec2<f32>(pad);
    let world = rect.xy + local;
    var out: NoteOut;
    out.pos = px_to_ndc(world);
    out.local_px = local - rect.zw * 0.5;
    out.size_px = rect.zw;
    out.color = color;
    out.params = params;
    out.screen_y = world.y;
    return out;
}

@fragment
fn fs_note(in: NoteOut) -> @location(0) vec4<f32> {
    let half_sz = in.size_px * 0.5;
    let d = rounded_box_sdf(in.local_px, half_sz, in.params.w);
    let top_fade = smoothstep(0.0, stage.dims.z * 0.08, in.screen_y);
    let vel = in.params.x;
    let active_hit = in.params.y;
    let is_black = in.params.z;

    // Soft colored neon outer aura spilling outside the note's SDF border.
    if d >= 0.5 {
        let aura_falloff = exp(-d * 0.42) * (0.28 + 0.36 * active_hit) * stage.fx.x;
        let aura_a = clamp(aura_falloff * in.color.a * (0.25 + 0.75 * top_fade), 0.0, 0.75);
        if aura_a <= 0.003 {
            discard;
        }
        return vec4<f32>(in.color.rgb * (1.15 + 0.65 * active_hit), aura_a);
    }

    let alpha = clamp(0.5 - d, 0.0, 1.0) * in.color.a;
    if alpha <= 0.002 {
        discard;
    }

    let uv = clamp((in.local_px + half_sz) / max(in.size_px, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));

    // Translucent 3D jewel-crystal body: deeper saturated core + bright neon edges
    // + sleek vertical glass catchlight + bottom-weighted energy gradient.
    let dist_center_x = abs(uv.x - 0.5) * 2.0;
    let jewel_core = mix(0.58, 1.08, pow(dist_center_x, 1.6));
    let glass_spec = exp(-pow((uv.x - 0.30) * 5.2, 2.0)) * 0.44;
    let vert_grad = mix(0.76, 1.24, pow(uv.y, 1.15));

    var base = in.color.rgb * jewel_core * vert_grad;
    base += mix(in.color.rgb, vec3<f32>(1.0, 0.99, 0.97), 0.55) * glass_spec;
    base *= mix(0.72, 1.30, vel);
    if is_black > 0.5 {
        base *= 0.90;
    }

    // Electric neon tube inner bevel right along the SDF edge.
    let rim = smoothstep(-3.2, -0.4, d) * (1.0 - smoothstep(-0.4, 0.45, d));
    let inner_tube = exp(d * 0.45) * 0.36;
    base += (in.color.rgb * 1.05 + vec3<f32>(0.24)) * (rim * 0.68 + inner_tube);

    // Subtle downward shimmer wave + blazing molten HDR tip when hitting the keys!
    if active_hit > 0.01 {
        let hit_dist = abs(stage.dims.z - in.screen_y);
        let tip_glow = exp(-hit_dist * 0.016) * active_hit;
        let pulse = 0.92 + 0.14 * sin(in.screen_y * 0.08 - stage.anim.x * 11.0);
        let boost = (1.0 + active_hit * 0.55 + tip_glow * 1.65) * pulse;
        // Preserve vibrant hue into HDR (only tint the hottest tip slightly toward warm white).
        base = base * boost + mix(in.color.rgb, vec3<f32>(1.0, 0.96, 0.90), 0.32) * tip_glow * 0.95;
    }

    return vec4<f32>(base, alpha * (0.25 + 0.75 * top_fade));
}

// ---------------------------------------------------------------------------
// Pass 1d: 5-kind additive cinema impacts
//   kind 0 = saturated radial impact halo
//   kind 1 = tall volumetric concert laser/light pillar with mist modulation
//   kind 2 = anamorphic horizontal cinema lens flare
//   kind 3 = expanding concentric shockwave ripple ring
//   kind 4 = billowing FBM illuminated stage-smoke plume
// ---------------------------------------------------------------------------
struct GlowOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>, // [-1, 1]
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
    @location(3) screen_px: vec2<f32>,
}

@vertex
fn vs_glow(
    @builtin(vertex_index) v_idx: u32,
    @location(0) center_size: vec4<f32>, // [cx, cy, rx, ry]
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
) -> GlowOut {
    let corner = quad_corner(v_idx);
    let local = corner * 2.0 - vec2<f32>(1.0);
    let world = center_size.xy + local * center_size.zw;
    var out: GlowOut;
    out.pos = px_to_ndc(world);
    out.local = local;
    out.color = color;
    out.params = params;
    out.screen_px = world;
    return out;
}

@fragment
fn fs_glow(in: GlowOut) -> @location(0) vec4<f32> {
    let kind = in.params.z;
    // Keep pillars, shockwaves & smoke strictly above the keyboard hit line.
    if (kind > 0.5 && kind != 2.0) && in.screen_px.y > stage.dims.z + 2.0 {
        discard;
    }
    var g = 0.0;
    if kind < 0.5 {
        // Kind 0: Rich saturated radial impact aura with tight jewel core.
        let r2 = dot(in.local, in.local);
        if r2 >= 1.0 {
            discard;
        }
        let soft = exp(-r2 * (2.4 + in.params.x));
        let core = exp(-r2 * 18.0) * in.params.y;
        let edge = 1.0 - smoothstep(0.60, 1.0, sqrt(r2));
        g = (soft + core) * edge;
    } else if kind < 1.5 {
        // Kind 1: Tall volumetric concert laser/light pillar cutting through stage mist.
        let gx = exp(-in.local.x * in.local.x * (2.2 + in.params.x));
        let gx_core = exp(-in.local.x * in.local.x * 22.0) * 0.55;
        let v_up = clamp((in.local.y + 1.0) * 0.5, 0.0, 1.0);
        let gy = pow(v_up, 1.55) * (1.0 - smoothstep(0.84, 1.0, in.local.y));
        let mist_mod = 0.72 + 0.42 * value_noise(vec2<f32>(in.local.x * 2.5 + in.params.w, v_up * 4.0 + stage.anim.x * 0.8));
        g = (gx + gx_core) * gy * mist_mod;
    } else if kind < 2.5 {
        // Kind 2: Anamorphic horizontal cinema lens flare along the hit line.
        let gx = exp(-abs(in.local.x) * (1.8 + in.params.x * 0.6));
        let gy_core = exp(-in.local.y * in.local.y * 42.0);
        let gy_halo = exp(-in.local.y * in.local.y * 8.5) * 0.35;
        let edge = 1.0 - smoothstep(0.75, 1.0, abs(in.local.x));
        g = gx * (gy_core + gy_halo) * edge;
    } else if kind < 3.5 {
        // Kind 3: Expanding concentric shockwave ripple arc above the hit line.
        let r = length(in.local);
        if r >= 1.0 {
            discard;
        }
        let target_r = in.params.x;
        let thick = max(in.params.y, 0.04);
        let ring = exp(-pow((r - target_r) / thick, 2.0));
        let inner_trail = exp(-max(target_r - r, 0.0) * 8.0) * step(r, target_r) * 0.25;
        let edge = 1.0 - smoothstep(0.85, 1.0, r);
        g = (ring + inner_trail) * edge;
    } else {
        // Kind 4: Billowing FBM illuminated stage-smoke / nebula cloud.
        let r2 = dot(in.local, in.local);
        if r2 >= 1.0 {
            discard;
        }
        let envelope = exp(-r2 * 2.8) * (1.0 - smoothstep(0.55, 1.0, sqrt(r2)));
        let n_uv = in.local * 2.2 + vec2<f32>(in.params.w, stage.anim.x * 0.45);
        let cloud = smoothstep(0.24, 0.82, fbm4(n_uv));
        g = envelope * (0.35 + 0.95 * cloud);
    }
    let rgb = in.color.rgb * (in.color.a * g);
    return vec4<f32>(rgb, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 1e: 3-kind additive particles
//   kind 0 = blazing velocity-stretched comet spark with 4-point star glint
//   kind 1 = dreamy photographic hollow chromatic bokeh orb
//   kind 2 = drifting luminous concert smoke wisp
// ---------------------------------------------------------------------------
struct ParticleOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>, // [kind, life, seed, 0]
}

@vertex
fn vs_particle(
    @builtin(vertex_index) v_idx: u32,
    @location(0) pos_size: vec4<f32>, // [x, y, radius, stretch]
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,   // [kind, vx, vy, life]
) -> ParticleOut {
    let corner = quad_corner(v_idx);
    let local = corner * 2.0 - vec2<f32>(1.0);
    let r = pos_size.z * 2.5;
    let stretch = pos_size.w;

    let v = params.yz;
    let speed = length(v);
    var dir = vec2<f32>(0.0, -1.0);
    if speed > 1.0 {
        dir = v / speed;
    }
    let perp = vec2<f32>(-dir.y, dir.x);
    let offset = perp * (local.x * r) + dir * (local.y * r * stretch);
    let world = pos_size.xy + offset;

    var out: ParticleOut;
    out.pos = px_to_ndc(world);
    out.local = local;
    out.color = color;
    out.params = vec4<f32>(params.x, params.w, pos_size.x * 0.03 + pos_size.y * 0.02, 0.0);
    return out;
}

@fragment
fn fs_particle(in: ParticleOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.local, in.local);
    if r2 >= 1.0 {
        discard;
    }
    let kind = in.params.x;
    var rgb = in.color.rgb;
    var intensity = 0.0;
    if kind < 0.5 {
        // Blazing comet spark: pinpoint diamond head + razor-slender neon tail + crisp star glint.
        let head_p = vec2<f32>(in.local.x, in.local.y - 0.24);
        let head = exp(-dot(head_p, head_p) * 30.0);
        let tail = exp(-in.local.x * in.local.x * 34.0) * smoothstep(-1.0, 0.35, in.local.y) * (1.0 - smoothstep(0.25, 0.95, in.local.y));
        let star = exp(-abs(head_p.x) * 16.0) * exp(-abs(head_p.y) * 4.2) * 0.42
                 + exp(-abs(head_p.y) * 16.0) * exp(-abs(head_p.x) * 4.2) * 0.24;
        let edge = 1.0 - smoothstep(0.62, 1.0, sqrt(r2));
        intensity = (head * 1.65 + tail * 0.62 + star) * edge;
        rgb = mix(rgb, vec3<f32>(1.0, 0.98, 0.94), clamp(head * 0.38, 0.0, 0.38));
    } else if kind < 1.5 {
        // Dreamy photographic hollow bokeh lens orb with crisp luminous outer ring.
        let r = sqrt(r2);
        let fill_glow = exp(-r2 * 2.2) * 0.42;
        let ring = exp(-pow((r - 0.66) * 7.5, 2.0)) * 0.72;
        let edge = 1.0 - smoothstep(0.80, 1.0, r);
        intensity = (fill_glow + ring) * edge;
    } else {
        // Drifting glowing concert smoke wisp.
        let r = sqrt(r2);
        let soft = exp(-r2 * 2.6) * (1.0 - smoothstep(0.60, 1.0, r));
        let n = value_noise(in.local * 2.4 + vec2<f32>(in.params.z, in.params.y * 2.2));
        intensity = soft * (0.45 + 0.85 * n);
    }
    return vec4<f32>(rgb * (in.color.a * intensity), 1.0);
}

// ---------------------------------------------------------------------------
// Pass 2: Half-res Bloom bright-pass extract
// ---------------------------------------------------------------------------
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

@fragment
fn fs_bloom_extract(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let texel = 1.0 / max(dims, vec2<f32>(1.0));
    let c0 = textureSample(src_tex, src_sampler, in.uv + texel * vec2<f32>(-0.5, -0.5)).rgb;
    let c1 = textureSample(src_tex, src_sampler, in.uv + texel * vec2<f32>( 0.5, -0.5)).rgb;
    let c2 = textureSample(src_tex, src_sampler, in.uv + texel * vec2<f32>(-0.5,  0.5)).rgb;
    let c3 = textureSample(src_tex, src_sampler, in.uv + texel * vec2<f32>( 0.5,  0.5)).rgb;
    let c = (c0 + c1 + c2 + c3) * 0.25;

    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let threshold = 0.42;
    let knee = 0.30;
    let soft = clamp(lum - threshold + knee, 0.0, 2.0 * knee);
    let contrib = max(lum - threshold, (soft * soft) / (4.0 * knee + 1e-4)) / max(lum, 1e-4);
    return vec4<f32>(c * contrib, 1.0);
}

// 4-tap box downsample for quarter-res & eighth-res bloom pyramid tiers.
@fragment
fn fs_bloom_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let texel = 1.0 / max(dims, vec2<f32>(1.0));
    let c0 = textureSample(src_tex, src_sampler, in.uv + texel * vec2<f32>(-0.5, -0.5)).rgb;
    let c1 = textureSample(src_tex, src_sampler, in.uv + texel * vec2<f32>( 0.5, -0.5)).rgb;
    let c2 = textureSample(src_tex, src_sampler, in.uv + texel * vec2<f32>(-0.5,  0.5)).rgb;
    let c3 = textureSample(src_tex, src_sampler, in.uv + texel * vec2<f32>( 0.5,  0.5)).rgb;
    return vec4<f32>((c0 + c1 + c2 + c3) * 0.25, 1.0);
}

// ---------------------------------------------------------------------------
// Separable 9-tap Gaussian blur (shared by half, quarter & eighth pyramid tiers)
// ---------------------------------------------------------------------------
struct BlurUniforms {
    // [dx, dy, 0, 0] in UV texel units
    dir: vec4<f32>,
}

@group(0) @binding(0) var blur_tex: texture_2d<f32>;
@group(0) @binding(1) var blur_sampler: sampler;
@group(0) @binding(2) var<uniform> blur: BlurUniforms;

@fragment
fn fs_bloom_blur(in: FullscreenOut) -> @location(0) vec4<f32> {
    let d = blur.dir.xy;
    var acc = textureSample(blur_tex, blur_sampler, in.uv).rgb * 0.227027;
    acc += textureSample(blur_tex, blur_sampler, in.uv + d * 1.384615).rgb * 0.316216;
    acc += textureSample(blur_tex, blur_sampler, in.uv - d * 1.384615).rgb * 0.316216;
    acc += textureSample(blur_tex, blur_sampler, in.uv + d * 3.230769).rgb * 0.070270;
    acc += textureSample(blur_tex, blur_sampler, in.uv - d * 3.230769).rgb * 0.070270;
    return vec4<f32>(acc, 1.0);
}

// ---------------------------------------------------------------------------
// Pass 5a: 3-Octave Cinema Bloom + Vibrance-Preserving ACES Composite
// ---------------------------------------------------------------------------
struct CompositeUniforms {
    // [bloom_strength, exposure, 0, 0]
    params: vec4<f32>,
}

@group(0) @binding(0) var comp_scene_tex: texture_2d<f32>;
@group(0) @binding(1) var comp_bloom_h_tex: texture_2d<f32>;
@group(0) @binding(2) var comp_bloom_q_tex: texture_2d<f32>;
@group(0) @binding(3) var comp_bloom_e_tex: texture_2d<f32>;
@group(0) @binding(4) var comp_sampler: sampler;
@group(0) @binding(5) var<uniform> comp: CompositeUniforms;

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let scene_col = textureSample(comp_scene_tex, comp_sampler, in.uv).rgb;
    let bh = textureSample(comp_bloom_h_tex, comp_sampler, in.uv).rgb;
    let bq = textureSample(comp_bloom_q_tex, comp_sampler, in.uv).rgb;
    let be = textureSample(comp_bloom_e_tex, comp_sampler, in.uv).rgb;
    let bloom = bh * 0.44 + bq * 0.42 + be * 0.38;
    let hdr = (scene_col + bloom * comp.params.x) * comp.params.y;
    var mapped = aces_tonemap(hdr);
    // Subtle filmic vibrance boost so rich neon hues stay lush after ACES compression.
    let lum = dot(mapped, vec3<f32>(0.2126, 0.7152, 0.0722));
    mapped = clamp(mix(vec3<f32>(lum), mapped, 1.12), vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(linear_to_srgb(mapped), 1.0);
}

// ---------------------------------------------------------------------------
// Pass 5b: Concert-Grand 88-Key Piano Keyboard with Lacquer Reflection & GI Spill
// ---------------------------------------------------------------------------
@group(1) @binding(0) var key_scene_tex: texture_2d<f32>;
@group(1) @binding(1) var key_bloom_tex: texture_2d<f32>;
@group(1) @binding(2) var key_sampler: sampler;

struct KeyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) size_px: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>, // [pressed, sustained, is_black, radius]
    @location(4) spill: vec4<f32>,  // [r, g, b, strength] neighbor neon GI spill
    @location(5) world_px: vec2<f32>,
}

@vertex
fn vs_key(
    @builtin(vertex_index) v_idx: u32,
    @location(0) rect: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec4<f32>,
    @location(3) spill: vec4<f32>,
) -> KeyOut {
    let corner = quad_corner(v_idx);
    let local = corner * rect.zw;
    let world = rect.xy + local;
    var out: KeyOut;
    out.pos = px_to_ndc(world);
    out.local_px = local - rect.zw * 0.5;
    out.size_px = rect.zw;
    out.color = color;
    out.params = params;
    out.spill = spill;
    out.world_px = world;
    return out;
}

@fragment
fn fs_key(in: KeyOut) -> @location(0) vec4<f32> {
    let half_sz = in.size_px * 0.5;
    let uv = clamp((in.local_px + half_sz) / max(in.size_px, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
    let pressed = in.params.x;
    let sustained = in.params.y;
    let is_black = in.params.z;

    // Sample mirrored stage + bloom reflection for polished concert-grand lacquer realism.
    let hit_y = max(stage.dims.z, 1.0);
    let below_hit = max(in.world_px.y - hit_y, 0.0);
    let refl_y = clamp(hit_y - below_hit * 1.45, 0.0, hit_y - 1.0);
    let refl_uv = vec2<f32>(clamp(in.world_px.x / max(stage.dims.x, 1.0), 0.0, 1.0), refl_y / max(stage.dims.y, 1.0));
    let refl_hdr = textureSample(key_scene_tex, key_sampler, refl_uv).rgb * 0.35
                 + textureSample(key_bloom_tex, key_sampler, refl_uv).rgb * 0.85;
    let refl_srgb = linear_to_srgb(aces_tonemap(refl_hdr));

    // Round only the bottom corners of piano keys.
    let p = in.local_px;
    let r = select(0.0, in.params.w, p.y > 0.0);
    let d = rounded_box_sdf(p, half_sz, r);
    let alpha = clamp(0.5 - d, 0.0, 1.0);
    if alpha <= 0.002 {
        discard;
    }

    var col: vec3<f32>;
    if is_black < 0.5 {
        // Concert-hall studio-lit sculpted ivory key (moodier & deeper contrast
        // than flat white so the neon stage and GI light spill pop dramatically).
        let top_shadow = smoothstep(0.04, 0.22, uv.y);
        let front_bevel = 1.0 - 0.22 * smoothstep(0.84, 1.0, uv.y);
        let edge_shade = 1.0 - 0.14 * pow(abs(uv.x - 0.5) * 2.0, 2.4);
        var ivory = vec3<f32>(0.80, 0.81, 0.86) * (0.64 + 0.36 * top_shadow) * front_bevel * edge_shade;

        // Subtle overhead lacquer specular across the ivory surface.
        let spec = exp(-pow((uv.y - 0.42) * 3.4, 2.0)) * 0.06;
        ivory += vec3<f32>(spec);

        // Real-time neighbor neon GI light spill + mirrored stage bounce!
        let top_bounce = exp(-uv.y * 3.1);
        ivory = mix(ivory, ivory * 0.72 + in.spill.rgb * 0.78, in.spill.a * top_bounce * 0.82);
        ivory += refl_srgb * exp(-uv.y * 4.2) * 0.34;

        // Sleek glossy ebony fallboard shadow + crimson velvet felt at very top seam.
        let felt = smoothstep(0.015, 0.032, uv.y) * (1.0 - smoothstep(0.042, 0.068, uv.y));
        let fallboard = 1.0 - smoothstep(0.012, 0.028, uv.y);
        ivory = mix(ivory, vec3<f32>(0.42, 0.035, 0.065), felt * 0.92);
        ivory = mix(ivory, vec3<f32>(0.04, 0.045, 0.06) + refl_srgb * 0.75, fallboard * 0.92);

        if pressed > 0.01 {
            // Physically depressed key: deeper top shadow + incandescent neon cascade!
            let sink_edge = 1.0 - 0.18 * pow(abs(uv.x - 0.5) * 2.0, 3.0);
            let tint_grad = mix(0.98, 0.62, uv.y);
            let hot_neon = mix(in.color.rgb, vec3<f32>(1.0, 0.98, 0.94), 0.30 * exp(-uv.y * 3.8));
            ivory = mix(ivory * 0.85, hot_neon * sink_edge, pressed * tint_grad);
            // Crisp luminous front-lip highlight on depressed keys.
            let lip_glow = smoothstep(0.84, 0.96, uv.y) * (1.0 - smoothstep(0.96, 1.0, uv.y));
            ivory += in.color.rgb * lip_glow * pressed * 0.35;
        } else if sustained > 0.01 {
            let tint_grad = mix(0.76, 0.24, uv.y);
            ivory = mix(ivory, in.color.rgb, sustained * tint_grad);
        }
        col = ivory;
    } else {
        // Glossy beveled Steinway ebony black key with mirrored neon stage reflections.
        let bevel_x = 1.0 - smoothstep(0.62, 1.0, abs(uv.x - 0.5) * 2.0);
        let side_rim = smoothstep(0.62, 0.88, abs(uv.x - 0.5) * 2.0) * (1.0 - smoothstep(0.88, 1.0, abs(uv.x - 0.5) * 2.0));
        let bottom_bevel = smoothstep(0.84, 0.97, uv.y);
        var ebony = mix(vec3<f32>(0.024, 0.028, 0.040), vec3<f32>(0.11, 0.12, 0.155), bevel_x * (0.45 + 0.55 * (1.0 - uv.y)));
        ebony += vec3<f32>(0.08, 0.085, 0.11) * bottom_bevel * bevel_x;
        // Glossy top lacquer reflection + neighbor GI rim catchlight!
        ebony += refl_srgb * (0.28 * exp(-uv.y * 2.6) * bevel_x + 0.22 * bottom_bevel * bevel_x);
        ebony += in.spill.rgb * (side_rim * 0.55 + exp(-uv.y * 3.0) * 0.35) * in.spill.a;

        if pressed > 0.01 {
            let glow_grad = mix(0.98, 0.62, uv.y);
            let lit = mix(in.color.rgb * 0.92, vec3<f32>(1.0, 0.98, 0.94), 0.30 * exp(-uv.y * 3.5));
            ebony = mix(ebony, lit, pressed * glow_grad);
            ebony += in.color.rgb * bottom_bevel * pressed * 0.30;
        } else if sustained > 0.01 {
            let glow_grad = mix(0.70, 0.24, uv.y);
            ebony = mix(ebony, in.color.rgb * 0.85, sustained * glow_grad);
        }
        col = ebony;
    }

    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}
