//! Pure `wgpu` offscreen & `TextureView` visual renderer (`mujica-visual`).
//!
//! Renders a [`SceneFrame`] through a 5-pass HDR + Bloom + Concert Keyboard
//! pipeline in WGSL. Exposes both [`GpuRenderer::render_to_view`] (matching
//! `docs/architecture.md` §2.8) and [`GpuRenderer::render_frame_rgba`] for
//! deterministic headless MP4/PNG export.

use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};

use crate::particles::ParticleInstance;
use crate::scene::{BeatLineInstance, GlowInstance, KeyInstance, NoteInstance, SceneFrame};

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StageUniforms {
    dims: [f32; 4],
    fx: [f32; 4],
    anim: [f32; 4],
    bg_top: [f32; 4],
    bg_mid: [f32; 4],
    bg_bottom: [f32; 4],
    spotlight: [f32; 4],
    hit_line_col: [f32; 4],
    sustain_col: [f32; 4],
    bar_col: [f32; 4],
    beat_col: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurUniforms {
    dir: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeUniforms {
    params: [f32; 4],
}

struct BloomTier {
    _a_tex: wgpu::Texture,
    a_view: wgpu::TextureView,
    _b_tex: wgpu::Texture,
    b_view: wgpu::TextureView,
    _blur_h_buf: wgpu::Buffer,
    _blur_v_buf: wgpu::Buffer,
    blur_h_bg: wgpu::BindGroup,
    blur_v_bg: wgpu::BindGroup,
}

impl BloomTier {
    fn new(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        sampler: &wgpu::Sampler,
        blur_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        let (a_tex, a_view) = create_render_texture(
            device,
            &format!("{label}-a"),
            w,
            h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (b_tex, b_view) = create_render_texture(
            device,
            &format!("{label}-b"),
            w,
            h,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let blur_h_buf = create_init_uniform(
            device,
            &format!("{label}-blur-h"),
            &BlurUniforms {
                dir: [1.0 / w as f32, 0.0, 0.0, 0.0],
            },
        );
        let blur_v_buf = create_init_uniform(
            device,
            &format!("{label}-blur-v"),
            &BlurUniforms {
                dir: [0.0, 1.0 / h as f32, 0.0, 0.0],
            },
        );
        let blur_h_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}-blur-h-bg")),
            layout: blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: blur_h_buf.as_entire_binding(),
                },
            ],
        });
        let blur_v_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}-blur-v-bg")),
            layout: blur_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: blur_v_buf.as_entire_binding(),
                },
            ],
        });
        Self {
            _a_tex: a_tex,
            a_view,
            _b_tex: b_tex,
            b_view,
            _blur_h_buf: blur_h_buf,
            _blur_v_buf: blur_v_buf,
            blur_h_bg,
            blur_v_bg,
        }
    }

    fn blur_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        iterations: usize,
    ) {
        for _ in 0..iterations {
            fullscreen_pass(
                encoder,
                "bloom-blur-h",
                &self.b_view,
                pipeline,
                &self.blur_h_bg,
            );
            fullscreen_pass(
                encoder,
                "bloom-blur-v",
                &self.a_view,
                pipeline,
                &self.blur_v_bg,
            );
        }
    }
}

/// Pure `wgpu` renderer for SeeMusic Pro concert piano visuals.
pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    width: u32,
    height: u32,
    target_format: wgpu::TextureFormat,

    // Offscreen HDR scene & 3-octave (1/2, 1/4, 1/8) cinema bloom pyramid.
    _scene_tex: wgpu::Texture,
    scene_view: wgpu::TextureView,
    bloom_h: BloomTier,
    bloom_q: BloomTier,
    bloom_e: BloomTier,

    // Offscreen RGBA8 readback target & staging buffer for headless export.
    output_tex: wgpu::Texture,
    output_view: wgpu::TextureView,
    readback_buf: wgpu::Buffer,
    padded_bytes_per_row: u32,

    // Retained layouts/sampler for fast zero-recompile resize.
    sampler: wgpu::Sampler,
    extract_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,
    key_refl_bgl: wgpu::BindGroupLayout,

    // Uniform buffers & bind groups.
    stage_buf: wgpu::Buffer,
    stage_bg: wgpu::BindGroup,
    bloom_extract_bg: wgpu::BindGroup,
    bloom_down_q_bg: wgpu::BindGroup,
    bloom_down_e_bg: wgpu::BindGroup,
    comp_buf: wgpu::Buffer,
    comp_bg: wgpu::BindGroup,
    key_refl_bg: wgpu::BindGroup,

    // Pipelines.
    backdrop_pipeline: wgpu::RenderPipeline,
    beat_pipeline: wgpu::RenderPipeline,
    note_pipeline: wgpu::RenderPipeline,
    glow_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    bloom_extract_pipeline: wgpu::RenderPipeline,
    bloom_downsample_pipeline: wgpu::RenderPipeline,
    bloom_blur_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    key_pipeline: wgpu::RenderPipeline,

    // Reusable dynamic instance buffers (grown on demand).
    beat_buf: DynamicInstanceBuffer<BeatLineInstance>,
    note_buf: DynamicInstanceBuffer<NoteInstance>,
    glow_buf: DynamicInstanceBuffer<GlowInstance>,
    particle_buf: DynamicInstanceBuffer<ParticleInstance>,
    key_buf: DynamicInstanceBuffer<KeyInstance>,
}

struct DynamicInstanceBuffer<T: Pod> {
    buf: wgpu::Buffer,
    capacity: usize,
    _marker: std::marker::PhantomData<T>,
}

impl<T: Pod> DynamicInstanceBuffer<T> {
    fn new(device: &wgpu::Device, label: &str, capacity: usize) -> Self {
        let cap = capacity.max(1);
        let size = (cap * std::mem::size_of::<T>()) as u64;
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buf,
            capacity: cap,
            _marker: std::marker::PhantomData,
        }
    }

    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        data: &[T],
    ) -> u32 {
        if data.is_empty() {
            return 0;
        }
        if data.len() > self.capacity {
            let new_cap = data.len().next_power_of_two().max(self.capacity * 2);
            self.buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (new_cap * std::mem::size_of::<T>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity = new_cap;
        }
        queue.write_buffer(&self.buf, 0, bytemuck::cast_slice(data));
        data.len() as u32
    }
}

impl GpuRenderer {
    /// Initialize a headless `wgpu` renderer targeting `Rgba8Unorm` output.
    ///
    /// Tries a high-performance hardware adapter first, then falls back to a
    /// software adapter (such as DX12 WARP on Windows or Lavapipe on Linux).
    pub fn new(width: u32, height: u32) -> Result<Self> {
        Self::new_with_format(width, height, wgpu::TextureFormat::Rgba8Unorm)
    }

    /// Initialize a `wgpu` renderer with a specific final target texture format.
    pub fn new_with_format(
        width: u32,
        height: u32,
        target_format: wgpu::TextureFormat,
    ) -> Result<Self> {
        let width = width.max(2);
        let height = height.max(2);
        // Serialize DX12/WARP/Vulkan loader + device creation across threads:
        // Windows DXGI/WARP can crash with STATUS_ACCESS_VIOLATION if two
        // threads initialize adapters/devices simultaneously (e.g. live preview
        // alongside offline export, or parallel unit tests).
        static GPU_INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let (adapter_name, device, queue) = {
            let _guard = GPU_INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::PRIMARY,
                ..Default::default()
            });

            let adapter = pollster::block_on(request_best_adapter(&instance))?;
            let info = adapter.get_info();
            let adapter_name = format!("{} ({:?})", info.name, info.backend);

            let (device, queue) =
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                    label: Some("mujica-visual-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits:
                        wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                    ..Default::default()
                }))
                .map_err(|err| anyhow!("wgpu device creation failed on {adapter_name}: {err}"))?;
            (adapter_name, device, queue)
        };

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mujica-visual-shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mujica-visual-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Offscreen HDR scene and output textures.
        let (scene_tex, scene_view) = create_render_texture(
            &device,
            "mujica-scene-hdr",
            width,
            height,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let (output_tex, output_view) = create_render_texture(
            &device,
            "mujica-output",
            width,
            height,
            target_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );

        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bpr.div_ceil(align) * align;
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mujica-readback"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        // Uniform buffers & bind group layouts.
        let stage_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stage-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let stage_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stage-uniforms"),
            size: std::mem::size_of::<StageUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stage_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stage-bg"),
            layout: &stage_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: stage_buf.as_entire_binding(),
            }],
        });

        let extract_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("extract-bgl"),
            entries: &[tex_entry(0), sampler_entry(1)],
        });
        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur-bgl"),
            entries: &[
                tex_entry(0),
                sampler_entry(1),
                uniform_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });

        // 3-octave cinema bloom pyramid (1/2, 1/4, 1/8 resolution).
        let bloom_h = BloomTier::new(
            &device,
            "mujica-bloom-half",
            width / 2,
            height / 2,
            &sampler,
            &blur_bgl,
        );
        let bloom_q = BloomTier::new(
            &device,
            "mujica-bloom-quarter",
            width / 4,
            height / 4,
            &sampler,
            &blur_bgl,
        );
        let bloom_e = BloomTier::new(
            &device,
            "mujica-bloom-eighth",
            width / 8,
            height / 8,
            &sampler,
            &blur_bgl,
        );

        let bloom_extract_bg =
            create_tex_sampler_bg(&device, "extract-bg", &extract_bgl, &scene_view, &sampler);
        let bloom_down_q_bg = create_tex_sampler_bg(
            &device,
            "bloom-down-q-bg",
            &extract_bgl,
            &bloom_h.a_view,
            &sampler,
        );
        let bloom_down_e_bg = create_tex_sampler_bg(
            &device,
            "bloom-down-e-bg",
            &extract_bgl,
            &bloom_q.a_view,
            &sampler,
        );

        let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("comp-bgl"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                tex_entry(2),
                tex_entry(3),
                sampler_entry(4),
                uniform_entry(5, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let comp_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("comp-uniforms"),
            size: std::mem::size_of::<CompositeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let comp_bg = create_comp_bg(
            &device,
            &comp_bgl,
            &scene_view,
            &bloom_h.a_view,
            &bloom_q.a_view,
            &bloom_e.a_view,
            &sampler,
            &comp_buf,
        );

        let key_refl_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("key-refl-bgl"),
            entries: &[tex_entry(0), tex_entry(1), sampler_entry(2)],
        });
        let key_refl_bg = create_key_refl_bg(
            &device,
            &key_refl_bgl,
            &scene_view,
            &bloom_h.a_view,
            &sampler,
        );

        // Pipeline layouts & render pipelines.
        let stage_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stage-pl"),
            bind_group_layouts: &[&stage_bgl],
            push_constant_ranges: &[],
        });
        let key_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("key-pl"),
            bind_group_layouts: &[&stage_bgl, &key_refl_bgl],
            push_constant_ranges: &[],
        });
        let extract_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("extract-pl"),
            bind_group_layouts: &[&extract_bgl],
            push_constant_ranges: &[],
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blur-pl"),
            bind_group_layouts: &[&blur_bgl],
            push_constant_ranges: &[],
        });
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("comp-pl"),
            bind_group_layouts: &[&comp_bgl],
            push_constant_ranges: &[],
        });

        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::OVER,
        };

        let backdrop_pipeline = make_pipeline(
            &device,
            "backdrop",
            &stage_pl,
            &shader,
            "vs_fullscreen",
            "fs_backdrop",
            &[],
            HDR_FORMAT,
            None,
        );
        let beat_pipeline = make_pipeline(
            &device,
            "beats",
            &stage_pl,
            &shader,
            "vs_beat",
            "fs_beat",
            &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<BeatLineInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 0,
                }],
            }],
            HDR_FORMAT,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let vec4x3_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 2,
            },
        ];
        let vec4x3_layout = wgpu::VertexBufferLayout {
            array_stride: 48,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &vec4x3_attrs,
        };
        let vec4x4_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 16,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 32,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 48,
                shader_location: 3,
            },
        ];
        let vec4x4_layout = wgpu::VertexBufferLayout {
            array_stride: 64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &vec4x4_attrs,
        };
        let note_pipeline = make_pipeline(
            &device,
            "notes",
            &stage_pl,
            &shader,
            "vs_note",
            "fs_note",
            std::slice::from_ref(&vec4x3_layout),
            HDR_FORMAT,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let glow_pipeline = make_pipeline(
            &device,
            "glows",
            &stage_pl,
            &shader,
            "vs_glow",
            "fs_glow",
            std::slice::from_ref(&vec4x3_layout),
            HDR_FORMAT,
            Some(additive_blend),
        );
        let particle_pipeline = make_pipeline(
            &device,
            "particles",
            &stage_pl,
            &shader,
            "vs_particle",
            "fs_particle",
            std::slice::from_ref(&vec4x3_layout),
            HDR_FORMAT,
            Some(additive_blend),
        );
        let bloom_extract_pipeline = make_pipeline(
            &device,
            "bloom-extract",
            &extract_pl,
            &shader,
            "vs_fullscreen",
            "fs_bloom_extract",
            &[],
            HDR_FORMAT,
            None,
        );
        let bloom_downsample_pipeline = make_pipeline(
            &device,
            "bloom-downsample",
            &extract_pl,
            &shader,
            "vs_fullscreen",
            "fs_bloom_downsample",
            &[],
            HDR_FORMAT,
            None,
        );
        let bloom_blur_pipeline = make_pipeline(
            &device,
            "bloom-blur",
            &blur_pl,
            &shader,
            "vs_fullscreen",
            "fs_bloom_blur",
            &[],
            HDR_FORMAT,
            None,
        );
        let composite_pipeline = make_pipeline(
            &device,
            "composite",
            &comp_pl,
            &shader,
            "vs_fullscreen",
            "fs_composite",
            &[],
            target_format,
            None,
        );
        let key_pipeline = make_pipeline(
            &device,
            "keys",
            &key_pl,
            &shader,
            "vs_key",
            "fs_key",
            &[vec4x4_layout],
            target_format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );

        Ok(Self {
            beat_buf: DynamicInstanceBuffer::new(&device, "beat-instances", 64),
            note_buf: DynamicInstanceBuffer::new(&device, "note-instances", 512),
            glow_buf: DynamicInstanceBuffer::new(&device, "glow-instances", 512),
            particle_buf: DynamicInstanceBuffer::new(&device, "particle-instances", 2048),
            key_buf: DynamicInstanceBuffer::new(&device, "key-instances", 96),
            device,
            queue,
            adapter_name,
            width,
            height,
            target_format,
            _scene_tex: scene_tex,
            scene_view,
            bloom_h,
            bloom_q,
            bloom_e,
            output_tex,
            output_view,
            readback_buf,
            padded_bytes_per_row,
            sampler,
            extract_bgl,
            blur_bgl,
            comp_bgl,
            key_refl_bgl,
            stage_buf,
            stage_bg,
            bloom_extract_bg,
            bloom_down_q_bg,
            bloom_down_e_bg,
            comp_buf,
            comp_bg,
            key_refl_bg,
            backdrop_pipeline,
            beat_pipeline,
            note_pipeline,
            glow_pipeline,
            particle_pipeline,
            bloom_extract_pipeline,
            bloom_downsample_pipeline,
            bloom_blur_pipeline,
            composite_pipeline,
            key_pipeline,
        })
    }

    /// Recreate only the size-dependent render targets, readback buffer, and
    /// texture bind groups while reusing the `wgpu::Device` and compiled WGSL
    /// pipelines (no-op if dimensions are unchanged).
    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(2);
        let height = height.max(2);
        if self.width == width && self.height == height {
            return;
        }
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let (scene_tex, scene_view) = create_render_texture(
            &self.device,
            "mujica-scene-hdr",
            width,
            height,
            HDR_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let bloom_h = BloomTier::new(
            &self.device,
            "mujica-bloom-half",
            width / 2,
            height / 2,
            &self.sampler,
            &self.blur_bgl,
        );
        let bloom_q = BloomTier::new(
            &self.device,
            "mujica-bloom-quarter",
            width / 4,
            height / 4,
            &self.sampler,
            &self.blur_bgl,
        );
        let bloom_e = BloomTier::new(
            &self.device,
            "mujica-bloom-eighth",
            width / 8,
            height / 8,
            &self.sampler,
            &self.blur_bgl,
        );
        let (output_tex, output_view) = create_render_texture(
            &self.device,
            "mujica-output",
            width,
            height,
            self.target_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );

        let unpadded_bpr = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bpr.div_ceil(align) * align;
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mujica-readback"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        self.bloom_extract_bg = create_tex_sampler_bg(
            &self.device,
            "extract-bg",
            &self.extract_bgl,
            &scene_view,
            &self.sampler,
        );
        self.bloom_down_q_bg = create_tex_sampler_bg(
            &self.device,
            "bloom-down-q-bg",
            &self.extract_bgl,
            &bloom_h.a_view,
            &self.sampler,
        );
        self.bloom_down_e_bg = create_tex_sampler_bg(
            &self.device,
            "bloom-down-e-bg",
            &self.extract_bgl,
            &bloom_q.a_view,
            &self.sampler,
        );
        self.comp_bg = create_comp_bg(
            &self.device,
            &self.comp_bgl,
            &scene_view,
            &bloom_h.a_view,
            &bloom_q.a_view,
            &bloom_e.a_view,
            &self.sampler,
            &self.comp_buf,
        );
        self.key_refl_bg = create_key_refl_bg(
            &self.device,
            &self.key_refl_bgl,
            &scene_view,
            &bloom_h.a_view,
            &self.sampler,
        );

        self.width = width;
        self.height = height;
        self._scene_tex = scene_tex;
        self.scene_view = scene_view;
        self.bloom_h = bloom_h;
        self.bloom_q = bloom_q;
        self.bloom_e = bloom_e;
        self.output_tex = output_tex;
        self.output_view = output_view;
        self.readback_buf = readback_buf;
        self.padded_bytes_per_row = padded_bytes_per_row;
    }

    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    /// Render `scene` directly into any caller-owned `wgpu::TextureView`
    /// (`docs/architecture.md` §2.8).
    pub fn render_to_view(&mut self, scene: &SceneFrame, target: &wgpu::TextureView) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mujica-visual-encoder"),
            });
        self.encode_frame(&mut encoder, scene, target);
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// Render `scene` offscreen and read back tightly packed RGBA8 pixels
    /// (`width * height * 4` bytes, top-to-bottom).
    pub fn render_frame_rgba(&mut self, scene: &SceneFrame) -> Result<Vec<u8>> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mujica-visual-offscreen"),
            });
        let output_view = self.output_view.clone();
        self.encode_frame(&mut encoder, scene, &output_view);

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.output_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .context("GPU readback channel closed")?
            .context("GPU staging buffer map failed")?;

        let mapped = slice.get_mapped_range();
        let row_bytes = (self.width * 4) as usize;
        let stride = self.padded_bytes_per_row as usize;
        let mut out = vec![0u8; row_bytes * self.height as usize];
        for row in 0..self.height as usize {
            let src = &mapped[row * stride..row * stride + row_bytes];
            let dst = &mut out[row * row_bytes..(row + 1) * row_bytes];
            dst.copy_from_slice(src);
        }
        drop(mapped);
        self.readback_buf.unmap();
        Ok(out)
    }

    fn encode_frame(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneFrame,
        target: &wgpu::TextureView,
    ) {
        let p = &scene.palette;
        let uniforms = StageUniforms {
            dims: [
                scene.width as f32,
                scene.height as f32,
                scene.hit_y,
                scene.keyboard_h,
            ],
            fx: [
                scene.glow_intensity,
                scene.bloom_strength,
                scene.sustain_energy,
                scene.hit_line_energy,
            ],
            anim: [scene.time as f32, 0.0, 0.0, 0.0],
            bg_top: [p.bg_top[0], p.bg_top[1], p.bg_top[2], 1.0],
            bg_mid: [p.bg_mid[0], p.bg_mid[1], p.bg_mid[2], 1.0],
            bg_bottom: [p.bg_bottom[0], p.bg_bottom[1], p.bg_bottom[2], 1.0],
            spotlight: [p.spotlight[0], p.spotlight[1], p.spotlight[2], 1.0],
            hit_line_col: [p.hit_line[0], p.hit_line[1], p.hit_line[2], 1.0],
            sustain_col: [p.sustain_tint[0], p.sustain_tint[1], p.sustain_tint[2], 1.0],
            bar_col: p.bar_line,
            beat_col: p.beat_line,
        };
        self.queue
            .write_buffer(&self.stage_buf, 0, bytemuck::bytes_of(&uniforms));

        let comp = CompositeUniforms {
            params: [scene.bloom_strength, 1.12, 0.0, 0.0],
        };
        self.queue
            .write_buffer(&self.comp_buf, 0, bytemuck::bytes_of(&comp));

        let beat_count = self.beat_buf.upload(
            &self.device,
            &self.queue,
            "beat-instances",
            &scene.beat_lines,
        );
        let note_count =
            self.note_buf
                .upload(&self.device, &self.queue, "note-instances", &scene.notes);
        let glow_count =
            self.glow_buf
                .upload(&self.device, &self.queue, "glow-instances", &scene.glows);
        let particle_count = self.particle_buf.upload(
            &self.device,
            &self.queue,
            "particle-instances",
            &scene.particles,
        );
        let keys = scene.key_instances();
        let key_count = self
            .key_buf
            .upload(&self.device, &self.queue, "key-instances", &keys);

        // Pass 1: HDR scene (backdrop -> beat grid -> notes -> additive glows -> additive particles).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene-hdr-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &self.stage_bg, &[]);
            pass.set_pipeline(&self.backdrop_pipeline);
            pass.draw(0..3, 0..1);

            if beat_count > 0 {
                pass.set_pipeline(&self.beat_pipeline);
                pass.set_vertex_buffer(0, self.beat_buf.buf.slice(..));
                pass.draw(0..6, 0..beat_count);
            }
            if note_count > 0 {
                pass.set_pipeline(&self.note_pipeline);
                pass.set_vertex_buffer(0, self.note_buf.buf.slice(..));
                pass.draw(0..6, 0..note_count);
            }
            if glow_count > 0 {
                pass.set_pipeline(&self.glow_pipeline);
                pass.set_vertex_buffer(0, self.glow_buf.buf.slice(..));
                pass.draw(0..6, 0..glow_count);
            }
            if particle_count > 0 {
                pass.set_pipeline(&self.particle_pipeline);
                pass.set_vertex_buffer(0, self.particle_buf.buf.slice(..));
                pass.draw(0..6, 0..particle_count);
            }
        }

        // Pass 2: Half-res bright-pass extract + 2x separable blur (tight halo).
        fullscreen_pass(
            encoder,
            "bloom-extract-pass",
            &self.bloom_h.a_view,
            &self.bloom_extract_pipeline,
            &self.bloom_extract_bg,
        );
        self.bloom_h
            .blur_pass(encoder, &self.bloom_blur_pipeline, 2);

        // Pass 3: Quarter-res downsample + 2x separable blur (mid concert aura).
        fullscreen_pass(
            encoder,
            "bloom-down-q-pass",
            &self.bloom_q.a_view,
            &self.bloom_downsample_pipeline,
            &self.bloom_down_q_bg,
        );
        self.bloom_q
            .blur_pass(encoder, &self.bloom_blur_pipeline, 2);

        // Pass 4: Eighth-res downsample + 2x separable blur (wide cinema atmospheric haze).
        fullscreen_pass(
            encoder,
            "bloom-down-e-pass",
            &self.bloom_e.a_view,
            &self.bloom_downsample_pipeline,
            &self.bloom_down_e_bg,
        );
        self.bloom_e
            .blur_pass(encoder, &self.bloom_blur_pipeline, 2);

        // Pass 5: 3-octave ACES filmic composite + concert-grand 88-key keyboard with reflections.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite-and-keyboard-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.comp_bg, &[]);
            pass.draw(0..3, 0..1);

            if key_count > 0 {
                pass.set_pipeline(&self.key_pipeline);
                pass.set_bind_group(0, &self.stage_bg, &[]);
                pass.set_bind_group(1, &self.key_refl_bg, &[]);
                pass.set_vertex_buffer(0, self.key_buf.buf.slice(..));
                pass.draw(0..6, 0..key_count);
            }
        }
    }
}

fn create_tex_sampler_bg(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

#[allow(clippy::too_many_arguments)]
fn create_comp_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene_view: &wgpu::TextureView,
    bloom_h: &wgpu::TextureView,
    bloom_q: &wgpu::TextureView,
    bloom_e: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    comp_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("comp-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(bloom_h),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(bloom_q),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(bloom_e),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: comp_buf.as_entire_binding(),
            },
        ],
    })
}

fn create_key_refl_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene_view: &wgpu::TextureView,
    bloom_h: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("key-refl-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(bloom_h),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

async fn request_best_adapter(instance: &wgpu::Instance) -> Result<wgpu::Adapter> {
    if let Ok(adapter) = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
    {
        return Ok(adapter);
    }
    instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: true,
        })
        .await
        .map_err(|err| anyhow!("no usable wgpu hardware or fallback adapter found: {err}"))
}

fn create_render_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_init_uniform<T: Pod>(device: &wgpu::Device, label: &str, val: &T) -> wgpu::Buffer {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: true,
    });
    buf.slice(..)
        .get_mapped_range_mut()
        .copy_from_slice(bytemuck::bytes_of(val));
    buf.unmap();
    buf
}

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    buffers: &[wgpu::VertexBufferLayout<'_>],
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

fn fullscreen_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.draw(0..3, 0..1);
}
