//! Deterministic offline MP4 video export (streaming raw RGBA frames + Mujica
//! 24-bit WAV into `ffmpeg`) and dependency-free PNG frame export.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use mujica_core::project::Project;
use mujica_core::visual::VisualConfig;

use crate::particles::ParticleSystem;
use crate::scene::{SceneFrame, VisualTimeline, keyboard_layout, stage_metrics};
use crate::{ActiveBackend, RendererBackend, StageRenderer};

/// Locate an `ffmpeg` executable without bundling any GPL binaries into Mujica.
///
/// Search order:
/// 1. `MUJICA_FFMPEG` environment variable (explicit override)
/// 2. `PATH` (`ffmpeg` / `ffmpeg.exe`)
/// 3. Common Homebrew / system installation locations
pub fn find_ffmpeg() -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os("MUJICA_FFMPEG") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }
    let bin = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let cand = dir.join(bin);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let fallbacks: &[&str] = if cfg!(target_os = "macos") {
        &["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
    } else if cfg!(windows) {
        &[
            r"C:\ffmpeg\bin\ffmpeg.exe",
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        ]
    } else {
        &["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
    };
    fallbacks.iter().map(PathBuf::from).find(|p| p.is_file())
}

/// Write an RGBA8 image (`width * height * 4` bytes) to a PNG file.
pub fn write_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba.len() != expected {
        bail!(
            "RGBA buffer size mismatch: got {} bytes, expected {} ({}x{}x4)",
            rgba.len(),
            expected,
            width,
            height
        );
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
    }
    let file = std::fs::File::create(path)
        .with_context(|| format!("could not create {}", path.display()))?;
    let w = BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .context("could not write PNG header")?;
    writer
        .write_image_data(rgba)
        .context("could not write PNG pixels")?;
    Ok(())
}

/// Options controlling deterministic offline MP4 export.
#[derive(Clone, Debug)]
pub struct VideoExportOptions {
    pub visual: VisualConfig,
    /// Pre-rendered offline audio WAV to mux into the MP4 (typically 24-bit 48 kHz).
    pub audio_wav: PathBuf,
    /// Output `.mp4` destination path.
    pub output_mp4: PathBuf,
    /// Extra reverb/sustain tail appended after the last note (seconds).
    pub tail_secs: f64,
    /// Preferred renderer backend (`Auto` tries `wgpu`, falls back to CPU).
    pub backend: RendererBackend,
    /// Explicit `ffmpeg` executable override (defaults to [`find_ffmpeg`]).
    pub ffmpeg_path: Option<PathBuf>,
}

/// Progress update emitted during offline MP4 video export.
#[derive(Clone, Debug)]
pub struct ExportProgress {
    pub frame: u32,
    pub total_frames: u32,
    pub backend: ActiveBackend,
}

/// Summary returned after a successful MP4 video export.
#[derive(Clone, Debug)]
pub struct VideoExportStats {
    pub output_path: String,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub frames: u32,
    pub duration_secs: f64,
    pub backend: ActiveBackend,
}

/// Build the exact `ffmpeg` CLI arguments for deterministic H.264 + AAC MP4 muxing.
pub fn ffmpeg_args(
    width: u32,
    height: u32,
    fps: u32,
    audio_wav: &Path,
    output_mp4: &Path,
) -> Vec<std::ffi::OsString> {
    use std::ffi::OsString;
    vec![
        OsString::from("-y"),
        OsString::from("-hide_banner"),
        OsString::from("-loglevel"),
        OsString::from("error"),
        OsString::from("-f"),
        OsString::from("rawvideo"),
        OsString::from("-pix_fmt"),
        OsString::from("rgba"),
        OsString::from("-s"),
        OsString::from(format!("{width}x{height}")),
        OsString::from("-r"),
        OsString::from(fps.to_string()),
        OsString::from("-i"),
        OsString::from("pipe:0"),
        OsString::from("-i"),
        audio_wav.as_os_str().to_os_string(),
        OsString::from("-map"),
        OsString::from("0:v:0"),
        OsString::from("-map"),
        OsString::from("1:a:0"),
        OsString::from("-c:v"),
        OsString::from("libx264"),
        OsString::from("-pix_fmt"),
        OsString::from("yuv420p"),
        OsString::from("-preset"),
        OsString::from("medium"),
        OsString::from("-crf"),
        OsString::from("18"),
        OsString::from("-c:a"),
        OsString::from("aac"),
        OsString::from("-b:a"),
        OsString::from("256k"),
        OsString::from("-movflags"),
        OsString::from("+faststart"),
        OsString::from("-shortest"),
        output_mp4.as_os_str().to_os_string(),
    ]
}

/// Render `project` frame-by-frame at fixed `1 / fps` steps and stream raw RGBA
/// frames directly into `ffmpeg` to mux with `opts.audio_wav` into an MP4 file.
pub fn export_video_mp4(
    project: &Project,
    opts: &VideoExportOptions,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(ExportProgress),
) -> Result<VideoExportStats> {
    let ffmpeg = opts
        .ffmpeg_path
        .clone()
        .or_else(find_ffmpeg)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "ffmpeg not found — install ffmpeg (e.g. `winget install Gyan.FFmpeg` / `brew install ffmpeg` / `apt install ffmpeg`) or set MUJICA_FFMPEG"
            )
        })?;

    if !opts.audio_wav.is_file() {
        bail!(
            "audio WAV for video muxing does not exist: {}",
            opts.audio_wav.display()
        );
    }

    let mut cfg = opts.visual.clone();
    cfg.repair();
    let (width, height) = cfg.dimensions();
    let fps = cfg.fps;
    let timeline = VisualTimeline::from_project(project, &cfg);
    if timeline.notes.is_empty() && timeline.duration <= 0.0 {
        bail!("project has no audible notes to export");
    }
    let duration_secs = (timeline.duration + opts.tail_secs.max(0.0)).max(0.25);
    let total_frames = ((duration_secs * fps as f64).ceil() as u32).max(1);

    if opts.output_mp4.file_name().is_none() {
        bail!("{} has no file name", opts.output_mp4.display());
    }
    if let Some(parent) = opts.output_mp4.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
    }

    // Exclusively reserve a short, uniquely named sibling `.mp4` so concurrent
    // exports never collide and a cancelled/failed export never clobbers an
    // existing video.
    let mut tmp_guard = TempFileGuard::reserve_sibling_mp4(&opts.output_mp4)?;

    let mut renderer = StageRenderer::new(width, height, opts.backend)?;
    let active_backend = renderer.backend().clone();
    let (hit_y, _) = stage_metrics(width, height, cfg.aspect);
    let keys = keyboard_layout(width as f32);
    let mut particles = ParticleSystem::new();

    let mut cmd = Command::new(&ffmpeg);
    cmd.args(ffmpeg_args(
        width,
        height,
        fps,
        &opts.audio_wav,
        tmp_guard.path(),
    ))
    .stdin(Stdio::piped())
    .stdout(Stdio::null())
    .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to launch ffmpeg at {}", ffmpeg.display()))?;

    let mut stdin = child
        .stdin
        .take()
        .context("failed to open ffmpeg stdin pipe")?;
    let stderr_handle = child.stderr.take().map(|mut err_pipe| {
        std::thread::spawn(move || {
            let mut buf = String::new();
            let _ = err_pipe.read_to_string(&mut buf);
            buf
        })
    });

    let mut write_err: Option<anyhow::Error> = None;
    let mut cancelled = false;
    for frame in 0..total_frames {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let t = frame as f64 / fps as f64;
        particles.advance_to(t, &timeline, &cfg, width as f32, hit_y, &keys);
        let scene = SceneFrame::build(width, height, t, &timeline, &cfg, particles.instances());
        let rgba = match renderer.render_frame_rgba(&scene) {
            Ok(rgba) => rgba,
            Err(err) => {
                write_err = Some(err);
                break;
            }
        };
        if let Err(err) = stdin.write_all(&rgba) {
            write_err = Some(anyhow::anyhow!(
                "ffmpeg pipe write failed at frame {frame}: {err}"
            ));
            break;
        }
        if frame == 0 || frame + 1 == total_frames || frame % (fps / 4).max(1) == 0 {
            on_progress(ExportProgress {
                frame: frame + 1,
                total_frames,
                backend: active_backend.clone(),
            });
        }
    }

    // Close stdin so ffmpeg flushes its encoder and exits cleanly.
    drop(stdin);

    if cancelled || cancel.load(Ordering::Relaxed) {
        let _ = child.kill();
        let _ = child.wait();
        if let Some(h) = stderr_handle {
            let _ = h.join();
        }
        bail!("video export cancelled");
    }

    // Poll child exit while observing cancellation so cancelling during encoder
    // flush / `+faststart` remux aborts promptly instead of overwriting output.
    let status = loop {
        if let Some(status) = child
            .try_wait()
            .context("failed polling ffmpeg process status")?
        {
            break status;
        }
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            bail!("video export cancelled");
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    let stderr_text = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if let Some(err) = write_err {
        if stderr_text.trim().is_empty() {
            return Err(err);
        }
        bail!("{err} (ffmpeg: {})", stderr_text.trim());
    }
    if !status.success() {
        let detail = stderr_text.trim();
        if detail.is_empty() {
            bail!("ffmpeg exited with status {status}");
        }
        bail!("ffmpeg failed ({status}): {detail}");
    }

    if cancel.load(Ordering::Relaxed) {
        bail!("video export cancelled");
    }

    // Atomically replace any existing destination directly without deleting it
    // first so a failed rename preserves the previous export intact.
    std::fs::rename(tmp_guard.path(), &opts.output_mp4).with_context(|| {
        format!(
            "failed to move encoded video {} -> {}",
            tmp_guard.path().display(),
            opts.output_mp4.display()
        )
    })?;
    tmp_guard.disarm();

    Ok(VideoExportStats {
        output_path: opts.output_mp4.display().to_string(),
        width,
        height,
        fps,
        frames: total_frames,
        duration_secs,
        backend: active_backend,
    })
}

/// RAII guard for a uniquely reserved sibling temporary file. Removes the temp
/// file automatically on any early return unless [`Self::disarm`] is called.
struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn reserve_sibling_mp4(target: &Path) -> Result<Self> {
        static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
        let mut last_err = None;
        for _ in 0..16 {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(NEXT_TMP.fetch_add(1, Ordering::Relaxed));
            h.write_u32(std::process::id());
            h.write_u128(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
            );
            let tmp = target.with_file_name(format!(".mujica-{:016x}.mp4", h.finish()));
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)
            {
                Ok(_file) => return Ok(Self { path: Some(tmp) }),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_err = Some(err);
                }
                Err(err) => {
                    return Err(err)
                        .with_context(|| format!("could not reserve {}", tmp.display()));
                }
            }
        }
        Err(last_err.expect("16 attempts")).context("could not allocate temporary export file")
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("temp file guard still armed")
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use mujica_core::project::{Note, Project, Region};
    use mujica_core::visual::{AspectPreset, VideoResolution, VisualConfig};

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("mujica-vis-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn tiny_project() -> Project {
        let mut p = Project::empty();
        let rid = p.alloc();
        let nid = p.alloc();
        p.tracks[0].regions.push(Region {
            id: rid,
            name: "Hit".to_string(),
            start: 0,
            len: 240,
            notes: vec![Note {
                id: nid,
                key: 60,
                velocity: 100,
                start: 0,
                len: 240,
                hand: None,
                voice: 0,
            }],
            controls: Vec::new(),
        });
        p
    }

    #[test]
    fn ffmpeg_args_encode_h264_yuv420p_aac_faststart() {
        let args: Vec<String> =
            ffmpeg_args(1080, 1920, 60, Path::new("mix.wav"), Path::new("out.mp4"))
                .into_iter()
                .map(|s| s.to_string_lossy().into_owned())
                .collect();
        assert!(args.contains(&"1080x1920".to_string()));
        assert!(args.contains(&"60".to_string()));
        assert!(args.contains(&"libx264".to_string()));
        assert!(args.contains(&"yuv420p".to_string()));
        assert!(args.contains(&"+faststart".to_string()));
        assert!(args.contains(&"aac".to_string()));
        assert_eq!(args.last().map(String::as_str), Some("out.mp4"));
    }

    #[test]
    fn export_video_mp4_streams_exact_bytes_and_handles_cancel() {
        let dir = unique_tmp_dir("pipe");
        let wav = dir.join("mix.wav");
        std::fs::write(&wav, b"RIFFfakeWAVE").unwrap();
        let out_mp4 = dir.join("stage.mp4");

        // Create a tiny cross-platform mock ffmpeg executable that drains raw
        // binary stdin and writes the exact received byte count to the target
        // output file (the final CLI argument).
        #[cfg(windows)]
        let mock_ffmpeg = {
            let p = dir.join("mock-ffmpeg.cmd");
            std::fs::write(
                &p,
                "@echo off\r\nsetlocal\r\n:loop\r\nif \"%~2\"==\"\" goto done\r\nshift\r\ngoto loop\r\n:done\r\nset \"MUJICA_OUT=%~1\"\r\npowershell -NoProfile -Command \"$in=[Console]::OpenStandardInput(); $buf=New-Object byte[] 65536; [long]$n=0; while(($r=$in.Read($buf,0,$buf.Length)) -gt 0){$n+=$r}; [IO.File]::WriteAllText($env:MUJICA_OUT, $n.ToString())\"\r\nexit /b %ERRORLEVEL%\r\n",
            )
            .unwrap();
            p
        };
        #[cfg(not(windows))]
        let mock_ffmpeg = {
            use std::os::unix::fs::PermissionsExt;
            let p = dir.join("mock-ffmpeg.sh");
            std::fs::write(
                &p,
                "#!/bin/sh\nout=\"\"\nfor a in \"$@\"; do out=\"$a\"; done\nwc -c | tr -d ' \\n' > \"$out\"\n",
            )
            .unwrap();
            let mut perms = std::fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&p, perms).unwrap();
            p
        };

        let project = tiny_project();
        let cfg = VisualConfig {
            aspect: AspectPreset::Landscape16x9,
            resolution: VideoResolution::Hd720,
            fps: 24,
            ..VisualConfig::default()
        };

        // 1. Pre-cancelled export aborts immediately and leaves no output file.
        let pre_cancel = AtomicBool::new(true);
        let opts = VideoExportOptions {
            visual: cfg.clone(),
            audio_wav: wav.clone(),
            output_mp4: out_mp4.clone(),
            tail_secs: 0.0,
            backend: RendererBackend::Cpu,
            ffmpeg_path: Some(mock_ffmpeg.clone()),
        };
        let err = export_video_mp4(&project, &opts, &pre_cancel, |_| {}).unwrap_err();
        assert!(err.to_string().contains("cancelled"), "err={err:#}");
        assert!(!out_mp4.exists(), "cancelled export must not leave output");

        // 2. Normal export streams exact RGBA frame bytes to mock ffmpeg and atomically creates out_mp4.
        let cancel = AtomicBool::new(false);
        let mut reported = 0u32;
        let stats = export_video_mp4(&project, &opts, &cancel, |p| {
            reported = reported.max(p.frame);
        })
        .unwrap();
        assert!(out_mp4.is_file(), "expected output file after export");
        assert_eq!(stats.width, 1280);
        assert_eq!(stats.height, 720);
        assert_eq!(stats.fps, 24);
        assert!(stats.frames >= 6 && reported == stats.frames);
        let received_bytes: u64 = std::fs::read_to_string(&out_mp4)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let expected_bytes = u64::from(stats.frames) * 1280 * 720 * 4;
        assert_eq!(received_bytes, expected_bytes);

        // 3. Re-exporting over an existing file preserves the previous export
        //    on cancellation and atomically replaces it on success, while
        //    concurrent exports allocate distinct sibling temp files and leave
        //    no temp artifacts behind.
        std::fs::write(&out_mp4, b"previous-export").unwrap();
        let err = export_video_mp4(&project, &opts, &pre_cancel, |_| {}).unwrap_err();
        assert!(err.to_string().contains("cancelled"), "err={err:#}");
        assert_eq!(
            std::fs::read(&out_mp4).unwrap(),
            b"previous-export",
            "cancelled export must preserve existing output"
        );

        let g1 = TempFileGuard::reserve_sibling_mp4(&out_mp4).unwrap();
        let g2 = TempFileGuard::reserve_sibling_mp4(&out_mp4).unwrap();
        assert_ne!(g1.path(), g2.path(), "concurrent temp paths must be unique");
        let p1 = g1.path().to_path_buf();
        let p2 = g2.path().to_path_buf();
        drop((g1, g2));
        assert!(
            !p1.exists() && !p2.exists(),
            "guards must clean up temp files"
        );

        let handles: Vec<_> = (0..2)
            .map(|_| {
                let project = project.clone();
                let opts = opts.clone();
                std::thread::spawn(move || {
                    let cancel = AtomicBool::new(false);
                    export_video_mp4(&project, &opts, &cancel, |_| {})
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap().unwrap();
        }
        assert_eq!(
            std::fs::read_to_string(&out_mp4)
                .unwrap()
                .trim()
                .parse::<u64>()
                .unwrap(),
            expected_bytes
        );
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".mujica-"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "unexpected leftover temp files: {leftovers:?}"
        );

        // 4. Cancellation triggered during ffmpeg finalization (after the final
        //    frame has been piped and while the encoder is flushing) aborts the
        //    export, cleans up the temp file, and preserves the existing output.
        #[cfg(windows)]
        let slow_finalize_ffmpeg = {
            let p = dir.join("mock-ffmpeg-slow.cmd");
            std::fs::write(
                &p,
                "@echo off\r\nsetlocal\r\n:loop\r\nif \"%~2\"==\"\" goto done\r\nshift\r\ngoto loop\r\n:done\r\nset \"MUJICA_OUT=%~1\"\r\npowershell -NoProfile -Command \"$in=[Console]::OpenStandardInput(); $buf=New-Object byte[] 65536; while($in.Read($buf,0,$buf.Length) -gt 0){}; Start-Sleep -Milliseconds 1500; if (Test-Path $env:MUJICA_OUT) { [IO.File]::WriteAllText($env:MUJICA_OUT, 'should-not-publish') }\"\r\nexit /b %ERRORLEVEL%\r\n",
            )
            .unwrap();
            p
        };
        #[cfg(not(windows))]
        let slow_finalize_ffmpeg = {
            use std::os::unix::fs::PermissionsExt;
            let p = dir.join("mock-ffmpeg-slow.sh");
            std::fs::write(
                &p,
                "#!/bin/sh\nout=\"\"\nfor a in \"$@\"; do out=\"$a\"; done\ncat > /dev/null\nsleep 1.5\nprintf 'should-not-publish' > \"$out\"\n",
            )
            .unwrap();
            let mut perms = std::fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&p, perms).unwrap();
            p
        };

        std::fs::write(&out_mp4, b"keep-existing-mp4").unwrap();
        let late_cancel = std::sync::Arc::new(AtomicBool::new(false));
        let cancel_on_finalize = std::sync::Arc::clone(&late_cancel);
        let slow_opts = VideoExportOptions {
            ffmpeg_path: Some(slow_finalize_ffmpeg),
            ..opts
        };
        let err = export_video_mp4(&project, &slow_opts, &late_cancel, move |p| {
            if p.frame == p.total_frames {
                let c = std::sync::Arc::clone(&cancel_on_finalize);
                std::thread::spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(80));
                    c.store(true, Ordering::Relaxed);
                });
            }
        })
        .unwrap_err();
        assert!(err.to_string().contains("cancelled"), "err={err:#}");
        assert_eq!(
            std::fs::read(&out_mp4).unwrap(),
            b"keep-existing-mp4",
            "cancelling during ffmpeg finalization must preserve existing destination"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".mujica-"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "leftover temp files after finalization cancel: {leftovers:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
