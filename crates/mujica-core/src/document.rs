//! The `.mujica` project file: the [`Project`] plus each plugin's state.
//!
//! JSON, so it diffs and survives hand edits. Plugin states are opaque blobs
//! (Kontakt's runs to megabytes) and go in as base64, one per plugin, since
//! tracks that share a plugin share its state. Plugin paths are stored as
//! they were; a project opened on another machine plays the piano on tracks
//! whose plugin isn't installed there.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use serde::{Deserialize, Serialize};

use crate::project::Project;

/// Written as `format` so a newer file is refused instead of misread.
pub const FORMAT: &str = "mujica-project";
/// Current `.mujica` project schema version (`1`: notes + plugins; `2`: adds
/// per-region `controls` such as CC 64 sustain pedal; `3`: adds hand/voice
/// tags on tracks/notes and tempo ramp curves; `4`: adds per-track GM
/// `bank`/`program` preset selection; `5`: adds optional `visual` preset
/// settings for `mujica-visual` stage rendering and MP4 video export).
pub const VERSION: u32 = 5;
pub const EXTENSION: &str = "mujica";

#[derive(Debug, PartialEq)]
pub struct Document {
    pub project: Project,
    /// Plugin path → its state blob.
    pub plugin_states: BTreeMap<PathBuf, Vec<u8>>,
}

#[derive(Serialize, Deserialize)]
struct File {
    format: String,
    version: u32,
    project: Project,
    #[serde(default)]
    plugins: Vec<PluginState>,
}

#[derive(Serialize, Deserialize)]
struct PluginState {
    path: PathBuf,
    /// Base64 of the plugin's state blob.
    state: String,
}

impl Document {
    pub fn to_json(&self) -> Result<String> {
        let file = File {
            format: FORMAT.to_string(),
            version: VERSION,
            project: self.project.clone(),
            plugins: self
                .plugin_states
                .iter()
                .map(|(path, state)| PluginState {
                    path: path.clone(),
                    state: B64.encode(state),
                })
                .collect(),
        };
        Ok(serde_json::to_string_pretty(&file)?)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let file: File = serde_json::from_str(text).context("not a Mujica project")?;
        if file.format != FORMAT {
            bail!("not a Mujica project (format {:?})", file.format);
        }
        if file.version == 0 {
            bail!("not a Mujica project (version 0)");
        }
        if file.version > VERSION {
            bail!(
                "this project was saved by a newer Mujica (version {}); update Mujica to open it",
                file.version
            );
        }
        let mut plugin_states = BTreeMap::new();
        for p in file.plugins {
            let state = B64
                .decode(p.state.as_bytes())
                .with_context(|| format!("bad state for {}", p.path.display()))?;
            plugin_states.insert(p.path, state);
        }
        let mut project = file.project;
        project.repair();
        Ok(Self {
            project,
            plugin_states,
        })
    }

    /// Write atomically (see [`write_atomic`]), so a crash mid-save never leaves
    /// a half-written project.
    pub fn save(&self, path: &Path) -> Result<()> {
        write_atomic(path, self.to_json()?.as_bytes())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("could not read {}", path.display()))?;
        Self::from_json(&text)
    }
}

/// A new file of this call's own in `path`'s directory, created exclusively.
///
/// The name is short (not `path`'s name plus a suffix, which could pass the
/// filesystem's name limit for a long project name) and random enough that a
/// stale one left by a killed writer, or a concurrent save, only costs a retry:
/// an existing file is never opened, truncated or removed.
fn create_temp_beside(path: &Path) -> Result<(std::path::PathBuf, std::fs::File)> {
    use std::hash::{BuildHasher, Hasher};
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut last = None;
    for _ in 0..16 {
        // RandomState is seeded per process from the OS; mix in a counter, the
        // pid and the clock so every attempt differs.
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        h.write_u32(std::process::id());
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        );
        let tmp = path.with_file_name(format!(".mujica-{:016x}.tmp", h.finish()));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(file) => return Ok((tmp, file)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => last = Some(err),
            Err(err) => {
                return Err(err).with_context(|| format!("could not write {}", tmp.display()));
            }
        }
    }
    Err(last.expect("16 attempts")).context("could not pick a temporary file name")
}

/// Replace `path` with `bytes` so that, whenever the process is killed or the
/// machine loses power, `path` holds either the old contents or the new ones,
/// never a truncated mix: write a temp file next to it, flush it to disk, rename
/// it over `path`, then flush the directory so the rename itself is durable.
/// Project files and plugin state files both go through here.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;

    if path.file_name().is_none() {
        anyhow::bail!("{} has no file name", path.display());
    }
    let (tmp, mut file) = create_temp_beside(path)?;
    // From here on the temp file is this call's, so it is the one to clean up.
    let result = (|| {
        file.write_all(bytes)
            .with_context(|| format!("could not write {}", tmp.display()))?;
        file.sync_all()
            .with_context(|| format!("could not flush {}", tmp.display()))?;
        drop(file);
        std::fs::rename(&tmp, path).with_context(|| format!("could not replace {}", path.display()))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return result;
    }
    // The rename is only durable once the directory entry is on disk, so a
    // failure here fails the save. Windows cannot open a directory this way, and
    // its rename is already journaled.
    #[cfg(unix)]
    if let Some(dir) = path.parent() {
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        std::fs::File::open(dir)
            .and_then(|d| d.sync_all())
            .with_context(|| format!("could not flush directory {}", dir.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::song::Song;

    /// Review M10: the old file stays whole until the new one is complete, and no
    /// temp file is left behind.
    #[test]
    fn write_atomic_replaces_whole_files() {
        let dir = std::env::temp_dir().join(format!("mujica-atomic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("kontakt.state");
        write_atomic(&path, b"old state").unwrap();
        write_atomic(&path, b"new state, longer").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new state, longer");
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(
            left,
            [std::ffi::OsString::from("kontakt.state")],
            "no temp file left"
        );
        // Saves of one file from several threads at once each publish a whole file.
        let threads: Vec<_> = (0..8u8)
            .map(|i| {
                let path = path.clone();
                std::thread::spawn(move || write_atomic(&path, &vec![i; 64 * 1024]).unwrap())
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len(), 64 * 1024);
        assert!(
            bytes.iter().all(|b| *b == bytes[0]),
            "one writer's whole file"
        );
        // A name near the filesystem's limit still saves: the temp name is short.
        let long = dir.join(format!("{}.mujica", "x".repeat(245)));
        write_atomic(&long, b"long name").unwrap();
        assert_eq!(std::fs::read(&long).unwrap(), b"long name");
        std::fs::remove_file(&long).unwrap();
        // A stale temp file is left alone, not reused or removed.
        let stale = dir.join(".mujica-0000000000000000.tmp");
        std::fs::write(&stale, b"stale").unwrap();
        write_atomic(&path, b"after stale").unwrap();
        assert_eq!(std::fs::read(&stale).unwrap(), b"stale");
        std::fs::remove_file(&stale).unwrap();
        // A write that cannot complete leaves the old file as it was.
        write_atomic(&path, b"new state, longer").unwrap();
        let missing = dir.join("no-such-dir").join("x.state");
        assert!(write_atomic(&missing, b"x").is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"new state, longer");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn doc() -> Document {
        let mut project = Project::from_song(&Song::demo());
        let cid = project.alloc();
        project.tracks[0].regions[0]
            .controls
            .push(crate::project::ControlEvent {
                id: cid,
                controller: crate::song::CC_SUSTAIN,
                tick: 240,
                value: 127,
            });
        project.tracks[0].instrument = Some("/Library/Audio/Plug-Ins/VST3/Kontakt 8.vst3".into());
        project.tracks[0].volume = 0.7;
        project.tracks[0].mute = true;
        let mut plugin_states = BTreeMap::new();
        plugin_states.insert(
            PathBuf::from("/Library/Audio/Plug-Ins/VST3/Kontakt 8.vst3"),
            vec![0, 1, 2, 255, 128],
        );
        Document {
            project,
            plugin_states,
        }
    }

    #[test]
    fn round_trips_the_project_and_plugin_states() {
        let d = doc();
        let back = Document::from_json(&d.to_json().unwrap()).unwrap();
        assert_eq!(back, d);
    }

    #[test]
    fn ids_keep_counting_after_a_load() {
        let mut back = Document::from_json(&doc().to_json().unwrap()).unwrap();
        let fresh = back.project.alloc();
        let used = back
            .project
            .tracks
            .iter()
            .flat_map(|t| {
                std::iter::once(t.id).chain(t.regions.iter().flat_map(|r| {
                    std::iter::once(r.id)
                        .chain(r.notes.iter().map(|n| n.id))
                        .chain(r.controls.iter().map(|c| c.id))
                }))
            })
            .max()
            .unwrap();
        assert!(fresh > used);
    }

    #[test]
    fn loads_v1_through_v4_projects_without_newer_fields() {
        let mut base = doc();
        base.project.tracks[0].regions[0].controls.clear();
        let v1_json = base
            .to_json()
            .unwrap()
            .replace("\"version\": 5", "\"version\": 1");
        assert!(!v1_json.contains("\"controls\""));
        assert!(!v1_json.contains("\"hand\""));
        assert!(!v1_json.contains("\"voice\""));
        assert!(!v1_json.contains("\"curve\""));
        assert!(!v1_json.contains("\"program\""));
        assert!(!v1_json.contains("\"bank\""));
        assert!(!v1_json.contains("\"visual\""));
        let back_v1 = Document::from_json(&v1_json).unwrap();
        assert_eq!(back_v1, base);

        let v2 = doc();
        let v2_json = v2
            .to_json()
            .unwrap()
            .replace("\"version\": 5", "\"version\": 2");
        let back_v2 = Document::from_json(&v2_json).unwrap();
        assert_eq!(back_v2, v2);

        let v3 = doc();
        let v3_json = v3
            .to_json()
            .unwrap()
            .replace("\"version\": 5", "\"version\": 3");
        let back_v3 = Document::from_json(&v3_json).unwrap();
        assert_eq!(back_v3, v3);

        let v4 = doc();
        let v4_json = v4
            .to_json()
            .unwrap()
            .replace("\"version\": 5", "\"version\": 4");
        let back_v4 = Document::from_json(&v4_json).unwrap();
        assert_eq!(back_v4, v4);
    }

    #[test]
    fn round_trips_hand_voice_tempo_ramp_gm_and_visual_in_v5() {
        let mut d = doc();
        d.project.tracks[0].hand = Some(crate::song::Hand::Right);
        d.project.tracks[0].bank = 2;
        d.project.tracks[0].program = 40;
        d.project.tracks[0].regions[0].notes[0].hand = Some(crate::song::Hand::Left);
        d.project.tracks[0].regions[0].notes[0].voice = 2;
        d.project.tempos = vec![
            crate::song::Tempo::ramp(0, 96.0),
            crate::song::Tempo::step(1920, 72.0),
        ];
        d.project.visual.aspect = crate::visual::AspectPreset::Portrait9x16;
        d.project.visual.theme = crate::visual::VisualTheme::Aurora;
        d.project.visual.fps = 30;
        let json = d.to_json().unwrap();
        assert!(json.contains("\"version\": 5"));
        assert!(json.contains("\"hand\": \"right\""));
        assert!(json.contains("\"hand\": \"left\""));
        assert!(json.contains("\"voice\": 2"));
        assert!(json.contains("\"curve\": \"ramp\""));
        assert!(json.contains("\"bank\": 2"));
        assert!(json.contains("\"program\": 40"));
        assert!(json.contains("\"portrait9x16\""));
        assert!(json.contains("\"aurora\""));
        let back = Document::from_json(&json).unwrap();
        assert_eq!(back, d);
    }

    #[test]
    fn refuses_other_files_and_newer_versions() {
        assert!(Document::from_json("{\"hello\": 1}").is_err());
        let cur = format!("\"version\": {VERSION}");
        let zero = doc().to_json().unwrap().replace(&cur, "\"version\": 0");
        assert!(Document::from_json(&zero).is_err());
        let newer = doc().to_json().unwrap().replace(&cur, "\"version\": 99");
        let err = Document::from_json(&newer).unwrap_err().to_string();
        assert!(err.contains("newer Mujica"), "{err}");
    }

    #[test]
    fn saves_and_loads_a_file() {
        let path = std::env::temp_dir().join(format!("mujica-doc-{}.mujica", std::process::id()));
        let d = doc();
        d.save(&path).unwrap();
        assert_eq!(Document::load(&path).unwrap(), d);
        std::fs::remove_file(path).ok();
    }
}
