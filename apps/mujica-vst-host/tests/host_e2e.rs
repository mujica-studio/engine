//! Out-of-process end-to-end acceptance tests for `mujica-vst-host` and
//! `VstClient`.
//!
//! Each test spawns the real `mujica-vst-host` binary using the opt-in
//! `.mujica-test` backend, exercising real OS shared memory, line-delimited JSON
//! IPC, stdout isolation, state round-trips, offline WAV rendering, and crash
//! detection across Linux, macOS, and Windows.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mujica_audio::Instrument;
use mujica_plugin::client::{RenderNote, TEST_PLUGIN_EXTENSION, VstClient};

const SAMPLE_RATE: u32 = 48_000;

struct TestDir(PathBuf);

impl TestDir {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mujica-host-e2e-{label}-{}-{nanos}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create temp test dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write_plugin(&self, stem: &str, json: &str) -> PathBuf {
        let path = self.0.join(format!("{stem}.{TEST_PLUGIN_EXTENSION}"));
        std::fs::write(&path, json).expect("write test plugin fixture");
        path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn measure_live_peak(instrument: &mut dyn Instrument, key: u8, timeout: Duration) -> f32 {
    instrument.note_on(0, key, 110);
    let mut peak = 0.0f32;
    let mut buf = [0.0f32; 512];
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline && peak < 0.01 {
        instrument.process(&mut buf, 256);
        for &s in &buf {
            peak = peak.max(s.abs());
        }
        if peak < 0.01 {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    instrument.all_notes_off();
    peak
}

fn wav_spec_and_peak(path: &Path) -> (hound::WavSpec, f32) {
    let mut reader = hound::WavReader::open(path).expect("open rendered WAV");
    let spec = reader.spec();
    let max_val = ((1i64 << (spec.bits_per_sample - 1)) - 1) as f32;
    let mut peak = 0.0f32;
    for sample in reader.samples::<i32>() {
        let s = sample.expect("read WAV sample") as f32 / max_val;
        peak = peak.max(s.abs());
    }
    (spec, peak)
}

#[test]
fn full_roundtrip_with_stdout_noise_isolation() {
    let dir = TestDir::new("roundtrip");
    let plugin = dir.write_plugin(
        "noisy",
        r#"{"name":"Noisy Synth","default_gain":1.0,"stdout_noise":true}"#,
    );

    let mut client = VstClient::load_test(&plugin, SAMPLE_RATE, None).expect("load test helper");
    assert_eq!(client.name, "Noisy Synth");
    assert!(!client.state_restored());
    assert!(client.is_alive());
    client.ping().expect("ping alive helper");

    // 1. Live MIDI -> SHM -> audio ring produces non-silent audio and advances heartbeat.
    let beats_before = client.heartbeat_count();
    let mut instrument = client.instrument();
    let live_peak = measure_live_peak(&mut instrument, 60, Duration::from_secs(5));
    assert!(
        live_peak > 0.01,
        "expected non-silent SHM audio, got peak {live_peak}"
    );
    drop(instrument);
    assert!(
        client.heartbeat_count() > beats_before,
        "expected helper audio heartbeat to advance during live playback"
    );

    // 2. Save default state, render baseline WAV, then load reduced-gain state
    //    and verify the state change is reflected in subsequent renders.
    let state_default = dir.path().join("default.state");
    let bytes = client
        .save_state(&state_default)
        .expect("save default state");
    assert!(bytes > 0);
    let saved = std::fs::read_to_string(&state_default).expect("read saved state");
    assert!(
        saved.contains("gain=1.0000"),
        "unexpected default state: {saved:?}"
    );

    let notes = vec![RenderNote {
        key: 60,
        velocity: 110,
        channel: 0,
        start: 0.0,
        end: 0.25,
    }];
    let wav_loud = dir.path().join("loud.wav");
    let (_, _, loud_peak) = client
        .render(&wav_loud, notes.clone(), 0.3, SAMPLE_RATE, 0.1, Vec::new())
        .expect("render loud WAV");
    let (spec, file_loud_peak) = wav_spec_and_peak(&wav_loud);
    assert_eq!(spec.channels, 2);
    assert_eq!(spec.sample_rate, SAMPLE_RATE);
    assert_eq!(spec.bits_per_sample, 24);
    assert!(
        loud_peak > 0.01 && file_loud_peak > 0.01,
        "expected audible loud render: reported={loud_peak}, file={file_loud_peak}"
    );

    let state_quiet = dir.path().join("quiet.state");
    std::fs::write(&state_quiet, "mujica-test:gain=0.2500").expect("write quiet state");
    client.load_state(&state_quiet).expect("load quiet state");

    let wav_quiet = dir.path().join("quiet.wav");
    let (_, _, quiet_peak) = client
        .render(&wav_quiet, notes, 0.3, SAMPLE_RATE, 0.1, Vec::new())
        .expect("render quiet WAV");
    assert!(
        quiet_peak > 0.001 && quiet_peak < loud_peak * 0.45,
        "expected quiet state to scale render peak down: loud={loud_peak}, quiet={quiet_peak}"
    );
}

#[test]
fn initial_state_loaded_at_startup() {
    let dir = TestDir::new("init-state");
    let plugin = dir.write_plugin("stateful", r#"{"name":"Stateful","default_gain":1.0}"#);
    let init_state = dir.path().join("startup.state");
    let payload = b"mujica-test:gain=0.2000;preset=warm";
    std::fs::write(&init_state, payload).expect("write initial state");

    let mut client = VstClient::load_test(&plugin, SAMPLE_RATE, Some(&init_state))
        .expect("load helper with initial state");
    assert!(
        client.state_restored(),
        "helper Ready event should report state_restored=true when startup state succeeded"
    );
    let out_state = dir.path().join("roundtripped.state");
    client.save_state(&out_state).expect("save state back out");
    assert_eq!(
        std::fs::read(&out_state).expect("read saved state"),
        payload
    );

    // Compare render peak against a default-gain instance.
    let mut loud_client =
        VstClient::load_test(&plugin, SAMPLE_RATE, None).expect("load default helper");
    assert!(
        !loud_client.state_restored(),
        "helper Ready event should report state_restored=false when no startup state was supplied"
    );
    let notes = vec![RenderNote {
        key: 64,
        velocity: 110,
        channel: 0,
        start: 0.0,
        end: 0.2,
    }];
    let (_, _, quiet_peak) = client
        .render(
            &dir.path().join("init-quiet.wav"),
            notes.clone(),
            0.25,
            SAMPLE_RATE,
            0.1,
            Vec::new(),
        )
        .expect("render with initial state");
    let (_, _, loud_peak) = loud_client
        .render(
            &dir.path().join("init-loud.wav"),
            notes,
            0.25,
            SAMPLE_RATE,
            0.1,
            Vec::new(),
        )
        .expect("render with default state");
    assert!(
        quiet_peak > 0.001 && quiet_peak < loud_peak * 0.4,
        "initial --state was not applied: quiet={quiet_peak}, loud={loud_peak}"
    );
}

#[test]
fn corrupted_state_returns_error_without_killing_helper() {
    let dir = TestDir::new("bad-state");
    let plugin = dir.write_plugin("resilient", "{}");
    let mut client = VstClient::load_test(&plugin, SAMPLE_RATE, None).expect("load helper");

    let bad_state = dir.path().join("bad.state");
    std::fs::write(&bad_state, b"INVALID:truncated-blob").expect("write invalid state");

    let err = client
        .load_state(&bad_state)
        .expect_err("corrupted state should fail");
    assert!(
        err.to_string().contains("corrupted test plugin state"),
        "unexpected error: {err:#}"
    );
    assert!(client.is_alive(), "helper should survive bad state error");
    client
        .ping()
        .expect("helper should keep answering RPCs after an error reply");
}

#[test]
fn editor_open_close_and_unsolicited_dismissal() {
    let dir = TestDir::new("editor");
    let plugin = dir.write_plugin("editor", r#"{"close_editor_after_ms":100}"#);
    let mut client = VstClient::load_test(&plugin, SAMPLE_RATE, None).expect("load helper");

    assert!(!client.editor_open());
    client.open_editor().expect("open headless editor");
    assert!(client.editor_open());

    // Wait for the helper to emit an unprompted `EditorClosed` event.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && client.editor_open() {
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(
        !client.editor_open(),
        "expected unprompted EditorClosed to clear editor_open"
    );

    // Reopening after dismissal and closing explicitly must both succeed.
    client.open_editor().expect("reopen editor after dismissal");
    assert!(client.editor_open());
    client.close_editor().expect("close editor explicitly");
    assert!(!client.editor_open());
}

#[test]
fn multichannel_cc7_scales_rendered_channels_independently() {
    let dir = TestDir::new("cc7");
    let plugin = dir.write_plugin("multi", "{}");
    let mut client = VstClient::load_test(&plugin, SAMPLE_RATE, None).expect("load helper");

    let notes = vec![RenderNote {
        key: 67,
        velocity: 110,
        channel: 1,
        start: 0.0,
        end: 0.25,
    }];
    // Mute channel 1 via CC 7 = 0 while leaving channel 0 at full volume.
    let (_, _, muted_peak) = client
        .render(
            &dir.path().join("ch1-muted.wav"),
            notes.clone(),
            0.3,
            SAMPLE_RATE,
            0.1,
            vec![(0, 7, 127), (1, 7, 0)],
        )
        .expect("render muted ch1");
    assert!(
        muted_peak < 1e-5,
        "expected muted channel 1 to render silence, got {muted_peak}"
    );

    let (_, _, audible_peak) = client
        .render(
            &dir.path().join("ch1-audible.wav"),
            notes,
            0.3,
            SAMPLE_RATE,
            0.1,
            vec![(0, 7, 0), (1, 7, 127)],
        )
        .expect("render audible ch1");
    assert!(
        audible_peak > 0.01,
        "expected audible channel 1, got {audible_peak}"
    );
}

#[test]
fn load_failure_reports_error_cleanly() {
    let dir = TestDir::new("fail-load");
    let plugin = dir.write_plugin("broken", r#"{"fail_load":"simulated init failure"}"#);

    let err = match VstClient::load_test(&plugin, SAMPLE_RATE, None) {
        Ok(_) => panic!("expected load failure"),
        Err(err) => err,
    };
    let text = format!("{err:#}");
    assert!(
        text.contains("helper exit code") || text.contains("exited"),
        "expected helper exit diagnostics in error, got: {text}"
    );
}

#[test]
fn helper_crash_during_rpc_is_detected_cleanly() {
    let dir = TestDir::new("crash-save");
    let plugin = dir.write_plugin("crasher", r#"{"crash_on_save":true}"#);
    let mut client = VstClient::load_test(&plugin, SAMPLE_RATE, None).expect("load crasher helper");
    assert!(client.is_alive());

    let state_path = dir.path().join("never-written.state");
    let err = client
        .save_state(&state_path)
        .expect_err("crashed helper must fail save_state promptly");
    let text = format!("{err:#}");
    assert!(
        text.contains("exited") || text.contains("closed"),
        "unexpected crash error: {text}"
    );
    assert!(
        !state_path.exists(),
        "aborted SaveState must not leave a partial state file"
    );

    // Wait briefly for OS process reap so `is_alive()` observes the exit.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline && client.is_alive() {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(!client.is_alive(), "crashed helper should report dead");
}

#[test]
fn production_load_never_activates_test_backend() {
    let dir = TestDir::new("opt-in-guard");
    let plugin = dir.write_plugin("guard", r#"{"name":"Should Never Load"}"#);

    // Calling `VstClient::load` (without `load_test`) must find and spawn the
    // real helper, yet refuse to activate the synthetic `.mujica-test` backend.
    let err = match VstClient::load(&plugin, SAMPLE_RATE, None) {
        Ok(_) => {
            panic!("VstClient::load unexpectedly loaded a .mujica-test fixture without opt-in env")
        }
        Err(err) => format!("{err:#}"),
    };
    assert!(
        !err.contains("VST helper not found"),
        "test must actually spawn mujica-vst-host, got: {err}"
    );
    assert!(
        err.contains("helper exit code") || err.contains("exited"),
        "expected helper to reject .mujica-test as an invalid real plugin, got: {err}"
    );
}

#[test]
fn timed_sustain_controls_extend_offline_plugin_render() {
    use mujica_plugin::protocol::RenderControl;

    let dir = TestDir::new("cc64-render");
    let plugin = dir.write_plugin("piano", "{}");
    let mut client = VstClient::load_test(&plugin, SAMPLE_RATE, None).expect("load helper");

    let notes = vec![RenderNote {
        key: 60,
        velocity: 110,
        channel: 0,
        start: 0.0,
        end: 0.1,
    }];
    let dry_wav = dir.path().join("dry.wav");
    let ped_wav = dir.path().join("pedaled.wav");
    client
        .render_with_controls(
            &dry_wav,
            notes.clone(),
            Vec::new(),
            0.2,
            SAMPLE_RATE,
            1.8,
            Vec::new(),
        )
        .expect("render dry");
    client
        .render_with_controls(
            &ped_wav,
            notes,
            vec![
                RenderControl {
                    channel: 0,
                    controller: 64,
                    value: 127,
                    time: 0.0,
                },
                RenderControl {
                    channel: 0,
                    controller: 64,
                    value: 0,
                    time: 1.8,
                },
            ],
            1.8,
            SAMPLE_RATE,
            0.2,
            Vec::new(),
        )
        .expect("render sustained");

    let peak_around_1_4s = |path: &std::path::Path| {
        let mut reader = hound::WavReader::open(path).expect("open wav");
        let samples: Vec<i32> = reader.samples::<i32>().map(Result::unwrap).collect();
        let lo = (1.3 * SAMPLE_RATE as f64) as usize * 2;
        let hi = (1.5 * SAMPLE_RATE as f64) as usize * 2;
        samples[lo..hi]
            .iter()
            .map(|s| (*s as f64 / 8_388_607.0).abs())
            .fold(0.0f64, f64::max)
    };
    let dry_peak = peak_around_1_4s(&dry_wav);
    let ped_peak = peak_around_1_4s(&ped_wav);
    assert!(
        dry_peak < 0.005,
        "dry note should decay by 1.4s: {dry_peak}"
    );
    assert!(
        ped_peak > 0.05,
        "sustained note should still ring at 1.4s: {ped_peak}"
    );
}
