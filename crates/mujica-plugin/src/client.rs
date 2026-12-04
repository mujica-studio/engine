//! Client side of the out-of-process VST3 host.
//!
//! Control/state/render go over line-delimited JSON on the helper's
//! stdin/stdout; real-time audio and MIDI use the shared-memory ring in
//! [`crate::shm`].

use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

pub use crate::protocol::{
    ALLOW_TEST_PLUGIN_ENV, HelperEvent, HelperRequest, RenderNote, TEST_PLUGIN_EXTENSION,
};
use crate::protocol::{Reply, Request, answers};
use crate::remote::RemoteInstrument;
use crate::shm::SharedMap;

pub struct VstClient {
    pub path: PathBuf,
    pub name: String,
    map: Arc<SharedMap>,
    child: Child,
    stdin: Mutex<BufWriter<ChildStdin>>,
    /// Events with the id of the request they answer (none if unprompted).
    events: Receiver<(Option<u64>, HelperEvent)>,
    /// The id the next request gets.
    next_id: u64,
    heartbeat: Heartbeat,
    /// Whether the plugin's editor is open: set by `open_editor`, cleared by
    /// `close_editor` or by the user closing its window (an unprompted
    /// `EditorClosed`).
    editor_open: bool,
    /// The helper's stdout closed. Kept, since `editor_open` may take the
    /// `Exited` event off the channel before a request waits for it.
    exited: bool,
    /// Whether startup `--state` restoration succeeded before activation.
    state_restored: bool,
    /// This helper's private `%TEMP%`, removed once the helper has exited.
    temp_dir: Option<PathBuf>,
}

impl VstClient {
    pub fn load(
        plugin: impl AsRef<Path>,
        sample_rate: u32,
        state_path: Option<&Path>,
    ) -> Result<Self> {
        Self::load_inner(plugin.as_ref(), sample_rate, state_path, false)
    }

    /// Spawn the real `mujica-vst-host` binary with the opt-in `.mujica-test`
    /// backend enabled on the child process only (without mutating the parent
    /// process environment). Used by out-of-process E2E tests and
    /// `mujica --self-check`.
    pub fn load_test(
        plugin: impl AsRef<Path>,
        sample_rate: u32,
        state_path: Option<&Path>,
    ) -> Result<Self> {
        Self::load_inner(plugin.as_ref(), sample_rate, state_path, true)
    }

    fn load_inner(
        plugin: &Path,
        sample_rate: u32,
        state_path: Option<&Path>,
        allow_test_plugin: bool,
    ) -> Result<Self> {
        let plugin = std::path::absolute(plugin).unwrap_or_else(|_| plugin.to_path_buf());
        let helper = helper_path()?;
        let shm_name = crate::shm::make_name();
        let map = Arc::new(SharedMap::create(&shm_name)?);
        map.set_sample_rate(sample_rate);

        let mut command = Command::new(&helper);
        configure_test_plugin_env(&mut command, allow_test_plugin);
        command
            .arg("--shm")
            .arg(&shm_name)
            .arg("--plugin")
            .arg(&plugin)
            .arg("--sample-rate")
            .arg(sample_rate.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        // The helper's stderr goes to a file, not a pipe: Kontakt 8.14 aborts
        // (`0x40000015`) during load when its log output is a pipe. The file
        // also survives the helper, so a crash is diagnosable afterwards.
        // `MUJICA_HELPER_LOG` only overrides the location.
        let log_path = helper_log_path();
        // Where this run's output starts, so a failure can replay just its own lines to
        // stderr instead of the whole accumulated log (see `log_since`).
        let log_offset = std::fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
        let log_ok = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map(|mut file| {
                use std::io::Write as _;
                let _ = writeln!(file, "\n--- helper for {} ---", plugin.display());
                file
            });
        match log_ok {
            Ok(file) => {
                command.stderr(Stdio::from(file));
            }
            Err(_) => {
                command.stderr(Stdio::piped());
            }
        }
        if let Some(state) = state_path {
            command.arg("--state").arg(state);
        }
        // Give the helper its own empty %TEMP%.
        //
        // Kontakt statically links libzmq 4.3.5, whose `create_ipc_wildcard_address`
        // does `_wtmpnam_s` + `_wmkdir` and *ignores the result*.  When that mkdir
        // fails, `signaler_t` leaves its `_r`/`_w` descriptors uninitialised, and the
        // garbage value reaches `epoll_ctl(EPOLL_CTL_ADD)`, which fails EBADF and
        // trips `errno_assert` at epoll.cpp:73 -> abort (`0x40000015`).  Upstream
        // fixed the unchecked call in Aug 2024, after 4.3.5 shipped, so the only
        // lever a host has is making sure that mkdir succeeds.
        //
        // In this user's real `%TEMP%` (900+ entries) `_wmkdir` returns
        // ACCESS_DENIED for every name `_wtmpnam_s` produces; in a fresh directory
        // it succeeds and Kontakt loads.  Note `tmpnam_s` caches the temp path on
        // first use, so this has to be set before the process starts — it cannot be
        // fixed from inside the helper.
        let temp_dir = helper_temp_dir();
        if let Some(tmp) = &temp_dir {
            command.env("TMP", tmp).env("TEMP", tmp);
        }
        // Start the helper in the plugin's parent directory (for Kontakt
        // Portable this is `...\Kontakt 8\x64`, next to ktp871.dll).  Doing
        // this at process creation is more reliable than only chdir-ing later.
        // Skip for `.mujica-test` fixtures so the helper does not hold a Windows
        // directory handle on a test's temporary folder.
        let is_test_fixture = allow_test_plugin
            && plugin
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(TEST_PLUGIN_EXTENSION));
        if !is_test_fixture && let Some(search_dir) = plugin_search_dir(&plugin) {
            command.current_dir(search_dir);
        }
        let mut child = command
            .spawn()
            .with_context(|| format!("could not start VST helper {}", helper.display()))?;

        let stdin = child
            .stdin
            .take()
            .context("helper stdin was not captured")?;
        let stdout = child
            .stdout
            .take()
            .context("helper stdout was not captured")?;
        if let Some(stderr) = child.stderr.take() {
            std::thread::Builder::new()
                .name("mujica-vst-helper-stderr".into())
                .spawn(move || {
                    for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                        eprintln!("vst-helper: {line}");
                    }
                })
                .ok();
        }
        let events = spawn_reader(stdout);

        // Record the helper's own pid in its temp dir, so another spawn can tell a
        // still-running helper from one left behind by a crashed Mujica. Written right
        // after spawn, before the long Kontakt load, so the window where only the UI
        // pid vouches for the directory is a few instructions wide.
        if let Some(dir) = &temp_dir {
            let _ = std::fs::write(dir.join(HELPER_PID_FILE), child.id().to_string());
        }

        let mut client = Self {
            path: plugin,
            name: "VST helper".to_string(),
            map,
            child,
            stdin: Mutex::new(BufWriter::new(stdin)),
            events,
            next_id: 1,
            heartbeat: Heartbeat::default(),
            editor_open: false,
            exited: false,
            state_restored: false,
            temp_dir,
        };

        // Kontakt 8.14 takes ~80s to instantiate on a cold cache on this machine
        // (it scans libraries and talks to NTKDaemon before the factory returns),
        // so 30s was timing out on a load that would have succeeded. Allow a wide
        // margin by default (240s), while allowing `mujica-accept` to tighten the
        // deadline via `set_load_timeout_override` so timed-out helpers are
        // killed and reaped right away instead of remaining orphaned.
        match client.wait_event(effective_load_timeout(), None, |ev| {
            matches!(ev, HelperEvent::Ready { .. })
        }) {
            Ok(HelperEvent::Ready {
                name,
                state_restored,
                ..
            }) => {
                client.name = name;
                client.state_restored = state_restored;
                Ok(client)
            }
            Ok(_) => anyhow::bail!("unexpected helper handshake"),
            Err(err) => {
                // `Exited` can arrive before the child is waitable; poll briefly
                // so the UI gets the actual exit code instead of a generic
                // "process exited".
                let deadline = Instant::now() + Duration::from_millis(500);
                let mut status = client.child.try_wait().ok().flatten();
                while status.is_none() && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                    status = client.child.try_wait().ok().flatten();
                }
                let _ = client.child.kill();
                let _ = client.child.wait();
                // The helper's stderr went to a file (it must not be a pipe — see above), so
                // nothing reached the terminal. Replay this run's portion now: an exit code
                // alone rarely says why, and the surrounding lines usually do.
                let code = status.and_then(|s| s.code());
                eprintln!("---- VST helper did not come up ----");
                eprintln!("plugin: {}", client.path.display());
                eprintln!("error : {err:#}");
                if let Some(code) = code {
                    eprintln!("exit  : {code} ({code:#x})");
                }
                let transcript = log_since(&log_path, log_offset);
                if transcript.trim().is_empty() {
                    eprintln!("helper wrote nothing to {}", log_path.display());
                } else {
                    eprintln!("helper output:");
                    for line in transcript.lines() {
                        eprintln!("  {line}");
                    }
                }
                eprintln!("------------------------------------");
                match code {
                    Some(code) => Err(anyhow::anyhow!("{err:#} (helper exit code {code})")),
                    None => Err(err),
                }
            }
        }
    }

    pub fn instrument(&self) -> RemoteInstrument {
        RemoteInstrument::new(self.map.clone(), self.name.clone())
    }

    /// The shared mapping, for diagnostics (see `examples/ring_backlog.rs`).
    pub fn shared_map(&self) -> Arc<SharedMap> {
        self.map.clone()
    }

    pub fn ping(&mut self) -> Result<()> {
        let id = self.request(&HelperRequest::Ping)?;
        self.wait_event(Duration::from_secs(15), Some(id), |ev| {
            matches!(ev, HelperEvent::Pong)
        })?;
        Ok(())
    }

    pub fn open_editor(&mut self) -> Result<()> {
        let id = self.request(&HelperRequest::OpenEditor)?;
        self.wait_event(Duration::from_secs(15), Some(id), |ev| {
            matches!(ev, HelperEvent::EditorOpened)
        })?;
        self.editor_open = true;
        Ok(())
    }

    /// Whether the plugin's editor window is still open. Reads what the helper
    /// sent on its own since the last request, so a window the user closed is
    /// seen as closed. Call between requests (the UI thread does).
    pub fn editor_open(&mut self) -> bool {
        while let Ok((_, event)) = self.events.try_recv() {
            self.track_editor(&event);
        }
        self.editor_open
    }

    /// Keep `editor_open` in step with what the helper says, whichever request
    /// (if any) the event answers: a late `EditorOpened` after a timed-out open
    /// still means a window is up.
    fn track_editor(&mut self, event: &HelperEvent) {
        match event {
            HelperEvent::EditorOpened => self.editor_open = true,
            HelperEvent::EditorClosed => self.editor_open = false,
            HelperEvent::Exited => {
                self.exited = true;
                self.editor_open = false;
            }
            _ => {}
        }
    }

    pub fn close_editor(&mut self) -> Result<()> {
        let id = self.request(&HelperRequest::CloseEditor)?;
        self.wait_event(Duration::from_secs(15), Some(id), |ev| {
            matches!(ev, HelperEvent::EditorClosed)
        })?;
        self.editor_open = false;
        Ok(())
    }

    pub fn save_state(&mut self, path: &Path) -> Result<usize> {
        let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let id = self.request(&HelperRequest::SaveState {
            path: path.display().to_string(),
        })?;
        match self.wait_event(Duration::from_secs(120), Some(id), |ev| {
            matches!(ev, HelperEvent::StateSaved { .. })
        })? {
            HelperEvent::StateSaved { bytes, .. } => Ok(bytes),
            _ => anyhow::bail!("unexpected save-state response"),
        }
    }

    pub fn load_state(&mut self, path: &Path) -> Result<()> {
        let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let id = self.request(&HelperRequest::LoadState {
            path: path.display().to_string(),
        })?;
        self.wait_event(Duration::from_secs(120), Some(id), |ev| {
            matches!(ev, HelperEvent::StateLoaded)
        })?;
        Ok(())
    }

    pub fn render(
        &mut self,
        output: &Path,
        notes: Vec<RenderNote>,
        duration: f64,
        sample_rate: u32,
        tail_secs: f64,
        controls: Vec<(u8, u8, u8)>,
    ) -> Result<(String, f64, f32)> {
        self.render_with_controls(
            output,
            notes,
            Vec::new(),
            duration,
            sample_rate,
            tail_secs,
            controls,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_with_controls(
        &mut self,
        output: &Path,
        notes: Vec<RenderNote>,
        timed_controls: Vec<crate::protocol::RenderControl>,
        duration: f64,
        sample_rate: u32,
        tail_secs: f64,
        controls: Vec<(u8, u8, u8)>,
    ) -> Result<(String, f64, f32)> {
        let output = std::path::absolute(output).unwrap_or_else(|_| output.to_path_buf());
        let id = self.request(&HelperRequest::Render {
            output: output.display().to_string(),
            sample_rate,
            notes,
            duration,
            tail_secs,
            controls,
            timed_controls,
        })?;
        match self.wait_event(Duration::from_secs(600), Some(id), |ev| {
            matches!(ev, HelperEvent::RenderDone { .. })
        })? {
            HelperEvent::RenderDone {
                path,
                duration,
                peak,
            } => Ok((path, duration, peak)),
            _ => anyhow::bail!("unexpected render response"),
        }
    }

    /// OS process ID of the out-of-process `mujica-vst-host` helper.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Whether the helper reported that startup `--state` was restored before
    /// audio activation.
    pub fn state_restored(&self) -> bool {
        self.state_restored
    }

    /// Monotonic heartbeat counter incremented by the helper's audio thread.
    pub fn heartbeat_count(&self) -> u64 {
        self.map.beats()
    }

    /// Whether the helper is still playing: its process is running and its
    /// audio thread is not stuck (a plugin deadlocked in `process`). A stuck one
    /// is reported dead, so its tracks fall back to the built-in piano and
    /// dropping the client kills it.
    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
            && self.heartbeat.alive(self.map.beats(), Instant::now())
    }

    /// Send `request` and return the id its reply will carry.
    fn request(&mut self, request: &HelperRequest) -> Result<u64> {
        // A request can hold the plugin for a while (saving Kontakt's state), and
        // the audio thread waits on it meanwhile. Start the stall clock afresh
        // after it rather than count that wait as a hang.
        self.heartbeat.reset();
        let id = self.next_id;
        self.next_id += 1;
        let mut line = serde_json::to_vec(&Request {
            id,
            request: request.clone(),
        })?;
        line.push(b'\n');
        let mut stdin = self
            .stdin
            .lock()
            .map_err(|_| anyhow::anyhow!("helper stdin poisoned"))?;
        stdin.write_all(&line)?;
        stdin.flush()?;
        Ok(id)
    }

    /// Wait for the event `wanted` picks among the replies to request `id` (any
    /// event when `id` is none). Replies to other requests, such as a late one to
    /// a request that already timed out, are skipped.
    fn wait_event<F>(
        &mut self,
        timeout: Duration,
        id: Option<u64>,
        wanted: F,
    ) -> Result<HelperEvent>
    where
        F: Fn(&HelperEvent) -> bool,
    {
        let started = Instant::now();
        loop {
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                anyhow::bail!("VST helper did not respond in time");
            }
            let next = if self.exited {
                Ok((None, HelperEvent::Exited))
            } else {
                self.events.recv_timeout(remaining)
            };
            if let Ok((_, event)) = &next {
                self.track_editor(event);
            }
            match next {
                Ok((_, HelperEvent::Exited)) => {
                    let status = self
                        .child
                        .try_wait()
                        .ok()
                        .flatten()
                        .map(|s| format!(" (exit {})", s.code().unwrap_or(-1)))
                        .unwrap_or_default();
                    anyhow::bail!("VST helper process exited{status}")
                }
                // A reply to another request (one that already timed out), or an
                // event nobody asked for: not this wait's answer.
                Ok((got, _)) if !answers(id, got) => {}
                Ok((_, HelperEvent::Error { message })) => anyhow::bail!("VST helper: {message}"),
                Ok((_, event)) => {
                    if wanted(&event) {
                        return Ok(event);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    anyhow::bail!("VST helper did not respond in time")
                }
                Err(RecvTimeoutError::Disconnected) => {
                    anyhow::bail!("VST helper channel closed")
                }
            }
        }
    }
}

impl Drop for VstClient {
    fn drop(&mut self) {
        let _ = self.request(&HelperRequest::Shutdown);
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut exited = false;
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        if !exited {
            let _ = self.child.kill();
            let _ = self.child.wait();
            self.map.set_main_alive(false);
        }
        if let Some(dir) = &self.temp_dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// How long the helper's audio thread may make no progress before the helper
/// counts as hung. Generous: a plugin may block it briefly while loading.
const STALL: Duration = Duration::from_secs(10);

/// Watches the helper's heartbeat across `is_alive` calls.
#[derive(Default)]
struct Heartbeat {
    /// The last count seen, and when it last changed.
    seen: Option<(u64, Instant)>,
}

impl Heartbeat {
    fn alive(&mut self, beats: u64, now: Instant) -> bool {
        match self.seen {
            Some((last, since)) if last == beats => {
                // Not started yet (still loading) is not a hang.
                beats == 0 || now.duration_since(since) < STALL
            }
            _ => {
                self.seen = Some((beats, now));
                true
            }
        }
    }

    fn reset(&mut self) {
        self.seen = None;
    }
}

fn plugin_search_dir(plugin: &Path) -> Option<&Path> {
    // Escape hatch for A/B testing a plugin that misbehaves when the helper
    // runs from a different working directory.
    if std::env::var_os("MUJICA_NO_CHDIR").is_some() {
        return None;
    }
    let parent = plugin.parent()?;
    let name = parent.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.eq_ignore_ascii_case("VST") || name.eq_ignore_ascii_case("VST3") {
        parent.parent().or(Some(parent))
    } else {
        Some(parent)
    }
}

/// Read the helper log from `offset` to the end — i.e. only the current run's output.
///
/// The log is append-only and shared by every run, so the byte offset captured before spawn
/// is what separates "this failure" from the whole history. Decoded lossily on purpose: the
/// plugin writes in the system codepage, and a readable approximation beats failing here.
/// (`app.rs` does a proper GBK decode for what it shows in the UI.)
fn log_since(path: &Path, offset: u64) -> String {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    if file.seek(SeekFrom::Start(offset)).is_err() {
        return String::new();
    }
    let mut bytes = Vec::new();
    if file.read_to_end(&mut bytes).is_err() {
        return String::new();
    }
    String::from_utf8_lossy(&bytes)
        .lines()
        .filter(|line| !line.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// A private, empty `%TEMP%` for one helper process.
///
/// See the call site for why Kontakt needs this. libzmq's `_wtmpnam_s` names are short
/// and derived from process state, so leftovers from an earlier run are what turn into
/// a collision later. Each helper therefore gets a fresh directory of its own under
/// `helper-tmp`, named `<ui pid>-<n>`. Several helpers run at once (one per plugin), so
/// a spawn must not touch the directories of helpers that are still running, including
/// those of another live Mujica that shares this directory. It only clears what a Mujica
/// that has already exited left behind. Returns `None` if the directory cannot
/// be prepared, in which case the helper simply inherits the ambient `%TEMP%`.
fn helper_temp_dir() -> Option<PathBuf> {
    if std::env::var_os("MUJICA_NO_PRIVATE_TEMP").is_some() {
        return None;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    new_helper_temp_dir(
        &mujica_platform::data_dir().join("helper-tmp"),
        std::process::id(),
        n,
    )
}

/// `true` when `pid` still has a process. A different pid is not proof that Mujica has
/// exited: two instances share this directory, and the other one may be live.
fn process_is_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        // `kill(0, 0)` signals our own process group, and a pid that does not fit in
        // `pid_t` wraps to a negative process-group id. Neither is a live owner.
        let Ok(pid) = i32::try_from(pid) else {
            return false;
        };
        if pid <= 0 {
            return false;
        }
        unsafe extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        let rc = unsafe { kill(pid, 0) };
        if rc == 0 {
            return true;
        }
        // EPERM: the process exists, we just may not signal it.
        std::io::Error::last_os_error().raw_os_error() == Some(1)
    }
    #[cfg(windows)]
    {
        if pid == 0 {
            return false;
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut std::ffi::c_void;
            fn GetExitCodeProcess(handle: *mut std::ffi::c_void, code: *mut u32) -> i32;
            fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
            fn GetLastError() -> u32;
        }
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const ERROR_ACCESS_DENIED: u32 = 5;
        const STILL_ACTIVE: u32 = 259;
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                // The process object is gone, unless we simply may not open it.
                return GetLastError() == ERROR_ACCESS_DENIED;
            }
            // A handle stays openable after the process exits (until every handle
            // closes), so a successful open is not proof of life: check the exit
            // code. STILL_ACTIVE means running; anything else means it has exited.
            let mut code = 0u32;
            let got = GetExitCodeProcess(handle, &mut code);
            CloseHandle(handle);
            got != 0 && code == STILL_ACTIVE
        }
    }
}

/// Owner pid of a `<pid>-<n>` helper directory, if the name has that shape.
fn helper_dir_owner(name: &str) -> Option<u32> {
    let (pid, rest) = name.split_once('-')?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    pid.parse().ok()
}

/// The helper's own pid, written into its temp dir right after spawn.
const HELPER_PID_FILE: &str = ".mujica-helper-pid";

/// Whether a helper temp directory's owner is still running, so it must be kept.
///
/// The directory is named `<ui pid>-<n>`. A matching UI pid means this run owns it.
/// Otherwise the directory may belong to another live Mujica, or to a helper that is
/// still running after its Mujica crashed mid-load — so also honour the helper pid the
/// spawn wrote into it. A directory with neither a recognisable name nor a live owner
/// is leftover from an exited run and can go.
fn helper_dir_in_use(dir: &Path, name: &str, own_pid: u32) -> bool {
    if let Some(owner) = helper_dir_owner(name)
        && (owner == own_pid || process_is_alive(owner))
    {
        return true;
    }
    if let Ok(text) = std::fs::read_to_string(dir.join(HELPER_PID_FILE))
        && let Ok(helper) = text.trim().parse::<u32>()
    {
        return process_is_alive(helper);
    }
    false
}

fn new_helper_temp_dir(root: &Path, pid: u32, n: u64) -> Option<PathBuf> {
    std::fs::create_dir_all(root).ok()?;
    if let Ok(entries) = std::fs::read_dir(root) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            if helper_dir_in_use(&path, &name.to_string_lossy(), pid) {
                continue;
            }
            // Best effort: a file we cannot delete is not worth failing the spawn over.
            let _ = if path.is_dir() {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            };
        }
    }
    let dir = root.join(format!("{pid}-{n}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).ok()?;
    Some(dir)
}

/// Where the helper writes its stderr log (see [`VstClient::load`]).
///
/// Defaults to `mujica-vst-host.log` in the writable data directory (see
/// [`crate::paths::data_dir`]); `MUJICA_HELPER_LOG` overrides it.
pub fn helper_log_path() -> PathBuf {
    std::env::var_os("MUJICA_HELPER_LOG")
        .map(PathBuf::from)
        .unwrap_or_else(|| mujica_platform::data_dir().join("mujica-vst-host.log"))
}

static HELPER_PATH_OVERRIDE: std::sync::RwLock<Option<PathBuf>> = std::sync::RwLock::new(None);
static LOAD_TIMEOUT_OVERRIDE: std::sync::RwLock<Option<Duration>> = std::sync::RwLock::new(None);

/// Override the `mujica-vst-host` binary path used by subsequent [`VstClient`]
/// loads in this process (used by `mujica-accept` to pin Stage 3 to the helper
/// beside `--mujica-bin`). Passing `None` clears the override.
pub fn set_helper_path_override(path: Option<PathBuf>) {
    if let Ok(mut slot) = HELPER_PATH_OVERRIDE.write() {
        *slot = path;
    }
}

/// Override the startup handshake timeout used by subsequent [`VstClient`]
/// loads in this process (default: 240 seconds). When a load exceeds this
/// deadline, [`VstClient::load`] kills and reaps the helper before returning.
pub fn set_load_timeout_override(timeout: Option<Duration>) {
    if let Ok(mut slot) = LOAD_TIMEOUT_OVERRIDE.write() {
        *slot = timeout;
    }
}

fn effective_load_timeout() -> Duration {
    LOAD_TIMEOUT_OVERRIDE
        .read()
        .ok()
        .and_then(|guard| *guard)
        .unwrap_or(Duration::from_secs(240))
}

fn helper_path() -> Result<PathBuf> {
    if let Ok(guard) = HELPER_PATH_OVERRIDE.read()
        && let Some(explicit) = guard.as_ref()
    {
        if explicit.exists() {
            return Ok(explicit.clone());
        }
        anyhow::bail!("configured VST helper not found at {}", explicit.display());
    }
    let exe = std::env::current_exe().context("could not locate current exe")?;
    let dir = exe
        .parent()
        .ok_or_else(|| anyhow::anyhow!("current exe has no directory"))?;
    let name = if cfg!(windows) {
        "mujica-vst-host.exe"
    } else {
        "mujica-vst-host"
    };
    // Normal app: target/debug/mujica-vst-host.exe (or sibling in a packaged
    // release directory). Examples and classic Cargo tests live one directory
    // deeper (`target/debug/examples`, `target/debug/deps`), and Cargo's
    // build-dir layout places test/example binaries under
    // `target/<profile>/build/<pkg>/<hash>/out/`.
    let mut candidates = vec![dir.join(name)];
    if let Some(parent) = dir.parent() {
        candidates.push(parent.join(name));
    }
    if dir.file_name().and_then(|s| s.to_str()) == Some("out") {
        for ancestor in dir.ancestors().skip(1).take(4) {
            if ancestor.file_name().and_then(|s| s.to_str()) == Some("build")
                && let Some(profile_dir) = ancestor.parent()
            {
                candidates.push(profile_dir.join(name));
                break;
            }
        }
    }
    for helper in candidates {
        if helper.exists() {
            return Ok(helper);
        }
    }
    anyhow::bail!(
        "VST helper not found next to {} (build it with `cargo build`)",
        exe.display()
    )
}

fn configure_test_plugin_env(command: &mut Command, allow_test_plugin: bool) {
    if allow_test_plugin {
        command.env(ALLOW_TEST_PLUGIN_ENV, "1");
    } else {
        command.env_remove(ALLOW_TEST_PLUGIN_ENV);
    }
}

fn spawn_reader(stdout: ChildStdout) -> Receiver<(Option<u64>, HelperEvent)> {
    let (tx, rx) = channel();
    std::thread::Builder::new()
        .name("mujica-vst-helper-events".into())
        .spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines() {
                let Ok(line) = line else {
                    break;
                };
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                match serde_json::from_str::<Reply>(line) {
                    Ok(Reply { id, event }) => {
                        let _ = tx.send((id, event));
                    }
                    Err(_) => {
                        // Never let plugin chatter poison the protocol.
                        eprintln!("vst-helper: {line}");
                    }
                }
            }
            let _ = tx.send((None, HelperEvent::Exited));
        })
        .expect("failed to spawn helper reader thread");
    rx
}

#[cfg(test)]
mod tests {
    use super::{HELPER_PID_FILE, helper_dir_owner, new_helper_temp_dir, process_is_alive};

    #[test]
    fn load_timeout_override_is_applied_and_reset() {
        use super::{effective_load_timeout, set_load_timeout_override};
        use std::time::Duration;

        set_load_timeout_override(None);
        assert_eq!(effective_load_timeout(), Duration::from_secs(240));
        set_load_timeout_override(Some(Duration::from_secs(45)));
        assert_eq!(effective_load_timeout(), Duration::from_secs(45));
        set_load_timeout_override(None);
        assert_eq!(effective_load_timeout(), Duration::from_secs(240));
    }

    /// Review M13: a helper whose audio thread stops making progress for STALL
    /// counts as dead; one still loading (no beat yet) or beating does not, and a
    /// request restarts the clock.
    #[test]
    fn a_frozen_heartbeat_means_a_hung_helper() {
        use super::{Heartbeat, STALL};
        use std::time::{Duration, Instant};
        let t0 = Instant::now();
        let mut h = Heartbeat::default();
        assert!(h.alive(0, t0));
        assert!(h.alive(0, t0 + STALL * 3), "still loading");
        assert!(h.alive(5, t0 + STALL * 3));
        assert!(h.alive(9, t0 + STALL * 4), "beating");
        assert!(h.alive(9, t0 + STALL * 4 + Duration::from_secs(1)));
        assert!(!h.alive(9, t0 + STALL * 5), "frozen for STALL");
        h.reset();
        assert!(h.alive(9, t0 + STALL * 9), "a request restarts the clock");
        assert!(!h.alive(9, t0 + STALL * 10));
    }

    /// A pid that belonged to a process which has already exited.
    fn dead_pid() -> u32 {
        let mut cmd = if cfg!(windows) {
            let mut c = std::process::Command::new("cmd");
            c.args(["/C", "exit"]);
            c
        } else {
            std::process::Command::new("true")
        };
        let child = cmd.spawn().unwrap();
        let pid = child.id();
        child.wait_with_output().unwrap();
        assert!(!process_is_alive(pid), "the waited child must be gone");
        pid
    }

    /// Starting a second helper must leave the first one's `%TEMP%` alone, and only
    /// clear what earlier runs of Mujica left behind.
    #[test]
    fn each_helper_gets_its_own_temp_dir() {
        let root =
            std::env::temp_dir().join(format!("mujica-helper-tmp-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        // pid 1 is init and still alive, so it must not stand in for an exited Mujica.
        let dead = dead_pid();
        std::fs::create_dir_all(root.join(format!("{dead}-0"))).unwrap();
        std::fs::write(root.join(format!("{dead}-0")).join("stale"), b"x").unwrap();
        std::fs::write(root.join("loose-file-from-old-builds"), b"x").unwrap();

        let first = new_helper_temp_dir(&root, 42, 0).unwrap();
        std::fs::write(first.join("zmq-ipc"), b"in use").unwrap();
        let second = new_helper_temp_dir(&root, 42, 1).unwrap();

        assert_ne!(first, second);
        assert!(
            first.join("zmq-ipc").exists(),
            "a running helper's files survive"
        );
        assert!(
            second.read_dir().unwrap().next().is_none(),
            "a new helper starts empty"
        );
        assert!(
            !root.join(format!("{dead}-0")).exists(),
            "an earlier run's directory is cleared"
        );
        assert!(!root.join("loose-file-from-old-builds").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Two Mujica instances share the data directory. Loading a plugin in the second must
    /// not delete the first one's helper files while that process is still alive.
    #[test]
    fn a_live_other_mujica_keeps_its_helper_dir() {
        let root =
            std::env::temp_dir().join(format!("mujica-helper-tmp-live-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let me = std::process::id();
        assert!(process_is_alive(me));
        assert!(
            !process_is_alive(u32::MAX),
            "a pid that cannot exist is not alive"
        );
        assert_eq!(helper_dir_owner(&format!("{me}-3")), Some(me));
        assert_eq!(helper_dir_owner("not-a-dir"), None);

        let other = root.join(format!("{me}-7"));
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(other.join("zmq-ipc"), b"in use").unwrap();
        // A dead owner's leftovers still go.
        let dead = dead_pid();
        std::fs::create_dir_all(root.join(format!("{dead}-0"))).unwrap();

        let mine = new_helper_temp_dir(&root, me.wrapping_add(1), 0).unwrap();
        assert!(
            other.join("zmq-ipc").exists(),
            "the other live Mujica's helper files survive"
        );
        assert!(!root.join(format!("{dead}-0")).exists());
        assert!(mine.read_dir().unwrap().next().is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Mujica crashed while its helper was still loading a plugin: the UI pid is dead
    /// but the helper is alive. Its directory must survive until the helper exits.
    #[test]
    fn a_running_helper_of_a_crashed_mujica_keeps_its_dir() {
        let root =
            std::env::temp_dir().join(format!("mujica-helper-tmp-orphan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dead_ui = dead_pid();
        let me = std::process::id();

        // Helper still running (this test process stands in for it).
        let orphan = root.join(format!("{dead_ui}-0"));
        std::fs::create_dir_all(&orphan).unwrap();
        std::fs::write(orphan.join(HELPER_PID_FILE), me.to_string()).unwrap();
        std::fs::write(orphan.join("zmq-ipc"), b"in use").unwrap();
        // Helper gone too: this one may be cleared.
        let gone = root.join(format!("{dead_ui}-1"));
        std::fs::create_dir_all(&gone).unwrap();
        std::fs::write(gone.join(HELPER_PID_FILE), dead_pid().to_string()).unwrap();

        new_helper_temp_dir(&root, me.wrapping_add(1), 0).unwrap();
        assert!(
            orphan.join("zmq-ipc").exists(),
            "a live helper's files survive"
        );
        assert!(!gone.exists(), "a dead helper's directory is cleared");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn production_helper_clears_test_plugin_env() {
        use super::{ALLOW_TEST_PLUGIN_ENV, configure_test_plugin_env};
        use std::ffi::OsStr;

        let mut prod = std::process::Command::new("mujica-vst-host");
        configure_test_plugin_env(&mut prod, false);
        assert!(
            prod.get_envs()
                .any(|(k, v)| k == OsStr::new(ALLOW_TEST_PLUGIN_ENV) && v.is_none()),
            "production spawn must explicitly remove {ALLOW_TEST_PLUGIN_ENV} so it cannot inherit it from the parent"
        );

        let mut test = std::process::Command::new("mujica-vst-host");
        configure_test_plugin_env(&mut test, true);
        assert!(
            test.get_envs()
                .any(|(k, v)| k == OsStr::new(ALLOW_TEST_PLUGIN_ENV) && v == Some(OsStr::new("1"))),
            "test spawn must set {ALLOW_TEST_PLUGIN_ENV}=1"
        );
    }
}
