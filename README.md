# mujica-engine

Headless real-time Rust DAW engine for **Mujica Studio** — powering native OS audio, live hardware MIDI, 128-GM SoundFont2 (`A320U.sf2` + custom `.sf2`), out-of-process VST3/VST2 plugin hosting (`surf-vst-host`, verified with Kontakt 8), and offline 24-bit/48 kHz WAV bounce.

## Architecture

- **`mujica-engine`** (`apps/mujica-engine`): headless real-time audio/MIDI/VST daemon communicating via versioned line-delimited JSON on stdin/stdout so any UI shell (`mujica-studio/mujica` in Pion + Invar) drives real audio with zero FFI link coupling and full process isolation.
- **`surf-vst-host`** (`apps/surf-plugin-host`): out-of-process VST3/VST2 plugin host (one process per plugin, lock-free shared-memory audio/MIDI ring, native editor window & state persistence).
- **Crates**: `surf-core`, `surf-platform`, `surf-midi` (WinMM / CoreMIDI / ALSA), `surf-audio` (`cpal` WASAPI/CoreAudio/ALSA + M5 device-loss recovery + `rustysynth` + `hound` 24-bit WAV), `surf-plugin`, `surf-visual`.

## Build & Test

```bash
cargo test --workspace
cargo build --release -p mujica-engine -p surf-plugin-host
```

## License

Dual-licensed under MIT OR Apache-2.0.
