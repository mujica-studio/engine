//! MIDI I/O for Mujica: live input from devices and Standard MIDI Files.

pub mod input;
pub mod smf;

pub use input::{LiveEvent, MidiHub, NoteSink, PortChange, TimedMidi};
