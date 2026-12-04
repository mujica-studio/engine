//! General MIDI Level 1 instrument catalog, families, and drum kits.
//!
//! Pure data and lookup helpers shared across the core model, MIDI import/export,
//! SoundFont preset browsing, and UI pickers.

use crate::song::DRUM_CHANNEL;

/// Number of standard General MIDI programs (`0..=127`).
pub const PROGRAM_COUNT: usize = 128;

/// Number of standard General MIDI instrument families (8 programs per family).
pub const FAMILY_COUNT: usize = 16;

/// General MIDI Level 1 family names, indexed by `program / 8`.
pub const GM_FAMILIES: [&str; FAMILY_COUNT] = [
    "Piano",
    "Chromatic Percussion",
    "Organ",
    "Guitar",
    "Bass",
    "Strings",
    "Ensemble",
    "Brass",
    "Reed",
    "Pipe",
    "Synth Lead",
    "Synth Pad",
    "Synth Effects",
    "Ethnic",
    "Percussive",
    "Sound Effects",
];

/// General MIDI Level 1 melodic instrument names, indexed by 0-based program (`0..=127`).
pub const GM_INSTRUMENTS: [&str; PROGRAM_COUNT] = [
    // 0..8: Piano
    "Acoustic Grand Piano",
    "Bright Acoustic Piano",
    "Electric Grand Piano",
    "Honky-tonk Piano",
    "Electric Piano 1",
    "Electric Piano 2",
    "Harpsichord",
    "Clavinet",
    // 8..16: Chromatic Percussion
    "Celesta",
    "Glockenspiel",
    "Music Box",
    "Vibraphone",
    "Marimba",
    "Xylophone",
    "Tubular Bells",
    "Dulcimer",
    // 16..24: Organ
    "Drawbar Organ",
    "Percussive Organ",
    "Rock Organ",
    "Church Organ",
    "Reed Organ",
    "Accordion",
    "Harmonica",
    "Tango Accordion",
    // 24..32: Guitar
    "Acoustic Guitar (nylon)",
    "Acoustic Guitar (steel)",
    "Electric Guitar (jazz)",
    "Electric Guitar (clean)",
    "Electric Guitar (muted)",
    "Overdriven Guitar",
    "Distortion Guitar",
    "Guitar Harmonics",
    // 32..40: Bass
    "Acoustic Bass",
    "Electric Bass (finger)",
    "Electric Bass (pick)",
    "Fretless Bass",
    "Slap Bass 1",
    "Slap Bass 2",
    "Synth Bass 1",
    "Synth Bass 2",
    // 40..48: Strings
    "Violin",
    "Viola",
    "Cello",
    "Contrabass",
    "Tremolo Strings",
    "Pizzicato Strings",
    "Orchestral Harp",
    "Timpani",
    // 48..56: Ensemble
    "String Ensemble 1",
    "String Ensemble 2",
    "Synth Strings 1",
    "Synth Strings 2",
    "Choir Aahs",
    "Voice Oohs",
    "Synth Choir",
    "Orchestra Hit",
    // 56..64: Brass
    "Trumpet",
    "Trombone",
    "Tuba",
    "Muted Trumpet",
    "French Horn",
    "Brass Section",
    "Synth Brass 1",
    "Synth Brass 2",
    // 64..72: Reed
    "Soprano Sax",
    "Alto Sax",
    "Tenor Sax",
    "Baritone Sax",
    "Oboe",
    "English Horn",
    "Bassoon",
    "Clarinet",
    // 72..80: Pipe
    "Piccolo",
    "Flute",
    "Recorder",
    "Pan Flute",
    "Blown Bottle",
    "Shakuhachi",
    "Whistle",
    "Ocarina",
    // 80..88: Synth Lead
    "Lead 1 (square)",
    "Lead 2 (sawtooth)",
    "Lead 3 (calliope)",
    "Lead 4 (chiff)",
    "Lead 5 (charang)",
    "Lead 6 (voice)",
    "Lead 7 (fifths)",
    "Lead 8 (bass + lead)",
    // 88..96: Synth Pad
    "Pad 1 (new age)",
    "Pad 2 (warm)",
    "Pad 3 (polysynth)",
    "Pad 4 (choir)",
    "Pad 5 (bowed)",
    "Pad 6 (metallic)",
    "Pad 7 (halo)",
    "Pad 8 (sweep)",
    // 96..104: Synth Effects
    "FX 1 (rain)",
    "FX 2 (soundtrack)",
    "FX 3 (crystal)",
    "FX 4 (atmosphere)",
    "FX 5 (brightness)",
    "FX 6 (goblins)",
    "FX 7 (echoes)",
    "FX 8 (sci-fi)",
    // 104..112: Ethnic
    "Sitar",
    "Banjo",
    "Shamisen",
    "Koto",
    "Kalimba",
    "Bagpipe",
    "Fiddle",
    "Shanai",
    // 112..120: Percussive
    "Tinkle Bell",
    "Agogo",
    "Steel Drums",
    "Woodblock",
    "Taiko Drum",
    "Melodic Tom",
    "Synth Drum",
    "Reverse Cymbal",
    // 120..128: Sound Effects
    "Guitar Fret Noise",
    "Breath Noise",
    "Seashore",
    "Bird Tweet",
    "Telephone Ring",
    "Helicopter",
    "Applause",
    "Gunshot",
];

/// Standard General MIDI / GS drum kit programs on MIDI channel 10 (0-based 9, Bank 128).
pub const GM_DRUM_KITS: &[(u8, &str)] = &[
    (0, "Standard Kit"),
    (8, "Room Kit"),
    (16, "Power Kit"),
    (24, "Electronic Kit"),
    (25, "TR-808 Kit"),
    (32, "Jazz Kit"),
    (40, "Brush Kit"),
    (48, "Orchestra Kit"),
    (56, "SFX Kit"),
];

/// Standard General MIDI name for melodic program `0..=127`.
pub fn instrument_name(program: u8) -> &'static str {
    GM_INSTRUMENTS[(program & 127) as usize]
}

/// Standard General MIDI / GS drum kit name for a percussion program on channel 10.
pub fn drum_kit_name(program: u8) -> &'static str {
    let p = program & 127;
    GM_DRUM_KITS
        .iter()
        .find(|&&(id, _)| id == p)
        .map_or("Standard Kit", |&(_, name)| name)
}

/// Standard GM display name for `(channel, program)`: drum kit on MIDI channel 10
/// (`DRUM_CHANNEL == 9`), melodic instrument on all other channels.
pub fn program_name(channel: u8, program: u8) -> &'static str {
    if channel == DRUM_CHANNEL {
        drum_kit_name(program)
    } else {
        instrument_name(program)
    }
}

/// GM family index (`0..16`) containing melodic `program` (`0..=127`).
pub fn family_index(program: u8) -> usize {
    ((program & 127) as usize) / 8
}

/// Name of GM family `index` (`0..16`).
pub fn family_name(index: usize) -> &'static str {
    GM_FAMILIES[index.min(FAMILY_COUNT - 1)]
}

/// Inclusive range of 0-based GM programs belonging to family `index` (`0..16`).
pub fn family_programs(index: usize) -> std::ops::Range<u8> {
    let start = (index.min(FAMILY_COUNT - 1) * 8) as u8;
    start..start + 8
}

/// Step to the next/previous standard drum kit program (`delta > 0` forward, `delta < 0` back).
pub fn step_drum_kit(current: u8, delta: i32) -> u8 {
    let p = current & 127;
    let idx = GM_DRUM_KITS
        .iter()
        .position(|&(id, _)| id == p)
        .unwrap_or(0);
    let len = GM_DRUM_KITS.len() as isize;
    let next = (idx as isize + delta as isize).rem_euclid(len) as usize;
    GM_DRUM_KITS[next].0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gm_catalog_covers_all_128_programs_and_16_families() {
        assert_eq!(GM_INSTRUMENTS.len(), 128);
        assert_eq!(GM_FAMILIES.len(), 16);
        assert_eq!(instrument_name(0), "Acoustic Grand Piano");
        assert_eq!(instrument_name(40), "Violin");
        assert_eq!(instrument_name(127), "Gunshot");
        assert_eq!(family_name(family_index(0)), "Piano");
        assert_eq!(family_name(family_index(40)), "Strings");
        assert_eq!(family_name(family_index(127)), "Sound Effects");
        assert_eq!(family_programs(0), 0..8);
        assert_eq!(family_programs(15), 120..128);
    }

    #[test]
    fn drum_channel_resolves_drum_kit_names() {
        assert_eq!(program_name(0, 0), "Acoustic Grand Piano");
        assert_eq!(program_name(DRUM_CHANNEL, 0), "Standard Kit");
        assert_eq!(program_name(DRUM_CHANNEL, 32), "Jazz Kit");
        assert_eq!(step_drum_kit(0, 1), 8);
        assert_eq!(step_drum_kit(0, -1), 56);
    }
}
