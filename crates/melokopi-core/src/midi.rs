//! Writing the melody as a standard MIDI file, for editors other than OpenUtau.
//!
//! The file has a single track and uses the same ticks as the .ustx project. The bytes are the
//! same as what the Python reference wrote with the `mido` library.

use std::path::Path;

use crate::pynum::round_half_even;
use crate::timeline::{Grid, TICKS_PER_BEAT, TickNote};

/// Loudness given to every note.
const VELOCITY: u8 = 90;

/// The melody cannot be written as a MIDI file.
#[derive(Debug, thiserror::Error)]
pub enum MidiError {
    #[error("MIDI has no note number {0}; the highest is 127")]
    Tone(u8),
    #[error("a MIDI time signature cannot have {0} beats per bar")]
    BeatsPerBar(u32),
    #[error("{0} BPM is too slow to be written in a MIDI file")]
    Tempo(f64),
    #[error("a note starts or ends before tick 0")]
    NegativeTime,
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

enum Message {
    /// A meta event: type byte and data.
    Meta(u8, Vec<u8>),
    /// A channel message: status byte and two data bytes.
    Channel(u8, [u8; 2]),
}

/// A single-track MIDI file (format 1) with the notes, the tempo changes of `grid`, and
/// `lyric` on every note.
pub fn to_bytes(notes: &[TickNote], grid: &Grid, lyric: &str) -> Result<Vec<u8>, MidiError> {
    let numerator = u8::try_from(grid.beats_per_bar())
        .map_err(|_| MidiError::BeatsPerBar(grid.beats_per_bar()))?;

    // (tick, order at the same tick, message); note-offs come before what starts at that tick.
    let mut events: Vec<(i64, u8, Message)> = Vec::with_capacity(3 * notes.len() + 1);
    for (tick, bpm) in grid.tempos() {
        // Microseconds per quarter note, in three bytes.
        let tempo = round_half_even(60.0 * 1e6 / bpm * 4.0 / 4.0);
        if !(0..=0xFF_FFFF).contains(&tempo) {
            return Err(MidiError::Tempo(bpm));
        }
        events.push((
            tick,
            1,
            Message::Meta(0x51, tempo.to_be_bytes()[5..].to_vec()),
        ));
    }
    for note in notes {
        if note.tone > 127 {
            return Err(MidiError::Tone(note.tone));
        }
        events.push((
            note.position,
            2,
            Message::Meta(0x05, lyric.as_bytes().to_vec()),
        ));
        events.push((
            note.position,
            3,
            Message::Channel(0x90, [note.tone, VELOCITY]),
        ));
        events.push((note.end(), 0, Message::Channel(0x80, [note.tone, 0])));
    }
    events.sort_by_key(|&(tick, order, _)| (tick, order));

    let mut track = Vec::new();
    write_meta(&mut track, 0, 0x03, b"Melody");
    // Numerator, denominator as a power of two, MIDI clocks per click, 32nd notes per quarter.
    write_meta(&mut track, 0, 0x58, &[numerator, 2, 24, 8]);
    let mut cursor = 0;
    let mut running_status = None;
    for (tick, _, message) in &events {
        let delta = u64::try_from(tick - cursor).map_err(|_| MidiError::NegativeTime)?;
        cursor = *tick;
        match message {
            Message::Meta(kind, data) => {
                write_meta(&mut track, delta, *kind, data);
                running_status = None;
            }
            Message::Channel(status, data) => {
                write_variable_int(&mut track, delta);
                // A message of the same kind as the one before leaves out its status byte.
                if running_status != Some(*status) {
                    track.push(*status);
                }
                track.extend_from_slice(data);
                running_status = Some(*status);
            }
        }
    }
    write_meta(&mut track, 0, 0x2F, &[]); // end of track

    let mut file = Vec::with_capacity(track.len() + 22);
    file.extend_from_slice(b"MThd");
    file.extend_from_slice(&6u32.to_be_bytes());
    file.extend_from_slice(&1u16.to_be_bytes()); // format 1
    file.extend_from_slice(&1u16.to_be_bytes()); // one track
    file.extend_from_slice(&(TICKS_PER_BEAT as u16).to_be_bytes());
    file.extend_from_slice(b"MTrk");
    file.extend_from_slice(&(track.len() as u32).to_be_bytes());
    file.extend_from_slice(&track);
    Ok(file)
}

/// Write the melody to a MIDI file. See [`to_bytes`].
pub fn write(
    path: impl AsRef<Path>,
    notes: &[TickNote],
    grid: &Grid,
    lyric: &str,
) -> Result<(), MidiError> {
    std::fs::write(path, to_bytes(notes, grid, lyric)?)?;
    Ok(())
}

fn write_meta(track: &mut Vec<u8>, delta: u64, kind: u8, data: &[u8]) {
    write_variable_int(track, delta);
    track.extend_from_slice(&[0xFF, kind]);
    write_variable_int(track, data.len() as u64);
    track.extend_from_slice(data);
}

/// MIDI's variable-length integer: seven bits per byte, most significant first, with the top
/// bit set on every byte but the last.
fn write_variable_int(track: &mut Vec<u8>, mut value: u64) {
    let mut bytes = [0u8; 10];
    let mut first = bytes.len() - 1;
    bytes[first] = (value & 0x7F) as u8;
    value >>= 7;
    while value > 0 {
        first -= 1;
        bytes[first] = (value & 0x7F) as u8 | 0x80;
        value >>= 7;
    }
    track.extend_from_slice(&bytes[first..]);
}
