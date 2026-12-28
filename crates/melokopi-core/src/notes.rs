//! Sung notes as the note model hears them, and the clean-up that needs no model.

use crate::pynum::{mean, median, round_half_even};
use crate::slicer::Chunk;

/// A sung note as the model heard it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawNote {
    /// Onset in seconds from the start of the recording.
    pub start: f64,
    /// End in seconds from the start of the recording.
    pub end: f64,
    /// MIDI note number. Fractional values mean the note was sung off the equal-tempered pitch.
    pub pitch: f64,
}

impl RawNote {
    pub fn new(start: f64, end: f64, pitch: f64) -> Self {
        Self { start, end, pitch }
    }
}

/// One entry of what the note model returns for a phrase: a stretch of time that is either a
/// note or a rest. The entries follow each other without gaps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhraseNote {
    /// Length in seconds.
    pub duration: f64,
    /// MIDI note number; meaningless for a rest.
    pub pitch: f64,
    /// False for a rest.
    pub voiced: bool,
}

impl PhraseNote {
    pub fn new(duration: f64, pitch: f64, voiced: bool) -> Self {
        Self {
            duration,
            pitch,
            voiced,
        }
    }
}

/// A note this much quieter than the song's typical note is accompaniment that leaked into the
/// separated vocal, not singing. In 1368 sung notes checked across 11 recordings the quietest
/// was 17 dB below the median note; a leaked bass note was 25 dB below.
pub const FAINT_DB: f64 = 20.0;

/// Remove notes that are far quieter than the rest. Returns the notes kept and the number
/// dropped.
///
/// Where the singer rests, a separated vocal still holds a faint remainder of the instruments,
/// and the note model sometimes hears a note in it. With fewer than eight notes there is no
/// telling what is typical, and nothing is dropped.
///
/// `mono` is the recording the notes were transcribed from, at `sample_rate`.
pub fn drop_faint_notes(
    notes: &[RawNote],
    mono: &[f32],
    sample_rate: u32,
) -> (Vec<RawNote>, usize) {
    if notes.len() < 8 {
        return (notes.to_vec(), 0);
    }
    let rate = f64::from(sample_rate);
    let levels: Vec<f64> = notes
        .iter()
        .map(|note| {
            let first = (note.start * rate) as i64;
            let last = (first + 1).max((note.end * rate) as i64);
            let (first, last) = slice_bounds(mono.len(), first, last);
            if last <= first {
                return -120.0;
            }
            let squares: Vec<f64> = mono[first..last]
                .iter()
                .map(|&sample| f64::from(sample) * f64::from(sample))
                .collect();
            10.0 * (mean(&squares) + 1e-12).log10()
        })
        .collect();
    let limit = median(&levels) - FAINT_DB;
    let kept: Vec<RawNote> = notes
        .iter()
        .zip(&levels)
        .filter(|(_, level)| **level >= limit)
        .map(|(note, _)| *note)
        .collect();
    let dropped = notes.len() - kept.len();
    (kept, dropped)
}

/// Bounds of the Python slice `sequence[first:last]` for a sequence of `length` items.
fn slice_bounds(length: usize, first: i64, last: i64) -> (usize, usize) {
    let length = length as i64;
    let clamp = |index: i64| {
        let index = if index < 0 { index + length } else { index };
        index.clamp(0, length) as usize
    };
    (clamp(first), clamp(last))
}

/// Place the notes of one phrase on the recording's time axis and append them to `notes`.
///
/// `result` is what the note model returned for the phrase `chunk`, in order. Rests and empty
/// entries only advance the time. When the phrase begins at a forced cut that ran through a
/// held note, its first note is glued to the last note of the previous phrase: same rounded
/// pitch, no gap, and the pitch becomes the average weighted by duration.
pub fn append_chunk_notes(
    notes: &mut Vec<RawNote>,
    chunk: &Chunk,
    result: &[PhraseNote],
    sample_rate: u32,
) {
    let mut time = chunk.start as f64 / f64::from(sample_rate);
    let mut first = true;
    for entry in result {
        let (start, end) = (time, time + entry.duration);
        time = end;
        if !entry.voiced || entry.duration <= 0.0 {
            first = false;
            continue;
        }
        let glued = match notes.last() {
            Some(previous)
                if first
                    && chunk.forced
                    && (previous.end - start).abs() < 1e-3
                    && round_half_even(previous.pitch) == round_half_even(entry.pitch) =>
            {
                // A forced cut ran through a held note: glue the two halves back together.
                let weight = (previous.end - previous.start) / (end - previous.start);
                let pitch = previous.pitch * weight + entry.pitch * (1.0 - weight);
                Some(RawNote::new(previous.start, end, pitch))
            }
            _ => None,
        };
        match glued {
            Some(note) => *notes.last_mut().expect("there is a previous note") = note,
            None => notes.push(RawNote::new(start, end, entry.pitch)),
        }
        first = false;
    }
}
