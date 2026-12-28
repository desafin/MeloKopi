//! Putting phrases back together and dropping leaked notes. Ported from the note tests in
//! `tests/test_units.py`.

mod support;

use melokopi_core::notes::{PhraseNote, RawNote, append_chunk_notes, drop_faint_notes};
use melokopi_core::slicer::Chunk;

/// An easy sample rate for arithmetic: one sample per millisecond.
const RATE: u32 = 1000;

fn chunk(start_seconds: f64, forced: bool) -> Chunk {
    Chunk {
        start: (start_seconds * f64::from(RATE)) as usize,
        len: 1,
        forced,
    }
}

fn phrase(entries: &[(f64, f64, bool)]) -> Vec<PhraseNote> {
    entries
        .iter()
        .map(|&(duration, pitch, voiced)| PhraseNote::new(duration, pitch, voiced))
        .collect()
}

#[test]
fn chunk_notes_are_placed_after_rests() {
    let mut notes = Vec::new();
    let result = phrase(&[
        (0.25, 0.0, false),
        (0.5, 60.2, true),
        (0.1, 0.0, false),
        (0.4, 62.0, true),
    ]);
    append_chunk_notes(&mut notes, &chunk(10.0, false), &result, RATE);
    assert_eq!(
        notes,
        [
            RawNote::new(10.25, 10.75, 60.2),
            RawNote::new(10.85, 11.25, 62.0)
        ]
    );
}

#[test]
fn held_note_across_a_forced_cut_is_rejoined() {
    let mut notes = Vec::new();
    append_chunk_notes(
        &mut notes,
        &chunk(0.0, false),
        &phrase(&[(1.0, 64.0, true), (3.0, 67.2, true)]),
        RATE,
    );
    append_chunk_notes(
        &mut notes,
        &chunk(4.0, true),
        &phrase(&[(1.0, 66.8, true), (1.0, 60.0, true)]),
        RATE,
    );
    assert_eq!(notes.len(), 3);
    assert_eq!((notes[1].start, notes[1].end), (1.0, 5.0));
    assert!((notes[1].pitch - 67.1).abs() < 1e-6); // 3 s at 67.2 and 1 s at 66.8
    assert_eq!(notes[2], RawNote::new(5.0, 6.0, 60.0));
}

#[test]
fn notes_are_not_joined_without_a_forced_cut_or_across_pitches() {
    let mut notes = Vec::new();
    append_chunk_notes(
        &mut notes,
        &chunk(0.0, false),
        &phrase(&[(1.0, 64.0, true)]),
        RATE,
    );
    append_chunk_notes(
        &mut notes,
        &chunk(1.0, false),
        &phrase(&[(1.0, 64.0, true)]),
        RATE,
    );
    append_chunk_notes(
        &mut notes,
        &chunk(2.0, true),
        &phrase(&[(1.0, 67.0, true)]),
        RATE,
    );
    append_chunk_notes(
        &mut notes,
        &chunk(3.0, true),
        &phrase(&[(0.5, 0.0, false), (1.0, 67.0, true)]),
        RATE,
    );
    assert_eq!(notes.len(), 4);
}

#[test]
fn faint_notes_are_dropped_as_leakage() {
    let rate = 8000;
    let mut mono = support::tone(rate, 12.0, 0.3, 220.0);
    let second = rate as usize;
    for sample in &mut mono[..2 * second] {
        *sample *= 0.3; // a softly sung opening, 10 dB down: still singing
    }
    for sample in &mut mono[10 * second..] {
        *sample *= 0.03; // 30 dB down: what is left of the band after the singer stops
    }
    let notes: Vec<RawNote> = (0..12)
        .map(|i| RawNote::new(f64::from(i), f64::from(i) + 0.9, 60.0))
        .collect();

    let (kept, dropped) = drop_faint_notes(&notes, &mono, rate);
    assert_eq!(dropped, 2);
    assert_eq!(kept, notes[..10]);

    // Too few notes to know what is typical: nothing is dropped.
    let few = &notes[8..];
    assert_eq!(drop_faint_notes(few, &mono, rate), (few.to_vec(), 0));
}
